"""N1 training. No split beyond June 2033 is requested by any fit."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from time import perf_counter, process_time

import numpy as np
import torch

from .. import network, trial, weekday
from ..common import HERE, digest, load_npz, read_json, utc, write_json
from ..metrics import choose_thresholds
from ..objectives import batches
from ..temporal_fit import recent_context
from ..windows import batch_targets, unpack
from . import PLAN, model

RECIPE = "recipes/r39.json"
STAT = ("default", "weak", "strong")


def options(method):
    return STAT if method == "weekday" else PLAN["neural"]


def roster():
    for method in PLAN["methods"]:
        for view in PLAN["inputs"]:
            for objective in options(method):
                for seed in (0,) if method == "weekday" else PLAN["seeds"]:
                    yield method, view, objective, seed


def task_name(key):
    if key not in roster():
        raise ValueError("Unregistered task")
    return "-".join(map(str, key))


def dest(root, key):
    return root / "runs" / task_name(key)


def filename(method):
    return "statistics.npz" if method == "weekday" else "best.pt"


def specification(key, plan):
    method, view, objective, seed = key
    recipe = read_json(HERE / RECIPE)
    arch, windows, fit = trial.materialize_config(recipe, method)
    if (
        fit.epochs != PLAN["epochs"]
        or recipe["name"] != PLAN["recipe"]
        or windows.steps != (12, 24, 28)
    ):
        raise ValueError("Different N1 training schedule or window")
    spec = {
        "key": list(key),
        "plan": plan,
        "method": method,
        "input": view,
        "objective": objective,
        "seed": seed,
        "windows": asdict(windows),
        "fit": asdict(fit),
    }
    if method == "weekday":
        spec["settings"] = dict(
            weekday.options(recipe), alpha=PLAN["weekday_alpha"][STAT.index(objective)]
        )
    else:
        spec["arch"] = asdict(arch)
    return spec


def signature(net, view):
    """Only compare the common initialization. Clock features enter at zero weight."""
    proof = hashlib.sha256()
    for k, w in net.state_dict().items():
        if view == "clock" and k == "signal_projection.weight":
            if torch.any(w != 0):
                raise ValueError("Nonzero clock initialization")
            continue
        name = k.replace("signal_projection.original.", "signal_projection.")
        proof.update(name.encode())
        proof.update(w.detach().cpu().numpy().tobytes())
    return proof.hexdigest()


def train_epoch(
    net, head, optimizer, training, bank, weights, local_weight, fit, seed, epoch
):
    """Use one forward pass for the original four tasks and the optional local task."""
    begin = perf_counter()
    cpu = process_time()
    net.train()
    positions = bank.positions("train")
    rng = np.random.default_rng([seed, epoch, 9917])
    parameters = list(net.parameters()) + (
        [] if head is None else list(head.parameters())
    )
    history = hashlib.sha256()
    totals = np.zeros(6)
    count = 0
    for codes in batches(positions, fit.batch, seed, epoch, fit.person_batches):
        batch = network.torch_batch(bank.input(codes))
        kept = recent_context(batch, rng, fit.shorten_days)
        y = batch_targets(training, codes)
        y["future"], y["future_mask"] = bank.supervise(codes)
        masked = network.mask_current(batch, fit.masking)
        history.update(codes.tobytes())
        history.update(bytes([kept]))
        history.update(masked[1].numpy().tobytes())
        optimizer.zero_grad(set_to_none=True)
        output, taps = model.train_forward(net, batch)
        targets = network.torch_batch(y)
        base, pieces = network.losses(
            output,
            targets,
            weights,
            aux=fit.auxiliary,
            ssl=fit.ssl,
            reconstruction=masked,
        )
        if head is not None:
            extra = head.loss(taps, targets, local_weight)
            loss = base + PLAN["local_weight"] * extra
        else:
            extra = base.new_zeros(())
            loss = base
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, fit.clip, error_if_nonfinite=True)
        optimizer.step()
        totals += np.r_[
            float(loss.detach()), pieces.numpy(), float(extra.detach())
        ] * len(codes)
        count += len(codes)
    if count != positions.size:
        raise RuntimeError("A training hour was dropped")
    history.update(torch.get_rng_state().numpy().tobytes())
    return {
        "loss": (totals / count).tolist(),
        "schedule": history.hexdigest(),
        "hours": count,
        "train_s": perf_counter() - begin,
        "cpu_s": process_time() - cpu,
    }


def neural(out, bank, labels, valid, spec):
    seed = spec["seed"]
    trial.seed_all(seed)
    fit = trial.Fit(**spec["fit"])
    arch = network.Architecture(**spec["arch"])
    objective = spec["objective"]
    view = spec["input"]
    extra, aux = model.target_set(labels["y"], objective, fit.pos_power)
    training = {**labels, **extra}
    size = np.prod(labels["y"].shape[:2])
    events = labels["y"].sum((0, 1))
    weights = torch.from_numpy(((size - events) / events) ** fit.pos_power).float()
    if aux is not None:
        torch.testing.assert_close(weights, aux[:, 0], atol=0, rtol=0)
    net = model.build(arch, bank.day_counts, view)
    initial = signature(net, view)
    head = (
        None if objective == "original" else model.LocalHeads(objective, arch.readout)
    )
    params = list(net.parameters()) + ([] if head is None else list(head.parameters()))
    optimizer = torch.optim.AdamW(params, lr=fit.lr, weight_decay=fit.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=fit.epochs, eta_min=fit.lr * 0.13
    )
    logs = []
    checkpoint = out / "resume.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["spec"] != spec or saved["initial"] != initial:
            raise ValueError("Different N1 resume configuration")
        net.load_state_dict(saved["weights"], strict=True)
        if head is not None:
            head.load_state_dict(saved["local"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        torch.set_rng_state(saved["rng"])
        logs = saved["logs"]
        print(utc(), out.name, "resume after", len(logs), flush=True)
    for epoch in range(len(logs) + 1, fit.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        record = train_epoch(
            net, head, optimizer, training, bank, weights, aux, fit, seed, epoch
        )
        schedule.step()
        pred, cal_s = trial.predict(net, bank, "cal", scores_only=True)
        cut, score = choose_thresholds(valid, pred["prob"])
        improved = not logs or score > max(x["calibration"] for x in logs)
        logs.append(
            dict(
                record,
                epoch=epoch,
                at=utc(),
                cal_s=cal_s,
                lr=lr,
                calibration=score,
                threshold=cut.tolist(),
            )
        )
        if improved:
            trial.save_pt(
                out / "best.pt",
                {
                    "format": model.FORMAT,
                    "weights": net.state_dict(),
                    "spec": spec,
                    "cut": cut.tolist(),
                    "epoch": epoch,
                    "catalog": bank.catalog,
                },
            )
        trial.save_pt(
            checkpoint,
            {
                "spec": spec,
                "initial": initial,
                "weights": net.state_dict(),
                "local": None if head is None else head.state_dict(),
                "optimizer": optimizer.state_dict(),
                "schedule": schedule.state_dict(),
                "rng": torch.get_rng_state(),
                "logs": logs,
            },
        )
        write_json(out / "epochs.json", logs)
        print(
            utc(),
            out.name,
            epoch,
            f"cal={score:.5f}",
            round(record["train_s"], 2),
            round(record["cpu_s"], 2),
            flush=True,
        )
    write_json(out / "epochs.json", logs)
    restored, windows, threshold = model.load(out / "best.pt")
    best = max(logs, key=lambda x: x["calibration"])
    check, verify_s = trial.predict(restored, bank, "cal", scores_only=True)
    cut, value = choose_thresholds(valid, check["prob"])
    np.testing.assert_array_equal(cut, threshold)
    if (
        value != best["calibration"]
        or threshold.tolist() != best["threshold"]
        or windows != bank.windows
    ):
        raise ValueError("N1 best model or calibration threshold is inconsistent")
    return {
        **model.describe(restored, windows.steps, view),
        "spec": spec,
        "initial": initial,
        "local_parameters": 0
        if head is None
        else sum(p.numel() for p in head.parameters()),
        "sha256": digest(out / "best.pt"),
        "train_s": sum(e["train_s"] for e in logs),
        "cpu_s": sum(e["cpu_s"] for e in logs),
        "calibration_s": verify_s + sum(e["cal_s"] for e in logs),
        "calibration": value,
        "epoch": best["epoch"],
        "threshold": cut.tolist(),
        "pos_weight": weights.tolist(),
        "local_weight": None if aux is None else aux.tolist(),
    }


def regression(out, bank, labels, valid, spec):
    trial.seed_all(0)
    begin = perf_counter()
    cpu = process_time()
    config = spec["settings"]
    profile = weekday.fit_profile(bank, labels, config["shrink"])
    codes = bank.positions("train").ravel()
    for i in range(0, len(codes), 1024):
        batch = codes[i : i + 1024]
        rows = weekday.statistics_input(
            bank.input(batch), profile, weekday.slot(unpack(batch)[1]), config["detail"]
        )
        if not i:
            x = np.empty((len(codes), rows.shape[1]), np.float32)
        x[i : i + len(batch)] = rows
    fitted = weekday.fit_logistic(
        x,
        labels["y"].reshape(-1, 3),
        config["alpha"],
        spec["fit"]["pos_power"],
        config["max_iter"],
    )
    elapsed, spent = perf_counter() - begin, process_time() - cpu
    del x
    state = {**fitted, **profile}
    cal, timer = weekday.weekday_predict(state, bank, "cal", config)
    cut, value = choose_thresholds(valid, cal["prob"])
    path = out / "statistics.npz"
    trial.save_predictions(path, dict(state, cut=cut))
    replay = load_npz(path)
    for k, v in state.items():
        np.testing.assert_array_equal(replay[k], v)
    np.testing.assert_array_equal(replay["cut"], cut)
    iterations = int(fitted["iterations"])
    write_json(
        out / "epochs.json",
        [
            {
                "epoch": iterations,
                "threshold": cut.tolist(),
                "calibration": value,
                "hours": len(codes),
                "train_s": elapsed,
                "cpu_s": spent,
                "cal_s": timer,
            }
        ],
    )
    return {
        "spec": spec,
        "parameters": int(fitted["beta"].size),
        "local_parameters": 0,
        "table_cells": sum(v.size for v in profile.values()),
        "sha256": digest(path),
        "epoch": iterations,
        "threshold": cut.tolist(),
        "calibration": value,
        "converged": bool(fitted["converged"]),
        "train_s": elapsed,
        "cpu_s": spent,
        "calibration_s": timer,
    }
