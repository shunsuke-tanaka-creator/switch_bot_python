"""C1 only fits in this module. Every new fit must be sealed before development inference."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from time import perf_counter

import numpy as np
import torch

from .. import trial, weekday
from ..common import HERE, digest, load_npz, read_json, utc, write_json
from ..metrics import choose_thresholds
from ..network import Architecture, MultiRate
from ..weekly_pairs import fit as weekly
from ..windows import WindowBank, Windows, targets, unpack
from . import shape

FORMAT = "1101-v1-development-C1"
EXPECTED = HERE / "state_memory/r39_expected.json"


def load_model(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["format"] != FORMAT:
        raise ValueError("Not a C1 checkpoint")
    spec = state["spec"]
    net = MultiRate(Architecture(**spec["arch"]), state["weights"]["day_counts"])
    shape.augment(net, spec["rule"])
    net.load_state_dict(state["weights"], strict=True)
    return net.eval(), Windows(**spec["windows"]), np.asarray(state["cut"], np.float32)


def compare_zero(key, scores, cut, objective, original):
    _, method, seed = key
    ref = read_json(EXPECTED)[f"r39-{method}-{seed}"]["cal"]
    if (
        list(scores.shape) != ref["shape"]
        or scores.dtype.str != ref["type"]
        or hashlib.sha256(scores.tobytes()).hexdigest() != ref["sha256"]
    ):
        raise ArithmeticError("C1 must start at the same r39 probabilities")
    np.testing.assert_array_equal(cut, original["threshold"])
    np.testing.assert_allclose(objective, original["cal"]["macro"], rtol=0, atol=1e-7)
    return ref["sha256"]


def neural(root, dest, out, key):
    rule, method, seed = key
    reference = ("repeat", method, seed)
    model, source, fit, spec, original = weekly.initialize(root, dest, reference)
    spec.update(variant="c1-" + rule, rule=rule, additional=shape.EXTRA[rule])
    started = perf_counter()
    bank = shape.ClockBank(source, rule)
    prepare_s = perf_counter() - started
    shape.augment(model, rule)
    training = targets(root, "train", bank.catalog)
    valid = targets(root, "cal", bank.catalog)["y"]
    pos = training["y"].sum((0, 1))
    weights = torch.from_numpy(
        ((np.prod(training["y"].shape[:2]) - pos) / pos) ** fit.pos_power
    ).float()
    np.testing.assert_array_equal(weights.numpy(), original["pos_weight"])
    # W1 repeat has a disabled auxiliary head. Reuse its complete train step,
    # including its mask, schedule hash and the same zero auxiliary loss.
    head = torch.nn.Parameter(torch.zeros(3, 32))
    opt = torch.optim.AdamW(
        [*model.parameters(), head], lr=weekly.LR, weight_decay=fit.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, weekly.EPOCHS, eta_min=0.13 * weekly.LR
    )
    logs, best = [], None
    path = out / "resume.pt"
    if path.exists():
        record = torch.load(path, map_location="cpu", weights_only=True)
        if record["spec"] != spec:
            raise ValueError("Different C1 checkpoint")
        model.load_state_dict(record["weights"])
        head.detach().copy_(record["head"])
        opt.load_state_dict(record["optimizer"])
        scheduler.load_state_dict(record["schedule"])
        logs, best = record["logs"], record["best"]
        torch.set_rng_state(record["rng"])
        print(utc(), out.name, "resume", len(logs), flush=True)
    for epoch in range(len(logs), weekly.EPOCHS + 1):
        row = {"epoch": epoch, "lr": 0.0, "train_s": 0.0}
        if epoch:
            row["lr"] = opt.param_groups[0]["lr"]
            row.update(
                weekly.epoch_step(
                    model, head, opt, bank, training, weights, fit, reference, epoch
                )
            )
            scheduler.step()
        pred, row["cal_s"] = trial.predict(model, bank, "cal", scores_only=True)
        cut, value = choose_thresholds(valid, pred["prob"])
        if not epoch:
            row["cal_probabilities"] = compare_zero(
                key, pred["prob"], cut, value, original
            )
        row.update(cut=cut.tolist(), calibration=value, at=utc())
        logs.append(row)
        if best is None or value > best["calibration"]:
            best = {
                **row,
                "weights": {k: v.clone() for k, v in model.state_dict().items()},
            }
        trial.save_pt(
            path,
            {
                "spec": spec,
                "weights": model.state_dict(),
                "head": head.detach(),
                "optimizer": opt.state_dict(),
                "schedule": scheduler.state_dict(),
                "logs": logs,
                "rng": torch.get_rng_state(),
                "best": best,
            },
        )
        write_json(out / "epochs.json", logs)
        print(
            utc(),
            out.name,
            epoch,
            f"cal={value:.5f}",
            round(row["train_s"], 2),
            flush=True,
        )
    write_json(out / "epochs.json", logs)
    saved = out / "best.pt"
    trial.save_pt(
        saved,
        {
            "format": FORMAT,
            "spec": spec,
            "epoch": best["epoch"],
            "cut": best["cut"],
            "weights": best["weights"],
        },
    )
    net, windows, cut = load_model(saved)
    return {
        **shape.describe(net, windows.steps),
        "spec": spec,
        "threshold": cut.tolist(),
        "sha256": digest(saved),
        "epoch": best["epoch"],
        "train_s": sum(r["train_s"] for r in logs),
        "calibration_s": sum(r["cal_s"] for r in logs),
        "prepare_s": prepare_s,
    }


def statistical(root, dest, out, key):
    rule, _, seed = key
    trial.seed_all(seed)
    config = read_json(HERE / "recipes/r39.json")
    _, windows, fit = trial.materialize_config(config, "weekday")
    settings = weekday.options(config)
    if fit.edge_strength or fit.soft_f1:
        raise ValueError("Use the original r39 weighted logistic objective")
    source = WindowBank(root, windows)
    started = perf_counter()
    bank = shape.ClockBank(source, rule, statistical=True)
    prepare_s = perf_counter() - started
    train = targets(root, "train", bank.catalog)
    tick = perf_counter()
    profile = weekday.fit_profile(bank, train, settings["shrink"])
    codes = bank.positions("train").ravel()
    for i in range(0, len(codes), 1024):
        batch = codes[i : i + 1024]
        mat = weekday.statistics_input(
            bank.input(batch),
            profile,
            weekday.slot(unpack(batch)[1]),
            settings["detail"],
        )
        if i == 0:
            data = np.empty((len(codes), mat.shape[1]), np.float32)
        data[i : i + len(batch)] = mat
    fitted = weekday.fit_logistic(
        data,
        train["y"].reshape(-1, 3),
        settings["alpha"],
        fit.pos_power,
        settings["max_iter"],
    )
    del data
    elapsed = perf_counter() - tick
    state = {**fitted, **profile}
    cal, timer = weekday.weekday_predict(state, bank, "cal", settings)
    valid = targets(root, "cal", bank.catalog)["y"]
    cut, value = choose_thresholds(valid, cal["prob"])
    saved = out / "statistics.npz"
    trial.save_predictions(saved, dict(**state, cut=cut))
    np.testing.assert_array_equal(cut, load_npz(saved)["cut"])
    write_json(
        out / "epochs.json",
        [
            {
                "epoch": int(fitted["iterations"]),
                "cut": cut.tolist(),
                "calibration": value,
            }
        ],
    )
    return {
        "spec": {
            "windows": asdict(windows),
            "settings": settings,
            "rule": rule,
            "seed": 0,
            "additional": shape.EXTRA[rule],
            "plan": digest(dest / "plan.json"),
        },
        "parameters": int(fitted["beta"].size),
        "additional_parameters": shape.EXTRA[rule] * 3 * 3,
        "table_cells": sum(a.size for a in profile.values()),
        "threshold": cut.tolist(),
        "sha256": digest(saved),
        "epoch": int(fitted["iterations"]),
        "converged": bool(fitted["converged"]),
        "train_s": elapsed,
        "calibration_s": timer,
        "prepare_s": prepare_s,
    }
