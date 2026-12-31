"""Refit the four original r39 models on each changed text view, without opening dev labels."""

from __future__ import annotations

from dataclasses import asdict
from time import perf_counter

import numpy as np
import torch

from .. import trial, weekday
from ..common import HERE, digest, load_npz, read_json, utc, write_json
from ..metrics import choose_thresholds
from ..network import MODES, MultiRate
from ..windows import targets, unpack
from .inputs import make_bank
from .text import TYPES

SEEDS = (37, 73, 127)
RECIPE = HERE / "recipes/r39.json"


def roster():
    for method in reversed(MODES):
        for seed in (0,) if method == "weekday" else SEEDS:
            for rule in TYPES:
                yield rule, method, seed


def active():
    return (key for key in roster() if key[0] != "sentence")


def folder(dest, key):
    if key not in roster():
        raise ValueError("Unknown J1 condition")
    return dest / "-".join(map(str, key))


def weight(method):
    return "statistics.npz" if method == "weekday" else "best.pt"


def prepare(root, dest, key, plan):
    if key not in active():
        raise ValueError("Reuse the original sentence models")
    rule, method, seed = key
    trial.seed_all(seed)
    cfg = read_json(RECIPE)
    arch, windows, fit = trial.materialize_config(cfg, method)
    if fit.average_from or fit.edge_strength or fit.epochs != 12:
        raise ValueError("Expected the r39 fit settings")
    bank = make_bank(root, windows, dest, rule)
    data = targets(root, "train", bank.catalog)
    cal = targets(root, "cal", bank.catalog)
    if (int(np.prod(data["y"].shape[:2])), int(np.prod(cal["y"].shape[:2]))) != (
        202464,
        52128,
    ):
        raise ValueError("Different time split")
    spec = {
        "name": "1101-v1-J1",
        "key": list(key),
        "plan": plan,
        "windows": asdict(windows),
        "fit": asdict(fit),
        "method": method,
        "seed": seed,
        "rule": rule,
    }
    if method == "weekday":
        spec["settings"] = weekday.options(cfg)
    else:
        spec["arch"] = asdict(arch)
    return arch, fit, bank, data, cal["y"], spec


def fit_one(root, dest, key, plan):
    out = folder(dest, key)
    arch, fit, bank, data, y, spec = prepare(root, dest, key, plan)
    if key[1] == "weekday":
        return statistical(out, bank, data, y, spec, fit)
    net = MultiRate(arch, bank.day_counts)
    n = data["y"].sum(axis=(0, 1))
    weights = torch.from_numpy(
        ((np.prod(data["y"].shape[:2]) - n) / n) ** fit.pos_power
    ).float()
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=fit.lr, weight_decay=fit.weight_decay
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=fit.epochs, eta_min=fit.lr * 0.13
    )
    logs = []
    resume = out / "resume.pt"
    if resume.exists():
        saved = torch.load(resume, weights_only=True, map_location="cpu")
        if saved["spec"] != spec:
            raise ValueError("Wrong J1 resume checkpoint")
        net.load_state_dict(saved["weights"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        torch.set_rng_state(saved["rng"])
        logs = saved["logs"]
        print(utc(), out.name, "resume after", len(logs), flush=True)
    for epoch in range(len(logs) + 1, fit.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        loss, seconds = trial.train_epoch(
            net, optimizer, data, bank, weights, fit, key[2], epoch
        )
        schedule.step()
        pred, cal_time = trial.predict(net, bank, "cal", scores_only=True)
        cut, metric = choose_thresholds(y, pred["prob"])
        improved = not logs or metric > max(r["calibration"] for r in logs)
        logs.append(
            {
                "epoch": epoch,
                "at": utc(),
                "train_s": seconds,
                "cal_s": cal_time,
                "lr": lr,
                "threshold": cut.tolist(),
                "loss": loss,
                "calibration": metric,
            }
        )
        if improved:
            trial.save_pt(
                out / "best.pt",
                {
                    "format": trial.FORMAT,
                    "weights": net.state_dict(),
                    "arch": asdict(arch),
                    "windows": asdict(bank.windows),
                    "cut": cut.tolist(),
                    "epoch": epoch,
                    "spec": spec,
                    "catalog": bank.catalog,
                },
            )
        trial.save_pt(
            resume,
            {
                "spec": spec,
                "weights": net.state_dict(),
                "optimizer": optimizer.state_dict(),
                "schedule": schedule.state_dict(),
                "rng": torch.get_rng_state(),
                "logs": logs,
            },
        )
        write_json(out / "epochs.json", logs)
        print(
            utc(), out.name, epoch, f"cal={metric:.5f}", round(seconds, 2), flush=True
        )
    write_json(out / "epochs.json", logs)
    fitted, windows, threshold = trial.load_model(out / "best.pt")
    optimal = max(logs, key=lambda r: r["calibration"])
    check, duration = trial.predict(fitted, bank, "cal", scores_only=True)
    cut, metric = choose_thresholds(y, check["prob"])
    if (
        windows != bank.windows
        or cut.tolist() != optimal["threshold"]
        or threshold.tolist() != cut.tolist()
        or metric != optimal["calibration"]
    ):
        raise ValueError("Different J1 checkpoint at calibration")
    return {
        **net.describe(bank.windows.steps),
        "spec": spec,
        "sha256": digest(out / "best.pt"),
        "train_s": sum(r["train_s"] for r in logs),
        "calibration_s": sum(r["cal_s"] for r in logs) + duration,
        "calibration": metric,
        "threshold": cut.tolist(),
        "epoch": optimal["epoch"],
        "cal_check_s": duration,
        "log": digest(out / "epochs.json"),
    }


def statistical(out, bank, data, y, spec, fit):
    settings = spec["settings"]
    begin = perf_counter()
    profile = weekday.fit_profile(bank, data, settings["shrink"])
    codes = bank.positions("train").ravel()
    for i in range(0, len(codes), 1024):
        block = codes[i : i + 1024]
        x = weekday.statistics_input(
            bank.input(block),
            profile,
            weekday.slot(unpack(block)[1]),
            settings["detail"],
        )
        if not i:
            values = np.empty((len(codes), x.shape[1]), np.float32)
        values[i : i + len(block)] = x
    lr = weekday.fit_logistic(
        values,
        data["y"].reshape(-1, 3),
        settings["alpha"],
        fit.pos_power,
        settings["max_iter"],
        soft_f1=fit.soft_f1,
        people=len(data["y"]),
    )
    elapsed = perf_counter() - begin
    del values
    state = {**lr, **profile}
    cal, timer = weekday.weekday_predict(state, bank, "cal", settings)
    cut, metric = choose_thresholds(y, cal["prob"])
    model = out / "statistics.npz"
    trial.save_predictions(model, {**state, "cut": cut})
    checked, extra = weekday.weekday_predict(load_npz(model), bank, "cal", settings)
    for field, v in cal.items():
        np.testing.assert_array_equal(v, checked[field])
    return {
        "spec": spec,
        "threshold": cut.tolist(),
        "calibration": metric,
        "epoch": int(lr["iterations"]),
        "converged": bool(lr["converged"]),
        "parameters": int(lr["beta"].size),
        "table_cells": sum(a.size for a in profile.values()),
        "train_s": elapsed,
        "calibration_s": timer + extra,
        "cal_check_s": extra,
        "sha256": digest(model),
    }
