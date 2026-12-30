"""G1 training only. Common a09 initialization, supervision, clipping and calibration."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import torch

from .. import trial
from ..common import HERE, digest, read_json, utc, write_json
from ..metrics import choose_thresholds
from ..network import MultiRate
from ..windows import WindowBank, targets
from .gates import MASKS, GateSharing, check_tied, flags

SEEDS = (37, 73, 127)
BASE = {"none": "shared", "ifgo": "independent", "weekday": "weekday"}
CONFIG = HERE / "recipes/a09.json"
EPOCHS = 12


def roster():
    for seed in SEEDS:
        for name in ("single", *MASKS):
            yield name, seed
    yield "weekday", 0


def new_trials():
    # Center pair first within each seed. No earlier scoring for these two.
    for seed in SEEDS:
        for name in (
            "f",
            "g",
            "single",
            *(m for m in MASKS if m not in (*BASE, "f", "g")),
        ):
            yield name, seed


def method(name):
    return BASE.get(name, "single" if name == "single" else "independent")


def folder(dest, key):
    if key not in roster():
        raise ValueError("Unknown G1 task")
    return dest / f"{key[0]}-{key[1]}"


def weight(name):
    return "statistics.npz" if name == "weekday" else "best.pt"


def size(name):
    if name == "single":
        return 52209
    return 52209 + sum(flags(name)) * 4736


def train(root, out, key, plan):
    if key not in new_trials():
        raise ValueError("Only new G1 fits may be trained here")
    name, seed = key
    trial.seed_all(seed)
    arch, windows, fit = trial.materialize_config(read_json(CONFIG), method(name))
    if (
        fit.average_from
        or fit.edge_strength
        or fit.epochs != EPOCHS
        or not arch.paired_initial
    ):
        raise ValueError("Need unmodified a09")
    spec = {
        "arch": asdict(arch),
        "windows": asdict(windows),
        "fit": asdict(fit),
        "seed": seed,
        "variant": "G1",
        "mask": name,
        "plan": plan,
    }
    bank = WindowBank(root, windows)
    data = targets(root, "train", bank.catalog)
    cal = targets(root, "cal", bank.catalog)
    if (np.prod(data["y"].shape[:2]), np.prod(cal["y"].shape[:2])) != (202464, 52128):
        raise ValueError("Unexpected G1 split")
    n = data["y"].sum(axis=(0, 1))
    weights = torch.from_numpy(
        ((np.prod(data["y"].shape[:2]) - n) / n) ** fit.pos_power
    ).float()
    core = MultiRate(arch, bank.day_counts)
    net = core if name == "single" else GateSharing(core, name)
    count = core.describe(windows.steps)["parameters"]
    redundant = 0 if net is core else check_tied(net.expand(), name)
    if count - redundant != size(name):
        raise ValueError("Unexpected number of G1 parameters")
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=fit.lr, weight_decay=fit.weight_decay
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=fit.epochs, eta_min=fit.lr * 0.13
    )
    resume = out / "resume.pt"
    logs = []
    if resume.exists():
        saved = torch.load(resume, weights_only=True, map_location="cpu")
        if saved["spec"] != spec:
            raise ValueError("Different G1 checkpoint")
        core.load_state_dict(saved["weights"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        torch.set_rng_state(saved["rng"])
        logs = saved["logs"]
        print(utc(), out.name, "resume after", len(logs), flush=True)
    for epoch in range(len(logs) + 1, fit.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        loss, seconds = trial.train_epoch(
            net, optimizer, data, bank, weights, fit, seed, epoch
        )
        schedule.step()
        pred, t = trial.predict(net, bank, "cal", scores_only=True)
        cuts, score = choose_thresholds(cal["y"], pred["prob"])
        improved = not logs or score > max(r["calibration"] for r in logs)
        logs.append(
            {
                "epoch": epoch,
                "at": utc(),
                "train_s": seconds,
                "cal_s": t,
                "lr": lr,
                "loss": loss,
                "threshold": cuts.tolist(),
                "calibration": score,
            }
        )
        if improved:
            state = core.state_dict() if net is core else net.expand()
            trial.save_pt(
                out / "best.pt",
                {
                    "format": trial.FORMAT,
                    "weights": state,
                    "arch": asdict(arch),
                    "windows": asdict(windows),
                    "cut": cuts.tolist(),
                    "epoch": epoch,
                    "spec": spec,
                    "catalog": bank.catalog,
                },
            )
        trial.save_pt(
            resume,
            {
                "weights": core.state_dict(),
                "optimizer": optimizer.state_dict(),
                "schedule": schedule.state_dict(),
                "rng": torch.get_rng_state(),
                "spec": spec,
                "logs": logs,
            },
        )
        write_json(out / "epochs.json", logs)
        print(utc(), out.name, epoch, f"cal={score:.5f}", round(seconds, 2), flush=True)
    write_json(out / "epochs.json", logs)
    # Verify the ordinary, materialized graph against the best calibration score.
    model, view, cut = trial.load_model(out / "best.pt")
    if view != windows:
        raise ValueError("Wrong G1 windows")
    check, elapsed = trial.predict(model, bank, "cal", scores_only=True)
    threshold, best = choose_thresholds(cal["y"], check["prob"])
    record = max(logs, key=lambda r: r["calibration"])
    if (
        threshold.tolist() != cut.tolist()
        or record["threshold"] != cut.tolist()
        or best != record["calibration"]
    ):
        raise ArithmeticError("Expanded G1 model differs on calibration")
    return {
        **core.describe(windows.steps),
        "free_parameters": size(name),
        "epoch": record["epoch"],
        "calibration": best,
        "threshold": cut.tolist(),
        "sha256": digest(out / "best.pt"),
        "train_s": sum(r["train_s"] for r in logs),
        "calibration_s": sum(r["cal_s"] for r in logs) + elapsed,
        "cal_check_s": elapsed,
    }
