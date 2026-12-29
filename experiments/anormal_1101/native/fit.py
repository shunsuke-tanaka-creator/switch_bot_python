"""S1. A development-only, restartable comparison with a matched additional training budget."""

from __future__ import annotations

import argparse
import fcntl
import os
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .. import reproduce, rhythm, trial
from ..common import (
    HERE,
    VERSION,
    digest,
    read_json,
    source_digest,
    utc,
    verify_files,
    write_json,
)
from ..metrics import choose_thresholds, summarize
from ..network import NEURAL
from ..prepare import features_dir
from ..windows import WindowBank, targets
from . import steps

SEEDS = (37, 73, 127)
RULES = ("stream", "window")
EPOCHS = 6
LR = 0.0006
FILES = (
    *trial.TRAINER_FILES,
    "common.py",
    "recipes/r25.json",
    "carry.py",
    "native/PLAN.md",
    "native/__init__.py",
    "native/state.py",
    "native/steps.py",
    "native/fit.py",
)
FORMAT = "anormal-1101-v1-development-S1"


def tasks() -> Iterator[tuple[str, str, int]]:
    for seed in SEEDS:
        for rule in RULES:
            for method in NEURAL:
                yield rule, method, seed


def parent(root, method, seed):
    return trial.experiment_folder(root, "r25", method, seed)


def register(root, dest):
    if (
        VERSION != "1101-v1"
        or root in dest.parents
        or dest in root.parents
        or dest == root
    ):
        raise ValueError("Keep S1 separate from the source study")
    reproduce.check_protocol()
    reproduce.check_corpus(root, "prefix")
    features = features_dir(root)
    manifest = features / "manifest.json"
    verify_files(features, read_json(manifest)["files"])
    rhythm.verify(root)
    record = {
        "format": FORMAT,
        "code": source_digest(FILES),
        "prefix": digest(root / "corpus" / VERSION / "prefix.json"),
        "data": digest(manifest),
        "rhythm": digest(rhythm.directory(root) / "manifest.json"),
        "trials": [list(t) for t in tasks()],
    }
    path = dest / "plan.json"
    if path.exists():
        if record != read_json(path):
            raise ValueError("Registered protocol or inputs changed")
    else:
        if dest.exists() and any(dest.iterdir()):
            raise ValueError("Use a new S1 output directory")
        write_json(path, record, exclusive=True)


def prepare(root, dest, method, seed):
    base = parent(root, method, seed)
    src = base / "best.pt"
    summary = read_json(base / "result.json")
    recipe = read_json(HERE / "recipes/r25.json")
    arch, windows, fit = trial.materialize_config(recipe, method)
    record = read_json(dest / "plan.json")
    spec = {
        "variant": "r25",
        "seed": seed,
        "version": VERSION,
        "arch": asdict(arch),
        "windows": asdict(windows),
        "fit": asdict(fit),
        "data": record["data"],
        "rhythm_source": record["rhythm"],
    }
    state = torch.load(src, weights_only=True, map_location="cpu")
    if (
        trial.compatible(state["spec"]) != spec
        or trial.compatible(read_json(base / "settings.json")["spec"]) != spec
        or summary["sha256"] != digest(src)
        or state["cut"] != summary["threshold"]
    ):
        raise ValueError("Incompatible parent fit")
    model, cfg, cut = trial.load_model(src)
    bank = WindowBank(root, windows)
    if (
        cfg != windows
        or model.cfg != arch
        or not np.array_equal(model.day_counts.numpy(), bank.day_counts)
    ):
        raise ValueError("Wrong network, observation layout or IDs")
    return model, bank, cut, fit, summary


def cpu_load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def training(net, bank, fit, directory, prefix, *, stream):
    train = targets(prefix, "train", bank.catalog)
    cal = targets(prefix, "cal", bank.catalog)
    totals = train["y"].sum((0, 1))
    weight = torch.from_numpy(
        ((np.prod(train["y"].shape[:2]) - totals) / totals) ** fit.pos_power
    ).float()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=fit.weight_decay)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=LR * 0.13)
    snapshot = directory / "resume.pt"
    logs, best = [], None
    if snapshot.exists():
        state = cpu_load(snapshot)
        net.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        cosine.load_state_dict(state["schedule"])
        logs = state["logs"]
        best = state["best"]
        torch.set_rng_state(state["rng"])
    for epoch in range(len(logs), EPOCHS + 1):
        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"] if epoch else 0.0}
        if epoch:
            row.update(steps.epoch(net, opt, bank, train, weight, fit, stream=stream))
            cosine.step()
        fields, elapsed = steps.forecast(
            net, bank, "cal", stream=stream, scores_only=True
        )
        cut, score = choose_thresholds(cal["y"], fields["prob"])
        row.update(calibration=score, cut=cut.tolist(), at=utc(), **elapsed)
        logs.append(row)
        if best is None or score > best["calibration"]:
            best = {
                **row,
                "weights": {k: v.clone() for k, v in net.state_dict().items()},
            }
        trial.save_pt(
            snapshot,
            {
                "weights": net.state_dict(),
                "optimizer": opt.state_dict(),
                "schedule": cosine.state_dict(),
                "rng": torch.get_rng_state(),
                "logs": logs,
                "best": best,
            },
        )
        write_json(directory / "epochs.json", logs)
        print(
            utc(),
            directory.name,
            epoch,
            f"cal={score:.5f}",
            round(row.get("train_s", 0), 2),
            flush=True,
        )
    write_json(directory / "epochs.json", logs)
    return logs, best, cal


def verify(directory):
    result = read_json(directory / "result.json")
    verify_files(directory, result["files"])
    if result["last_epoch"] != EPOCHS:
        raise ValueError("Partial result")
    return result


def fit_one(root, dest, rule, method, seed):
    if (rule, method, seed) not in tasks():
        raise ValueError("Not an S1 fit")
    trial.seed_all(seed)
    net, bank, old_cut, fit, summary = prepare(root, dest, method, seed)
    stream = rule == "stream"
    key = f"{rule}-{method}-{seed}"
    identity = {
        "format": FORMAT,
        "plan": digest(dest / "plan.json"),
        "parent": summary["sha256"],
        "method": method,
        "seed": seed,
        "rule": rule,
    }
    directory = dest / key
    settings = directory / "settings.json"
    if settings.exists():
        if read_json(settings)["spec"] != identity:
            raise ValueError("Interrupted fit changed")
        if (directory / "result.json").exists():
            return verify(directory)["dev"]["macro"]
    else:
        write_json(
            settings,
            {"spec": identity, "start": utc(), "environment": trial.environment()},
            exclusive=True,
        )
    print(utc(), key, "start", flush=True)
    logs, best, cal = training(net, bank, fit, directory, root, stream=stream)
    if not stream and abs(summary["cal"]["macro"] - logs[0]["calibration"]) > 1e-7:
        raise ArithmeticError("Original window calibration not reproduced")
    checkpoint = directory / "selected.pt"
    trial.save_pt(
        checkpoint,
        {
            "spec": identity,
            "arch": asdict(net.cfg),
            "windows": asdict(bank.windows),
            **best,
        },
    )
    winner = cpu_load(checkpoint)
    net.load_state_dict(winner["weights"])
    selected = winner["cut"]
    fields, _ = steps.forecast(net, bank, "cal", stream=stream)
    summary_cal = summarize(cal, fields, selected)
    if abs(summary_cal["macro"] - winner["calibration"]) > 1e-7:
        raise ArithmeticError("Checkpoint score changed on reload")
    pred, elapsed = steps.forecast(net, bank, "dev", stream=stream)
    trial.save_predictions(directory / "dev.npz", pred)
    outputs = [settings.name, "epochs.json", checkpoint.name, "dev.npz"]
    if stream:
        start_net, _, _ = trial.load_model(parent(root, method, seed) / "best.pt")
        raw, unchanged_time = steps.forecast(start_net, bank, "dev", stream=True)
        trial.save_predictions(directory / "switch.npz", raw)
        outputs.append("switch.npz")
    dev = targets(root, "dev", bank.catalog)
    result = {
        **identity,
        "parameters": sum(p.numel() for p in net.parameters()),
        "epoch": winner["epoch"],
        "cut": selected,
        "last_epoch": logs[-1]["epoch"],
        "train_s": sum(v.get("train_s", 0.0) for v in logs),
        "cal": summary_cal,
        "dev": summarize(dev, pred, selected),
        "files": {name: digest(directory / name) for name in outputs},
        **elapsed,
    }
    if stream:
        result.update(
            switch=summarize(dev, raw, old_cut),
            cut_only=summarize(dev, raw, logs[0]["cut"]),
            switch_time=unchanged_time,
        )
    write_json(
        directory / "result.json", {**result, "completed": utc()}, exclusive=True
    )
    return verify(directory)["dev"]["macro"]


def worker(args):
    score = fit_one(*args)
    print(utc(), *args[2:], f"dev={score:.6f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    root, dest = args.prefix.resolve(), args.output.resolve()
    if not 1 <= args.jobs <= 4:
        p.error("Choose 1–4 workers")
    os.umask(0o077)
    register(root, dest)
    with (dest / "study.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = [(root, dest, *task) for task in tasks()]
        if args.jobs == 1:
            for job in jobs:
                worker(job)
        else:
            with ProcessPoolExecutor(args.jobs) as pool:
                list(pool.map(worker, jobs))


if __name__ == "__main__":
    main()
