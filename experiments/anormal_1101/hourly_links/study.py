"""Warm-start T1 at the r48 checkpoints. The experiment is restricted to the v1 prefix."""

from __future__ import annotations

import argparse
import fcntl
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from .. import reproduce, rhythm, trial, weekday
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
from .model import RULES, Aligned

FORMAT = "anormal-1101-v1-development-T1"
FILES = (
    *trial.TRAINER_FILES,
    "common.py",
    "recipes/r48.json",
    "weekday.py",
    "hourly_links/PLAN.md",
    "hourly_links/__init__.py",
    "hourly_links/model.py",
    "hourly_links/study.py",
)
SEEDS = (37, 73, 127)
EPOCHS = 4
LR = 0.0005
WEEKDAY = ("extended", "weekday", 0)


def tasks():
    yield WEEKDAY
    for seed in SEEDS:
        for rule in RULES:
            for method in NEURAL:
                yield rule, method, seed


def parent(root, method, seed):
    return trial.experiment_folder(root, "r48", method, seed)


def path(dest, key):
    if key not in tasks():
        raise ValueError("Unregistered experiment")
    return dest / "-".join(map(str, key))


def parent_files(root):
    for rule, m, seed in tasks():
        # Use one reference to each original fit, including the weekday model.
        if rule != "recent" and m != "weekday":
            continue
        p = parent(root, m, seed)
        files = ("result.json", "settings.json", "dev.npz")
        yield from (p / name for name in files)
        yield p / ("statistics.npz" if m == "weekday" else "best.pt")


def register(root, dest):
    if VERSION != "1101-v1" or root.is_relative_to(dest) or dest.is_relative_to(root):
        raise ValueError("Use a separate T1 output directory")
    reproduce.check_protocol()
    reproduce.check_corpus(root, "prefix")
    data = features_dir(root)
    verify_files(data, read_json(data / "manifest.json")["files"])
    rhythm.verify(root)
    plan = {
        "format": FORMAT,
        "code": source_digest(FILES),
        "prefix": digest(root / "corpus" / VERSION / "prefix.json"),
        "data": digest(data / "manifest.json"),
        "rhythm": digest(rhythm.directory(root) / "manifest.json"),
        "parents": {str(p.relative_to(root)): digest(p) for p in parent_files(root)},
        "trials": [list(k) for k in tasks()],
    }
    name = dest / "plan.json"
    if name.exists():
        if read_json(name) != plan:
            raise ValueError("T1 sources or parents changed")
    else:
        if dest.exists() and any(dest.iterdir()):
            raise ValueError("Expected empty T1 folder")
        write_json(name, plan, exclusive=True)


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def prepare(root, dest, key):
    rule, method, seed = key
    arch, old, fit = trial.materialize_config(
        read_json(HERE / "recipes/r48.json"), method
    )
    folder = parent(root, method, seed)
    base = folder / "best.pt"
    checkpoint = load(base)
    plan = read_json(dest / "plan.json")
    origin = read_json(folder / "result.json")
    spec = {
        "variant": "r48",
        "version": VERSION,
        "arch": asdict(arch),
        "seed": seed,
        "windows": asdict(old),
        "fit": asdict(fit),
        "data": plan["data"],
        "rhythm_source": plan["rhythm"],
    }
    if (
        trial.compatible(checkpoint["spec"]) != spec
        or trial.compatible(read_json(folder / "settings.json")["spec"]) != spec
        or digest(base) != origin["sha256"]
        or checkpoint["cut"] != origin["threshold"]
        or checkpoint["format"] != trial.FORMAT
    ):
        raise ValueError("Unexpected parent fit")
    windows = replace(old, micro_hours=1 if rule == "recent" else 24)
    bank = WindowBank(root, windows)
    net = Aligned(arch, bank.day_counts, rule)
    net.load_state_dict(checkpoint["weights"], strict=True)
    if not np.array_equal(net.day_counts.numpy(), bank.day_counts):
        raise ValueError("Different identity register")
    if net.describe(windows.steps)["parameters"] != origin["parameters"]:
        raise ValueError("Changed network capacity")
    return net, bank, fit, origin


def optimize(root, directory, key, net, bank, fit, origin):
    training = targets(root, "train", bank.catalog)
    cal = targets(root, "cal", bank.catalog)
    pos = training["y"].sum((0, 1))
    weight = torch.from_numpy(
        ((np.prod(training["y"].shape[:2]) - pos) / pos) ** fit.pos_power
    ).float()
    np.testing.assert_array_equal(weight.numpy(), origin["pos_weight"])
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=fit.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, EPOCHS, eta_min=0.13 * LR
    )
    logs, best = [], None
    resume = directory / "resume.pt"
    if resume.exists():
        saved = load(resume)
        net.load_state_dict(saved["weights"])
        opt.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["schedule"])
        logs, best = saved["logs"], saved["best"]
        torch.set_rng_state(saved["rng"])
        print(utc(), directory.name, "resuming after", len(logs) - 1, flush=True)

    for epoch in range(len(logs), EPOCHS + 1):
        row = {"epoch": epoch, "train_s": 0.0, "lr": 0.0}
        if epoch:
            row["lr"] = opt.param_groups[0]["lr"]
            row["loss"], row["train_s"] = trial.train_epoch(
                net, opt, training, bank, weight, fit, key[2], epoch + fit.epochs
            )
            scheduler.step()
        pred, row["cal_s"] = trial.predict(net, bank, "cal", scores_only=True)
        cut, score = choose_thresholds(cal["y"], pred["prob"])
        if epoch == 0 and key[0] == "recent":
            np.testing.assert_array_equal(cut, origin["threshold"])
            np.testing.assert_allclose(score, origin["cal"]["macro"], atol=1e-7, rtol=0)
        row.update(cut=cut.tolist(), calibration=score, at=utc())
        logs.append(row)
        if best is None or best["calibration"] < score:
            best = {
                **row,
                "weights": {k: v.clone() for k, v in net.state_dict().items()},
            }
        trial.save_pt(
            resume,
            {
                "weights": net.state_dict(),
                "optimizer": opt.state_dict(),
                "schedule": scheduler.state_dict(),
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
            round(row["train_s"], 2),
            flush=True,
        )
    write_json(directory / "epochs.json", logs)
    return logs, best


def check(dest, key):
    folder = path(dest, key)
    proof = read_json(folder / "manifest.json")
    if proof["plan"] != digest(dest / "plan.json") or proof["key"] != list(key):
        raise ValueError("Wrong study or trial")
    expected = {"settings.json", "result.json", "dev.npz"}
    expected.update(
        ("statistics.npz", "cal.npz")
        if key == WEEKDAY
        else ("epochs.json", "selected.pt")
    )
    if set(proof["files"]) != expected:
        raise ValueError("Incomplete T1 manifest")
    verify_files(folder, proof["files"])
    return read_json(folder / "result.json")


def train_neural(root, dest, key, identity):
    directory = path(dest, key)
    trial.seed_all(key[2])
    net, bank, fit, old = prepare(root, dest, key)
    spec = {
        **identity,
        "parent": old["sha256"],
        "windows": asdict(bank.windows),
        "config": asdict(net.cfg),
    }
    settings = directory / "settings.json"
    if settings.exists():
        if read_json(settings)["spec"] != spec:
            raise ValueError("Wrong previous T1 trial")
    else:
        write_json(
            settings,
            {"spec": spec, "environment": trial.environment(), "start": utc()},
            exclusive=True,
        )
    logs, best = optimize(root, directory, key, net, bank, fit, old)
    selected = directory / "selected.pt"
    trial.save_pt(selected, {"format": FORMAT, "spec": spec, **best})
    net.load_state_dict(load(selected)["weights"])
    fields, seconds = trial.predict(net, bank, "dev")
    trial.save_predictions(directory / "dev.npz", fields)
    cut = best["cut"]
    info = {
        **net.describe(bank.windows.steps),
        "method": key[1],
        "seed": key[2],
        "rule": key[0],
        "epoch": best["epoch"],
        "threshold": cut,
        "sha256": digest(selected),
        "infer_s": seconds,
        "calibration_s": sum(e["cal_s"] for e in logs),
        "train_s": sum(e["train_s"] for e in logs),
        "dev": summarize(targets(root, "dev", bank.catalog), fields, cut),
        "completed": utc(),
    }
    write_json(directory / "result.json", info)
    return ("epochs.json", "selected.pt")


def run(args):
    root, dest, key = args
    folder = path(dest, key)
    folder.mkdir(exist_ok=True)
    identity = {"plan": digest(dest / "plan.json"), "key": list(key)}
    with (folder / "lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if not (folder / "manifest.json").exists():
            print(utc(), folder.name, "starting", flush=True)
            if key == WEEKDAY:
                config = read_json(HERE / "recipes/r48.json")
                config["name"] = "t1-extended"
                config["windows"]["micro_hours"] = 24
                weekday.run_weekday(root, config, folder)
                more = ("cal.npz", "statistics.npz")
            else:
                more = train_neural(root, dest, key, identity)
            names = ("settings.json", "result.json", "dev.npz", *more)
            files = {k: digest(folder / k) for k in names}
            write_json(
                folder / "manifest.json", {**identity, "files": files}, exclusive=True
            )
        r = check(dest, key)
        print(utc(), folder.name, "complete", r["dev"]["macro"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument(
        "--seeds", type=int, choices=(0, *SEEDS), nargs="+", default=(0, *SEEDS)
    )
    args = parser.parse_args()
    os.umask(0o077)
    root, dest = args.study.resolve(), args.output.resolve()
    register(root, dest)
    selected = [key for key in tasks() if key[2] in args.seeds]
    queue = (
        (root, dest, k)
        for k in selected
        if not (path(dest, k) / "manifest.json").exists()
    )
    if args.jobs == 1:
        for arg in queue:
            run(arg)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(run, queue))
    for key in selected:
        check(dest, key)
    print(utc(), len(selected), "T1 trials verified", flush=True)


if __name__ == "__main__":
    main()
