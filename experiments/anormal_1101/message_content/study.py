"""Prepare fixed text views, calibrate, then seal all four methods and five conditions."""

from __future__ import annotations

import argparse
import fcntl
from pathlib import Path

import torch

from .. import trial, weekday
from ..common import (
    HERE,
    digest,
    load_npz,
    read_json,
    source_digest,
    utc,
    verify_files,
    write_json,
)
from ..weekly_pairs import fit as reference
from . import inputs
from . import training as tr

FILES = (
    *trial.TRAINER_FILES,
    "common.py",
    "weekday.py",
    "weekly_pairs/fit.py",
    "native/replay.py",
    "gate_sharing/study.py",
    "recipes/r39.json",
    "message_content/study.py",
    "message_content/training.py",
    *inputs.SOURCES,
)
EXPECTED = HERE / "reports/message_content/manifest.json"


def parents(root):
    yield from reference.parents(root)


def plan(root, dest):
    manifest = inputs.ready(root, dest)
    if manifest != read_json(EXPECTED):
        raise ValueError("Different J1 source data or text transformations")
    registry = read_json(HERE / "reports/selection.json")["frozen_files"]
    parent = {str(p.relative_to(root)): digest(p) for p in parents(root)}
    if len(parent) != 40 or any(
        registry[p] != sha for p, sha in parent.items() if not p.endswith("/dev.npz")
    ):
        raise ValueError("Different r39 reference fits")
    return {
        "name": "1101-v1-J1",
        "files": source_digest(FILES),
        "inputs": digest(dest / "inputs/manifest.json"),
        "parents": parent,
        "tasks": [list(k) for k in tr.roster()],
    }


def register(root, dest):
    value = plan(root, dest)
    file = dest / "plan.json"
    with (dest / "plan.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if not file.exists():
            write_json(file, value, exclusive=True)
        if read_json(file) != value:
            raise ValueError("Different J1 conditions")
    return digest(file)


def training_files(dest, key):
    d = tr.folder(dest, key)
    yield d / "fit.json"
    yield d / tr.weight(key[1])
    if key[1] != "weekday":
        yield d / "epochs.json"


def check(root, dest, key, signature):
    rule, method, seed = key
    d = tr.folder(dest, key)
    doc = read_json(d / "fit.json")
    spec = doc["spec"]
    cfg = read_json(tr.RECIPE)
    arch, windows, fit = trial.materialize_config(cfg, method)
    parent = read_json(reference.parent(root, method, seed) / "result.json")
    file = d / tr.weight(method)
    if (
        spec["plan"] != signature
        or spec["key"] != list(key)
        or spec["method"] != method
        or spec["rule"] != rule
        or spec["seed"] != seed
        or spec["name"] != "1101-v1-J1"
        or trial.Windows(**spec["windows"]) != windows
        or trial.Fit(**spec["fit"]) != fit
        or digest(file) != doc["sha256"]
        or doc["parameters"] != parent["parameters"]
    ):
        raise ValueError("Inconsistent J1 fit")
    if method == "weekday":
        state = load_npz(file)
        if (
            spec["settings"] != weekday.options(cfg)
            or state["cut"].tolist() != doc["threshold"]
            or doc["table_cells"] != parent["table_cells"]
            or int(state["iterations"]) != doc["epoch"]
        ):
            raise ValueError("Unexpected statistical parameters")
        return doc
    saved = torch.load(file, map_location="cpu", weights_only=True)
    logs = read_json(d / "epochs.json")
    best = max(logs, key=lambda r: r["calibration"])
    if (
        doc["log"] != digest(d / "epochs.json")
        or saved["format"] != trial.FORMAT
        or [r["epoch"] for r in logs] != list(range(1, 13))
        or saved["spec"] != spec
        or trial.Architecture(**saved["arch"]) != arch
        or spec["arch"] != saved["arch"]
        or spec["windows"] != saved["windows"]
        or best["epoch"] != doc["epoch"]
        or saved["epoch"] != doc["epoch"]
        or best["threshold"] != doc["threshold"]
        or doc["threshold"] != saved["cut"]
        or best["calibration"] != doc["calibration"]
        or parent["encoder_mac"] != doc["encoder_mac"]
    ):
        raise ValueError("Unexpected checkpoint or epoch")
    return doc


def calibrate(root, dest, key, signature):
    if key not in tr.active():
        raise ValueError("Not a new J1 model")
    d = tr.folder(dest, key)
    d.mkdir(exist_ok=True)
    with (d / "training.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        file = d / "fit.json"
        if not file.exists():
            if (dest / "lock.json").exists():
                raise ValueError("Missing sealed model")
            start = utc()
            env = trial.environment()
            print(start, d.name, "starting", flush=True)
            info = tr.fit_one(root, dest, key, signature)
            write_json(
                file,
                {"environment": env, "start": start, "end": utc(), **info},
                exclusive=True,
            )
            print(utc(), d.name, "selected", info["epoch"], flush=True)
        check(root, dest, key, signature)


def inventory(root, dest):
    spec = read_json(dest / "plan.json")
    if spec["files"] != source_digest(FILES) or spec["tasks"] != [
        list(k) for k in tr.roster()
    ]:
        raise ValueError("Different J1 code or trials")
    verify_files(root, spec["parents"])
    signature = digest(dest / "plan.json")
    files = {}
    for key in tr.active():
        check(root, dest, key, signature)
        for p in training_files(dest, key):
            files[str(p.relative_to(dest))] = digest(p)
    if len(files) != 116:
        raise ValueError("Missing new training files")
    return {"plan": signature, "files": files}


def seal(root, dest):
    info = inventory(root, dest)
    path = dest / "lock.json"
    if not path.exists():
        write_json(path, info, exclusive=True)
    if read_json(path) != info:
        raise ValueError("Inconsistent J1 inventory")
    return digest(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("phase", choices=("calibrate", "seal"))
    p.add_argument("--seeds", type=int, nargs="+", choices=(0, *tr.SEEDS))
    args = p.parse_args()
    if args.seeds and args.phase == "seal":
        p.error("The lock must include every model")
    root, dest = args.root.resolve(), args.dest.resolve()
    signature = register(root, dest)
    print(utc(), "J1", signature, flush=True)
    if args.phase == "calibrate":
        for key in tr.active():
            if not args.seeds or key[2] in args.seeds:
                calibrate(root, dest, key, signature)
    if not args.seeds:
        print(utc(), "sealed", seal(root, dest), flush=True)


if __name__ == "__main__":
    main()
