"""Calibrate G1 in non-overlapping seed shards. Seal all 52 fits before scoring."""

from __future__ import annotations

import argparse
import fcntl
import os
import shutil
from pathlib import Path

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
from ..prepare import features_dir
from . import training as tr
from .gates import check_tied

FILES = (
    *trial.TRAINER_FILES,
    "common.py",
    "prepare.py",
    "weekday.py",
    "native/replay.py",
    "recipes/a09.json",
    "recipes/r39.json",
    "gate_sharing/__init__.py",
    "gate_sharing/gates.py",
    "gate_sharing/training.py",
    "gate_sharing/PLAN.md",
    "gate_sharing/study.py",
)


def prefix(root):
    if VERSION != "1101-v1":
        raise ValueError("G1 is restricted to 1101-v1")
    reproduce.check_protocol()
    reproduce.check_corpus(root, "prefix")
    data = features_dir(root)
    verify_files(data, read_json(data / "manifest.json")["files"])
    rhythm.verify(root)
    files = (
        root / "corpus" / VERSION / "prefix.json",
        data / "manifest.json",
        rhythm.directory(root) / "manifest.json",
    )
    return {str(p.relative_to(root)): digest(p) for p in files}


def control_keys():
    return tuple(key for key in tr.roster() if key[0] in tr.BASE)


def control_files(name):
    return ("settings.json", "result.json", tr.weight(name), "dev.npz") + (
        () if name == "weekday" else ("epochs.json",)
    )


def original(key):
    name, seed = key
    return Path(
        "runs", "r39" if name == "weekday" else "a09", tr.BASE[name], f"s{seed}"
    )


def copy_controls(root, dest, archive):
    """Only already published a09 endpoints and the identical r39 statistic."""
    for key in control_keys():
        out = tr.folder(dest, key)
        out.mkdir(exist_ok=True)
        src = root / original(key) if archive is None else tr.folder(archive, key)
        for f in control_files(key[0]):
            dst = out / f
            if not dst.exists():
                tmp = out / (f + ".partial")
                shutil.copyfile(src / f, tmp)
                os.replace(tmp, dst)


def identify(root, dest):
    observed = prefix(root)
    registry = read_json(HERE / "reports/selection.json")["frozen_files"]
    if not all(registry[k] == v for k, v in observed.items()):
        raise ValueError("Different prefix")
    controls = {}
    for key in control_keys():
        name = key[0]
        folder = tr.folder(dest, key)
        for f in control_files(name):
            sha = digest(folder / f)
            if (
                f not in ("dev.npz", "epochs.json")
                and registry[str(original(key) / f)] != sha
            ):
                raise ValueError("Changed G1 endpoint")
            controls[str((folder / f).relative_to(dest))] = sha
        spec = read_json(folder / "settings.json")
        if spec["code"] != source_digest(spec["code"]):
            raise ValueError("Different a09 trainer")
    a, b = read_json(tr.CONFIG), read_json(HERE / "recipes/r39.json")
    if (a["windows"], a["fit"], weekday.options(a)) != (
        b["windows"],
        b["fit"],
        weekday.options(b),
    ):
        raise ValueError("Mismatched weekday control")
    return {
        "study": "1101-v1-G1",
        "prefix": observed,
        "controls": controls,
        "code": source_digest(FILES),
        "tasks": [list(k) for k in tr.roster()],
    }


def register(root, dest, archive=None):
    if root.is_relative_to(dest) or dest.is_relative_to(root):
        raise ValueError("Use separate G1 and development roots")
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "study.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        p = dest / "plan.json"
        if not p.is_file():
            names = {tr.folder(dest, k).name for k in control_keys()} | {"study.lock"}
            if any(f.name not in names for f in dest.iterdir()):
                raise ValueError("G1 must start in an empty folder")
            copy_controls(root, dest, archive)
        data = identify(root, dest)
        if not p.exists():
            write_json(p, data, exclusive=True)
        if read_json(p) != data:
            raise ValueError("Different G1 plan; restore the reference implementation")
        return digest(p)


def fit_one(root, dest, key, plan):
    folder = tr.folder(dest, key)
    folder.mkdir(exist_ok=True)
    with (folder / "training.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        rec = folder / "fit.json"
        if not rec.exists():
            if (dest / "lock.json").exists():
                raise ValueError("Sealed G1 file missing")
            start = utc()
            print(start, folder.name, "starting", flush=True)
            env = trial.environment()
            out = tr.train(root, folder, key, plan)
            write_json(
                rec,
                {
                    "plan": plan,
                    "key": list(key),
                    "start": start,
                    "end": utc(),
                    "environment": env,
                    "log": digest(folder / "epochs.json"),
                    **out,
                },
                exclusive=True,
            )
            print(utc(), folder.name, "selected", out["epoch"], flush=True)
        check_fit(dest, key, plan)


def check_fit(dest, key, plan):
    name, seed = key
    d = tr.folder(dest, key)
    old = name in tr.BASE
    file = "result.json" if old else "fit.json"
    r = read_json(d / file)
    if digest(d / tr.weight(name)) != r["sha256"]:
        raise ValueError("Different selected weights")
    if old:
        if (r["method"], r["seed"]) != (tr.BASE[name], seed):
            raise ValueError("Wrong G1 control")
    elif (
        r["plan"] != plan
        or r["key"] != list(key)
        or r["log"] != digest(d / "epochs.json")
    ):
        raise ValueError("Different G1 fit")
    if name == "weekday":
        return r
    logs = read_json(d / "epochs.json")
    if [v["epoch"] for v in logs] != list(range(1, tr.EPOCHS + 1)):
        raise ValueError("Incomplete G1 epochs")
    best = max(logs, key=lambda v: v["calibration"])
    state = torch.load(d / "best.pt", map_location="cpu", weights_only=True)
    arch, view, _ = trial.materialize_config(read_json(tr.CONFIG), tr.method(name))
    if (
        state["format"] != trial.FORMAT
        or trial.Architecture(**state["arch"]) != arch
        or trial.Windows(**state["windows"]) != view
        or state["spec"]["seed"] != seed
        or (
            not old and (state["spec"]["mask"] != name or state["spec"]["plan"] != plan)
        )
        or best["epoch"] != r["epoch"]
        or state["epoch"] != r["epoch"]
        or best["threshold"] != r["threshold"]
        or state["cut"] != r["threshold"]
        or abs(best["calibration"] - (r["cal"]["macro"] if old else r["calibration"]))
        > 1e-7
    ):
        raise ValueError("G1 epoch selection mismatch")
    unused = 0 if name in ("single", "none") else check_tied(state["weights"], name)
    if r["parameters"] - unused != tr.size(name) or r.get(
        "free_parameters", r["parameters"]
    ) != tr.size(name):
        raise ValueError("G1 count mismatch")
    return r


def inventory(dest):
    path = dest / "plan.json"
    plan = digest(path)
    info = read_json(path)
    if info["code"] != source_digest(FILES) or info["tasks"] != [
        list(k) for k in tr.roster()
    ]:
        raise ValueError("Inconsistent G1 protocol")
    verify_files(dest, info["controls"])
    files = dict(info["controls"])
    for key in tr.roster():
        check_fit(dest, key, plan)
        if key[0] not in tr.BASE:
            folder = tr.folder(dest, key)
            for f in ("fit.json", "epochs.json", "best.pt"):
                files[str((folder / f).relative_to(dest))] = digest(folder / f)
    return {"plan": plan, "files": files}


def seal(dest, *, verify=False):
    path = dest / "lock.json"
    required = inventory(dest)
    if not path.is_file() and not verify:
        write_json(path, required, exclusive=True)
    if read_json(path) != required:
        raise ValueError("G1 lock mismatch")
    return digest(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("phase", choices=("calibrate", "seal"))
    parser.add_argument(
        "--controls",
        type=Path,
        help="Existing G1 archive, only its published end controls are copied",
    )
    parser.add_argument("--seeds", type=int, nargs="+", choices=tr.SEEDS)
    a = parser.parse_args()
    if a.phase == "seal" and a.seeds:
        parser.error("G1 seal always requires all fits")
    root, dest = a.root.resolve(), a.dest.resolve()
    plan = register(root, dest, a.controls.resolve() if a.controls else None)
    print(utc(), "G1", plan, flush=True)
    if a.phase == "calibrate":
        for key in tr.new_trials():
            if not a.seeds or key[1] in a.seeds:
                fit_one(root, dest, key, plan)
    if not a.seeds:
        print(utc(), "sealed", seal(dest), flush=True)


if __name__ == "__main__":
    main()
