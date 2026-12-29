"""C1 development experiment. Calibrate all models before creating new dev predictions."""

from __future__ import annotations

import argparse
import fcntl
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .. import reproduce, rhythm, trial, weekday
from ..common import (
    HERE,
    VERSION,
    digest,
    load_npz,
    read_json,
    source_digest,
    utc,
    verify_files,
    write_json,
)
from ..native.replay import compare
from ..network import MODES
from ..prepare import features_dir
from ..weekly_pairs import fit as weekly
from ..windows import WindowBank, Windows
from . import shape, training

FILES = (
    *weekly.FILES,
    "prepare.py",
    "state_memory/r39_expected.json",
    "clock_shape/__init__.py",
    "clock_shape/PLAN.md",
    "clock_shape/shape.py",
    "clock_shape/training.py",
    "clock_shape/study.py",
)
SEEDS = (0, *weekly.SEEDS)


def tasks():
    for m in reversed(MODES):
        for s in (0,) if m == "weekday" else weekly.SEEDS:
            for rule in shape.EXTRA:
                yield rule, m, s


def directory(dest, key):
    if key not in tasks():
        raise ValueError("Trial not in C1")
    return dest / "-".join(map(str, key))


def name(method):
    return "statistics.npz" if method == "weekday" else "best.pt"


def keep(path, value):
    if path.is_file():
        if read_json(path) != value:
            raise ValueError("Inconsistent C1 file " + str(path))
    else:
        write_json(path, value, exclusive=True)


def plan(root, dest):
    if root.is_relative_to(dest) or dest.is_relative_to(root) or VERSION != "1101-v1":
        raise ValueError("Use a separate C1 location and v1 inputs")
    reproduce.check_protocol()
    reproduce.check_corpus(root, "prefix")
    data = features_dir(root)
    verify_files(data, read_json(data / "manifest.json")["files"])
    rhythm.verify(root)
    registry = read_json(HERE / "reports/selection.json")["frozen_files"]
    parents = {str(p.relative_to(root)): digest(p) for p in weekly.parents(root)}
    if any(registry[k] != v for k, v in parents.items() if k in registry):
        raise ValueError("Different C1 source model")
    manifests = [
        root / "corpus" / VERSION / "prefix.json",
        data / "manifest.json",
        rhythm.directory(root) / "manifest.json",
    ]
    for p in manifests:
        if registry[str(p.relative_to(root))] != digest(p):
            raise ValueError("Different reference series")
    return {
        "format": training.FORMAT,
        "source": source_digest(FILES),
        "tasks": [list(k) for k in tasks()],
        "prefix": digest(manifests[0]),
        "data": digest(manifests[1]),
        "rhythm": digest(manifests[2]),
        "parents": parents,
    }


def calibrate(job):
    root, dest, key = job
    folder = directory(dest, key)
    folder.mkdir(exist_ok=True)
    with (folder / "training.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        file = folder / "fit.json"
        if not file.exists():
            start = utc()
            print(start, folder.name, "fit", flush=True)
            fn = training.statistical if key[1] == "weekday" else training.neural
            result = fn(root, dest, folder, key)
            keep(
                file,
                {
                    "trial": list(key),
                    "start": start,
                    "completed": utc(),
                    "environment": trial.environment(),
                    "epochs": digest(folder / "epochs.json"),
                    **result,
                },
            )
        validate_fit(dest, key)
        print(utc(), folder.name, "fitted", flush=True)


def validate_fit(dest, key):
    rule, method, seed = key
    folder = directory(dest, key)
    info = read_json(folder / "fit.json")
    spec = info["spec"]
    file = folder / name(method)
    logs = read_json(folder / "epochs.json")
    winner = max(logs, key=lambda r: r["calibration"])
    if (
        info["trial"] != list(key)
        or spec["plan"] != digest(dest / "plan.json")
        or spec["seed"] != seed
        or spec["rule"] != rule
        or spec["additional"] != shape.EXTRA[rule]
        or info["sha256"] != digest(file)
        or info["epochs"] != digest(folder / "epochs.json")
        or info["epoch"] != winner["epoch"]
        or info["threshold"] != winner["cut"]
    ):
        raise ValueError("Different C1 model, scores, or thresholds")
    if method == "weekday":
        if len(logs) != 1 or info["additional_parameters"] != 9 * shape.EXTRA[rule]:
            raise ValueError("Wrong C1 statistical dimensions")
        np.testing.assert_array_equal(load_npz(file)["cut"], info["threshold"])
    else:
        checkpoint = torch.load(file, map_location="cpu", weights_only=True)
        old = read_json(training.EXPECTED)[f"r39-{method}-{seed}"]
        if (
            [r["epoch"] for r in logs] != list(range(weekly.EPOCHS + 1))
            or logs[0]["cal_probabilities"] != old["cal"]["sha256"]
            or logs[0]["cut"] != old["raw"]
            or spec["arch"]["method"] != method
            or spec["variant"] != "c1-" + rule
            or checkpoint["format"] != training.FORMAT
            or checkpoint["spec"] != spec
            or checkpoint["epoch"] != info["epoch"]
            or checkpoint["cut"] != info["threshold"]
            or info["additional_parameters"] != 40 * shape.EXTRA[rule]
        ):
            raise ValueError("Wrong C1 initialization, parameters or saved state")
    return info


def lock(dest):
    files = {}
    for key in tasks():
        validate_fit(dest, key)
        folder = directory(dest, key)
        for k in ("fit.json", "epochs.json", name(key[1])):
            file = folder / k
            files[str(file.relative_to(dest))] = digest(file)
    return {"plan": digest(dest / "plan.json"), "files": files}


def infer(job):
    root, dest, key, replay = job
    rule, method, seed = key
    folder = directory(dest, key)
    trial.seed_all(seed)
    info = validate_fit(dest, key)
    file = folder / "dev.npz"
    report = folder / "forecast.json"
    if replay or not report.exists():
        start = perf_counter()
        if method == "weekday":
            state = load_npz(folder / name(method))
            window = Windows(**info["spec"]["windows"])
            base = WindowBank(root, window)
            bank = shape.ClockBank(base, rule, statistical=True, until="dev")
            duration = perf_counter() - start
            pred, seconds = weekday.weekday_predict(
                state, bank, "dev", info["spec"]["settings"]
            )
        else:
            model, window, _ = training.load_model(folder / name(method))
            base = WindowBank(root, window)
            bank = shape.ClockBank(base, rule, until="dev")
            duration = perf_counter() - start
            pred, seconds = trial.predict(model, bank, "dev")
        if file.exists():
            compare(file, pred)
        elif not replay:
            trial.save_predictions(file, pred)
        else:
            raise ValueError("Missing C1 forecast")
        if not replay:
            keep(
                report,
                {
                    "lock": digest(dest / "lock.json"),
                    "key": list(key),
                    "dev": digest(file),
                    "prepare_s": duration,
                    "infer_s": seconds,
                    "at": utc(),
                },
            )
        print(utc(), folder.name, "verified" if replay else "estimated", flush=True)
        return {
            "trial": list(key),
            "sha256": digest(file),
            "fields": sorted(pred),
            "bytes": sum(v.nbytes for v in pred.values()),
            "hours": int(np.prod(pred["prob"].shape[:2])),
        }


def inventory(dest):
    files = {}
    frozen = digest(dest / "lock.json")
    for key in tasks():
        folder = directory(dest, key)
        ref = folder / "forecast.json"
        file = folder / "dev.npz"
        meta = read_json(ref)
        if (
            meta["lock"] != frozen
            or meta["key"] != list(key)
            or meta["dev"] != digest(file)
        ):
            raise ValueError("Mismatched C1 forecast")
        for p in (ref, file):
            files[str(p.relative_to(dest))] = digest(p)
    return {"lock": frozen, "files": files}


def workers(fn, tasks, count):
    if count == 1:
        return [fn(x) for x in tasks]
    with ProcessPoolExecutor(max_workers=count) as pool:
        return list(pool.map(fn, tasks))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("phase", choices=("calibrate", "evaluate", "replay"))
    p.add_argument("--jobs", type=int, default=1, choices=(1, 2, 3, 4))
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS)
    args = p.parse_args()
    root, dest = args.root.resolve(), args.dest.resolve()
    os.umask(0o077)
    first = dest / "plan.json"
    if not first.exists() and (
        args.phase != "calibrate" or dest.exists() and any(dest.iterdir())
    ):
        p.error("Start C1 with calibrate at an unused destination")
    if args.seeds is not None and args.phase != "calibrate":
        p.error("Use all the models in evaluate and replay")
    keep(first, plan(root, dest))
    if args.phase == "calibrate":
        queue = [
            (root, dest, key)
            for key in tasks()
            if not args.seeds or key[2] in args.seeds
        ]
        workers(calibrate, queue, args.jobs)
        if args.seeds is None:
            keep(dest / "lock.json", lock(dest))
            print(utc(), "locked", digest(dest / "lock.json"), flush=True)
        return
    if lock(dest) != read_json(dest / "lock.json"):
        raise ValueError("Need the complete calibration lock")
    replay = args.phase == "replay"
    if replay and inventory(dest) != read_json(dest / "estimates.json"):
        raise ValueError("Different C1 archive")
    records = workers(infer, [(root, dest, k, replay) for k in tasks()], args.jobs)
    keep(dest / "estimates.json", inventory(dest))
    print(utc(), "inventory", digest(dest / "estimates.json"), flush=True)
    if replay:
        result = {
            "inventory": digest(dest / "estimates.json"),
            "trials": len(records),
            "bytes": sum(r["bytes"] for r in records),
            "fields": sum(len(r["fields"]) for r in records),
            "checks": records,
        }
        keep(dest / "tables" / "replay.json", result)
        print({k: v for k, v in result.items() if k != "checks"})


if __name__ == "__main__":
    main()
