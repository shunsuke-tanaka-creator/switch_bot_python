"""M1 fit, seal, and replay. No access to 2034 or to another participant's states."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from .. import reproduce, rhythm, trial
from ..common import (
    HERE,
    PROTOCOL,
    VERSION,
    digest,
    load_npz,
    read_json,
    source_digest,
    utc,
    verify_files,
)
from ..network import MODES
from ..prepare import features_dir
from ..response_updates.study import checked_record, load_truth
from . import readout, views

FILES = (
    *trial.TRAINER_FILES,
    "score_history.py",
    "runtime.py",
    "common.py",
    "prepare.py",
    "weekday.py",
    "response_updates/study.py",
    "response_updates/receipts.py",
    "state_memory/__init__.py",
    "state_memory/PLAN.md",
    "state_memory/r39_expected.json",
    "state_memory/views.py",
    "state_memory/readout.py",
    "state_memory/study.py",
)
REGISTRY = HERE / "reports/selection.json"
EXPECTED = HERE / "state_memory/r39_expected.json"
SEEDS = tuple(PROTOCOL["development_seeds"])


def roster():
    # Statistical summaries are checked first and only computed once.
    for m in reversed(MODES):
        for seed in (0,) if m == "weekday" else SEEDS:
            yield m, seed


def name(key):
    return f"r39-{key[0]}-{key[1]}"


def plan(root):
    frozen = read_json(REGISTRY)["frozen_files"]
    prefix = f"corpus/{VERSION}/prefix.json"
    if VERSION != "1101-v1" or digest(root / prefix) != frozen[prefix]:
        raise ValueError("Wrong M1 prefix")
    reproduce.check_corpus(root, "prefix")
    directory = features_dir(root)
    verify_files(directory, read_json(directory / "manifest.json")["files"])
    rhythm.verify(root)
    paths = [directory / "manifest.json", rhythm.directory(root) / "manifest.json"]
    for m, s in roster():
        folder = trial.experiment_folder(root, "r39", m, s)
        paths.extend(
            folder / k
            for k in (
                "best.pt" if m != "weekday" else "statistics.npz",
                "settings.json",
                "result.json",
            )
        )
    files = {str(p.relative_to(root)): frozen[str(p.relative_to(root))] for p in paths}
    verify_files(root, files)
    return {
        "format": "1101-v1-development-M1",
        "source": source_digest(FILES),
        "registry": digest(REGISTRY),
        "inputs": files,
        "prefix": frozen[prefix],
    }


def stamp(x):
    return {
        "type": x.dtype.str,
        "shape": list(x.shape),
        "sha256": hashlib.sha256(x.tobytes()).hexdigest(),
    }


def identity(record):
    return {k: stamp(v) for k, v in record._asdict().items()}


def reproduce_part(engine, bank, tag, expected):
    sample = views.capture(engine, bank, bank.positions(tag))
    if stamp(sample.prob) != expected[tag]:
        raise ArithmeticError("Different original r39 probabilities for " + tag)
    return sample


def preceding(engine, bank, pos):
    codes = pos[:, :1] - np.arange(views.PAST, 0, -1)
    if np.any(codes // 100000 != pos[:, :1] // 100000):
        raise ValueError("Personal history crosses a participant boundary")
    return views.capture(engine, bank, codes)


def fit(root, dest, key):
    label = name(key)
    expected = read_json(EXPECTED)[label]
    engine, bank = views.open_model(root, key)
    start = perf_counter()
    prior = preceding(engine, bank, bank.positions("cal"))
    calibration = reproduce_part(engine, bank, "cal", expected)
    features = prior.extend(calibration)
    access = perf_counter() - start
    first, second = [load_truth(root, tag) for tag in ("first", "second")]
    start = perf_counter()
    policy = readout.calibrate(
        features, np.concatenate([first, second], axis=1), expected["raw"]
    )
    elapsed = perf_counter() - start
    if policy["rules"]["history"]["cut"] != expected["history"]:
        raise ArithmeticError("The history-only threshold did not reproduce")
    record = {
        "key": list(key),
        "plan": digest(dest / "plan.json"),
        "input": identity(features),
        "policy": policy,
        "trailing": identity(calibration.take(-views.PAST)),
    }
    path = dest / "policies" / (label + ".json")
    cache = dest / "cache" / (label + ".npz")
    if not cache.is_file():
        cache.parent.mkdir(exist_ok=True)
        trial.save_predictions(cache, calibration.take(-views.PAST)._asdict())
    checked_record(path, record)
    print(utc(), label, "fitted", round(access, 3), round(elapsed, 3), flush=True)


def lock(dest):
    files = {}
    plan_id = digest(dest / "plan.json")
    for key in roster():
        path = dest / "policies" / (name(key) + ".json")
        inf = read_json(path)
        if (
            inf["key"] != list(key)
            or inf["plan"] != plan_id
            or set(inf["policy"]["rules"]) != set(views.EXTRA)
        ):
            raise ValueError("Missing or different M1 calibration")
        files[str(path.relative_to(dest))] = digest(path)
    return {"plan": plan_id, "files": files}


def run(root, dest, key):
    label = name(key)
    expected = read_json(EXPECTED)[label]
    record = read_json(dest / "policies" / (label + ".json"))
    engine, bank = views.open_model(root, key)
    start = perf_counter()
    cached = dest / "cache" / (label + ".npz")
    if cached.is_file():
        prior = views.Record(**load_npz(cached))
    else:
        prior = preceding(engine, bank, bank.positions("dev"))
    if identity(prior) != record["trailing"]:
        raise ArithmeticError("The preceding 84 days have changed")
    current = reproduce_part(engine, bank, "dev", expected)
    full = prior.extend(current)
    access = perf_counter() - start
    start = perf_counter()
    results = {
        k: np.packbits(hit, axis=1, bitorder="little")
        for k, hit in readout.decisions(full, record["policy"])
    }
    elapsed = perf_counter() - start
    path = dest / "decisions" / (label + ".npz")
    if path.is_file():
        check = load_npz(path)
        if set(check) != set(views.RULES):
            raise ValueError("Unexpected decision set")
        for rule, flags in results.items():
            np.testing.assert_array_equal(check[rule], flags)
    else:
        path.parent.mkdir(exist_ok=True)
        trial.save_predictions(path, results)
    point = {
        "key": list(key),
        "input": identity(full),
        "lock": digest(dest / "lock.json"),
        "flags": digest(path),
    }
    checked_record(path.with_suffix(".json"), point)
    print(utc(), label, "scored", round(access, 3), round(elapsed, 3), flush=True)


def inventory(dest):
    frozen = digest(dest / "lock.json")
    files = {}
    for key in roster():
        path = dest / "decisions" / (name(key) + ".npz")
        read = path.with_suffix(".json")
        rec = read_json(read)
        if (
            rec["key"] != list(key)
            or rec["lock"] != frozen
            or rec["flags"] != digest(path)
        ):
            raise ValueError("Wrong M1 output")
        for f in (path, read):
            files[str(f.relative_to(dest))] = digest(f)
    return {"lock": frozen, "files": files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("phase", choices=("calibrate", "evaluate", "replay"))
    parser.add_argument("--methods", nargs="+", choices=MODES)
    args = parser.parse_args()
    root, dest = args.prefix.resolve(), args.study.resolve()
    if root.is_relative_to(dest) or dest.is_relative_to(root):
        parser.error("Separate M1 destination required")
    first = dest / "plan.json"
    if not first.exists() and (
        args.phase != "calibrate" or dest.exists() and any(dest.iterdir())
    ):
        parser.error("Use an unused directory when starting M1")
    checked_record(first, plan(root))
    if args.methods and args.phase != "calibrate":
        parser.error("Use all models for scoring and replay")
    repeat = args.phase == "replay"
    if repeat and (
        lock(dest) != read_json(dest / "lock.json")
        or inventory(dest) != read_json(dest / "estimates.json")
    ):
        raise ValueError("Incomplete M1 archive")
    if args.phase != "evaluate":
        for key in roster():
            if args.methods and key[0] not in args.methods:
                continue
            if repeat or not (dest / "policies" / (name(key) + ".json")).exists():
                fit(root, dest, key)
        if args.methods:
            return
        checked_record(dest / "lock.json", lock(dest))
        print(utc(), "calibration lock", digest(dest / "lock.json"), flush=True)
    if args.phase != "calibrate":
        if read_json(dest / "lock.json") != lock(dest):
            raise ValueError("Freeze all M1 models first")
        for key in roster():
            if repeat or not (dest / "decisions" / (name(key) + ".json")).exists():
                run(root, dest, key)
        checked_record(dest / "estimates.json", inventory(dest))
        print(utc(), "forecasts", digest(dest / "estimates.json"), flush=True)


if __name__ == "__main__":
    main()
