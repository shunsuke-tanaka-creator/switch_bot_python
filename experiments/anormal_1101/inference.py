"""Predict every registered condition without opening scoring targets. Seal before adjudication."""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from .common import (
    FINALS,
    HOURS,
    PEOPLE,
    VERSION,
    digest,
    read_json,
    utc,
    verify_files,
    write_json,
)
from .freeze import guard_external
from .generate import require_lock
from .prepare import CONDITIONS, features_dir
from .runtime import Engine
from .trial import experiment_folder, save_predictions
from .windows import WindowBank

CASES = (("test", "observed"), ("replication", "observed"), ("test", "drop_context"), ("test", "block"))


def cases(job):
    return CASES if "primary" in job["groups"] else CASES[:1]


def prediction_dir(root):
    return Path(root) / "predictions" / VERSION


def prediction_base(root, job, part, condition):
    return prediction_dir(root) / part / condition / job["variant"] / job["method"] / f"s{job['seed']}"


def expected_files(root, lock):
    return [
        prediction_base(root, job, part, condition).with_suffix(extension)
        for job in lock["jobs"]
        for part, condition in cases(job)
        for extension in (".npz", ".json")
    ]


def _verify_archive(root):
    folder = prediction_dir(root)
    archive = read_json(folder / "index.json")
    if archive["selection"] != digest(Path(root) / "selection.json"):
        raise ValueError("Selection changed")
    lock = require_lock(root)
    guard_external(root, lock)
    if set(archive["files"]) != {str(f.relative_to(folder)) for f in expected_files(root, lock)}:
        raise ValueError("The fixed set of forecasts is incomplete")
    verify_files(folder, archive["files"])
    return lock


def _group(inputs):
    root, part, condition, jobs = inputs
    manifest = digest(features_dir(root, part, condition) / "manifest.json")
    bank = None
    for job in jobs:
        target = prediction_base(root, job, part, condition)
        bundle, meta = target.with_suffix(".npz"), target.with_suffix(".json")
        stamp = dict(
            weights=job["sha256"],
            features=manifest,
            condition=condition,
            branch=part,
            selection=digest(root / "selection.json"),
            threshold=job["threshold"],
        )
        if meta.exists():
            prev = read_json(meta)
            if prev["source"] != stamp or digest(bundle) != prev["sha256"]:
                raise RuntimeError("Refuse to overwrite an existing forecast")
            continue
        source = experiment_folder(root, job["variant"], job["method"], job["seed"])
        engine = Engine(source)
        if bank is None or bank.windows != engine.windows:
            bank = WindowBank(root, engine.windows, part, condition)
        started = perf_counter()
        if "primary" in job["groups"]:
            data, elapsed = engine.estimates(bank, part)
        else:
            data, elapsed = engine.predict(bank, part)
        total = perf_counter() - started
        if data["prob"].shape != (len(PEOPLE), HOURS[part], 3):
            raise ValueError("Wrong number of forecasts")
        if not all(np.isfinite(v).all() for v in data.values()) or not np.all(
            (data["prob"] >= 0) & (data["prob"] <= 1)
        ):
            raise ValueError("Invalid prediction")
        state_timing = None
        if "state_probe" in job["groups"] and (part, condition) == CASES[0]:
            from .carry import replay, verify_arrays

            extra, state_timing = replay(engine.state, bank, part)
            verify_arrays(data, extra, state_timing)
            data.update(extra)
        target.parent.mkdir(exist_ok=True, parents=True)
        save_predictions(bundle, data)
        record = dict(
            source=stamp,
            sha256=digest(bundle),
            forward_s=elapsed,
            with_maps_s=total,
            state_timing=state_timing,
            completed=utc(),
            positions=len(PEOPLE) * HOURS[part],
        )
        write_json(meta, record, exclusive=True)
        print(utc(), str(target.relative_to(root)), f"{elapsed:.1f}s", flush=True)
    return len(jobs)


def run(root, workers=3):
    root = Path(root)
    lock = require_lock(root)
    guard_external(root, lock)
    dest = prediction_dir(root)
    if (dest / "index.json").exists():
        return _verify_archive(root)
    groups = defaultdict(list)
    needs_signals = any(c.get("windows", {}).get("rhythm") for c in lock["recipes"].values())
    for part, condition in CASES:
        if part not in FINALS or condition not in CONDITIONS:
            raise ValueError("Unknown prediction condition")
        path = features_dir(root, part, condition)
        manifest = read_json(path / "manifest.json")
        if manifest["source"]["code"] != {n: lock["source"][n] for n in manifest["source"]["code"]}:
            raise ValueError("The final feature extractor differs from development")
        if manifest["source"]["data"] != digest(root / "corpus" / VERSION / "final.json"):
            raise ValueError("Final features from wrong data")
        verify_files(path, manifest["files"])
        if needs_signals:
            from .rhythm import build, verify

            build(root, part, condition)
            verify(root, part, condition)
    for j in lock["jobs"]:
        for part, condition in cases(j):
            groups[(part, condition, j["variant"], j["method"])].append(j)
    packs = [(root, k[0], k[1], v) for k, v in sorted(groups.items(), key=lambda p: -len(p[1]))]
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    with ProcessPoolExecutor(max_workers=workers) as pool:
        n = sum(pool.map(_group, packs))
    files = {str(f.relative_to(dest)): digest(f) for f in expected_files(root, lock)}
    if n * 2 != len(files):
        raise ValueError("Duplicated or absent forecast")
    write_json(
        dest / "index.json",
        dict(files=files, selection=digest(root / "selection.json"), count=n, completed=utc()),
        exclusive=True,
    )
    return _verify_archive(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    run(args.root, args.jobs)
