"""Prepare N1 arrays once. Fit the registered tasks with locks; seal before development."""

from __future__ import annotations

import fcntl
import os
import subprocess
from contextlib import contextmanager
from time import perf_counter

import numpy as np
import torch

from .. import prepare, rhythm, trial
from ..common import (
    VERSION,
    digest,
    load_npz,
    read_json,
    source_digest,
    utc,
    verify_files,
    write_json,
)
from ..network import MODES
from ..windows import Windows, targets
from . import PLAN, data, inputs, model
from . import training as tr

TRAINER = (
    *trial.TRAINER_FILES,
    *prepare.FEATURE_SOURCE,
    "common.py",
    "weekday.py",
    tr.RECIPE,
    "clock_shape/__init__.py",
    "clock_shape/shape.py",
    "cohort/model.py",
    "cohort/inputs.py",
    "cohort/study.py",
    "cohort/training.py",
)


@contextmanager
def named_lock(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def manifests(root):
    return [
        prepare.features_dir(root) / "manifest.json",
        rhythm.directory(root) / "manifest.json",
    ]


def file_hashes(root, files):
    return {str(p.relative_to(root)): digest(p) for p in files}


def design(root):
    if (
        VERSION != PLAN["version"]
        or tuple(PLAN["methods"]) != MODES
        or len(set(tr.roster())) != 132
    ):
        raise ValueError("N1 needs all 132 fits")
    files = [
        root / "registered.json",
        root / "checks/prefix/complete.json",
        root / "checks/prefix/policy.json",
        *manifests(root),
    ]
    return {
        "version": VERSION,
        "inputs": file_hashes(root, files),
        "trainer": source_digest(TRAINER),
        "tasks": [list(key) for key in tr.roster()],
    }


def prepare_once(root):
    data.verify(root)
    with named_lock(root / "locks/prepare.lock"):
        if (root / "selection.json").exists() and not (root / "training.json").exists():
            raise ValueError("Missing sealed training record")
        prepare.build(root)
        rhythm.build(root)
        rhythm.verify(root)
        data.save(root / "training.json", design(root))
        print(utc(), "N1 training", digest(root / "training.json"), flush=True)


def validate(root, *, arrays=True):
    data.verify(root)
    if read_json(root / "training.json") != design(root):
        raise ValueError("N1 inputs or training recipe changed")
    if arrays:
        for path in manifests(root):
            verify_files(path.parent, read_json(path)["files"])
    return digest(root / "training.json")


def check(root, key, stamp, *, weights=True):
    out = tr.dest(root, key)
    info = read_json(out / "result.json")
    if info["spec"] != tr.specification(key, stamp):
        raise ValueError("Unregistered model settings")
    path = out / tr.filename(key[0])
    logs = read_json(out / "epochs.json")
    required = 1 if key[0] == "weekday" else PLAN["epochs"]
    if (
        digest(path) != info["sha256"]
        or len(logs) != required
        or any(log["hours"] != 202464 for log in logs)
        or (required > 1 and [r["epoch"] for r in logs] != list(range(1, required + 1)))
    ):
        raise ValueError("Different weights or training hours")
    best = max(logs, key=lambda r: r["calibration"])
    if any(best[k] != info[k] for k in ("epoch", "threshold", "calibration")):
        raise ValueError("Inconsistent calibration selection")
    if weights:
        if key[0] == "weekday":
            threshold = load_npz(path)["cut"]
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)
            if (
                state["format"] != model.FORMAT
                or state["spec"] != info["spec"]
                or state["epoch"] != best["epoch"]
                or state["catalog"]
                != read_json(prepare.features_dir(root) / "catalog.json")
            ):
                raise ValueError("N1 checkpoint belongs to another run")
            threshold = np.asarray(state["cut"], np.float32)
        np.testing.assert_array_equal(threshold, info["threshold"])
    return info


def trace(root, key):
    out = tr.dest(root, key)
    return [out / f for f in [tr.filename(key[0]), "epochs.json", "result.json"]]


def fit_one(root, key, stamp, banks, labels, valid):
    dest = tr.dest(root, key)
    stamp_file = root / "training.json"
    with named_lock(root / "locks" / (dest.name + ".lock")):
        if (dest / "result.json").is_file():
            check(root, key, stamp)
            return
        if (
            any((root / f).exists() for f in ("trained.json", "selection.json"))
            or digest(stamp_file) != stamp
        ):
            raise ValueError("Training has already been sealed or changed")
        spec = tr.specification(key, stamp)
        dest.mkdir(parents=True, exist_ok=True)
        record = (
            root
            / "attempts"
            / dest.name
            / f"{utc().replace(':', '-')}-{os.getpid()}.json"
        )
        status = {
            "at": utc(),
            "spec": spec,
            "environment": trial.environment(),
            "revision": subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip(),
            "resume": (dest / "resume.pt").exists(),
            "status": "running",
        }
        write_json(record, status, exclusive=True)
        print(utc(), dest.name, "starting", flush=True)
        try:
            begin = perf_counter()
            bank = banks.get(key[1], key[0])
            preparation = perf_counter() - begin
            if key[0] == "weekday":
                # Avoid concurrent dense fits exhausting memory on a four-core host.
                with named_lock(root / "locks/regression.lock"):
                    result = tr.regression(dest, bank, labels, valid, spec)
            else:
                result = tr.neural(dest, bank, labels, valid, spec)
            write_json(
                dest / "result.json",
                dict(result, view_setup_s=preparation, completed=utc()),
                exclusive=True,
            )
            check(root, key, stamp)
        except BaseException as e:
            write_json(record, dict(status, status="failed", stop=utc(), error=str(e)))
            raise
        write_json(
            record,
            dict(status, status="completed", stop=utc(), sha256=result["sha256"]),
        )
        print(utc(), dest.name, "selected", result["epoch"], flush=True)


def fit(root, shard, shards):
    if not 0 <= shard < shards <= 16:
        raise ValueError("Choose a valid zero-based shard")
    trial.seed_all(0)
    stamp = validate(root)
    keys = list(tr.roster())[shard::shards]
    banks = inputs.Banks(
        root, Windows(**tr.specification(keys[0], stamp)["windows"]), "cal"
    )
    catalog = banks.base.catalog
    labels = targets(root, "train", catalog)
    valid = targets(root, "cal", catalog)["y"]
    if labels["y"].shape != (12, 16872, 3) or valid.shape != (12, 4344, 3):
        raise ValueError("N1 period mismatch")
    for key in keys:
        fit_one(root, key, stamp, banks, labels, valid)


def matched(root, key, record, history):
    """Six observations/target choices must start together and see the same training draws."""
    if key[0] == "weekday":
        return
    logs = read_json(tr.dest(root, key) / "epochs.json")
    common = key[0] + "-" + str(key[3])
    proposal = {"initial": record["initial"], "schedule": [r["schedule"] for r in logs]}
    if history.setdefault(common, proposal) != proposal:
        raise ValueError(
            "Different initialization, order, truncation, mask, or RNG state"
        )


def inventory(root, stamp, *, weights):
    files = []
    checks = {}
    for key in tr.roster():
        info = check(root, key, stamp, weights=weights)
        matched(root, key, info, checks)
        files.extend(trace(root, key))
    if len(checks) != 21 or len(files) != 396:
        raise RuntimeError("Missing model comparisons")
    return {
        "version": VERSION,
        "training": stamp,
        "paired": checks,
        "files": file_hashes(root, files),
    }


def seal(root):
    stamp = validate(root)
    with named_lock(root / "locks/trained.lock"):
        dest = root / "trained.json"
        data.save(dest, inventory(root, stamp, weights=True))
    print(utc(), "N1 calibrated", digest(dest), flush=True)


def proof(root, *, arrays=True):
    stamp = validate(root, arrays=arrays)
    summary = read_json(root / "trained.json")
    if summary != inventory(root, stamp, weights=False):
        raise ValueError("The calibration choices are no longer sealed")
    return digest(root / "trained.json")
