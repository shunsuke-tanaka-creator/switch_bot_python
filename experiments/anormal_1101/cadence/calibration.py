"""Fit readouts on calibration quarters only. Bind all evidence before drawing new futures."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .. import generate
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
from ..metrics import confusions, statistics
from ..quality import dump_csv
from ..runtime import Engine
from ..trial import save_predictions
from ..windows import WindowBank, targets
from . import PLAN, readout, training, views

READOUT_FILES = (
    "cadence/readout.py",
    "cadence/calibration.py",
    "duration_probe.py",
    "score_history.py",
    "runtime.py",
)
EVALUATION_FILES = (
    *READOUT_FILES,
    "cadence/plan.json",
    "cadence/__main__.py",
    "cadence/__init__.py",
    "reproduce.py",
    "cadence/PLAN.md",
    "cadence/pipeline.py",
    "cadence/training.py",
    "cadence/reports.py",
    "cadence/views.py",
    "cadence/evaluation.py",
    "cadence/analysis.py",
    "cadence/contrasts.py",
    "outcomes.py",
    "quality.py",
    "audit.py",
    "wording.py",
    "uncertainty.py",
)


def policy(root, arm, task):
    return views.base_dir(root, arm) / "policies" / (training.name(task) + ".json")


def identity(root, arm, task):
    base = views.base_dir(root, arm)
    return {
        "training": digest(base / "complete.json"),
        "code": source_digest(READOUT_FILES),
        "arm": arm,
        "trial": training.name(task),
    }


def check(root, arm, task):
    path = policy(root, arm, task)
    model = read_json(path)
    expected = {path.with_suffix(f".{part}.npz").name for part in ("cal", "dev")}
    if (
        model["source"] != identity(root, arm, task)
        or set(model["files"]) != expected
        or tuple(row["rule"] for row in model["dev"]) != readout.READOUTS
        or set(model["policy"]["cuts"]) != set(readout.READOUTS)
    ):
        raise ValueError("Readout or training data changed")
    verify_files(path.parent, model["files"])
    return model


def _calibrate(args):
    root, work, arm, task = args
    path = policy(root, arm, task)
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        return check(root, arm, task)["dev"]
    source = identity(root, arm, task)
    folder = training.job_path(root, arm, task)
    engine = Engine(folder)
    bank = WindowBank(work, engine.windows)
    files = {}
    seconds = {}
    rows = []
    model = None
    for part in ("cal", "dev"):
        original = load_npz(folder / (part + ".npz"))
        # No target enters the recurrent state or the temporal windows.
        p, _, timing = readout.predict(engine, bank, part, original)
        sample = path.with_suffix("." + part + ".npz")
        save_predictions(sample, {"extra": p[:, :, :-1]})
        files[sample.name] = digest(sample)
        seconds[part] = timing
        if part == "cal":
            y = targets(work, part, bank.catalog)["y"].astype(bool)
            model = readout.fit(y, p, engine.cut)
            continue
        flags = readout.decisions(p, model)
        y = targets(work, part, bank.catalog)["y"].astype(bool)
        for rule, hit in zip(readout.READOUTS, flags, strict=True):
            score = statistics(confusions(y, hit))["f1"]
            fpr = statistics(confusions(y.any(-1), hit.any(-1)))["fpr"]
            rows.append(
                {
                    "arm": arm,
                    "method": task[2],
                    "seed": task[3],
                    "rule": rule,
                    "macro": float(score.mean()),
                    "short": float(score[:, 0].mean()),
                    "medium": float(score[:, 1].mean()),
                    "long": float(score[:, 2].mean()),
                    "any_fpr": float(fpr.mean()),
                }
            )
        if abs(rows[0]["macro"] - engine.result["dev"]["macro"]) > 1e-10:
            raise ValueError("Baseline development result did not reproduce")
    write_json(
        path,
        {
            "source": source,
            "files": files,
            "policy": model,
            "dev": rows,
            "seconds": seconds,
        },
        exclusive=True,
    )
    print(utc(), "readout", arm, source["trial"], "complete", flush=True)
    return rows


def calibrate(root, arm, jobs):
    if (root / "selection.json").exists() or (
        root / "corpus" / VERSION / "final.json"
    ).exists():
        raise ValueError("No calibration after sealing the new cohort")
    training.verify(root, arm)
    tasks = training.tasks()
    base = views.base_dir(root, arm)
    if all(policy(root, arm, t).exists() for t in tasks):
        rows = [row for t in tasks for row in check(root, arm, t)["dev"]]
    else:
        with (
            views.prefix(root, arm) as work,
            ProcessPoolExecutor(max_workers=jobs) as pool,
        ):
            requests = ((root, work, arm, t) for t in tasks)
            rows = [row for group in pool.map(_calibrate, requests) for row in group]
    dump_csv(base / "readouts-dev.csv", rows)


def _collect(root):
    files = {"registered.json": digest(root / "registered.json")}
    for arm in PLAN["training"]:
        base = views.base_dir(root, arm)
        record = training.verify(root, arm)
        files.update(record["files"])
        for path in (
            base / "complete.json",
            base / "readouts-dev.csv",
            base / "derived/coverage.csv",
        ):
            files[str(path.relative_to(root))] = digest(path)
        for task in training.tasks():
            item = check(root, arm, task)
            path = policy(root, arm, task)
            files[str(path.relative_to(root))] = digest(path)
            for name, sha in item["files"].items():
                files[str((path.parent / name).relative_to(root))] = sha
    return {
        "version": VERSION,
        "plan": PLAN,
        "complete": True,
        "generator": source_digest(generate.GENERATOR),
        "code": source_digest(EVALUATION_FILES),
        "frozen_files": files,
        "prefix": digest(root / "checks/prefix/complete.json"),
    }


def verify_seal(root):
    root = Path(root)
    lock = generate.require_lock(root)
    if lock != _collect(root):
        raise ValueError("Revised readout, schedule, data or model after the lock")
    return digest(root / "selection.json")


def seal(root, jobs):
    path = root / "selection.json"
    if not path.exists():
        if any(
            (root / "corpus" / VERSION / part).exists()
            for part in (*generate.FINALS, "final.json")
        ):
            raise ValueError("A test branch already exists")
        for arm in PLAN["training"]:
            calibrate(root, arm, jobs)
        write_json(path, _collect(root), exclusive=True)
    print(utc(), "sealed", verify_seal(root), flush=True)
