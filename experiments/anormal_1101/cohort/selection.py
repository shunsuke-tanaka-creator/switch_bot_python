"""Close development, observations, weights, keyboard maps and evaluation code before 2034."""

from __future__ import annotations

import csv
from pathlib import Path

from research import data as research_data

from .. import generate
from ..common import (
    FINALS,
    VERSION,
    digest,
    read_json,
    source_digest,
    utc,
    verify_files,
)
from . import PLAN, data, development, study
from . import training as tr

SCORING = (
    "cohort/selection.py",
    "cohort/pipeline.py",
    "cohort/forecast.py",
    "cohort/feedback.py",
    "cohort/results.py",
    "cohort/contrasts.py",
    "cohort/aggregate.py",
    "outcomes.py",
    "uncertainty.py",
    "reproduce.py",
    "cadence/contrasts.py",
    "cadence/analysis.py",
    "cadence/evaluation.py",
    "condition_bands.py",
    "keyboard.py",
    "ema_replay.py",
)
RESEARCH = (
    "data.py",
    "text.py",
    "text_config.py",
    "discovery_map.py",
    "weather_mood.py",
    "questions.py",
    "context_data.py",
    "task_categories.py",
)


def original_modules():
    folder = Path(research_data.__file__).resolve().parent
    return {name: digest(folder / name) for name in RESEARCH}


def check_choices(dest, winners):
    """Independently reconstruct the means and the tie order from all saved seed rows."""
    values = {}
    with (dest / "seeds.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["method"], row["view"], row["objective"], int(row["seed"]))
            if key in values or int(row["hours"]) != 52992:
                raise ValueError("Extra result or different development sample")
            values[key] = float(row["macro"])
    selected, rows = development.choose(values)
    if selected != winners:
        raise ValueError("Development selection differs")
    with (dest / "scores.csv").open(encoding="utf-8", newline="") as f:
        for a, b in zip(csv.DictReader(f), rows, strict=True):
            if a != {k: "" if v is None else str(v) for k, v in b.items()}:
                raise ValueError("Changed comparison of development candidates")


def inventory(root, *, arrays):
    trained = study.proof(root, arrays=arrays)
    dev = development.proof(root, trained, arrays=arrays)
    check_choices(root / "development", dev["winners"])
    index = [
        root / "training.json",
        root / "trained.json",
        root / "development/complete.json",
        root / "registered.json",
        root / "checks/prefix/complete.json",
        root / "checks/prefix/policy.json",
        *study.manifests(root),
    ]
    # The value archives are large. Include hashes of their metadata, which in
    # turn contain the hashes of all five raw fields and of the archived arrays.
    frozen = study.file_hashes(root, index)
    frozen.update(dev["files"])
    frozen.update(read_json(root / "trained.json")["files"])
    frozen.update(read_json(root / "checks/prefix/complete.json"))
    for name, value in read_json(root / "checks/prefix/policy.json")["files"].items():
        frozen["checks/prefix/" + name] = value
    verify_files(root, frozen)
    model_keys = list(tr.roster())
    winners = set(development.finalists(dev["winners"]))
    tasks = []
    for k in model_keys:
        fit = read_json(tr.dest(root, k) / "result.json")
        tasks.append(
            {
                "key": list(k),
                "weights": fit["sha256"],
                "cut": fit["threshold"],
                "selected": k in winners,
            }
        )
    return {
        "version": VERSION,
        "complete": True,
        "plan": PLAN,
        "generator": source_digest(generate.GENERATOR),
        "code": source_digest(
            (*study.TRAINER, *data.CHECK_SOURCE, *development.SOURCE, *SCORING)
        ),
        "research": original_modules(),
        "winners": dev["winners"],
        "models": tasks,
        "frozen_files": frozen,
    }


def verify(root, *, arrays=True):
    lock = generate.require_lock(root)
    if lock != inventory(root, arrays=arrays):
        raise ValueError("Inconsistent N1 pre-test selection, files or code")
    return lock


def close(root):
    with study.named_lock(root / "locks/selection.lock"):
        path = root / "selection.json"
        if path.exists():
            verify(root, arrays=False)
        else:
            if any(
                (root / base / VERSION / k).exists()
                for base in ("corpus", "features", "rhythm")
                for k in FINALS
            ) or any(
                (root / d).exists()
                for d in (
                    "predictions",
                    "evaluation",
                    "checks/final",
                    f"vectors/{VERSION}/final.json",
                )
            ):
                raise ValueError("Final data were present before selection")
            lock = inventory(root, arrays=True)
            data.save(path, lock)
            generate.require_lock(root)
    print(utc(), "selection", digest(path), flush=True)


def final_data(root, encoder, jobs):
    with study.named_lock(root / "locks/final.lock"):
        verify(root, arrays=False)
        data.build(root, encoder, jobs, final=True)
