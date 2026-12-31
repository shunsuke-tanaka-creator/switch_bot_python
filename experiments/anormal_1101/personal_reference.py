"""Which hourly baseline is needed to recognize a departure from one's habits?

Sensitivity experiment with fixed r39 checkpoints, reported independently
from the matching retrained ablations. Only synthetic training means are
averaged across people. No other participant's current events are accessed
when forming the replacement features.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np

from . import decision, rhythm
from .common import (
    CLOCK,
    DEV_END,
    FIT_END,
    PEOPLE,
    PROFILES,
    VERSION,
    digest,
    read_json,
    source_digest,
    verify_files,
    write_json,
)
from .inference import _verify_archive, prediction_base
from .metrics import confusions, statistics
from .network import MODES
from .prepare import features_dir
from .reference_filter import PRIOR, hourly_source, job_list, provenance
from .runtime import Engine
from .scoring import save_rows
from .trial import experiment_folder, save_predictions
from .uncertainty import percentile
from .windows import WindowBank, pooled_views

RULES = ("self", "clock", "peers", "others")
DIR = "personal-reference"
TABLES = ("intervals.csv", "people.csv", "performance.csv")
SOURCE = (
    "personal_reference.py",
    "docs/personal-reference.md",
    "reference_filter.py",
    "decision.py",
    "reference.py",
    "rhythm.py",
    "windows.py",
    "protocol.json",
    "assets/people.csv",
    "runtime.py",
    "metrics.py",
    "uncertainty.py",
)
PATTERNS = np.asarray([PROFILES[pid].pattern for pid in PEOPLE])


def substitute(stats, rule):
    """Leave the scale of each measure fixed. Week indices begin at the training origin."""
    if (
        stats.shape != (len(PEOPLE), 168, 2, len(rhythm.MEASURES))
        or not np.isfinite(stats).all()
    ):
        raise ValueError("Expected the twelve frozen weekday profiles")
    if rule not in RULES:
        raise ValueError("Unknown profile")
    updated = stats.copy()
    means = stats[:, :, 0]
    if rule == "clock":
        hours = means.reshape(len(PEOPLE), 7, 24, -1).mean(1, dtype=np.float64)
        updated[:, :, 0] = np.tile(hours, (1, 7, 1))
    elif rule in ("peers", "others"):
        for i, pattern in enumerate(PATTERNS):
            available = np.arange(len(PEOPLE)) != i
            if rule == "peers":
                available &= PATTERNS == pattern
            if available.sum() != (2 if rule == "peers" else 11):
                raise ValueError("Unexpected peer count")
            updated[i, :, 0] = means[available].mean(0, dtype=np.float64)
    np.testing.assert_array_equal(updated[:, :, 1], stats[:, :, 1])
    return updated


def measurements(bank):
    """Recover the pre-standardization hour series, including the required prefix."""
    if bank.part not in ("prefix", "test") or bank.condition != "observed":
        raise ValueError("Only the two observed periods")
    root = bank.root
    stats = np.load(features_dir(root) / "stats.npy", mmap_mode="r", allow_pickle=False)
    micro = np.load(features_dir(root) / "micro.npy", mmap_mode="r", allow_pickle=False)
    means = np.load(rhythm.directory(root) / "hour_stats.npy", allow_pickle=False)
    signals = []
    for i in range(len(PEOPLE)):
        scale = stats[i, 0]
        values = rhythm.summarize(rhythm.measure(micro[i], scale), 12)
        np.testing.assert_array_equal(
            rhythm.fit_baseline(values[:FIT_END], True), means[i]
        )
        if bank.part == "test":
            # Match the exact 28-hour warmup used by rhythm.build.
            x = np.concatenate([micro[i, -28:], bank.micro[i]], axis=0)
            extra = rhythm.summarize(rhythm.measure(x, scale, DEV_END - 28), 12)[28:]
            values = np.concatenate([values[-PRIOR:], extra], axis=0)
        signals.append(values)
    return np.stack(signals), means


def changed_bank(bank, before, x, stats, rule):
    """Never change raw observations, micro signals, the mask or a cache file."""
    updated = substitute(stats, rule)
    origin = DEV_END - PRIOR if bank.part == "test" else 0
    h = np.empty_like(before)
    if x.shape != (*before.shape[:2], len(rhythm.MEASURES)):
        raise ValueError("Unaligned reference series")
    for i in range(len(PEOPLE)):
        h[i] = rhythm.standardize(x[i], updated[i], origin)
    if rule == "self":
        np.testing.assert_array_equal(h, before)
    else:
        np.testing.assert_array_equal(
            h[:, :, 2 * len(rhythm.MEASURES) :],
            before[:, :, 2 * len(rhythm.MEASURES) :],
        )
    hour, day = pooled_views(h, bank.windows, bank.rhythm["hour"].shape[1])
    view = copy.copy(bank)
    view.rhythm = {**bank.rhythm, "hour": hour, "day": day}
    for field in ("hour", "day"):
        index = 0 if rule == "self" else 2 * len(rhythm.MEASURES)
        np.testing.assert_array_equal(
            view.rhythm[field][:, :, index:], bank.rhythm[field][:, :, index:]
        )
    return view


def summary(counts):
    original = decision.describe(counts, "self")
    for key in RULES:
        data = original if key == "self" else decision.describe(counts, key)
        for (scope, method), (value, draws) in data.items():
            old, base = original[scope, method]
            interval = percentile(draws - base)
            yield {
                "rule": key,
                "scope": scope,
                "contrast": method,
                "estimate": value,
                **percentile(draws),
                "change": value - old,
                "change_lo": interval["lo"],
                "change_hi": interval["hi"],
            }


def baseline(root, part, method, seed):
    if part == "dev":
        return experiment_folder(root, "r39", method, seed) / "dev.npz"
    if part == "test":
        return prediction_base(
            root, {"variant": "r39", "method": method, "seed": seed}, "test", "observed"
        ).with_suffix(".npz")
    raise ValueError("Unexpected evaluation split")


def metadata(root, part):
    return {"source": source_digest(SOURCE), "origin": provenance(root, part)}


def names():
    return [
        f"{rule}-{name}"
        for _, _, name in job_list()
        for rule in RULES
        if rule != "self"
    ]


def verify(root, part):
    dest = root / DIR / part
    manifest = read_json(dest / "manifest.json")
    if manifest["metadata"] != metadata(root, part) or set(manifest["files"]) != {
        *TABLES,
        *(name + ext for name in names() for ext in (".json", ".npz")),
    }:
        raise ValueError("Different personal-reference experiment")
    verify_files(dest, manifest["files"])


def compute(root, part, dest, origin):
    if part == "test":
        jobs = _verify_archive(root)["jobs"]
        frozen = {(r["method"], r["seed"]): r for r in jobs if r["variant"] == "r39"}
    engines = {}
    for method, seed, name in job_list():
        engine = Engine(experiment_folder(root, "r39", method, seed))
        if (engine.method, engine.result["variant"], engine.result["seed"]) != (
            method,
            "r39",
            seed,
        ):
            raise ValueError("Unrecognized r39 engine")
        if part == "test":
            model = frozen[method, seed]
            if any(engine.result[k] != model[k] for k in ("sha256", "threshold")):
                raise ValueError("Different r39 models")
        engines[name] = engine
    bank = WindowBank(
        root,
        next(iter(engines.values())).windows,
        "prefix" if part == "dev" else "test",
    )
    source = hourly_source(bank)
    x, stats = measurements(bank)
    changed_bank(bank, source, x, stats, "self")
    print("Reconstructed hourly reference and daily inputs exactly", part, flush=True)
    for rule in RULES[1:]:
        view = changed_bank(bank, source, x, stats, rule)
        for name, engine in engines.items():
            out = dest / f"{rule}-{name}.npz"
            note = out.with_suffix(".json")
            if note.exists():
                if read_json(note) != {
                    "inputs": origin,
                    "name": out.name,
                    "digest": digest(out),
                }:
                    raise ValueError("Stale profile predictions")
                continue
            p = engine.predict(view, part)[0]["prob"]
            if not np.all((p >= 0) & (p <= 1)):
                raise ValueError("Bad probabilities")
            save_predictions(out, {"prob": p})
            write_json(
                note,
                {"inputs": origin, "name": out.name, "digest": digest(out)},
                exclusive=True,
            )
            print(part, rule, name, flush=True)
        del view


def score(root, part, dest):
    truth = decision.labels(root, part)
    events = decision.ledger(root, part, truth.shape[1])
    counts = {m: {r: [] for r in RULES} for m in MODES}
    performance, persons = [], []
    for method, seed, name in job_list():
        cut = np.asarray(
            read_json(experiment_folder(root, "r39", method, seed) / "result.json")[
                "threshold"
            ],
            np.float32,
        )
        for rule in RULES:
            path = (
                baseline(root, part, method, seed)
                if rule == "self"
                else dest / f"{rule}-{name}.npz"
            )
            fired = decision.probabilities(path) >= cut
            if fired.shape != truth.shape:
                raise ValueError("Incompatible forecasts")
            total, rows = decision.per_run(truth, fired, events)
            counts[method][rule].append(total)
            info = {"method": method, "seed": seed, "rule": rule}
            performance.extend({**info, **row} for row in rows)
            f1 = statistics(total)["f1"]
            fpr = statistics(confusions(truth.any(-1), fired.any(-1)))["fpr"]
            if rule == "self":
                original = fired
                prior = f1.mean(1)
            for i, pid in enumerate(PEOPLE):
                persons.append(
                    {
                        **info,
                        "person": pid,
                        "pattern": PATTERNS[i],
                        "macro": f1[i].mean(),
                        "change": f1[i].mean() - prior[i],
                        **dict(zip(CLOCK, f1[i], strict=True)),
                        "normal_any_fpr": fpr[i],
                        "any_flag_changed": (fired[i] != original[i]).any(1).mean(),
                    }
                )
    save_rows(dest / "intervals.csv", list(summary(counts)))
    save_rows(dest / "people.csv", persons)
    save_rows(dest / "performance.csv", performance)


def run(root, part):
    if (
        part == "test"
        and not (root / "evaluation" / VERSION / "verdict.json").is_file()
    ):
        raise ValueError("Run the primary test first")
    if part not in ("dev", "test"):
        raise ValueError("Unregistered study period")
    path = root / DIR / part
    if (path / "manifest.json").exists():
        verify(root, part)
        return
    if part == "dev" and (root / "selection.json").exists():
        raise ValueError("Complete development diagnostics before final lock")
    path.mkdir(exist_ok=True, parents=True)
    origin = metadata(root, part)
    compute(root, part, path, origin)
    score(root, part, path)
    files = [*TABLES, *(name + ext for name in names() for ext in (".json", ".npz"))]
    write_json(
        path / "manifest.json",
        {"metadata": origin, "files": {k: digest(path / k) for k in files}},
        exclusive=True,
    )
    verify(root, part)
    print(part, "personal reference check complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("part", choices=("dev", "test"))
    args = parser.parse_args()
    run(args.root.resolve(), args.part)
