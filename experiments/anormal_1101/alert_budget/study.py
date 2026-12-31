"""Fit P1 on 2033 H1, then evaluate the sealed thresholds on 2033 H2."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from .. import outcomes, reproduce, uncertainty
from ..common import (
    CLOCK,
    HERE,
    PEOPLE,
    VERSION,
    digest,
    read_json,
    source_digest,
    verify_files,
    write_json,
)
from ..duration_filter.study import SEEDS, models, y_by_period
from ..metrics import confusions, statistics
from ..native.results import scoring_episodes
from ..network import MODES
from ..quality import dump_csv
from .thresholds import CAPS, RULES, fit

FILES = (
    "alert_budget/PLAN.md",
    "alert_budget/thresholds.py",
    "alert_budget/study.py",
    "duration_filter/study.py",
    "native/results.py",
    "metrics.py",
    "uncertainty.py",
    "outcomes.py",
    "reports/decision-policy.json",
)
SOURCE = "079d3859434ba6f98fef74b74b4c1ad8dbef866fae4bfb49cbf12afd7efe9616"
PREFIX = "08e8b4d6026d42629bb396cd56b4a2869d9943ad045897540957916c8dd17c66"
PAIRS = (
    ("shrink", "each"),
    ("personal", "each"),
    ("shrink", "personal"),
    ("each", "pooled"),
    ("pooled", "raw"),
    ("shrink", "raw"),
)
SETTINGS = (("raw", None),) + tuple((r, c) for c in CAPS for r in RULES)


def check_inputs(root, source):
    if (
        digest(root / "corpus" / VERSION / "prefix.json") != PREFIX
        or digest(source / "inputs.json") != SOURCE
    ):
        raise ValueError(
            "Use the original 1101-v1 development inputs and paired H1 score cache"
        )
    reproduce.check_corpus(root, "prefix")
    index = read_json(source / "inputs.json")
    records = index["scores"]
    if set(records) != {name for name, _ in models()} or index["selection"] != digest(
        HERE / "reports/selection.json"
    ):
        raise ValueError("Different models or scores")
    verify_files(source, {k + ".npz": v["digest"] for k, v in records.items()})
    return records


def fix(path, obj):
    if not path.exists():
        write_json(path, obj, exclusive=True)
    if read_json(path) != obj:
        raise ValueError(f"Unexpected P1 artifact: {path}")


def burden(y, hit):
    """Rate conditional on joint normality. The first hour has no known predecessor."""
    normal = ~y.any(axis=2)
    alarm = hit.any(axis=2)
    if not normal[:, 1:].any(1).all():
        raise ValueError("No eligible normal time")
    rate = (normal & alarm).sum(1) / normal.sum(1)
    new = normal[:, 1:] & alarm[:, 1:] & ~alarm[:, :-1]
    return rate, 1000 * new.sum(1) / normal[:, 1:].sum(1)


def calibrate(root, source, dest):
    version = {"scores": SOURCE, "prefix": PREFIX, "program": source_digest(FILES)}
    fix(dest / "setup.json", version)
    cal = y_by_period(root, "cal")
    choices = {}
    for name, item in models():
        path = dest / "cuts" / (name + ".json")
        if not path.exists():
            if (dest / "seal.json").exists():
                raise ValueError("Missing sealed thresholds")
            with np.load(source / (name + ".npz"), allow_pickle=False) as f:
                scores = f["cal"]
            thresholds = fit(cal, scores)
            np.testing.assert_array_equal(thresholds["raw", None][0], item["threshold"])
            rows = []
            for rule, cap in SETTINGS:
                cut = thresholds[rule, cap]
                hit = scores >= cut[:, None, :]
                rates, _ = burden(cal, hit)
                limit = rates.mean() if rule == "pooled" else rates.max()
                if cap and limit > cap / 100 + 1e-12:
                    raise ValueError("Calibration ceiling violated")
                if rule in ("raw", "pooled", "each") and (cut != cut[0]).any():
                    raise ValueError("Expected common thresholds")
                f1 = statistics(confusions(cal, hit))["f1"].mean(1)
                rows.append(
                    {
                        "rule": rule,
                        "cap": cap,
                        "cut": cut.tolist(),
                        "f1": f1.tolist(),
                        "fpr": rates.tolist(),
                    }
                )
            fix(path, {"name": name, "version": version, "choices": rows})
            print("calibrated", name, flush=True)
        saved = read_json(path)
        if (
            saved["version"] != version
            or saved["name"] != name
            or [(r["rule"], r["cap"]) for r in saved["choices"]] != list(SETTINGS)
        ):
            raise ValueError("Threshold inventory mismatch")
        choices[name] = digest(path)
    fix(dest / "seal.json", {"version": version, "choices": choices})


def aggregate(records):
    """Paired comparisons and the same resamples for all ceiling effects."""
    counts = {}
    for rule, cap in SETTINGS:
        panel = np.stack(
            [
                np.stack(
                    [records[rule, cap, m, s if m != "weekday" else 0] for s in SEEDS]
                )
                for m in MODES
            ]
        )
        counts[rule, cap] = panel
        for row in uncertainty.comparisons(panel):
            yield dict(rule=rule, cap=cap, **row)
    for cap in CAPS:
        for high, low in PAIRS:
            pair = [counts[high, cap], counts[low, cap if low != "raw" else None]]
            for j, method in enumerate(MODES):
                data = np.stack([v[j] for v in pair])
                value, draw = uncertainty.bootstrap(data)
                change = value[0] - value[1]
                samples = draw[:, 0] - draw[:, 1]
                by_seed = uncertainty.f1_values(data.sum(3)).mean(2)
                delta = by_seed[0] - by_seed[1]
                for k, scope in enumerate((*CLOCK, "macro")):

                    def select(a, k=k):
                        return a[..., k] if k < 3 else a.mean(-1)

                    n = 1 if method == "weekday" else len(SEEDS)
                    yield dict(
                        rule=f"{high}-{low}",
                        cap=cap,
                        scope=scope,
                        contrast=method,
                        estimate=float(select(change)),
                        seeds=n,
                        seed_sd=float(select(delta).std(ddof=1)) if n > 1 else None,
                        **uncertainty.percentile(select(samples)),
                    )


def assess(truth, flags, episodes):
    rates, starts = burden(truth, flags)
    counts = confusions(truth, flags)
    f1 = statistics(counts)["f1"]
    events = outcomes.event_outcomes(episodes, flags)
    if not events or any(r["horizon"] != CLOCK[2] for r in events):
        raise ValueError("Expected incident long events")
    metrics = dict(
        macro=f1.mean(),
        **dict(zip(CLOCK, f1.mean(0), strict=True)),
        fpr=rates.mean(),
        worst_fpr=rates.max(),
        new_per_1000=starts.mean(),
        events=len(events),
        within24=np.mean([(r["first_h"] or np.inf) <= 24 for r in events]),
        capped_h=np.mean([r["capped_h"] for r in events]),
    )
    return counts, rates, starts, metrics


def save(dest, filename, rows):
    path = dest / filename
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        partial = Path(temp) / filename
        dump_csv(partial, rows)
        if path.exists():
            if digest(partial) != digest(path):
                raise ValueError(f"Different existing {path}")
        else:
            path.hardlink_to(partial)
    return digest(path)


def score(root, source, dest, inputs):
    seal = read_json(dest / "seal.json")
    verify_files(dest / "cuts", {n + ".json": h for n, h in seal["choices"].items()})
    truth = y_by_period(root, "dev")
    incidents, underway = scoring_episodes(root)
    long_events = [[r for r in person if r["scale"] == 2] for person in incidents]
    totals, people, seeds = {}, [], []
    for name, model in models():
        method, seed = model["method"], model["seed"]
        with np.load(source / (name + ".npz"), allow_pickle=False) as f:
            scores = f["dev"]
        if (
            scores.shape != truth.shape
            or not np.isfinite(scores).all()
            or (scores < 0).any()
            or (scores > 1).any()
        ):
            raise ValueError("Invalid development probabilities")
        for record in read_json(dest / "cuts" / (name + ".json"))["choices"]:
            rule, cap = record["rule"], record["cap"]
            info = {"rule": rule, "cap": cap, "method": method, "seed": seed}
            cuts = np.array(record["cut"], np.float32)
            hit = scores >= cuts[:, None, :]
            counts, rates, starts, values = assess(truth, hit, long_events)
            if rule == "raw":
                np.testing.assert_array_equal(counts, inputs[name]["original"])
            totals[rule, cap, method, seed] = counts[:, None, :, :]
            seeds.append(
                dict(
                    **info,
                    **values,
                    cal_fpr=np.mean(record["fpr"]),
                    cal_macro=np.mean(record["f1"]),
                    above=int((rates > cap / 100 + 1e-12).sum()) if cap else None,
                )
            )
            for i, pid in enumerate(PEOPLE):
                row = dict(
                    **info,
                    person=pid,
                    cal_fpr=record["fpr"][i],
                    cal_macro=record["f1"][i],
                    fpr=rates[i],
                    new_per_1000=starts[i],
                )
                for j, scale in enumerate(CLOCK):
                    row["cut_" + scale] = cuts[i, j]
                    for k, label in enumerate(("tp", "fp", "fn", "tn")):
                        row[scale + "_" + label] = counts[i, j, k]
                people.append(row)
    intervals = list(aggregate(totals))
    tables = {"seeds.csv": seeds, "people.csv": people, "intervals.csv": intervals}
    (center,) = (
        r
        for r in intervals
        if (r["rule"], r["cap"], r["contrast"], r["scope"])
        == ("shrink-each", 10, "independent", "macro")
    )
    summary = {
        "seal": digest(dest / "seal.json"),
        "models": len(inputs),
        "settings": len(SETTINGS),
        "rows": {k: len(v) for k, v in tables.items()},
        "dev_hours": int(np.prod(truth.shape[:2])),
        "exclude_from_delay_only": underway,
        "registered_effect": center,
        "files": {k: save(dest, k, v) for k, v in tables.items()},
    }
    fix(dest / "checks.json", summary)
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("prefix", "source", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--calibrate-only", action="store_true")
    args = parser.parse_args()
    root, source, dest = (x.resolve() for x in (args.prefix, args.source, args.output))
    for d in (root, source):
        if dest.is_relative_to(d) or d.is_relative_to(dest):
            parser.error("Keep P1 separate from both inputs")
    inputs = check_inputs(root, source)
    calibrate(root, source, dest)
    if not args.calibrate_only:
        score(root, source, dest, inputs)


if __name__ == "__main__":
    main()
