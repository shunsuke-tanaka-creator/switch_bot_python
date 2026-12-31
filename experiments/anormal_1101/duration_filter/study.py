"""Fit the H1 development-only readout. Keep even weak variants and all gain curves."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .. import outcomes, reproduce, trial, uncertainty
from ..common import (
    CAL_END,
    CLOCK,
    DEV_END,
    FIT_END,
    HERE,
    PEOPLE,
    PREFIX,
    PROTOCOL,
    WARMUP,
    corpus,
    digest,
    read_json,
    source_digest,
    verify_files,
    write_json,
)
from ..metrics import confusions, statistics
from ..native.results import scoring_episodes
from ..network import MODES
from ..quality import dump_csv
from . import forward, policy

FILES = (
    "duration_filter/PLAN.md",
    "duration_filter/forward.py",
    "duration_filter/policy.py",
    "duration_filter/study.py",
    "metrics.py",
    "score_history.py",
    "outcomes.py",
    "uncertainty.py",
    "native/results.py",
    "reports/decision-policy.json",
    "reports/score-history.json",
)
PAIRS = (
    ("blend", "history"),
    ("innovation", "repeat"),
    ("age", "innovation"),
    ("blend", "age"),
)
SEEDS = PROTOCOL["locked_seeds"]


def models():
    records = read_json(HERE / "reports/decision-policy.json")["models"]
    for m in MODES:
        entries = records[m]
        if [x["seed"] for x in entries] != ([0] if m == "weekday" else SEEDS):
            raise ValueError("Different primary model order")
        for r in entries:
            yield m + "-" + str(r["seed"]), r


def cache(root, directory):
    """Copy only calibration & development scores, never the 2034 labels or predictions."""
    if root.is_relative_to(directory) or directory.is_relative_to(root):
        raise ValueError("Use a separate directory")
    reproduce.check_corpus(root, "prefix")
    selection = root / "selection.json"
    if digest(selection) != digest(HERE / "reports/selection.json"):
        raise ValueError("Expected frozen v1 primary models")
    folder = directory / "source"
    folder.mkdir(parents=True, exist_ok=True)
    records = {}
    for name, item in models():
        base = trial.experiment_folder(
            root, item["variant"], item["method"], item["seed"]
        )
        result = read_json(base / "result.json")
        if (
            result["sha256"] != item["weights"]
            or digest(base / "cal.npz") != item["calibration"]
        ):
            raise ValueError("Unregistered model or calibration sequence")
        data = {}
        for part in ("cal", "dev"):
            with np.load(base / (part + ".npz"), allow_pickle=False) as f:
                data[part] = f["prob"]
        path = folder / (name + ".npz")
        if path.exists():
            with np.load(path, allow_pickle=False) as f:
                for k, v in data.items():
                    np.testing.assert_array_equal(f[k], v)
        else:
            trial.save_predictions(path, data)
        records[name] = {
            "digest": digest(path),
            "original": result["dev"]["counts"],
            "dev_source": digest(base / "dev.npz"),
        }
    path = folder / "inputs.json"
    info = {"scores": records, "selection": digest(selection)}
    if path.exists():
        if read_json(path) != info:
            raise ValueError("Changed cache")
    else:
        write_json(path, info, exclusive=True)


def y_by_period(root, part):
    rows = []
    for person in PEOPLE:
        pieces = []
        for split in PREFIX[:2] if part == "train" else PREFIX[2:]:
            with np.load(
                corpus(root, person, split) / "truth.npz", allow_pickle=False
            ) as data:
                pieces.append(data["y"])
        index = {
            "train": slice(WARMUP, None),
            "cal": slice(None, CAL_END - FIT_END),
            "dev": slice(CAL_END - FIT_END, DEV_END - FIT_END),
        }[part]
        rows.append(np.concatenate(pieces)[index])
    return np.stack(rows)


def lock(root, dest, source):
    reproduce.check_corpus(root, "prefix")
    cache_info = read_json(source / "inputs.json")
    if cache_info["selection"] != digest(HERE / "reports/selection.json"):
        raise ValueError("Wrong study version")
    stamps = cache_info["scores"]
    verify_files(
        source, {name + ".npz": item["digest"] for name, item in stamps.items()}
    )
    path = dest / "setup.json"
    plan = {
        "source": digest(source / "inputs.json"),
        "code": source_digest(FILES),
        "prefix": digest(root / "corpus" / "1101-v1" / "prefix.json"),
    }
    if path.exists():
        if read_json(path) != plan:
            raise ValueError("Analysis or scores changed")
    else:
        write_json(path, plan, exclusive=True)
    train = y_by_period(root, "train")
    laws = [forward.learn(truth) for truth in np.moveaxis(train, -1, 0)]
    reference = read_json(HERE / "reports/score-history.json")["rules"]
    cal = y_by_period(root, "cal")
    policies = {}
    for name, _ in models():
        path = dest / "policies" / (name + ".json")
        if not path.exists():
            with np.load(source / (name + ".npz"), allow_pickle=False) as data:
                fitted = policy.calibrate(data["cal"], cal, laws, reference[name])
            write_json(path, fitted, exclusive=True)
            print("fixed", name, flush=True)
        policies[name] = digest(path)
    stamp = dest / "policies.json"
    fixed = {"version": plan, "laws": laws, "coefficients": policies}
    if stamp.exists():
        if fixed != read_json(stamp):
            raise ValueError("Calibration or training durations changed")
    else:
        write_json(stamp, fixed, exclusive=True)
    return laws, stamps


def evaluate(truth, hit, events):
    daily = outcomes.daily_counts(truth, hit)
    stats = statistics(daily.sum(1))
    f1 = stats["f1"]
    any_fpr = statistics(confusions(truth.any(-1), hit.any(-1)))["fpr"]
    incidents = [
        e for e in outcomes.event_outcomes(events, hit) if e["horizon"] == CLOCK[-1]
    ]
    timing = {
        "long_events": len(incidents),
        "within24": np.mean(
            [e["first_h"] is not None and e["first_h"] <= 24 for e in incidents]
        ),
        "capped_h": np.mean([e["capped_h"] for e in incidents]),
    }
    row = {
        "macro": f1.mean(),
        **dict(zip(CLOCK, f1.mean(0), strict=True)),
        "any_fpr": any_fpr.mean(),
        "long_fpr": stats["fpr"][:, 2].mean(),
        **timing,
    }
    return row, daily


def intervals(counts):
    groups = {}
    for rule in policy.RULES:
        block = np.stack(
            [
                np.stack([counts[rule, m, s if m != "weekday" else 0] for s in SEEDS])
                for m in MODES
            ]
        )
        groups[rule] = uncertainty.bootstrap(block)
        for r in uncertainty.comparisons(block):
            yield {"rule": rule, "reference": "", **r}
    for high, low in PAIRS:
        point = groups[high][0] - groups[low][0]
        draws = groups[high][1] - groups[low][1]
        for j, m in enumerate(MODES):
            delta = point[j]
            b = draws[:, j]
            for scope, value, uncert in zip(
                (*CLOCK, "macro"),
                (*delta, delta.mean()),
                (*b.T, b.mean(1)),
                strict=True,
            ):
                yield {
                    "rule": high,
                    "reference": low,
                    "scope": scope,
                    "contrast": m,
                    "estimate": value,
                    "seeds": 1 if m == "weekday" else len(SEEDS),
                    "seed_sd": None,
                    **uncertainty.percentile(uncert),
                }


def score(root, dest, source, laws, stamps):
    truth = y_by_period(root, "dev")
    events, ongoing = scoring_episodes(root)
    rows, all_counts, files = [], {}, {}
    for name, item in models():
        model = read_json(dest / "policies" / (name + ".json"))
        path = dest / "decisions" / (name + ".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with np.load(source / (name + ".npz"), allow_pickle=False) as data:
                alarms = policy.apply(data["dev"], model, laws)
            bits = np.packbits(
                np.stack(list(alarms.values())), axis=2, bitorder="little"
            )
            trial.save_predictions(path, {"flags": bits})
        files[str(path.relative_to(dest))] = digest(path)
        with np.load(path, allow_pickle=False) as data:
            hits = np.unpackbits(data["flags"], axis=2, bitorder="little").astype(bool)
        if hits.shape != (len(policy.RULES), *truth.shape):
            raise ValueError("Different decision clocks")
        for rule, hit in zip(policy.RULES, hits, strict=True):
            values, counts = evaluate(truth, hit, events)
            if rule == "raw":
                np.testing.assert_array_equal(counts.sum(1), stamps[name]["original"])
            rows.append(
                {"rule": rule, "method": item["method"], "seed": item["seed"], **values}
            )
            all_counts[rule, item["method"], item["seed"]] = counts
        print("scored", name, flush=True)
    dump_csv(dest / "seeds.csv", rows)
    dump_csv(dest / "intervals.csv", list(intervals(all_counts)))
    for k in ("policies.json", "seeds.csv", "intervals.csv"):
        files[k] = digest(dest / k)
    recap = {
        "hours": int(np.prod(truth.shape[:2])),
        "underway": ongoing,
        "rows": len(rows),
        "files": files,
    }
    if (dest / "checks.json").exists() and recap != read_json(dest / "checks.json"):
        raise ArithmeticError("Results differ from previous scoring")
    write_json(dest / "checks.json", recap)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--scores", type=Path, help="Optional extracted source/ folder")
    args = p.parse_args()
    root, dest = args.study.resolve(), args.output.resolve()
    if root.is_relative_to(dest) or dest.is_relative_to(root):
        p.error("Use a dedicated development output directory")
    if args.scores is None:
        cache(root, dest)
    source = args.scores.resolve() if args.scores else dest / "source"
    laws, stamps = lock(root, dest, source)
    score(root, dest, source, laws, stamps)


if __name__ == "__main__":
    main()
