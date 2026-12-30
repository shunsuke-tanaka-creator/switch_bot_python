"""J1. Score after the 50 models are fixed, grouping only at the evaluation stage."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from .. import metrics, outcomes, release
from ..clock_shape.results import long_events
from ..common import CLOCK, HERE, digest, load_npz, read_json, write_json
from ..development_pairs import paired_effects
from ..native.results import audit, scoring_episodes
from ..network import MODES
from ..prepare import features_dir
from ..quality import dump_csv
from ..windows import targets
from . import forecast, study, text
from . import training as tr

CENTER = ("clock", "sentence")
PAIRS = (
    CENTER,
    ("clock", "person"),
    ("person", "sentence"),
    ("sentence", "identity"),
    ("identity", "blank"),
    ("sentence", "blank"),
)
TABLES = ("seeds.csv", "intervals.csv", "by_text.csv", "long_events.csv")


def partitions(truth, flags, labels):
    if (
        labels.shape != truth.shape[:2]
        or labels.dtype.kind not in "iu"
        or (np.any(labels < 0) or np.any(labels >= len(text.GROUPS)))
    ):
        raise ValueError("Incorrect message recurrence groups")
    masks = [("message", label, labels == i) for i, label in enumerate(text.GROUPS)]
    rows = outcomes.stratified(truth, flags, masks)
    for _, level, selected in masks:
        if selected.any():
            continue
        for h in (*CLOCK, "any"):
            rows.append(
                {
                    "group": "message",
                    "level": level,
                    "horizon": h,
                    "n": 0,
                    "people": 0,
                    "positive_people": 0,
                    "tp": 0,
                    "fp": 0,
                    "fn": 0,
                    "tn": 0,
                    "prevalence": None,
                    "f1": None,
                    "precision": None,
                    "recall": None,
                    "fpr": None,
                    "pooled_fpr": None,
                }
            )
    expected = np.concatenate([truth, truth.any(-1, keepdims=True)], -1)
    predicted = np.concatenate([flags, flags.any(-1, keepdims=True)], -1)
    for i, key in enumerate((*CLOCK, "any")):
        scope = [r for r in rows if r["horizon"] == key]
        if len(scope) != len(masks) or sum(r["n"] for r in scope) != labels.size:
            raise ValueError("Unassigned hour")
        a, b = expected[..., i].astype(bool), predicted[..., i].astype(bool)
        for name, check in zip(
            ("tp", "fp", "fn", "tn"), (a & b, ~a & b, a & ~b, ~a & ~b), strict=True
        ):
            if sum(r[name] for r in scope) != int(check.sum()):
                raise ArithmeticError("Changed confusion totals")
    return rows


def comparisons(counts):
    blocks = {
        rule: np.stack(
            [
                np.stack(
                    [
                        counts[rule, m, 0 if m == "weekday" else seed]
                        for seed in tr.SEEDS
                    ]
                )
                for m in MODES
            ]
        )
        for rule in text.TYPES
    }
    return list(paired_effects(blocks, PAIRS, CENTER))


def collect(root, dest):
    data = targets(root, "dev", read_json(features_dir(root) / "catalog.json"))
    episodes, ongoing = scoring_episodes(root)
    long = [[e for e in person if e["scale"] == 2] for person in episodes]
    labels = np.load(dest / "inputs/dev_groups.npy", allow_pickle=False)
    scores, texts, cases, cache = [], [], [], {}
    for key in tr.roster():
        rule, method, seed = key
        folder = forecast.location(root, dest, key)
        if rule == "sentence":
            info = read_json(folder / "result.json")
            info["calibration"] = info["cal"]["macro"]
        else:
            info = read_json(folder / "fit.json")
            info["infer_s"] = read_json(folder / "forecast.json")["infer_s"]
        pred = load_npz(folder / "dev.npz")
        cut = info["threshold"]
        expected = info["dev"] if "dev" in info else metrics.summarize(data, pred, cut)
        values, cache[key] = audit(data, info, pred, cut, expected, long)
        flag = pred["prob"] >= np.array(cut, np.float32)
        row = {"setting": rule, "method": method, "seed": seed}
        events = long_events(long, flag)
        texts.extend({**row, **v} for v in partitions(data["y"], flag, labels))
        cases.extend({**row, **v} for v in events)
        scores.append(
            {
                **row,
                "calibration": info["calibration"],
                "calibration_s": info["calibration_s"],
                "encoder_mac": info.get("encoder_mac"),
                "table_cells": info.get("table_cells"),
                "onset_24h": np.mean([r["onset_24h"] for r in events]),
                "already_on": np.mean([r["already_on"] for r in events]),
                **values,
            }
        )
    intervals = comparisons(cache)
    center = [
        r
        for r in intervals
        if r["scope"] == "macro"
        and r["setting"] == "-".join(CENTER)
        and r["contrast"] in ("independent", "independent-shared")
    ]
    if (len(scores), len(cases), len(texts), len(intervals), len(center)) != (
        50,
        1050,
        1000,
        260,
        2,
    ):
        raise ValueError("Incomplete J1 tables")
    checks = {
        "center": center,
        "groups": dict(
            zip(
                text.GROUPS,
                np.bincount(labels.flatten(), minlength=5).tolist(),
                strict=True,
            )
        ),
        "hours": labels.size,
        "underway": ongoing,
        "long_events": sum(map(len, long)),
        "reused": 10,
        "rows": len(scores),
        "cases": len(cases),
        "slices": len(texts),
        "intervals": len(intervals),
    }
    return checks, (scores, intervals, texts, cases)


def build(root, dest):
    lock = forecast.verify(root, dest, estimates=True)
    checks, tables = collect(root, dest)
    checks.update(lock=lock, estimates=digest(dest / "estimates.json"))
    out = dest / "tables"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        path = Path(tmp)
        for file, rows in zip(TABLES, tables, strict=True):
            dump_csv(path / file, rows)
        checks["files"] = {f: digest(path / f) for f in TABLES}
        write_json(path / "checks.json", checks)
        for f in path.iterdir():
            if (out / f.name).exists() and digest(f) != digest(out / f.name):
                raise ArithmeticError("Inconsistent archived J1 table")
        for f in path.iterdir():
            if not (out / f.name).exists():
                f.replace(out / f.name)
    return checks


def bundle(root, dest, output):
    members = {
        "J1.md": HERE / "message_content/README.md",
        "PLAN.md": HERE / "message_content/PLAN.md",
    }
    release.attach(members, root, study.parents(root), "prefix")
    files = [dest / k for k in ("plan.json", "lock.json", "estimates.json")]
    for path in files[1:3]:
        files.extend(dest / k for k in read_json(path)["files"])
    files.extend(dest / "tables" / f for f in (*TABLES, "checks.json"))
    release.attach(members, dest, files, "j1")
    release.write_zip(output, members)
    return {"archive": output.name, "files": len(members), "sha256": digest(output)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--zip", type=Path)
    args = p.parse_args()
    print(build(args.root.resolve(), args.dest.resolve()), flush=True)
    if args.zip:
        print(bundle(args.root, args.dest, args.zip))


if __name__ == "__main__":
    main()
