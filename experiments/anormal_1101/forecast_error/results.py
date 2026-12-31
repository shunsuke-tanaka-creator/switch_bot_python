"""E1. Score after the 50 models are fixed, including per-person and per-scale forecast diagnostics."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from .. import metrics, release
from ..clock_shape.results import long_events
from ..common import CLOCK, HERE, PEOPLE, digest, load_npz, read_json, write_json
from ..development_pairs import paired_effects
from ..native.results import audit, scoring_episodes
from ..network import MODES
from ..prepare import features_dir
from ..quality import dump_csv
from ..windows import targets
from . import forecast, study
from . import intervals as iv
from . import training as tr

CENTER = ("error", "paired")
PAIRS = (
    CENTER,
    ("error", "base"),
    ("error", "direct"),
    ("paired", "direct"),
    ("direct", "base"),
    ("error", "inclusive"),
)
TABLES = ("seeds.csv", "intervals.csv", "forecast_quality.csv", "long_events.csv")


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
        for rule in iv.RULES
    }
    return list(paired_effects(blocks, PAIRS, CENTER))


def collect(root, dest):
    data = targets(root, "dev", read_json(features_dir(root) / "catalog.json"))
    episodes, ongoing = scoring_episodes(root)
    long = [[e for e in person if e["scale"] == 2] for person in episodes]
    scores, quality, cases, cache = [], [], [], {}
    for key in tr.roster():
        rule, method, seed = key
        folder = forecast.location(root, dest, key)
        if rule == "base":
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
        if rule in iv.RULES[2:]:
            details = read_json(folder / "forecast.json")["quality"]
            if {(v["person"], v["scope"]) for v in details} != {
                (person, scale) for person in PEOPLE for scale in CLOCK
            }:
                raise ValueError("Missing a person or forecast scale")
            for v in details:
                if (
                    v["entries"] != iv.N * 4416
                    or not 0 <= v["observed"] <= v["entries"]
                ):
                    raise ValueError("Invalid forecast counts")
                quality.append({**row, **v})
        cases.extend({**row, **v} for v in events)
        scores.append(
            {
                **row,
                "calibration": info["calibration"],
                "calibration_s": info["calibration_s"],
                "encoder_mac": info.get("encoder_mac"),
                "table_cells": info.get("table_cells"),
                "forecast_cells": info.get("forecast_cells", 0),
                "added_mac": info.get("added_mac", 0),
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
    if (len(scores), len(cases), len(quality), len(intervals), len(center)) != (
        50,
        1050,
        1080,
        260,
        2,
    ):
        raise ValueError("Incomplete E1 tables")
    checks = {
        "center": center,
        "hours": int(data["y"].shape[0] * data["y"].shape[1]),
        "underway": ongoing,
        "long_events": sum(map(len, long)),
        "reused": 10,
        "rows": len(scores),
        "cases": len(cases),
        "diagnostics": len(quality),
        "intervals": len(intervals),
    }
    return checks, (scores, intervals, quality, cases)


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
                raise ArithmeticError("Inconsistent archived E1 table")
        for f in path.iterdir():
            if not (out / f.name).exists():
                f.replace(out / f.name)
    return checks


def bundle(root, dest, output):
    members = {
        "E1.md": HERE / "forecast_error/README.md",
        "PLAN.md": HERE / "forecast_error/PLAN.md",
    }
    release.attach(members, root, study.parents(root), "prefix")
    files = [dest / k for k in ("plan.json", "lock.json", "estimates.json")]
    for path in files[1:3]:
        files.extend(dest / k for k in read_json(path)["files"])
    files.extend(dest / "tables" / f for f in (*TABLES, "checks.json"))
    release.attach(members, dest, files, "e1")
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
