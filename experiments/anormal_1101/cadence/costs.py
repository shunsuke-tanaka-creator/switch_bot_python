"""Summarize all 66 fits and the 440 distinct K1 forward passes."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean, median

from ..common import HERE, digest, read_json
from ..quality import dump_csv
from . import recheck as rc


def encoder_cost(row):
    if row["method"] == "weekday":
        return {}
    # r39 uses input projection 40 and a separate readout 32 at each rate.
    day_width = (
        row["hidden"][-1] if isinstance(row["hidden"], (list, tuple)) else row["hidden"]
    )
    if tuple(row["steps"]) != (12, 24, 28):
        raise ValueError("Expected r39 windows")
    per_day = 40 * (98 + 48) + 4 * day_width * (40 + day_width)
    return {
        f"mac_{days}d": row["encoder_mac"] - (28 - days) * per_day
        for days in (2, 7, 28)
    }


def build(data, review):
    header = read_json(HERE / "reports/cadence/bundles.json")
    if (
        digest(data / "selection.json") != header["selection"]
        or digest(review / "selection.json") != header["selection"]
    ):
        raise ValueError("Use the paired K1 archives")
    registered = read_json(data / "selection.json")["frozen_files"]
    assessment = review / "evaluation"
    if digest(assessment / "manifest.json") != digest(
        HERE / "reports/cadence/manifest.json"
    ):
        raise ValueError("Expected the original timing record")
    timing = assessment / "inference.csv"
    if digest(timing) != read_json(assessment / "manifest.json")["files"][timing.name]:
        raise ValueError("Incomplete timing table")
    with timing.open(encoding="utf-8") as f:
        results = list(csv.DictReader(f))
    if len(results) != 440:
        raise ValueError("One timing required per distinct forecast")
    rows = []
    for arm in rc.ARMS:
        for method in rc.METHODS:
            for seed in (0,) if method == "weekday" else rc.SEEDS:
                key = f"models/{arm}/runs/r39/{method}/s{seed}/result.json"
                if digest(data / key) != registered[key]:
                    raise ValueError("Unregistered training receipt")
                rec = read_json(data / key)
                if (rec["variant"], rec["method"], rec["seed"]) != (
                    "r39",
                    method,
                    int(seed),
                ):
                    raise ValueError("Wrong model")
                trials = [
                    r
                    for r in results
                    if (r["arm"], r["method"], r["seed"]) == (arm, method, str(seed))
                ]
                times = {(t["part"], t["regime"]) for t in trials}
                wanted = {
                    (p, r)
                    for p in rc.PATHS
                    for r in rc.REGIMES
                    if arm != "timely" or r in ("changing", "loss")
                }
                if times != wanted or len(trials) != len(wanted):
                    raise ValueError("Duplicate or missing observation regimes")
                mac = encoder_cost(rec)
                rows.append(
                    {
                        "arm": arm,
                        "method": method,
                        "seed": seed,
                        "parameters": rec["parameters"],
                        "table_cells": rec.get("table_cells"),
                        "train_s": rec["train_s"],
                        "calibration_s": rec["calibration_s"],
                        "forward_cases": len(trials),
                        "mean_d28_s": mean(float(r["d28_s"]) for r in trials),
                        "mean_three_s": mean(
                            sum(float(r[f"d{d}_s"]) for d in (2, 7, 28)) for r in trials
                        ),
                        "mac_28d": mac.get("mac_28d"),
                        "mac_three": sum(mac.values()) if mac else None,
                    }
                )
    if len(rows) != 66 or sum(r["forward_cases"] for r in rows) != 440:
        raise ValueError("Mismatch in fit inventory")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "review", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Supply a new output filename")
    rows = build(args.data, args.review)
    dump_csv(args.output, rows)
    for m in rc.METHODS:
        estimates = [r for r in rows if r["method"] == m]
        print(
            m,
            len(estimates),
            estimates[0]["mac_three"],
            *[
                round(median(r[key] for r in estimates), 2)
                for key in ("train_s", "calibration_s", "mean_d28_s", "mean_three_s")
            ],
        )
