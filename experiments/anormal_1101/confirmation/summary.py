"""Person- and seed-matched intervals for the exploratory ID display diagnostic."""

from __future__ import annotations

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from ..common import PEOPLE, PROTOCOL, digest, write_json
from ..network import MODES
from ..quality import dump_csv
from ..uncertainty import draw_weights, percentile
from .replay import POLICIES, REASONS, WIRE

PAIR = (
    ("original_live", "original"),
    ("time", "original"),
    ("context", "time"),
    ("context", "original"),
    ("context_live", "context"),
    ("context_live", "original"),
)
METRICS = ("display_rate", "correct_rate", "wrong_rate")


def columns(rows):
    """Keep the response as denominator. Multiple seeds have the same response times."""
    examples = {}
    fields = ("train", "cal_n", "n", "ready")
    for r in rows:
        tag = r["axis"], r["person"]
        info = tuple(int(r[k]) for k in fields)
        if examples.setdefault(tag, info) != info:
            raise ValueError("Unmatched responses across policies, models or seeds")
        if sum(int(r[k]) for k in REASONS) != int(r["n"]):
            raise ArithmeticError("Missing display status")
        if (
            not 0
            <= int(r["shown_right"])
            <= int(r["shown"])
            <= min(int(r["ready"]), int(r["passed"]))
        ):
            raise ArithmeticError("Invalid eligible counts")
        yield (r["axis"], r["policy"], r["method"], int(r["seed"]), r["person"]), r


def aggregate(data, axis, rule, method, draw):
    seeds = PROTOCOL["locked_seeds"] if method != "weekday" else [0]
    names = [(axis, rule, method, s, p) for s in seeds for p in PEOPLE]
    col = lambda field: np.asarray(
        [int(data[key][field]) for key in names], float
    ).reshape(len(seeds), -1)
    n = col("n")
    # 1 deterministic seed is broadcast over paired bootstrap replicates only.
    observed = np.stack(
        [n, col("shown"), col("shown_right"), col("shown") - col("shown_right")], axis=2
    )
    if len(seeds) == 1:
        shape = (len(PROTOCOL["locked_seeds"]), len(PEOPLE), 4)
        observed = np.broadcast_to(observed, shape)
    boot = draw @ observed.reshape(-1, 4)
    mean = observed.mean(0).sum(0)
    total = lambda field: float(col(field).sum(1).mean())
    displayed = mean[1]
    row = {
        "axis": axis,
        "method": method,
        "policy": rule,
        "seeds": len(seeds),
        "responses": int(mean[0]),
        "cal_n": int(total("cal_n")),
        "cal_accuracy": total("cal_correct") / total("cal_n"),
        "cal_no_candidate": total("cal_missing") / total("cal_n"),
        "eligible_profiles": int(col("eligible_profile").sum()),
        "profiles": len(names),
        "ready": int(total("ready")),
        **{f"{k}_rate": total(k) / mean[0] for k in REASONS},
        "no_recent_input_after_gate_rate": (total("passed") - displayed) / mean[0],
        **dict(zip(METRICS, mean[1:] / mean[0], strict=True)),
        "precision": mean[2] / displayed if displayed else None,
        "mean_added": total("added"),
    }
    return row, mean[1:] / mean[0], boot[:, 1:] / boot[:, 0, None]


def analyze(rows):
    data = dict(columns(rows))
    if len(data) != len(rows) or len(data) != 22 * len(PEOPLE) * len(POLICIES) * len(
        WIRE
    ):
        raise ValueError("Incomplete or duplicate ID studies")
    bs = PROTOCOL["bootstrap"]
    rng = np.random.default_rng(bs["seed"])
    people = draw_weights(rng, len(PEOPLE), bs["replicates"])
    seeds = draw_weights(rng, len(PROTOCOL["locked_seeds"]), bs["replicates"])
    draw = (people[:, None, :] * seeds[:, :, None]).reshape(len(people), -1)
    results, intervals = [], []
    for axis, method in product(WIRE, MODES):
        stats = {}
        for rule in POLICIES:
            record, mean, noise = aggregate(data, axis, rule, method, draw)
            results.append(record)
            stats[rule] = (mean, noise)
        for high, low in (*((r, "") for r in POLICIES), *PAIR):
            mean, noise = stats[high]
            if low:
                mean = mean - stats[low][0]
                noise = noise - stats[low][1]
            for i, label in enumerate(METRICS):
                intervals.append(
                    {
                        "axis": axis,
                        "method": method,
                        "policy": high,
                        "reference": low,
                        "metric": label,
                        "estimate": mean[i],
                        **percentile(noise[:, i]),
                    }
                )
    return results, intervals


def run(dest):
    with (dest / "counts.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    results, intervals = analyze(rows)
    dump_csv(dest / "summary.csv", results)
    dump_csv(dest / "intervals.csv", intervals)
    files = {
        k: digest(dest / k)
        for k in (
            "counts.csv",
            "source.json",
            "manifest.json",
            "summary.csv",
            "intervals.csv",
        )
    }
    write_json(
        dest / "checks.json",
        {
            "files": files,
            "rows": len(rows),
            "conditions": len(results),
            "intervals": len(intervals),
        },
    )
    print(len(results), "settings", len(intervals), "intervals")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    run(p.parse_args().output)
