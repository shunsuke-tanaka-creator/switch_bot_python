"""I1 paired display and error rates, with the same response denominators as before."""

from __future__ import annotations

import argparse
import csv
import tempfile
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from .. import release
from ..common import (
    HERE,
    PEOPLE,
    PROTOCOL,
    digest,
    read_json,
    verify_files,
    write_json,
)
from ..confirmation.summary import METRICS, aggregate, columns
from ..network import MODES
from ..quality import dump_csv
from ..runtime import WIRE
from ..uncertainty import draw_weights, percentile
from . import readout, study

CONTROLS = ("original", "context_live")
ALL = (*CONTROLS, *readout.RULES)
PAIRS = (
    ("message", "presence"),
    ("message", "fixed"),
    ("message", "context_live"),
    ("message", "original"),
    ("presence", "period"),
    ("period", "state"),
)
TABLES = ("counts.csv", "by_text.csv", "summary.csv", "strata.csv", "intervals.csv")


def collect(old, dest):
    sources = study.verify(old)
    files = read_json(dest / "inventory.json")
    if read_json(dest / "plan.json") != study.plan(old, dest) or set(files) != {
        f"trials/{Path(f).stem}.json" for f in sources
    }:
        raise ValueError("Different I1 trials")
    verify_files(dest, files)
    with (study.OLD / "counts.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["policy"] in CONTROLS]
    strata = []
    for f in sorted(files):
        result = read_json(dest / f)
        if result["plan"] != digest(dest / "plan.json"):
            raise ValueError("I1 trial was produced with different inputs")
        for trial in result["records"]:
            key, counts = trial["trial"], trial["counts"]
            groups = trial["by_text"]
            if (
                key["policy"] not in readout.RULES
                or len(groups) != 2
                or {r["has_text"] for r in groups} != {0, 1}
                or any(
                    sum(r[k] for r in groups) != counts[k]
                    for k in ("n", "shown", "shown_right")
                )
                or not all(0 <= r["direct_right"] <= r["n"] for r in groups)
            ):
                raise ValueError("Inconsistent I1 release counts")
            rows.append({**key, **counts})
            strata.extend({**key, **r} for r in groups)
    if len(rows) != 3696 or len(strata) != 5280:
        raise ValueError("Incomplete I1 trial coverage")
    return rows, strata


def stratified(rows):
    cache = defaultdict(list)
    for r in rows:
        cache[r["axis"], r["method"], r["policy"], r["has_text"]].append(r)
    table = []
    for (a, m, k, has), current in sorted(cache.items()):
        n = sum(v["n"] for v in current)
        seeds = 1 if m == "weekday" else len(PROTOCOL["locked_seeds"])
        if not n or len(current) != seeds * len(PEOPLE) or n % seeds:
            raise ArithmeticError("Different text support")
        correct = sum(v["shown_right"] for v in current)
        shown = sum(v["shown"] for v in current)
        table.append(
            {
                "axis": a,
                "method": m,
                "policy": k,
                "has_text": has,
                "responses": n // seeds,
                "seeds": seeds,
                "display_rate": shown / n,
                "correct_rate": correct / n,
                "wrong_rate": (shown - correct) / n,
                "precision": correct / shown if shown else None,
                "direct_accuracy": sum(v["direct_right"] for v in current) / n,
            }
        )
    return table


def summarize(rows, slices):
    data = dict(columns(rows))
    if len(data) != len(rows):
        raise ValueError("Duplicate axis or participant")
    bs = PROTOCOL["bootstrap"]
    rng = np.random.default_rng(bs["seed"])
    people = draw_weights(rng, len(PEOPLE), bs["replicates"])
    seeds = draw_weights(rng, len(PROTOCOL["locked_seeds"]), bs["replicates"])
    draw = (people[:, None, :] * seeds[:, :, None]).reshape(len(people), -1)
    active = defaultdict(set)
    for (axis, policy, method, _, pid), r in data.items():
        if int(r["shown"]):
            active[axis, policy, method].add(pid)
    shared = defaultdict(list)
    for row in slices:
        shared[row["axis"], row["policy"], row["method"]].append(row)
    results, intervals = [], []
    for axis, method in product(WIRE, MODES):
        estimates = {}
        for rule in ALL:
            info, mean, noise = aggregate(data, axis, rule, method, draw)
            key = (axis, rule, method)
            info["people_displayed"] = len(active[key])
            info["direct_accuracy"] = None
            if rule in readout.RULES:
                parts = shared[key]
                n = sum(r["responses"] for r in parts)
                if n != info["responses"] or len(parts) != 2:
                    raise ValueError("Mismatch in text strata")
                info["direct_accuracy"] = (
                    sum(r["direct_accuracy"] * r["responses"] for r in parts) / n
                )
            results.append(info)
            estimates[rule] = (mean, noise)
        for high, low in (*((r, "") for r in ALL), *PAIRS):
            value, samples = estimates[high]
            if low:
                value = value - estimates[low][0]
                samples = samples - estimates[low][1]
            for i, metric in enumerate(METRICS):
                intervals.append(
                    {
                        "axis": axis,
                        "method": method,
                        "policy": high,
                        "reference": low,
                        "metric": metric,
                        "estimate": float(value[i]),
                        **percentile(samples[:, i]),
                    }
                )
    return results, intervals


def verify_controls(summary):
    with (study.OLD / "summary.csv").open(encoding="utf-8") as f:
        old = {(r["axis"], r["method"], r["policy"]): r for r in csv.DictReader(f)}
    n = 0
    for row in summary:
        if row["policy"] not in CONTROLS:
            continue
        ref = old[row["axis"], row["method"], row["policy"]]
        for k in METRICS:
            np.testing.assert_allclose(float(ref[k]), row[k], rtol=0, atol=1e-12)
            n += 1
    if n != 48:
        raise ValueError("Missing prior results")
    return n


def build(old, dest):
    rows, groups = collect(old, dest)
    strata = stratified(groups)
    summary, intervals = summarize(rows, strata)
    central = [
        r
        for r in intervals
        if r["method"] == "independent"
        and r["axis"] == "behavior"
        and (r["policy"], r["reference"]) == PAIRS[0]
    ]
    if (len(summary), len(strata), len(intervals), len(central)) != (56, 80, 312, 3):
        raise ValueError("Incomplete I1 contrasts")
    checks = {
        "center": central,
        "verified_prior_rates": verify_controls(summary),
        "plan": digest(dest / "plan.json"),
        "inventory": digest(dest / "inventory.json"),
        "rows": len(rows),
        "slices": len(groups),
        "intervals": len(intervals),
    }
    table = dest / "tables"
    table.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        path = Path(temp)
        for file, values in zip(
            TABLES, (rows, groups, summary, strata, intervals), strict=True
        ):
            dump_csv(path / file, values)
        checks["files"] = {k: digest(path / k) for k in TABLES}
        write_json(path / "checks.json", checks)
        for f in path.iterdir():
            if (table / f.name).exists() and digest(table / f.name) != digest(f):
                raise ArithmeticError("I1 differs from the provided tables")
        for f in path.iterdir():
            if not (table / f.name).exists():
                f.replace(table / f.name)
    return checks


def bundle(dest, output):
    files = [dest / k for k in ("plan.json", "inventory.json", "text.npz")]
    files.extend(dest / k for k in read_json(dest / "inventory.json"))
    files.extend(dest / "tables" / k for k in (*TABLES, "checks.json"))
    members = {
        "I1.md": HERE / "identity_text/README.md",
        "PLAN.md": HERE / "identity_text/PLAN.md",
    }
    release.attach(members, dest, files, "i1")
    release.write_zip(output, members)
    return {"archive": output.name, "files": len(members), "sha256": digest(output)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("anchors", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--zip", type=Path)
    args = p.parse_args()
    print(build(args.anchors, args.dest), flush=True)
    if args.zip:
        print(bundle(args.dest, args.zip))


if __name__ == "__main__":
    main()
