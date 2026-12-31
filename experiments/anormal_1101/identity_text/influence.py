"""Descriptive per-person contribution to I1 message minus presence, after scoring."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from ..quality import dump_csv


def _count(row):
    n, shown, right = map(int, (row["n"], row["shown"], row["shown_right"]))
    if not (0 <= right <= shown <= n and n > 0):
        raise ValueError("Invalid display counts")
    return n, right, shown - right


def compare(rows):
    """Keep participants intact across seeds, including those with no displays."""
    pairs = defaultdict(dict)
    for r in rows:
        k = (r["axis"], r["method"], r["person"], r["seed"])
        name = r["policy"]
        if name not in ("presence", "message"):
            continue
        if name in pairs[k]:
            raise ValueError("Duplicate I1 counts")
        pairs[k][name] = _count(r)
    groups = defaultdict(dict)
    for (axis, method, person, seed), pair in pairs.items():
        if set(pair) != {"presence", "message"}:
            raise ValueError("Missing condition")
        n, a, b = pair["presence"]
        m, c, d = pair["message"]
        if n != m:
            raise ValueError("Need the same responses")
        groups[axis, method].setdefault(person, {})[seed] = (n, a, b, c, d)
    if not groups:
        raise ValueError("Empty input")
    result = []
    for (axis, method), people in sorted(groups.items()):
        seeds = set(next(iter(people.values())))
        stats = {}
        if len(people) < 2:
            raise ValueError("Need at least two people")
        for pid, runs in people.items():
            if set(runs) != seeds or len({r[0] for r in runs.values()}) != 1:
                raise ValueError("Inconsistent seeds or denominators")
            stats[pid] = tuple(map(sum, zip(*runs.values(), strict=True)))
        total, a0, b0, c0, d0 = map(sum, zip(*stats.values(), strict=True))
        for pid, (n, a, b, c, d) in sorted(stats.items()):
            result.append(
                {
                    "axis": axis,
                    "method": method,
                    "person": pid,
                    "seeds": len(seeds),
                    "responses_per_seed": n // len(seeds),
                    "presence_right": a,
                    "presence_wrong": b,
                    "message_right": c,
                    "message_wrong": d,
                    "gain_right": (c - a) / n,
                    "gain_wrong": (d - b) / n,
                    "without_person_right": (c0 - a0 - (c - a)) / (total - n),
                    "without_person_wrong": (d0 - b0 - (d - b)) / (total - n),
                }
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.counts.open(encoding="utf-8") as f:
        out = compare(csv.DictReader(f))
    dump_csv(args.output, out)


if __name__ == "__main__":
    main()
