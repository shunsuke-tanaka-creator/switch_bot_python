"""Exploratory comparison across development designs, using only the aggregate CSV.

Compare against the strongest control separately for each outcome. Signs
always mean independent minus control. The unit of summary is a condition,
not a new person or a new random seed. No estimates enter model selection.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "reports" / "development" / "conditions.csv"
CONTROLS = ("single", "shared", "weekday")
OUTCOMES = ("dev", "short", "medium", "long", "any_fpr", "place", "behavior", "mae")
LOWER = ("any_fpr", "mae")


def assemble(rows, count):
    """Take a complete prefix of the design history. Ignore later ablations."""
    if not 1 <= count <= 50:
        raise ValueError("Specify a prefix of r00 to r49")
    expected = {f"r{i:02d}": {} for i in range(count)}
    seeds = json.loads((HERE / "protocol.json").read_text())["development_seeds"]
    for row in rows:
        name, method = row["variant"], row["method"]
        if name not in expected:
            continue
        cell = expected[name]
        wanted = [0] if method == "weekday" else seeds
        if (
            method in cell
            or method not in (*CONTROLS, "independent")
            or row["complete"] != "True"
            or int(row["n"]) != len(wanted)
            or [int(v) for v in row["seeds"].split()] != wanted
        ):
            raise ValueError(f"Unexpected method or development seeds: {name}/{method}")
        values = {k: float(row[k]) for k in OUTCOMES}
        if not all(0 <= v <= (4 if k == "mae" else 1) for k, v in values.items()):
            raise ValueError(f"Invalid metric: {name}/{method}")
        mean_f1 = fmean(values[k] for k in OUTCOMES[1:4])
        if not math.isclose(values["dev"], mean_f1, rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"Macro-F1 mismatch: {name}/{method}")
        cell[method] = values
    for name, cell in expected.items():
        if set(cell) != {"independent", *CONTROLS}:
            raise ValueError(f"Missing development row: {name}")
    return expected


def profile(cells):
    """Summarize all rows plus mutually exclusive groups defined by the recipe."""
    groups = {"all": list(cells)}
    for name in cells:
        recipe = json.loads((HERE / "recipes" / f"{name}.json").read_text())
        if recipe["name"] != name or recipe.get("methods"):
            raise ValueError(f"Check the grouping for {name}")
        tapered = recipe["arch"].get("tapered", False)
        pooled = recipe["windows"].get("pooled", False)
        key = ("tapered" if tapered else "uniform") + ("_pooled" if pooled else "_direct")
        groups.setdefault(key, []).append(name)
    for group, names in groups.items():
        for metric in OUTCOMES:
            best = min if metric in LOWER else max
            scale = 1 if metric == "mae" else 100
            diffs = []
            for name in names:
                data = cells[name]
                control = best(data[m][metric] for m in CONTROLS)
                diffs.append((data["independent"][metric] - control) * scale)
            sign = -1 if metric in LOWER else 1
            yield dict(
                group=group,
                metric=metric,
                unit="scale" if metric == "mae" else "pp",
                mean=fmean(diffs),
                better=sum(sign * value > 0 for value in diffs),
                tied=diffs.count(0),
                total=len(diffs),
                minimum=min(diffs),
                maximum=max(diffs),
            )


def transitions(cells):
    """Within-method changes for the three consecutive design interventions."""
    for before, after in (("r08", "r09"), ("r09", "r10"), ("r10", "r17")):
        if after not in cells:
            continue
        for method in ("single", "shared", "independent"):
            a, b = cells[before][method], cells[after][method]
            yield dict(
                before=before,
                after=after,
                method=method,
                **{k: 100 * (b[k] - a[k]) for k in OUTCOMES[:5]},
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=ARCHIVE)
    parser.add_argument("--count", type=int, default=25)
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8", newline="") as handle:
        cells = assemble(csv.DictReader(handle), args.count)
    for row in profile(cells):
        print(
            "{group:16} {metric:9} {mean:+.5f} {unit:5} "
            "{better}/{total} ties={tied} range=[{minimum:+.5f},{maximum:+.5f}]".format(**row)
        )
    for row in transitions(cells):
        print(
            "{before} → {after} {method:11} macro={dev:+.3f} short={short:+.3f} "
            "medium={medium:+.3f} long={long:+.3f} any_fpr={any_fpr:+.3f} pp".format(**row)
        )


if __name__ == "__main__":
    main()
