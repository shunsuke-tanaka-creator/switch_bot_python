"""Display only the registered comparisons already reported for each experiment.

This is a transcription of the individual reports, including K1. It does not
reselect settings or estimate a new interval across cohorts.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

NAMES = {
    "1101-v1": "初回",
    "1101-k1": "報告頻度が変動",
    "1201-n1": "日内の時刻と損失",
}
METHODS = ("single", "shared", "independent", "weekday")
CONTROLS = {"single": "単一", "shared": "共有", "weekday": "統計"}
PARTS = {"test": "第1経路", "replication": "第2経路"}


def read(path, **filters):
    with path.open(encoding="utf-8", newline="") as src:
        return [
            r for r in csv.DictReader(src) if all(r[k] == v for k, v in filters.items())
        ]


def comparison(reports, version, part):
    if version == "1101-v1":
        rows = read(
            reports / "evaluation/intervals.csv",
            part=part,
            condition="observed",
            scope="macro",
            unit="person_seed",
        )
        scores = {key: one(rows, "contrast", key) for key in METHODS}
        gap = one(rows, "contrast", "independent-best")
    elif version == "1101-k1":
        rows = read(
            reports / "cadence/intervals.csv",
            part=part,
            arm="timely",
            regime="changing",
            rule="multi",
            metric="macro",
        )
        scores = {key: one(rows, "method", key) for key in METHODS}
        gap = one(rows, "method", "independent-best")
    else:
        folder = {"1201-n1": "cohort"}[version]
        source = reports / folder / "evaluation"
        where = {"part": part, "condition": "observed", "metric": "macro"}
        rows = read(source / "intervals.csv", selected="1", **where)
        scores = {key: one(rows, "method", key) for key in METHODS}
        (gap,) = read(
            source / "comparisons.csv",
            contrast="independent-best",
            comparison="chosen",
            **where,
        )

    for key, row in scores.items():
        if "seeds" in row and int(row["seeds"]) != (1 if key == "weekday" else 7):
            raise ValueError("Unexpected number of fits")
        if not 0 <= float(row["estimate"]) <= 1:
            raise ValueError("Invalid Macro-F1")
    scores = {k: float(r["estimate"]) for k, r in scores.items()}
    best = max(CONTROLS, key=scores.get)
    if (
        not math.isclose(
            scores["independent"] - scores[best], float(gap["estimate"]), abs_tol=1e-12
        )
        or not -1 <= float(gap["lo"]) <= float(gap["hi"]) <= 1
    ):
        raise ValueError("Inconsistent published values")
    return scores, CONTROLS[best], gap


def one(rows, field, value):
    (result,) = [r for r in rows if r[field] == value]
    return result


def line(version, scores, best, gap):
    d, lo, hi = [
        f"{100 * float(gap[k]):+.2f}".replace("-", "−")
        for k in ("estimate", "lo", "hi")
    ]
    values = "|".join(f"{scores[k]:.4f}" for k in METHODS)
    return f"|{version}|{values}|{best}|{d}|［{lo}，{hi}］|"


def main(reports, output):
    rows = []
    for part, name in PARTS.items():
        print(f"## {name}\n")
        print("|実験|単一|共有|独立|統計|最良対照|差（ポイント）|差の95%区間|")
        print("|---|---:|---:|---:|---:|---|---:|---:|")
        for version, label in NAMES.items():
            scores, best, gap = comparison(reports, version, part)
            print(line(version, scores, best, gap))
            rows.append((f"{name}　{version}　{label}", gap, "estimate"))
        print()

    if output is not None:
        from . import figures

        figures.setup()
        figures.difference_figure(
            rows,
            output,
            "three-studies",
            "独立型と最良対照のMacro-F1の差。第1経路で判定し、同じ人の第2経路を別に集計した。",
            show_target=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", type=Path)
    options = parser.parse_args()
    main(Path(__file__).resolve().parent / "reports", options.figures)
