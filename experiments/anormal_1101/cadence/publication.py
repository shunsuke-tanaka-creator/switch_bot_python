"""Build summary tables and print figures from the independent K1 review archive."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from . import recheck as rc

CASE = ("arm", "part", "regime")
DIMS = (*CASE, "method")
COUNTS = (
    "opportunities",
    "displayed",
    "answered",
    "visible_answers",
    "bins",
    "original",
    "transmitted",
    "retained",
)
SIDE = ("place_n", "behavior_n", "place", "behavior", "mae", "mae_now", "mae_daily")


def save(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        out = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def average(values):
    present = [float(x) for x in values if x != ""]
    return float(np.mean(present)) if present else None


def ancillary(root, dest):
    coverage = rc.table(root, "coverage.csv", (*CASE, "pid"))
    aux = rc.table(root, "auxiliary.csv", (*DIMS, "seed"))
    recovery = rc.table(root, "adaptation.csv", (*rc.FIELDS, "seed", "person"))
    inputs, outputs = [], []
    for case in product(rc.ARMS, rc.PATHS, rc.REGIMES):
        header = dict(zip(CASE, case, strict=True))
        rows = [coverage.pop((*case, pid)) for pid in rc.PEOPLE]
        inputs.append({**header, **{k: sum(int(r[k]) for r in rows) for k in COUNTS}})
        for method in rc.METHODS:
            seeds = rc.seed_list(method)
            scores = [aux.pop((*case, method, str(seed))) for seed in seeds]
            if len({(r["place_n"], r["behavior_n"]) for r in scores}) != 1:
                raise ValueError("Different denominators")
            side = {k: average(r[k] for r in scores) for k in SIDE}
            for rule in rc.RULES:
                sample = [
                    recovery.pop((*case, rule, method, str(s), pid))
                    for s, pid in product(seeds, rc.PEOPLE)
                ]
                support = sum(int(r["assessable"]) for r in sample)
                observed = sum(bool(r["recovery_d"]) for r in sample)
                if sum(r["capped_d"] != "" for r in sample) != support:
                    raise ValueError("Different recovery support")
                outputs.append(
                    {
                        **header,
                        "method": method,
                        "rule": rule,
                        "seeds": len(seeds),
                        **side,
                        "assessable_people": support / len(seeds),
                        "recovered_fraction": observed / support if support else None,
                        **{
                            k: average(r[k] for r in sample)
                            for k in (
                                "capped_d",
                                "recovery_d",
                                "base_fpr",
                                "week_one_fpr",
                                "week_four_fpr",
                            )
                        },
                    }
                )
    if any((coverage, aux, recovery)):
        raise ValueError("Unexpected rows")
    save(dest / "coverage_totals.csv", inputs)
    save(dest / "additional_outputs.csv", outputs)


def development(root, dest):
    """Recompute every descriptive development mean, without using any final data."""
    lock = rc.read(root / "selection.json")
    records = []
    for arm in rc.ARMS:
        relative = f"models/{arm}/readouts-dev.csv"
        path = root / relative
        rc.require(rc.digest(path) == lock["frozen_files"][relative], relative)
        groups = defaultdict(dict)
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                key = row["rule"], row["method"]
                seed = int(row["seed"])
                rc.require(seed not in groups[key] and row["arm"] == arm, key)
                groups[key][seed] = row
        for rule, method in product(rc.RULES, rc.METHODS):
            rows = groups.pop((rule, method))
            rc.require(set(rows) == set(rc.seed_list(method)), method)
            values = rows.values()
            records.append(
                {
                    "arm": arm,
                    "rule": rule,
                    "method": method,
                    "seeds": len(rows),
                    **{k: average(r[k] for r in values) for k in rc.METRICS[:5]},
                    "macro_sd": float(
                        np.std([float(r["macro"]) for r in values], ddof=1)
                    )
                    if len(rows) > 1
                    else None,
                }
            )
        if groups:
            raise ValueError("Unexpected development condition")
    save(dest / "development_means.csv", records)


def illustrate(intervals, effects, dest):
    from matplotlib.ticker import MaxNLocator

    from .. import figures as f

    f.setup()
    primary = [
        {**intervals[(*rc.ANCHOR, m, metric)], "contrast": m, "scope": metric}
        for m in rc.METHODS
        for metric in f.HEADINGS
    ]
    f.primary_figure(
        primary,
        dest,
        filename="k1-primary",
        note="個別の95%区間。追試の本経路・事前指定条件",
    )
    fig, axes = f.plt.subplots(2, 2, figsize=(9.6, 6.6))
    fig.subplots_adjust(
        left=0.153, right=0.972, bottom=0.165, top=0.881, hspace=0.58, wspace=0.55
    )
    arms = ("dense", "varied", "timely")
    labels = ("元の頻度", "変動学習", "入力と照合")
    regimes = ("all", "active", "changing", "loss")
    titles = ("元の頻度で送信", "入力時のみ送信", "28日ごとに変動", "入力中も半減")
    values = []
    for i, axis in enumerate(axes.flat):
        f.axes_style(axis)
        axis.set_yticks([0, 1, 2], labels[::-1], fontsize=9.3)
        axis.set_ylim(-0.52, 2.52)
        axis.set_title(titles[i], loc="left", pad=8, fontsize=11.7)
        for j, arm in enumerate(arms):
            if arm == "timely":
                axis.axhspan(-0.46, 0.46, color=f.FILL, zorder=-2)
            for k, m in enumerate(rc.METHODS):
                row = intervals[arm, "test", regimes[i], "multi", m, "macro"]
                values.extend(float(row[n]) for n in ("estimate", "lo", "hi"))
                f.mark(
                    axis, row, 2 - j + (0.235 - 0.156 * k), method=m, marker_size=5.6
                )
    for axis in axes.flat:
        axis.set_xlim(max(0, min(values) - 0.025), min(1, max(values) + 0.025))
        axis.xaxis.set_major_locator(MaxNLocator(6))
        axis.tick_params(axis="x", labelsize=8.8)
    f.legend(fig, y=0.99, size=10)
    fig.text(
        0.02,
        0.064,
        "本経路で日数と履歴を併用した判定の Macro-F1。各段は学習条件、各図は評価時の送信条件を示す。",
        fontsize=9.6,
        color=f.SUB,
    )
    fig.text(
        0.02,
        0.022,
        "横線は個別の95%区間。入力と照合した場合、入力中の報告が残る3条件では入力配列が一致した。",
        fontsize=9.6,
        color=f.SUB,
    )
    f.emit(fig, dest, "k1-frequency")

    metrics = ("macro", "long", "within24", "any_fpr")
    titles = ("Macro-F1", "長期 F1", "長期の初日検出率", "平常時の誤警報率")
    comparisons = rc.PAIRS["rule"]
    labels = ("併用 − 元の閾値", "併用 − 履歴", "日数 − 現在値", "履歴 − 現在値")
    fig, axes = f.plt.subplots(2, 2, figsize=(9.6, 7.2))
    fig.subplots_adjust(
        left=0.173, right=0.967, bottom=0.16, top=0.887, hspace=0.52, wspace=0.79
    )
    for axis, metric, title in zip(axes.flat, metrics, titles, strict=True):
        f.axes_style(axis)
        axis.set_title(title + " の差", loc="left", pad=7, fontsize=11.5)
        axis.set_yticks([3, 2, 1, 0], labels, fontsize=9.2)
        axis.set_ylim(-0.53, 3.53)
        axis.axvline(0, color=f.SUB, ls="--", lw=1)
        axis.axhspan(2.55, 3.45, color=f.FILL, zorder=-2)
        for j, (high, low) in enumerate(comparisons):
            for k, m in enumerate(rc.METHODS):
                row = effects[
                    "timely", "test", "changing", high, m, "rule", low, metric
                ]
                f.mark(
                    axis,
                    row,
                    3 - j + (0.235 - 0.156 * k),
                    method=m,
                    scale=100,
                    marker_size=5.5,
                )
        axis.tick_params(axis="x", labelsize=8.7)
        axis.xaxis.set_major_locator(MaxNLocator(5))
    f.legend(fig, y=0.992, size=10)
    fig.text(
        0.02,
        0.071,
        "入力と照合し、送信頻度が変動した本経路。現在値は28日、日数は2・7・28日、併用は日数と履歴を使った。",
        fontsize=9.3,
        color=f.SUB,
    )
    fig.text(
        0.02,
        0.030,
        "左から右を引いた差（ポイント）と個別の95%区間。誤警報率はマイナスの方向が改善を示す。",
        fontsize=9.3,
        color=f.SUB,
    )
    f.emit(fig, dest, "k1-readout")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("tables", type=Path)
    p.add_argument("--development-only", action="store_true")
    p.add_argument("--figures", type=Path)
    args = p.parse_args()
    src, dest = args.source.resolve(), args.tables.resolve()
    if dest.is_relative_to(src):
        p.error("Keep derived publication tables outside the study")
    if args.development_only:
        if args.figures:
            p.error("No final illustrations in development mode")
        development(src, dest)
        return
    audit = rc.check(src)
    ancillary(src, dest)
    if args.figures:
        if args.figures.resolve().is_relative_to(src):
            p.error("Save illustrations outside the study")
        intervals = rc.table(src, "intervals.csv", (*rc.FIELDS, "metric"))
        effects = rc.table(
            src, "effects.csv", (*rc.FIELDS, "axis", "reference", "metric")
        )
        illustrate(intervals, effects, args.figures)
    print(audit["status"], audit["verified_rows"])


if __name__ == "__main__":
    main()
