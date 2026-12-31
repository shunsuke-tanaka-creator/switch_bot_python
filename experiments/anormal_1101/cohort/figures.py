"""Publication graphics for N1 and U1, produced from tabulated outputs with no fitting code."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import figures as chart
from . import PLAN

CASES = (
    ("test", "observed", "第1経路・通常観測（主判定）"),
    ("replication", "observed", "第2経路・通常観測"),
    ("test", "drop_context", "第1経路・端末情報を半減"),
    ("test", "block", "第1経路・毎週6時間連続欠測"),
)
PRIMARY = {"part": "test", "condition": "observed"}
VIEWS = {"pooled": "集約", "clock": "時刻を追加"}


@dataclass(frozen=True)
class Labels:
    code: str
    plan: dict
    factor: str
    titles: tuple
    effects: tuple

    def __post_init__(self):
        if (
            len(self.titles) != 3
            or len(self.effects) != 3
            or len(self.plan["neural"]) != 3
        ):
            raise ValueError("Expected three reader or training conditions")

    def targets(self):
        return zip(self.plan["neural"], self.titles, strict=True)

    def pairs(self):
        a, b, c = self.plan["neural"]
        return zip(self.effects, (f"{b}-{a}", f"{c}-{b}", f"{c}-{a}"), strict=True)


N1 = Labels(
    "n1",
    PLAN,
    "学習目標",
    ("元の損失", "現在", "現在と変化"),
    ("現在を追加", "変化を追加", "両方を追加"),
)


def decisions(rows, scheme=N1):
    """Return one primary result per method and measure, without ranking on final data."""
    selected = chart.subset(rows, selected="1", **PRIMARY)
    for method in chart.METHODS:
        group = chart.subset(selected, method=method)
        keys = {(r["view"], r["objective"]) for r in group}
        n = 1 if method == "weekday" else len(scheme.plan["seeds"])
        if len(keys) != 1 or not all(int(r["seeds"]) == n for r in group):
            raise ValueError("Missing or conflicting selection")
        for metric in chart.HEADINGS:
            yield dict(chart.pick(group, metric=metric), scope=metric, contrast=method)


def comparisons(rows, output, scheme=N1):
    def gap(key, part="test", condition="observed"):
        return chart.pick(
            rows,
            part=part,
            condition=condition,
            comparison=key,
            metric="macro",
            contrast="independent-best",
        )

    chart.difference_figure(
        [
            (label, gap("chosen", part, condition), "estimate")
            for part, condition, label in CASES
        ],
        output,
        scheme.code + "-gap",
        "各条件で独立型から最良対照を引いたMacro-F1の差。開発時に選んだ設定を固定した。",
        show_target=True,
    )
    chart.difference_figure(
        [
            (vl + "・" + label, gap(view + "-" + objective), "estimate")
            for view, vl in VIEWS.items()
            for objective, label in scheme.targets()
        ],
        output,
        scheme.code + "-same",
        f"第1経路の通常観測。入力と{scheme.factor}をそろえた6比較。各点の区間は多重性を補正していない。",
        show_target=True,
    )


def treatment(rows, output, scheme=N1):
    macro = chart.subset(rows, metric="macro")
    counts = {int(r["joint_n"]) for r in macro}
    if counts != {len(macro)}:
        raise ValueError("Incomplete family of effects")
    for method, suffix in (
        ("independent", "effects"),
        ("independent-shared", "interaction"),
    ):

        def effect(factor, fixed, contrast, key=method):
            item = chart.pick(
                macro,
                method=key,
                part="test",
                factor=factor,
                fixed=fixed,
                contrast=contrast,
            )
            return {**item, "lo": item["joint_lo"], "hi": item["joint_hi"]}

        data = [
            (
                f"時刻を追加　／{title}",
                effect("input", target, "clock-pooled"),
                "estimate",
            )
            for target, title in scheme.targets()
        ]
        for name, key in scheme.pairs():
            for view, label in VIEWS.items():
                data.append(
                    (f"{name}　／{label}", effect("objective", view, key), "estimate")
                )
        label = (
            "独立型のMacro-F1の変化。"
            if method == "independent"
            else "独立型の変化から共有型の変化を引いた値。"
        )
        chart.difference_figure(
            data,
            output,
            scheme.code + "-" + suffix,
            f"第1経路。{label}横線は2経路の全{len(macro)}効果をまとめた同時95%区間。",
        )


def profiles(rows, output, scheme=N1):
    chosen = chart.subset(rows, selected="1", **PRIMARY)
    names = {
        "regular": "出勤中心",
        "hybrid": "在宅併用",
        "study": "学生",
        "shift": "交替勤務",
    }
    values, labels = [], []
    for person in scheme.plan["participants"]:
        all_rows = chart.subset(chosen, person=person)
        (pattern,) = {r["pattern"] for r in all_rows}
        labels.append(f"{names[pattern]}  {person}")
        scores = []
        for m in chart.METHODS:
            seeds = [0] if m == "weekday" else scheme.plan["seeds"]
            data = [
                float(chart.pick(all_rows, method=m, seed=str(s))["macro"])
                for s in seeds
            ]
            scores.append(np.mean(data))
        values.append(scores)
    chart.heatmap(
        labels,
        values,
        output,
        title="第1経路の通常観測　人物別 Macro-F1",
        name=scheme.code + "-people",
    )


def timing(rows, output, scheme=N1):
    """Separate false alerts and delay, and distinguish alert hours from new episodes."""
    columns = (
        ("any_fpr", "平常時の誤警報率（%）", 100),
        ("capped_h", "長期の検出遅延（時間）", 1),
        ("within24", "初日に警報あり（%）", 100),
        ("new_within24", "初日に新規警報あり（%）", 100),
    )
    fig, axes = chart.plt.subplots(2, 2, figsize=(8.5, 5.65))
    fig.subplots_adjust(
        left=0.161, right=0.92, top=0.91, bottom=0.15, wspace=0.96, hspace=0.7
    )
    for ax, (metric, title, scale) in zip(axes.flat, columns, strict=True):
        items = chart.subset(rows, **PRIMARY, metric=metric, selected="1")
        if len(items) != 4:
            raise ValueError("All four selected estimates are required")
        chart.axes_style(ax)
        ax.set_title(title, fontsize=11.4, pad=10, loc="left")
        ax.set_ylim(-0.52, 3.52)
        upper = max(float(r["hi"]) for r in items) * scale
        ax.set_xlim(0, max(5, np.ceil(upper / 5) * 5))
        ax.set_yticks([3, 2, 1, 0], [chart.NAMES[m] for m in chart.METHODS])
        ax.tick_params(axis="both", labelsize=9.5)
        for i, m in enumerate(chart.METHODS):
            center = chart.mark(
                ax, chart.pick(items, method=m), 3 - i, method=m, scale=scale
            )
            ax.text(
                1.05,
                3 - i,
                f"{center:.1f}",
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=9.8,
                color=chart.COLORS[m],
            )
    fig.text(
        0.02,
        0.03,
        "第1経路。遅延は未検出を終了時点で打ち切る。新規警報では開始前から続く発報を除いた。横線は95%区間。",
        fontsize=8.9,
        color=chart.SUB,
    )
    chart.emit(fig, output, scheme.code + "-timing")


def make(source, output, scheme=N1):
    chart.setup()
    rows = chart.load(source, "intervals")
    if {p["person"] for p in chart.load(source, "people")} != set(
        scheme.plan["participants"]
    ):
        raise ValueError("Plot source belongs to a different cohort")
    chart.primary_figure(
        list(decisions(rows, scheme)), output, scheme.code + "-primary"
    )
    comparisons(chart.load(source, "comparisons"), output, scheme)
    treatment(chart.load(source, "effects"), output, scheme)
    profiles(chart.load(source, "people"), output, scheme)
    timing(rows, output, scheme)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    make(args.tables, args.output)
