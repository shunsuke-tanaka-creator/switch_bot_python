"""Publication figures regenerated purely from published CSVs, never from live datasets."""

from __future__ import annotations

import argparse
import csv
import json
import math
from importlib.util import find_spec
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

METHODS = ("single", "shared", "independent", "weekday")
NAMES = dict(zip(METHODS, ("単一LSTM", "三階層・共有", "三階層・独立", "曜日時刻統計")))
COLORS = dict(zip(METHODS, ("#315C97", "#BA551B", "#007460", "#725D85")))
MARKERS = dict(zip(METHODS, ("o", "s", "D", "^")))
INK, SUB, RULE, FILL = "#172D42", "#465E71", "#D6DFE4", "#F1F5F7"
GREEN = COLORS["independent"]
TERRA = "#A04435"
HORIZONS = ("short", "medium", "long")
HEADINGS = dict(zip(("macro", *HORIZONS), ("Macro-F1", "短期 F1", "中期 F1", "長期 F1")))
CONDITIONS = (
    ("test", "observed", "本条件"),
    ("replication", "observed", "再現条件"),
    ("test", "drop_context", "端末の付加情報を50%欠測"),
    ("test", "block", "毎週6時間の連続欠測"),
)


def japanese_font():
    package = find_spec("japanize_matplotlib")
    if not package or not package.origin:
        raise RuntimeError("Install the optional plotting dependency japanize-matplotlib==1.1.3")
    return Path(package.origin).parent / "fonts" / "ipaexg.ttf"


def setup():
    font = japanese_font()
    fm.fontManager.addfont(font)
    family = fm.FontProperties(fname=font).get_name()
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": 10.5,
            "axes.labelcolor": SUB,
            "text.color": INK,
            "xtick.color": SUB,
            "ytick.color": INK,
            "axes.edgecolor": RULE,
            "axes.linewidth": 0.8,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "legend.frameon": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "lines.solid_capstyle": "round",
        }
    )


def load(directory, table):
    with (Path(directory) / (table + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def subset(rows, **filters):
    return [r for r in rows if all(r[k] == v for k, v in filters.items())]


def pick(rows, **filters):
    result = subset(rows, **filters)
    if len(result) != 1:
        raise ValueError(f"Expected one record for {filters}, found {len(result)}")
    return result[0]


def emit(figure, dest, filename):
    dest.mkdir(exist_ok=True, parents=True)
    for suffix in ("pdf", "png"):
        kwargs = {"metadata": {"CreationDate": None, "ModDate": None}} if suffix == "pdf" else {"dpi": 200}
        figure.savefig(dest / (filename + "." + suffix), **kwargs)
    plt.close(figure)


def axes_style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=RULE, linewidth=0.7, zorder=0)


def mark(ax, row, pos, *, method=None, scale=1.0, key="estimate", marker_size=6):
    value, lo, hi = [float(row[k]) * scale for k in (key, "lo", "hi")]
    color = COLORS[method] if method else (GREEN if value >= 0 else TERRA)
    marker = MARKERS.get(method, "o")
    # Percentile intervals for a maximum-selected comparison need not be symmetric
    # around the point estimate and may even exclude that point.
    ax.plot([lo, hi], [pos, pos], color=color, lw=1.35, zorder=2)
    ax.plot([lo, hi], [pos, pos], color=color, marker="|", linestyle="", markersize=6, zorder=2)
    ax.plot(
        value,
        pos,
        marker=marker,
        markersize=marker_size,
        markerfacecolor=color,
        markeredgecolor="white",
        markeredgewidth=0.65,
        linestyle="",
        zorder=3,
    )
    return value


def primary_figure(rows, dest, filename="performance", note="人物・シード対応の95%区間"):
    """The same scale and ordering are used for all four panels."""
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.5))
    fig.subplots_adjust(left=0.152, right=0.913, top=0.92, bottom=0.135, wspace=0.92, hspace=0.62)
    estimates = [r for r in rows if r["contrast"] in METHODS]
    xmin = max(0, math.floor(min(float(r["lo"]) for r in estimates) * 10 - 0.05) * 0.1)
    xmax = min(1, math.ceil(max(float(r["hi"]) for r in estimates) * 10 + 0.05) * 0.1)
    if xmax - xmin < 0.3:
        xmin = max(0, xmax - 0.3)
    for ax, key in zip(axes.flatten(), HEADINGS):
        axes_style(ax)
        ax.set_title(HEADINGS[key], loc="left", fontsize=12, pad=8, color=INK)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(-0.48, 3.5)
        ax.xaxis.set_major_locator(MultipleLocator(0.1 if xmax - xmin < 0.65 else 0.2))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.tick_params(axis="both", labelsize=9.7)
        ax.set_yticks(range(3, -1, -1), [NAMES[m] for m in METHODS])
        for i, method in enumerate(METHODS):
            row = pick(rows, scope=key, contrast=method)
            center = mark(ax, row, 3 - i, method=method)
            ax.text(
                1.055,
                3 - i,
                f"{center:.3f}",
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=10,
                color=COLORS[method],
            )
    fig.text(0.02, 0.02, "点は各方式の平均値。横線は" + note + "。", fontsize=9, color=SUB)
    emit(fig, dest, filename)


def difference_figure(rows, dest, name, caption, show_target=False):
    """rows is a list of (Japanese caption, estimate record, estimate field name)."""
    if not rows:
        return
    n = len(rows)
    fig, ax = plt.subplots(figsize=(8.4, 1.07 + 0.39 * n))
    fig.subplots_adjust(
        left=0.325, right=0.712, bottom=0.72 / (1.07 + 0.39 * n), top=1 - 0.32 / (1.07 + 0.39 * n)
    )
    axes_style(ax)
    lims = [0] + ([5] if show_target else [])
    for _, r, k in rows:
        lims.extend(100 * float(r[j]) for j in ("lo", "hi", k))
    tick = next((k for k in (0.5, 1, 2, 2.5, 5, 10, 15, 20) if (max(lims) - min(lims)) / k <= 6), 25)
    ax.set_xlim(math.floor(min(lims) / tick - 0.15) * tick, math.ceil(max(lims) / tick + 0.15) * tick)
    ax.xaxis.set_major_locator(MultipleLocator(tick))
    ax.tick_params(axis="x", labelsize=9)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_yticks(range(n - 1, -1, -1), [label for label, _, _ in rows], fontsize=10)
    ax.axvline(0, lw=1.15, color=INK)
    # Offsets in axes coordinates grow with the number of rows. Keep
    # the header inside the fixed 0.32-inch top margin on tall plots.
    header_y = 1 + min(0.045, 0.1 / (fig.get_figheight() * ax.get_position().height))
    if show_target:
        ax.axvline(5, lw=1.25, ls="--", color=COLORS["shared"])
        ax.text(
            5,
            header_y,
            "目標 +5",
            color=COLORS["shared"],
            ha="center",
            va="bottom",
            fontsize=9,
            transform=ax.get_xaxis_transform(),
        )
    ax.text(
        1.06,
        header_y,
        "差（ポイント）と95%区間",
        color=SUB,
        ha="left",
        va="bottom",
        fontsize=9,
        transform=ax.transAxes,
    )
    for i, (_, row, key) in enumerate(rows):
        y = n - 1 - i
        if i % 2 == 0:
            ax.axhspan(y - 0.47, y + 0.47, color=FILL, zorder=-2, lw=0)
        point = mark(ax, row, y, key=key, scale=100)
        numbers = [point, 100 * float(row["lo"]), 100 * float(row["hi"])]
        for j, (x, v) in enumerate(zip((1.22, 1.46, 1.67), numbers)):
            ax.text(
                x,
                y,
                f"{v:+.2f}",
                color=INK if j == 0 else SUB,
                ha="right",
                va="center",
                fontfamily="DejaVu Sans",
                fontsize=9.3,
                transform=ax.get_yaxis_transform(),
            )
        for x, v in ((1.25, "["), (1.47, ","), (1.68, "]")):
            ax.text(
                x,
                y,
                v,
                fontsize=9.5,
                color=SUB,
                ha="left",
                va="center",
                transform=ax.get_yaxis_transform(),
            )
    fig.text(0.02, 0.06 / (1.07 + 0.39 * n), caption, fontsize=9.1, color=SUB)
    emit(fig, dest, name)


def case_plot(intervals, dest):
    rows = []
    for part, condition, label in CONDITIONS:
        row = pick(
            intervals,
            part=part,
            condition=condition,
            scope="macro",
            contrast="independent-best",
            unit="person_seed",
        )
        rows.append((label, row, "estimate"))
    rows.append(
        (
            "本条件・週ブロックで再標本化",
            pick(
                intervals,
                part="test",
                condition="observed",
                scope="macro",
                contrast="independent-best",
                unit="person_seed_week",
            ),
            "estimate",
        )
    )
    difference_figure(
        rows,
        dest,
        "case-differences",
        "独立型のMacro-F1からその条件で最も高い対照の値を引いた差。正は独立型が上回る。",
        True,
    )


def legend(fig, y=0.97, size=9.3):
    handles = [
        Line2D([], [], marker=MARKERS[k], ms=6, color=COLORS[k], linestyle="", label=NAMES[k])
        for k in METHODS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=4,
        columnspacing=1.5,
        handletextpad=0.25,
        fontsize=size,
    )


def development_plot(conditions, intervals, dest, captions=None):
    """Dot plot, not a smoothed trend. Trials are alternatives, not repeated measurements."""
    captions = captions or {}
    active = sorted(set(r["variant"] for r in intervals))
    if not active:
        return
    chunks = [active[i : i + 15] for i in range(0, len(active), 15)]
    for page, variants in enumerate(chunks, 1):
        n = len(variants)
        h = 1.44 + n * 0.39
        fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, h), gridspec_kw={"width_ratios": [1.3, 1]})
        fig.subplots_adjust(left=0.255, right=0.96, bottom=0.65 / h, top=1 - 0.78 / h, wspace=0.23)
        legend(fig, 1)
        for ax in (left, right):
            axes_style(ax)
            ax.set_ylim(-0.53, n - 0.47)
            ax.tick_params(labelsize=9.4)
            for i in range(n):
                if i % 2 == 0:
                    ax.axhspan(n - i - 1.47, n - i - 0.53, color=FILL, zorder=-2, lw=0)
        labels = [f"{k}  {captions.get(k, '')}".strip() for k in variants]
        left.set_yticks(range(n - 1, -1, -1), labels)
        right.set_yticks([])
        left.set_title("開発 Macro-F1", loc="left", pad=8, fontsize=11)
        right.set_title("独立型と最良対照の差（ポイント）", loc="left", pad=8, fontsize=10.2)
        left.set_xlim(0.35, 0.80)
        left.xaxis.set_major_locator(MultipleLocator(0.1))
        left.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        left.tick_params(axis="y", labelsize=9.2)
        right.axvline(0, color=INK, lw=1.15)
        right.axvline(5, color=COLORS["shared"], ls="--", lw=1.2)
        limit = max(
            [5]
            + [
                abs(float(r[k])) * 100
                for r in intervals
                if r["scope"] == "macro" and r["contrast"] == "independent-best"
                for k in ("lo", "hi")
            ]
        )
        limit = math.ceil(limit + 0.5)
        right.set_xlim(-limit, limit)
        right.xaxis.set_major_locator(MultipleLocator(max(2, math.ceil(limit / 3))))
        for idx, k in enumerate(variants):
            y = n - 1 - idx
            for method, offset in zip(METHODS, [0.245, 0.08, -0.08, -0.245]):
                row = pick(conditions, variant=k, method=method)
                value = float(row["dev"])
                if not left.get_xlim()[0] < value < left.get_xlim()[1]:
                    left.set_xlim(0, 1)
                left.plot(
                    value,
                    y + offset,
                    marker=MARKERS[method],
                    color=COLORS[method],
                    ms=5.6,
                    markeredgecolor="white",
                    markeredgewidth=0.5,
                    ls="",
                )
            gap = pick(intervals, variant=k, scope="macro", contrast="independent-best")
            mark(right, gap, y, scale=100, marker_size=5.3)
        fig.text(
            0.02,
            0.07 / h,
            "開発3シード平均。統計方式は1回。右図の横線は95%区間、破線は目標の+5ポイント。",
            fontsize=9,
            color=SUB,
        )
        emit(fig, dest, f"development-{page}")


def heatmap(people, values, dest, title="人物別 Macro-F1", name="participants"):
    """Rows are equally weighted by person. The final column is a difference in points."""
    n = len(people)
    mat = np.asarray(values)
    if mat.shape != (n, 4) or not np.isfinite(mat).all():
        raise ValueError("Incomplete matrix")
    diff = 100 * (mat[:, 2] - mat[:, [0, 1, 3]].max(1))
    cmap = LinearSegmentedColormap.from_list("levels", ["#FBFCFD", "#CDE4E6", "#67A9A6", "#165D60"])
    lower = math.floor(mat.min() * 10) * 0.1
    upper = max(lower + 0.1, math.ceil(mat.max() * 10) * 0.1)
    fig, ax = plt.subplots(figsize=(8.4, n * 0.35 + 1.06))
    height = n * 0.35 + 1.06
    fig.subplots_adjust(left=0.234, right=0.985, bottom=0.42 / height, top=1 - 0.63 / height)
    ax.set_xlim(-0.03, 5.18)
    ax.set_ylim(-0.03, n + 0.03)
    ax.set_axis_off()
    for j, method in enumerate(METHODS):
        ax.text(j + 0.5, n + 0.22, NAMES[method], fontsize=9.7, va="bottom", ha="center")
    ax.text(4.59, n + 0.22, "差（ポイント）", fontsize=9.7, va="bottom", ha="center")
    for i, label in enumerate(people):
        y = n - i - 1
        ax.text(-0.09, y + 0.5, label, ha="right", va="center", fontsize=10.1)
        for j, v in enumerate(mat[i]):
            z = (v - lower) / (upper - lower)
            ax.add_patch(plt.Rectangle((j + 0.013, y + 0.026), 0.974, 0.948, color=cmap(z), lw=0))
            ax.text(
                j + 0.5,
                y + 0.5,
                f"{v:.3f}",
                color="white" if z > 0.765 else "#0C2538",
                fontsize=10.4,
                va="center",
                ha="center",
                fontfamily="DejaVu Sans",
            )
        ax.text(
            4.59,
            y + 0.5,
            f"{diff[i]:+.2f}",
            color=GREEN if diff[i] >= 0 else TERRA,
            fontfamily="DejaVu Sans",
            fontsize=10.5,
            va="center",
            ha="center",
        )
    fig.text(0.018, 1 - 0.245 / height, title, ha="left", va="top", fontsize=11)
    fig.text(
        0.018,
        0.055 / height,
        "濃い色ほどF1が高い。差は各行の独立型から同じ行で最も高い対照を引いた値。",
        fontsize=9,
        color=SUB,
    )
    emit(fig, dest, name)


def strata_plots(records, dest):
    main = subset(records, part="test", condition="observed")
    persons = sorted({r["level"] for r in main if r["group"] == "person"})

    def metric(group, level, method):
        return np.mean(
            [float(pick(main, group=group, level=level, method=method, horizon=h)["f1"]) for h in HORIZONS]
        )

    heatmap(persons, [[metric("person", pid, m) for m in METHODS] for pid in persons], dest)
    strata = [
        ("pattern", "regular", "定時勤務"),
        ("pattern", "hybrid", "在宅併用"),
        ("pattern", "study", "学業・実習"),
        ("pattern", "shift", "交代勤務"),
        ("calendar", "planned", "予定変更あり"),
        ("calendar", "routine", "通常の予定"),
        ("visibility", "fresh_session", "直近に入力あり"),
        ("visibility", "no_fresh_session", "入力なし"),
        ("visibility", "steps_unknown", "歩数不明"),
        ("visibility", "left_phone", "端末不携帯"),
        ("wording", "self_exact", "本人の既出文"),
        ("wording", "other_exact", "他者の既出文"),
        ("wording", "similar", "表現の類似度が高い"),
        ("wording", "less_similar", "類似度が低い"),
    ]
    heatmap(
        [s[2] for s in strata],
        [[metric(s[0], s[1], m) for m in METHODS] for s in strata],
        dest,
        title="条件別 Macro-F1",
        name="strata",
    )


def transitions_plot(records, dest, name="transitions"):
    """The first fortnight avoids the selective loss of shorter multi-week episodes."""
    days = np.arange(1, 15)
    long = subset(records, horizon="long")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.75))
    fig.subplots_adjust(left=0.085, right=0.974, bottom=0.225, top=0.765, wspace=0.23)
    legend(fig, 1.0)
    for ax, (phase, title) in zip(
        axes, (("after_start", "開始後の検出率（%）"), ("after_end", "終了後の偽陽性率（%）"))
    ):
        ax.set_title(title, loc="left", color=INK, pad=8, fontsize=11)
        ax.spines[:].set_visible(False)
        ax.set_ylim(-2, 102)
        ax.set_xlim(0.65, 14.35)
        ax.set_axisbelow(True)
        ax.set_xticks([1, 3, 5, 7, 9, 11, 14])
        ax.tick_params(pad=5, labelsize=9.4)
        ax.yaxis.set_major_locator(MultipleLocator(20))
        ax.grid(axis="y", color=RULE, linewidth=0.7)
        for method in METHODS:
            rates = []
            for d in days:
                row = pick(long, phase=phase, method=method, first_hour=str(24 * (d - 1) + 1))
                rates.append(float(row["alert_rate"] or "nan") * 100)
            ax.plot(
                days,
                rates,
                color=COLORS[method],
                marker=MARKERS[method],
                linewidth=1.45,
                ms=4,
                markeredgewidth=0.35,
                markeredgecolor="white",
            )
        ax.set_xlabel("経過日数", fontsize=9.5)
    fig.text(
        0.015,
        0.022,
        "各日の対象時間のうち長期の警報が出た割合を、人物・シードで平均。次の状態変化までを集計。",
        fontsize=9,
        color=SUB,
    )
    emit(fig, dest, name)


def examples_plot(records, dest):
    """Show all selected cases, including missed or ambiguous events."""
    participants = list(dict.fromkeys(r["person"] for r in records))
    if len(participants) != 4:
        raise ValueError("All four prespecified cases are required")
    fig, axes = plt.subplots(4, 1, figsize=(8.4, 8.8))
    fig.subplots_adjust(left=0.16, right=0.98, top=0.941, bottom=0.12, hspace=0.58)
    heading = dict(short="短期", medium="中期", long="長期", any="いずれかの逸脱")
    fields = ("target", "session", *METHODS)
    colors = (INK, "#737D84", *(COLORS[k] for k in METHODS))
    labels = ["正解", "入力あり", "単一LSTM", "三階層・共有", "三階層・独立", "曜日時刻統計"]
    for ax, p in zip(axes, participants):
        subset_rows = [r for r in records if r["person"] == p]
        first = subset_rows[0]
        unit = "日" if first["step_h"] == "24" else "時間"
        span = int(first["duration_h"]) // int(first["step_h"])
        left = int(subset_rows[0]["offset"])
        stop = int(subset_rows[-1]["offset"]) + 1
        if [int(r["offset"]) for r in subset_rows] != list(range(left, stop)):
            raise ValueError("Timeline is not consecutive")
        for i, (k, col) in enumerate(zip(fields, colors)):
            cmap = LinearSegmentedColormap.from_list("alert", [FILL, col])
            for r in subset_rows:
                ax.add_patch(
                    plt.Rectangle(
                        (int(r["offset"]), i),
                        1,
                        1,
                        facecolor=cmap(float(r[k])),
                        edgecolor="white",
                        lw=0.65,
                    )
                )
        if first["horizon"] != "any":
            for t in (0, span):
                ax.axvline(t, color=INK, lw=0.95, ls="--")
        ax.set_xlim(left, stop)
        ax.set_ylim(6, 0)
        ax.set_yticks(np.arange(6) + 0.5, labels, fontsize=9.2)
        gap = 1 if stop - left <= 10 else 3 if stop - left <= 25 else 5
        ticks = list(range(0, stop + 1, gap)) + list(range(-gap, left - 1, -gap))
        ax.set_xticks(sorted(ticks))
        ax.tick_params(axis="x", labelsize=8.5, pad=3)
        for spine in ax.spines.values():
            spine.set_visible(False)
        time = first["start"].split("T")
        date = f"{int(time[0][5:7])}月{int(time[0][8:])}日{int(time[1])}時"
        title = f"{p}　{heading[first['horizon']]}　{first['event']}"
        ax.text(0, 1.07, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=10.6)
        ax.text(
            1,
            1.07,
            f"{date}からの{unit}数",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9.2,
            color=SUB,
        )
    fig.text(
        0.025,
        0.046,
        "色が濃いほど、正解が陽性、入力あり、各方式が警報を出した割合が高い。破線は対象区間の両端。",
        fontsize=9,
        color=SUB,
    )
    fig.text(
        0.025,
        0.021,
        "長期は1日ごと、それ以外は1時間ごと。ニューラル方式は7シード平均。例の選定にモデルの判定は使わない。",
        fontsize=9,
        color=SUB,
    )
    emit(fig, dest, "examples")


def recovery_plot(people, timings, dest):
    """Report baseline burden and non-recoveries alongside the restricted time to recovery."""
    table_keys = ("base_fpr", "week_one_fpr", "week_four_fpr")
    summaries = []
    support = None
    for method in METHODS:
        records = subset(people, method=method)
        if len(records) != 12 or len({row["person"] for row in records}) != 12:
            raise ValueError("Expected 12 distinct people for the annual adaptation figure")
        valid = [row for row in records if float(row["assessable"]) == 1]
        if not valid:
            raise ValueError("No assessable people")
        cells = []
        for key in table_keys:
            vals = [float(r[key]) for r in valid if r[key] != ""]
            cells.append((np.mean(vals) if vals else None, len(vals)))
        count = [x[1] for x in cells]
        if support is not None and count != support:
            raise ValueError("Recovery week support differs by method")
        support = count
        summaries.append(cells)
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.1), gridspec_kw={"width_ratios": [1.25, 1.05, 1.0]})
    fig.subplots_adjust(left=0.152, right=0.971, top=0.75, bottom=0.265, wspace=0.26)
    for ax in axes:
        axes_style(ax)
        ax.set_ylim(3.55, -0.56)
        ax.set_yticks([])
    table = axes[0]
    table.set_xlim(-0.5, 2.5)
    table.set_xticks([])
    table.set_yticks(range(len(METHODS)), [NAMES[m] for m in METHODS], fontsize=9.1)
    for i, label in enumerate(("変化前", "第1週", "第4週")):
        table.text(i, -0.75, label, fontsize=9.0, va="bottom", ha="center", color=SUB)
    table.set_title("逸脱がない時間の偽陽性率", loc="left", fontsize=10.2, pad=24)
    for i, cells in enumerate(summaries):
        if i % 2 == 0:
            table.axhspan(i - 0.49, i + 0.49, facecolor=FILL)
        for j, (value, n) in enumerate(cells):
            table.text(
                j,
                i,
                f"{value * 100:.1f}%" if n else "—",
                fontsize=9.5,
                ha="center",
                va="center",
                color=COLORS[METHODS[i]],
            )
    for ax, (metric, label, factor, ticks, limits) in zip(
        axes[1:],
        [
            ("capped_d", "回復までの日数", 1, [7, 14, 21, 28], (6.35, 28.65)),
            ("censored", "未回復の割合（%）", 100, [0, 25, 50, 75, 100], (-3, 103)),
        ],
    ):
        ax.set_title(label, loc="left", fontsize=10.2, pad=24)
        ax.set_xlim(*limits)
        ax.set_xticks(ticks, fontsize=8.8, labels=[str(t) for t in ticks])
        for pos, method in enumerate(METHODS):
            row = pick(timings, scope="change", metric=metric, contrast=method)
            if int(row["people"]) != support[0]:
                raise ValueError("Recovery support inconsistent with timing intervals")
            mark(ax, row, pos, method=method, scale=factor, marker_size=6.8)
    fig.text(
        0.018,
        0.105,
        f"左表は全尺度が陰性の時間を対象とし、変化前・第1週・第4週の順に{support[0]}人、{support[1]}人、{support[2]}人の平均。",
        fontsize=9,
        color=SUB,
    )
    fig.text(
        0.018,
        0.034,
        "回復は変化前の偽陽性率＋2ポイント以内に戻った最初の7日移動窓で判定。未回復は28日で打ち切り。線は95%区間。",
        fontsize=8.9,
        color=SUB,
    )
    emit(fig, dest, "recovery")


def render(source, dest, plan, development_only=False):
    setup()
    dev = source / "development"
    runs = load(dev, "conditions")
    intervals = load(dev, "development_intervals")
    development_plot(runs, intervals, dest, plan.get("captions", {}))
    if development_only:
        return
    evaluation = source / "evaluation"
    final = load(evaluation, "intervals")
    primary_figure(subset(final, part="test", condition="observed", unit="person_seed"), dest)
    case_plot(final, dest)
    transitions_plot(subset(load(evaluation, "transitions_mean"), part="test", condition="observed"), dest)
    strata_plots(load(evaluation, "strata_mean"), dest)
    recovery_plot(
        subset(load(evaluation, "adaptation_mean"), part="test", condition="observed"),
        subset(load(evaluation, "timing_intervals"), part="test", condition="observed"),
        dest,
    )
    if (evaluation / "examples.csv").is_file():
        examples_plot(load(evaluation, "examples"), dest)
    by_name = {r["name"]: r for r in load(evaluation, "contrasts")}
    for group in plan.get("contrast_charts", []):
        rows = [(label, by_name[key], "difference") for key, label in group["rows"]]
        difference_figure(rows, dest, group["figure"], group["caption"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--development-only", action="store_true")
    a = p.parse_args()
    plan = json.loads(a.plan.read_text()) if a.plan else {}
    render(a.reports, a.destination, plan, a.development_only)
