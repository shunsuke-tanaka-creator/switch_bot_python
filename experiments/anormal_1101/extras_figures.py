"""Draw the post-primary v1 development diagnostics from the published tables alone."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.ticker import MaxNLocator

from . import figures as f

NATIVE = {
    "base": "元の窓",
    "switch": "推論だけ継承",
    "cut": "閾値を再校正",
    "window": "窓で追加学習",
    "stream": "継承して学習",
}
LINKS = {
    "base": "元の窓",
    "recent": "1時間・末尾",
    "extended": "24時間・末尾",
    "aligned": "24時間・全位置",
}
WEEKLY = {
    "base": "追加前",
    "repeat": "追加学習のみ",
    "local": "各層の分類",
    "unmatched": "相手を入替",
    "matched": "曜日・時刻一致",
}
SHAPE = {
    "base": "追加前",
    "repeat": "追加学習のみ",
    "magnitude": "振幅のみ",
    "relative": "窓の終端が基準",
    "clock": "午前0時が基準",
}
FORECAST = {
    "base": "追加前",
    "direct": "直近の観測",
    "inclusive": "全期間で予測",
    "paired": "予測と観測を並べる",
    "error": "予測との差",
}
MESSAGES = {
    "sentence": "文の意味",
    "blank": "本文を除く",
    "identity": "文字列の識別",
    "person": "本人平均との差",
    "clock": "同時刻との差",
}
IDENTITY = {
    "original": "元の表現",
    "context_live": "時刻と状態で検索",
    "state": "状態で回帰",
    "period": "時刻・曜日を追加",
    "presence": "文の有無を追加",
    "fixed": "文の内容、固定",
    "message": "文の内容、更新",
}
RESPONSES = {
    "raw": "元の判定",
    "personal": "スコア履歴",
    "forecast": "補助出力",
    "receipt": "受信時刻",
    "answer": "回答内容",
    "residual": "推定のずれ",
    "both": "内容とずれ",
    "week": "1週遅らせる",
}
MEMORY = {
    "raw": "元の判定",
    "history": "スコア履歴",
    "scores": "スコアの差",
    "state": "各層の現在値",
    "daily": "直近8日",
    "offset": "曜日をずらす",
    "remote": "5〜12週前",
    "weekly": "直近8週",
}
DURATION = {
    "raw": "元の判定",
    "history": "本人の履歴",
    "repeat": "現在値を反復",
    "innovation": "新しい情報",
    "age": "経過時間",
    "blend": "履歴と経過時間",
}
CONFIRM = {
    "original": "元の表現",
    "original_live": "元の表現＋更新",
    "time": "時刻と曜日",
    "context": "時刻と状態",
    "context_live": "時刻と状態＋更新",
}


def group(ax, title, labels, *, highlight=None):
    f.axes_style(ax)
    ax.set_ylim(-0.51, len(labels) - 0.49)
    ax.set_yticks(range(len(labels) - 1, -1, -1), labels, fontsize=10)
    ax.tick_params(axis="x", labelsize=9.4)
    ax.set_title(title, fontsize=11.4, loc="left", color=f.INK, pad=8.5)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    if highlight is not None:
        ax.axhspan(highlight - 0.48, highlight + 0.48, color=f.FILL, zorder=-1)


def note(fig, lines):
    for i, s in enumerate(lines[::-1]):
        fig.text(0.02, 0.022 + i * 0.054, s, fontsize=9.1, color=f.SUB)


def confirmation(root, out, *, identity=False):
    name_key = "identity_text" if identity else "confirmation"
    policies = IDENTITY if identity else CONFIRM
    rows = f.load(root / name_key, "intervals")
    fig, axes = f.plt.subplots(2, 2, figsize=(8.8, 6.6 if identity else 5.5))
    fig.subplots_adjust(
        left=0.189, right=0.915, bottom=0.19, top=0.923, wspace=0.96, hspace=0.58
    )
    for pair, axis, title in zip(
        axes, ("place", "behavior"), ("拠点", "行動"), strict=True
    ):
        for ax, metric, name, method in zip(
            pair,
            ("correct_rate", "wrong_rate"),
            ("正しく表示", "誤って表示"),
            ("independent", "shared"),
            strict=True,
        ):
            group(ax, f"{title}を{name}（%）", list(policies.values()), highlight=0)
            high = 0.0
            for y, rule in enumerate(reversed(policies)):
                r = f.pick(
                    rows,
                    axis=axis,
                    method="independent",
                    policy=rule,
                    reference="",
                    metric=metric,
                )
                value = f.mark(ax, r, y, method=method, scale=100)
                high = max(high, float(r["hi"]) * 100)
                ax.text(
                    1.055,
                    y,
                    f"{value:.2f}",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    fontsize=9.7,
                    color=f.COLORS[method],
                )
            ax.set_xlim(-0.035 * high, high * 1.07)
    note(
        fig,
        [
            "独立型の開発比較。分母は非表示を含む全回答で、各シードで拠点689件、行動739件。横線は個別の95%区間。",
            "回帰の各行は「固定」以外で受信した回答を次回以降に反映する。軸の尺度は図ごとに異なる。表示は模擬した。"
            if identity
            else "更新は推定後に受信した回答を次回以降に反映する。軸の尺度は図ごとに異なる。実際の表示や通知は行っていない。",
        ],
    )
    f.emit(fig, out, name_key.replace("_", "-"))


def duration(root, out):
    base = root / "duration_filter"
    rows = f.load(base, "intervals")
    timing = json.loads((base / "post-hoc.json").read_text(encoding="utf-8"))[
        "independent_long_timing"
    ]
    fig, axes = f.plt.subplots(1, 2, figsize=(9.2, 4.3))
    fig.subplots_adjust(left=0.147, right=0.926, bottom=0.213, top=0.893, wspace=0.79)
    group(axes[0], "開発 Macro-F1", list(DURATION.values()), highlight=0)
    group(axes[1], "長期の初日検出率（%）", list(DURATION.values()), highlight=0)
    estimates = []
    for i, rule in enumerate(reversed(DURATION)):
        row = f.pick(
            rows, contrast="independent", scope="macro", rule=rule, reference=""
        )
        v = f.mark(axes[0], row, i, method="independent", marker_size=7)
        estimates.extend(float(row[k]) for k in ("lo", "hi"))
        axes[0].text(
            1.045,
            i,
            f"{v:.4f}",
            transform=axes[0].get_yaxis_transform(),
            color=f.GREEN,
            fontsize=9.8,
            va="center",
        )
        both = 100 * timing[rule]["within24"]
        fresh = 100 * timing[rule]["new_alarm_within24"]
        ax = axes[1]
        ax.plot([fresh, both], [i, i], color="#88a9ad", lw=1.7)
        ax.plot(both, i, marker="o", markersize=7, color=f.GREEN)
        ax.plot(fresh, i, marker="s", markersize=6, color=f.COLORS["single"])
        ax.text(
            1.045,
            i,
            f"{both:.1f}",
            transform=ax.get_yaxis_transform(),
            color=f.GREEN,
            fontsize=9.8,
            va="center",
        )
    axes[0].set_xlim(min(estimates) - 0.008, max(estimates) + 0.008)
    axes[1].set_xlim(0, 53)
    axes[1].set_xticks(np.arange(0, 51, 10))
    note(
        fig,
        [
            "独立型の開発比較。左の横線は個別の95%区間。右は開発期間に始まった長期の21事例を7シードで採点した。",
            "右図の丸と数値は開始後24時間以内に警報が出た割合。四角はこの間に新しい警報が始まった割合。",
        ],
    )
    f.emit(fig, out, "duration-filter")


def recurrent(root, out, key, settings, sub):
    rows = f.load(root / key, "intervals")
    fig, axes = f.plt.subplots(1, 2, figsize=(9.1, 5.4))
    fig.subplots_adjust(left=0.165, right=0.905, top=0.824, bottom=0.20, wspace=0.78)
    group(axes[0], "開発 Macro-F1", list(settings.values()), highlight=0)
    group(
        axes[1],
        "独立型と最良対照の差（ポイント）",
        list(settings.values()),
        highlight=0,
    )
    axes[1].axvline(0, lw=0.9, color=f.SUB, zorder=1)
    limits = [[], [0]]
    for i, setting in enumerate(reversed(settings)):
        for k, method in enumerate(f.METHODS):
            row = f.pick(rows, setting=setting, contrast=method, scope="macro")
            limits[0].extend(float(row[n]) for n in ("lo", "hi"))
            f.mark(axes[0], row, i + 0.27 - k * 0.18, method=method)
        delta = f.pick(
            rows, setting=setting, contrast="independent-best", scope="macro"
        )
        v = f.mark(axes[1], delta, i, scale=100, marker_size=7)
        limits[1].extend(float(delta[n]) * 100 for n in ("lo", "hi"))
        axes[1].text(
            1.06,
            i,
            f"{v:+.2f}",
            transform=axes[1].get_yaxis_transform(),
            color=f.GREEN if v >= 0 else f.TERRA,
            fontsize=10,
            va="center",
        )
    for axis, x in zip(axes, limits, strict=True):
        span = max(x) - min(x)
        axis.set_xlim(min(x) - 0.06 * span, max(x) + 0.06 * span)
    f.legend(fig, y=0.992, size=9.7)
    note(
        fig,
        [
            "2033年後半の開発期間。横線は人物とシードを対応させた個別の95%区間。各抽出で最良対照を選び直した。",
            sub,
        ],
    )
    f.emit(fig, out, key.replace("_", "-"))


def phases(root, out, key):
    responses = key == "response_updates"
    rows = f.load(root / key, "intervals")
    if responses:
        rows = f.subset(rows, panel="selected")
    treatments = RESPONSES if responses else MEMORY
    effect = "both-answer" if responses else "weekly-state"
    title = "推定のずれを加えた差" if responses else "週ごとの比較を加えた差"
    fig, axes = f.plt.subplots(1, 2, figsize=(9.2, 6.15))
    fig.subplots_adjust(left=0.153, right=0.94, top=0.842, bottom=0.173, wspace=0.60)
    highlight = 1 if responses else 0
    group(axes[0], "開発 Macro-F1", list(treatments.values()), highlight=highlight)
    group(
        axes[1],
        title + "（ポイント）",
        ["Macro-F1", "短期", "中期", "長期"],
        highlight=3,
    )
    axes[1].axvline(0, lw=0.9, color=f.SUB, zorder=1)
    for j, method in enumerate(f.METHODS):
        for i, setting in enumerate(reversed(treatments)):
            row = f.pick(rows, setting=setting, contrast=method, scope="macro")
            f.mark(axes[0], row, i + 0.30 - 0.20 * j, method=method, marker_size=5.3)
        for i, scope in enumerate(("long", "medium", "short", "macro")):
            row = f.pick(rows, setting=effect, contrast=method, scope=scope)
            f.mark(axes[1], row, i + 0.30 - 0.20 * j, method=method, scale=100)
    f.legend(fig, y=0.994, size=9.8)
    note(
        fig,
        [
            "右図は「内容とずれ」から「回答内容」を引いた値。初回の採用条件で、受信済みの回答だけを使った。"
            if responses
            else "右図は「直近8週」から「各層の現在値」を引いた値。統計方式は各窓の観測を要約した。",
            "横線は人物とシードを対応させた個別の95%区間。全て初回実験の2033年後半の成績。",
        ],
    )
    f.emit(fig, out, key.replace("_", "-"))


def gate_sharing(root, out):
    from .gate_sharing.gates import GATES, MASKS

    rows = f.subset(f.load(root / "gate_sharing", "intervals"), scope="macro")
    fig = f.plt.figure(figsize=(9.1, 6.28))
    grid = fig.add_gridspec(
        2,
        2,
        left=0.108,
        right=0.916,
        top=0.918,
        bottom=0.198,
        width_ratios=[1.1, 1.0],
        hspace=0.51,
        wspace=0.98,
    )
    all_rules = fig.add_subplot(grid[:, 0])
    labels = ["全共有", *MASKS[1:-1], "全独立"]
    group(all_rules, "階層ごとに分けた重みと開発 Macro-F1", labels)
    for start, end in ((1, 4), (11, 14)):
        all_rules.axhspan(start - 0.5, end + 0.5, color=f.FILL, zorder=-1)
    for i, mask in enumerate(reversed(MASKS)):
        row = f.pick(rows, kind="model", label=mask)
        method = {"none": "shared", "ifgo": "independent"}.get(mask, "single")
        v = f.mark(all_rules, row, i, method=method, marker_size=5.7)
        all_rules.text(
            1.044,
            i,
            f"{v:.4f}",
            transform=all_rules.get_yaxis_transform(),
            color=f.COLORS[method],
            va="center",
            fontsize=9.0,
        )
    panels = (
        (
            "allocation",
            "全独立と全共有の差の内訳（ポイント）",
            dict(zip(GATES, ("入力 i", "忘却 f", "候補 g", "出力 o"), strict=True)),
        ),
        (
            "control",
            "全独立と対照の差（ポイント）",
            {
                "ifgo-single": "単一",
                "ifgo-none": "全共有",
                "ifgo-weekday": "曜日時刻",
                "ifgo-best": "最良対照",
            },
        ),
    )
    for k, (kind, title, names) in enumerate(panels):
        ax = fig.add_subplot(grid[k, 1])
        group(ax, title, list(names.values()))
        ax.axvline(0, lw=0.9, color=f.SUB, zorder=1)
        for i, key in enumerate(reversed(names)):
            r = f.pick(rows, kind=kind, label=key)
            v = f.mark(ax, r, i, scale=100, marker_size=6.5)
            ax.text(
                1.039,
                i,
                f"{v:+.2f}",
                transform=ax.get_yaxis_transform(),
                color=f.GREEN if v >= 0 else f.TERRA,
                va="center",
                fontsize=9.1,
            )
    note(
        fig,
        [
            "左図の英字は独立にした要素。1、2、3個ずつ独立にした条件は、同じ個数の中でパラメータ数が等しい。",
            "右上は重みを分ける順番を24通り試し、各要素での増減を平均した値。横線は個別の95%区間。",
        ],
    )
    f.emit(fig, out, "gate-sharing")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("destination", type=Path)
    choices = (
        "confirmation",
        "duration_filter",
        "native",
        "hourly_links",
        "weekly_pairs",
        "response_updates",
        "state_memory",
        "clock_shape",
        "identity_text",
        "gate_sharing",
        "message_content",
        "forecast_error",
    )
    p.add_argument("--only", nargs="+", choices=choices, default=choices)
    args = p.parse_args()
    f.setup()
    for name in ("response_updates", "state_memory"):
        if name in args.only:
            phases(args.reports, args.destination, name)
    if "confirmation" in args.only:
        confirmation(args.reports, args.destination)
    if "identity_text" in args.only:
        confirmation(args.reports, args.destination, identity=True)
    if "gate_sharing" in args.only:
        gate_sharing(args.reports, args.destination)
    if "forecast_error" in args.only:
        recurrent(
            args.reports,
            args.destination,
            "forecast_error",
            FORECAST,
            "下の2段は予測器の補助学習を平常時に限った。上から3段目は逸脱時も含めて学習し、予測との差を使った。",
        )
    if "message_content" in args.only:
        recurrent(
            args.reports,
            args.destination,
            "message_content",
            MESSAGES,
            "本文を除いた条件にも、打鍵数、修正、文章の長さ、文の有無などは残した。本人の履歴は直前の56日間。",
        )
    if "clock_shape" in args.only:
        recurrent(
            args.reports,
            args.destination,
            "clock_shape",
            SHAPE,
            "下の2段は直近28日について、各日24時間の中での偏差を同じ周期で表し、時刻の基準だけを変えた。",
        )
    if "duration_filter" in args.only:
        duration(args.reports, args.destination)
    if "native" in args.only:
        recurrent(
            args.reports,
            args.destination,
            "native",
            NATIVE,
            "単一型では継承とともに系列の読込順も変わる。統計方式は状態を持たず、同じ予測を各段に再掲した。",
        )
    if "weekly_pairs" in args.only:
        recurrent(
            args.reports,
            args.destination,
            "weekly_pairs",
            WEEKLY,
            "追加学習は同じ順の観測に対し4回。下の2段は順位を学ぶ相手を変えた。統計方式は同じ予測を再掲した。",
        )
    if "hourly_links" in args.only:
        recurrent(
            args.reports,
            args.destination,
            "hourly_links",
            LINKS,
            "時間は5分系列の長さ。末尾は直近の要約だけを渡し、全位置は各時間までの要約を24回渡した。",
        )


if __name__ == "__main__":
    main()
