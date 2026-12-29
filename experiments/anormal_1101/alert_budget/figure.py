"""Plot the sealed P1 calibration ceilings against subsequent outcomes."""

import argparse
from pathlib import Path
from statistics import mean

from .. import figures as f
from ..extras_figures import group, note

NAMES = {
    "raw": "制約なし",
    "pooled": "平均を制限",
    "each": "全員を制限",
    "personal": "個人別",
    "shrink": "個人別・併用",
}


def render(folder, output):
    data = f.load(folder, "seeds")
    ci = f.load(folder, "intervals")
    f.setup()
    fig, axes = f.plt.subplots(2, 2, figsize=(9.25, 6.2))
    fig.subplots_adjust(
        left=0.164, right=0.952, top=0.860, bottom=0.187, wspace=0.64, hspace=0.61
    )
    for ax, (key, title) in zip(
        axes.flat,
        [
            ("macro", "開発 Macro-F1 と95%区間"),
            ("fpr", "平常時の偽陽性率（%）"),
            ("within24", "長期の初日検出率（%）"),
            ("capped_h", "未検出を含む遅延（時間）"),
        ],
        strict=True,
    ):
        group(ax, title, list(NAMES.values()), highlight=0)
        for i, rule in enumerate(reversed(NAMES)):
            cap = "" if rule == "raw" else "10"
            for j, method in enumerate(f.METHODS):
                y = i + 0.27 - j * 0.18
                query = {"rule": rule, "method": method, "cap": cap}
                rows = f.subset(data, **query)
                if len(rows) != (1 if method == "weekday" else 7):
                    raise ValueError(f"Missing seed for {query}")
                value = mean(float(r[key]) for r in rows)
                if key == "macro":
                    row = f.pick(ci, rule=rule, scope=key, cap=cap, contrast=method)
                    if (
                        abs(value - f.mark(ax, row, y, method=method, marker_size=5.8))
                        > 1e-12
                    ):
                        raise ValueError("Mismatch in macro F1")
                else:
                    x = value if key == "capped_h" else value * 100
                    ax.plot(
                        x,
                        y,
                        color=f.COLORS[method],
                        marker=f.MARKERS[method],
                        markersize=5.7,
                        markeredgewidth=0.5,
                        markeredgecolor="white",
                        linestyle="",
                    )
        if key == "fpr":
            ax.axvline(10, color=f.INK, linestyle="--", linewidth=0.85, zorder=1)
        if key != "macro":
            ax.set_xlim(left=0)
    f.legend(fig, y=0.995, size=9.6)
    note(
        fig,
        [
            "制約ありの4条件では、2033年上半期の偽陽性率の上限を10%とした。図は全て同年下半期の開発成績。",
            "破線は校正時の上限。初日検出と遅延は開発期間中に始まった長期の逸脱21件について集計した。",
        ],
    )
    f.emit(fig, output, "alert-budget")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    render(args.reports, args.out)
