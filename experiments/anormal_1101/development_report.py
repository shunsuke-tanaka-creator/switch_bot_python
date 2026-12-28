"""Audit development-only selection from the original confusion counts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .common import CAL_END, CLOCK, DEV_END, HERE, PEOPLE, PROTOCOL, read_json
from .freeze import choices, official_jobs
from .network import MODES
from .scoring import ablate, factorial_effects, input_by_topology, save_rows
from .trial import experiment_folder
from .uncertainty import comparisons, f1_values

NAMES = {"single": "単一", "shared": "共有", "independent": "独立", "weekday": "統計"}


def load_counts(root, plan):
    grid = plan["eligible"]
    variants = sorted(grid["independent"])
    if any(sorted(grid[m]) != variants for m in MODES):
        raise ValueError("A row-wise comparison requires the same designs")
    winners, rankings, _ = choices(root, grid)
    if plan["expected_winners"] != winners:
        raise ValueError("Changed selection")
    groups = {}
    for variant in variants:
        rows = []
        for method in MODES:
            counts = []
            for seed in PROTOCOL["development_seeds"]:
                run = experiment_folder(root, variant, method, 0 if method == "weekday" else seed)
                dev = read_json(run / "result.json")["dev"]
                c = np.asarray(dev["counts"])
                if (
                    c.shape != (len(PEOPLE), len(CLOCK), 4)
                    or c.dtype.kind not in "iu"
                    or (c < 0).any()
                    or (c.sum(-1) != DEV_END - CAL_END).any()
                    or not np.isclose(f1_values(c).mean(), dev["macro"], rtol=0, atol=1e-12)
                ):
                    raise ValueError(f"Invalid development counts: {run}")
                counts.append(c)
            rows.append(counts)
        groups[variant] = np.array(rows)
    first = next(iter(groups.values()))
    truth = first[0, 0, ..., 0] + first[0, 0, ..., 2]
    if any((data[..., 0] + data[..., 2] != truth).any() for data in groups.values()):
        raise ValueError("The positives must agree across all fits")
    return groups, winners, rankings


def intervals(groups, selected):
    # Axis 3 is a single aggregated time block. Resample participants and seeds only.
    selected_counts = [groups[selected[m]][i] for i, m in enumerate(MODES)]
    return comparisons(np.stack(selected_counts)[:, :, :, None])


def leave_out(groups, rankings):
    """Hold one person's development scores out of design choice only, without fitting."""
    scores = {name: f1_values(raw).mean(axis=(1, 3)) for name, raw in groups.items()}
    for k, pid in enumerate(PEOPLE):
        for j, method in enumerate(MODES):

            def key(item, j=j, k=k):
                others = np.delete(scores[item["variant"]][j], k)
                return -others.mean(), item["parameters"], item["mean_train_s"], item["variant"]

            best = min(rankings[method], key=key)
            name = best["variant"]
            yield {
                "omitted": pid,
                "method": method,
                "selected": name,
                "selection_score": -key(best)[0],
                "omitted_score": scores[name][j, k],
            }


def pp(x):
    return f"{100 * x:+.2f}".replace("-", "−")


def compact(rows, scope="macro"):
    return {row["contrast"]: row for row in rows if row["scope"] == scope}


def line(cells):
    return "| " + " | ".join(cells) + " |"


def report(groups, winners, aligned, omitted, captions):
    names = list(groups)
    macro = compact(aligned)
    n = len(PROTOCOL["development_seeds"])
    people = len(PEOPLE)
    trials = (3 * n + 1) * len(names)
    yield f"# 開発期間での選定結果　{names[0]}〜{names[-1]}"
    yield ""
    yield (
        f"2033年7月〜12月の架空の{people}人、{(DEV_END - CAL_END) * people:,}人時間で"
        f"{len(names)}条件・{trials}試行を比較した。ニューラル方式は{n}シードの平均、"
        "統計方式は決定的な1試行を用いた。開発期間に基づく選択の影響を含む。"
        "主要な評価は未使用の2034年の本条件で行う。"
    )
    yield ""
    yield "## 各方式で開発Macro-F1が最も高かった条件"
    yield ""
    yield "| 方式 | 条件 | Macro-F1 | シード間SD | 95%区間 | 短期 | 中期 | 長期 |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|"
    for m in MODES:
        row = macro[m]
        sd = row["seed_sd"]
        yield line(
            [
                NAMES[m],
                winners[m],
                f"{row['estimate']:.4f}",
                "—" if sd is None else f"{sd:.4f}",
                f"{row['lo']:.4f}〜{row['hi']:.4f}",
                *(f"{compact(aligned, h)[m]['estimate']:.4f}" for h in CLOCK),
            ]
        )
    yield ""
    yield "独立型から、その指標で最も成績のよい対照を引いた。差は全てポイントで示す。"
    yield ""
    yield "| 指標 | 最良対照 | 差 | 95%区間 |"
    yield "|---|---|---:|---:|"
    for scope, title in zip(("macro", *CLOCK), ("Macro-F1", "短期", "中期", "長期")):
        subset = compact(aligned, scope)
        best = max(PROTOCOL["controls"], key=lambda m: subset[m]["estimate"])
        gap = subset["independent-best"]
        yield line([title, NAMES[best], pp(gap["estimate"]), f"{pp(gap['lo'])}〜{pp(gap['hi'])}"])
    yield ""
    yield (
        "採用条件は固定し、人物とシードを対応させた5,000回の再標本化で"
        "最良の対照を毎回選び直した。区間は条件選択や多重比較を補正していない。"
        "[指標別の全区間](winners.csv)"
    )
    yield ""
    yield "## 条件を選ぶときに1人を除くとどう変わるか"
    yield ""
    yield (
        "開発成績の集計から1人ずつ外し、残る11人で設定を選び、外した人の開発成績を調べた。"
        "学習と校正には全員が参加し、候補も全員の開発結果を参考に設計している。"
        "この検査で分かるのは、条件の選択が誰を集計するかでどの程度変わるかに限られる。"
        "[除いた人物別の選択](leave-out.csv)"
    )
    yield ""
    yield "| 方式 | 選ばれた条件と回数 | 除いた人の平均Macro-F1 |"
    yield "|---|---|---:|"
    for m in MODES:
        records = [r for r in omitted if r["method"] == m]
        choices_m = [r["selected"] for r in records]
        freq = "、".join(f"{c} が{choices_m.count(c)}回" for c in sorted(set(choices_m)))
        avg = np.mean([r["omitted_score"] for r in records])
        yield line([NAMES[m], freq, f"{avg:.4f}"])
    yield ""
    yield "## 同じ条件番号での比較"
    yield ""
    by_name = {v: compact(intervals(groups, dict.fromkeys(MODES, v))) for v in names}
    gaps = [by_name[v]["independent-best"]["estimate"] for v in names]
    yield (
        f"同じ行で独立型が3対照全てを上回ったのは{len(names)}条件中"
        f"{sum(v > 0 for v in gaps)}条件で、差の中央値は{pp(np.median(gaps))}ポイント。"
        "各行で同一の開発期間を使うため、独立な反復とは数えない。"
        "条件名は主にニューラル方式の変更点を表す。統計方式は同じ番号で割り当てた"
        "観測表現と統計モデル固有の設定を使う。"
    )
    yield ""
    yield "| 条件 | 主な変更点 | 単一 | 共有 | 独立 | 統計 | 独立−最良対照 | 95%区間 |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|"
    for v, values in by_name.items():
        gap = values["independent-best"]
        yield line(
            [
                f"[{v}](../../recipes/{v}.json)",
                captions[v],
                *(f"{values[m]['estimate']:.4f}" for m in MODES),
                pp(gap["estimate"]),
                f"{pp(gap['lo'])}〜{pp(gap['hi'])}",
            ]
        )
    yield ""
    yield "[選択計画](../../plan.json) ／ [仮説と検証の記録](../../docs/development.md)"


def export(root, dest, plan):
    groups, winners, rankings = load_counts(root, plan)
    selected = intervals(groups, winners)
    omitted = list(leave_out(groups, rankings))
    names = list(groups)
    lines = report(groups, winners, selected, omitted, plan["captions"])
    markdown = "\n".join(lines) + "\n"
    dest.mkdir(exist_ok=True, parents=True)
    save_rows(dest / "winners.csv", selected)
    save_rows(dest / "leave-out.csv", omitted)
    (dest / f"{names[0]}-{names[-1]}.md").write_text(markdown, encoding="utf-8")


def supplemental(root, output):
    """Recompute fixed ablations on development data after the additional fits."""
    plan = read_json(HERE / "plan.json")
    jobs = official_jobs(plan["expected_winners"], plan["ablations"])
    grid = {}
    positive = None
    for job in jobs:
        m, v, s = job["method"], job["variant"], job["seed"]
        if s not in (*PROTOCOL["development_seeds"], 0):
            continue
        c = np.asarray(read_json(experiment_folder(root, v, m, s) / "result.json")["dev"]["counts"])
        if c.shape != (len(PEOPLE), len(CLOCK), 4) or (c.sum(-1) != DEV_END - CAL_END).any():
            raise ValueError("Unexpected person, hour or scale counts")
        if positive is None:
            positive = c[..., 0] + c[..., 2]
        np.testing.assert_array_equal(positive, c[..., 0] + c[..., 2])
        grid[m, v, s] = c[:, None]
    output.mkdir(exist_ok=False, parents=True)
    for name, items in [
        ("contrasts", ablate(plan, grid)),
        ("interactions", list(input_by_topology(plan, grid))),
        ("factorials", factorial_effects(plan, grid)),
    ]:
        print(name, len(items), flush=True)
        save_rows(output / (name + ".csv"), items)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--ablations", action="store_true")
    args = p.parse_args()
    if args.ablations:
        supplemental(args.root, args.dest)
    else:
        export(args.root, args.dest, read_json(HERE / "plan.json"))
