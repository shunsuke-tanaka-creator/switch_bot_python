"""Construct the 1101-v1 comparison plan from all 50 development conditions.

This module never reads the evaluation branches. It can resume a partially
completed development sweep if its processes have stopped. The default action
only inventories runs. The plan action writes new comparison recipes and plan
under this experiment's source directory. The extra action requires the exact
same plan, then fits only missing models and verifies development predictions.

    python -m experiments.anormal_1101.planning "$LAB" status
    python -m experiments.anormal_1101.planning "$LAB" develop --jobs 4
    python -m experiments.anormal_1101.planning "$LAB" plan
    python -m experiments.anormal_1101.planning "$LAB" extra --jobs 4

Use reproduce seal and reproduce evaluate as separate steps after verification.
"""

from __future__ import annotations

import argparse
import copy
from collections import defaultdict
from pathlib import Path

from .common import HERE, PROTOCOL, digest, read_json, write_json
from .freeze import check_cells, choices, official_jobs
from .network import MODES, NEURAL
from .prepare import features_dir
from .reproduce import check_protocol, development_jobs, extra_jobs, run_step
from .sweep import launch_jobs
from .trial import experiment_folder, materialize_config

PROPOSAL = "independent"
SEEDS = PROTOCOL["development_seeds"]
DIRECTORY = HERE / "recipes"
CAPTIONS = (
    "初期設計", "前年と暦", "同曜日差", "個人偏差", "融合ゲート",
    "正則化", "局所読出し", "日窓14日", "日正則化", "容量配分",
    "偏差を集計", "元入力1割", "短期3時間", "前年と暦", "末端の補正",
    "勾配分離", "境界重視", "日窓短縮", "元入力45%", "フォーカル",
    "初期値補正", "入力補正", "日窓10日", "中期12時間", "両窓短縮",
    "午前0時", "前年と暦", "暦の位相", "疎な履歴", "3日集計",
    "7日集計", "状態差", "階層内調整", "上位で調整", "人物別学習",
    "F1損失", "途中の教師", "群を隠す", "重みの平均", "1〜8週前",
    "5〜12週前", "49〜56週前", "短縮と境界", "中長期重点", "直近の加算",
    "日系列で調整", "短中期調整", "短縮と補正", "上位へ補正", "18エポック",
)
NAMES = [f"r{i:02d}" for i in range(50)]
ELIGIBLE = {m: list(NAMES) for m in MODES}
ROUNDS = (
    (0, 1, 2, 3), (3, 4, 5, 6, 7), (5, 8, 9, 10, 11),
    (5, 12, 13, 14, 15), (10, 16, 17, 18, 19), (10, 20, 21, 22, 23, 24),
    (10, 25, 26, 27, 28, 29, 30), (17, 31, 32, 33), (17, 34, 35, 36, 37, 38),
    (17, 39, 40, 41, 42, 43), (17, 44, 45, 46), (17, 47, 48, 49),
)
FIGURES = {
    "ablations": "採用した独立型から各要素を除いたときの差（ポイント）",
    "topology": "同じ入力と学習条件で比較した構造の差（ポイント）",
    "input": "独立型の入力や更新周期を変えた効果（ポイント）",
    "learning": "独立型の学習と接続を変えた効果（ポイント）",
}

# Change one setting across architectures. Only include the statistical model
# if it received the corresponding input or objective change.
MATCHED = (
    ("basic_rhythm", 3, 0, "個人の偏差を追加", True),
    ("pool", 10, 9, "偏差の計算を日集計の前へ", True),
    ("fixed_day", 25, 10, "日系列を0時に更新", True),
    ("joint_annual", 26, 10, "前年等の履歴と暦の位相", True),
    ("phase", 27, 10, "暦の位相だけ", True),
    ("lagged_year", 28, 10, "前年等の履歴だけ", True),
    ("week_pool", 30, 10, "偏差を7日集計", True),
    ("preceding_recent", 39, 17, "直近1〜8週の基準", True),
    ("preceding_older", 40, 17, "5〜12週前の基準", True),
    ("retrospective", 41, 17, "前年同時期の基準", True),
    ("shorten", 17, 10, "学習中の履歴短縮", False),
    ("person_batches", 34, 17, "人物別のミニバッチ", False),
    ("loss_per_person", 35, 34, "人物別F1の損失を追加", True),
    ("fixed_delta", 31, 17, "固定係数の状態差", False),
    ("local_gate", 32, 31, "自階層で係数を調整", False),
    ("multi_resolution", 9, 8, "隠れ幅配分と別射影", False),
    ("trajectory", 33, 17, "上位状態を使う差分", False),
    ("context_gate", 33, 32, "上位の状態で係数を調整", False),
    ("recent_writes", 46, 17, "直近の書込みを短期・中期で調整", False),
    ("fast_guidance", 46, 45, "短期と中期からの情報", False),
    ("downward_shortened", 47, 17, "履歴短縮と上位からの入力補正", False),
    ("train_longer", 49, 17, "学習を18エポックに延長", False),
)
OTHER = (
    ("terminal", 14, 5, "日系列で末端を補正"),
    ("isolate", 15, 5, "検出勾配の分離"),
    ("bridge_state", 20, 10, "上位から初期状態を補正"),
    ("bridge_input", 21, 10, "上位から入力を補正"),
    ("auxiliary_path", 36, 17, "日系列の途中にも教師"),
    ("edge_and_short", 42, 17, "履歴短縮と境界の重視"),
    ("annual_at_start", 1, 0, ""), ("annual_regularized", 13, 5, ""),
    ("micro_length", 12, 5, ""), ("day_length", 22, 10, ""),
    ("hour_length", 23, 10, ""), ("both_lengths", 24, 10, ""),
    ("three_days", 29, 10, ""), ("edge", 16, 10, ""),
    ("local_reference_gap", 40, 39, ""), ("selective_focal", 43, 17, ""),
    ("group_dropout", 37, 17, ""), ("average_weights", 38, 17, ""),
    ("fixed_write", 44, 17, ""), ("within_write", 45, 44, ""),
)
FACTORIALS = (
    ("windows", "10days", "12hours", 24, 22, 23, 10, MODES),
    ("annual", "phase", "older_history", 26, 27, 28, 10, MODES),
    ("edge", "emphasize_switch", "shorten_history", 42, 16, 17, 10, NEURAL),
    ("feedback", "coarse_bias", "shorten_history", 47, 21, 17, 10, NEURAL),
)


def derived(source, variant, **settings):
    recipe = copy.deepcopy(source)
    recipe["name"] = variant
    for group, fields in settings.items():
        recipe[group].update(fields)
    return recipe


def switches(recipe):
    arch, windows, fit = materialize_config(recipe, PROPOSAL)
    for i, (key, title) in enumerate(zip(("micro", "hour", "day"), ("5分系列", "1時間系列", "日系列"))):
        yield f"a0{i}", key, title, dict(arch=dict(omit=i))
    yield "a03", "memory", "窓内の状態継承", dict(arch=dict(carry=False, path_loss=0.0))
    yield "a04", "text", "確定文・文字数", dict(windows=dict(text=False))
    yield "a05", "answers", "主観回答の履歴", dict(windows=dict(history=False))
    if windows.rhythm:
        yield "a06", "personal", "個人の偏差", dict(
            windows=dict(rhythm=False, pooled=False, pool_hours=24, anchor_gap=0),
            arch=dict(group_dropout=0.0, raw_day_weight=1.0),
        )
    if arch.tapered:
        yield "a07", "capacity", "隠れ幅配分と別射影", dict(arch=dict(tapered=False))
    if (arch.bridge, arch.fusion, arch.trajectory, arch.daily_update) != ("none", "concat", "last", "none"):
        yield "a08", "connection", "追加した接続や読出し", dict(
            arch=dict(bridge="none", fusion="concat", trajectory="last", daily_update="none"),
        )
    if fit.shorten_days:
        yield "a10", "duration", "学習中の履歴短縮", dict(fit=dict(shorten_days=0.0))
    if arch.path_loss:
        yield "a11", "path", "日系列の補助教師", dict(arch=dict(path_loss=0.0))


def construct(recipes, winners):
    """Return only JSON-compatible records. Never choose winners from a test score."""
    if len(CAPTIONS) != 50 or {i for group in ROUNDS for i in group} != set(range(50)):
        raise ValueError("Incomplete design history")
    if set(recipes) != set(NAMES) or set(winners) != set(MODES):
        raise ValueError("Incomplete development grid")
    base = winners[PROPOSAL]
    original = recipes[base]
    new = {}
    cells = defaultdict(set)
    figures = defaultdict(list)
    contrasts, interactions, factorials = [], [], []

    def compare(name, full, reduced, group="", title=""):
        if full == reduced:
            raise ValueError(f"Unchanged contrast {name}")
        cells["comparisons"].update((full, reduced))
        contrasts.append(dict(name=name, full=list(full), reduced=list(reduced), seeds=SEEDS))
        if group:
            figures[group].append([name, title])

    known = {materialize_config(recipes[v], PROPOSAL): v for v in NAMES}
    for slot, key, title, changes in switches(original):
        recipe = derived(original, slot, **changes)
        config = materialize_config(recipe, PROPOSAL)
        if config not in known:
            known[config] = slot
            new[slot] = recipe
        compare("with_" + key, (PROPOSAL, base), (PROPOSAL, known[config]), "ablations", title)

    new["a09"] = derived(original, "a09", arch=dict(tapered=False, paired_initial=True))
    compare("paired_start", (PROPOSAL, "a09"), ("shared", "a09"), "topology", "同じ幅・同じ初期重み")
    # For r48, reverse the single model's order without the new upward connections.
    new["a12"] = derived(recipes["r17"], "a12", arch=dict(bridge="fine_first"))
    compare("single_order", ("single", "a12"), ("single", "r17"))
    compare("single_upward", ("single", "r48"), ("single", "a12"))
    compare("upward", (PROPOSAL, "r48"), (PROPOSAL, "r17"))
    compare("upward_shared", ("shared", "r48"), ("shared", "r17"))
    interactions.append(
        dict(name="upward_x_shared", control="shared", augmented="r48", base="r17", seeds=SEEDS)
    )

    for method, label in (("single", "単一型"), ("shared", "共有型"), ("weekday", "統計方式")):
        compare("matched_" + method, (PROPOSAL, base), (method, base), "topology", "独立型 − " + label)
        other = winners[method]
        if method != "weekday" and other != base:
            compare("matched_at_" + method, (PROPOSAL, other), (method, other))
    for method in (PROPOSAL, "shared"):
        cells["state_probe"].add((method, "r25"))

    for name, i, j, label, include_stat in MATCHED:
        full, reduced = NAMES[i], NAMES[j]
        group = "input" if include_stat and name != "loss_per_person" else "learning"
        compare(name, (PROPOSAL, full), (PROPOSAL, reduced), group, label)
        for method in PROTOCOL["controls"]:
            if method == "weekday" and not include_stat:
                continue
            compare(name + "_" + method, (method, full), (method, reduced))
            interactions.append(
                dict(name=name + "_x_" + method, control=method, augmented=full, base=reduced, seeds=SEEDS)
            )
    for name, i, j, title in OTHER:
        compare(name, (PROPOSAL, NAMES[i]), (PROPOSAL, NAMES[j]), "learning" if title else "", title)
    for name, one, two, both, a, b, neither, methods in FACTORIALS:
        for method in methods:
            cells["comparisons"].update((method, NAMES[i]) for i in (both, a, b, neither))
            factorials.append(dict(
                name=name + "_within_" + method,
                method=method,
                first=one,
                second=two,
                both=NAMES[both],
                first_only=NAMES[a],
                second_only=NAMES[b],
                neither=NAMES[neither],
                seeds=[0] if method == "weekday" else SEEDS,
            ))
    extras = {
        key: [
            dict(method=m, variant=v, seeds=[0] if m == "weekday" else SEEDS)
            for m, v in sorted(pairs, key=lambda pair: pair[::-1])
        ]
        for key, pairs in cells.items()
    }
    plan = dict(
        eligible=ELIGIBLE,
        expected_winners=winners,
        ablations=extras,
        improvement_rounds=[[NAMES[i] for i in group] for group in ROUNDS],
        contrasts=contrasts,
        interactions=interactions,
        factorials=factorials,
        captions=dict(zip(NAMES, CAPTIONS)),
        contrast_charts=[dict(figure=k, caption=title, rows=figures[k]) for k, title in FIGURES.items()],
    )
    work = official_jobs(winners, extras)
    check_cells(plan, work)
    for item in work:
        name = item["variant"]
        materialize_config(new[name] if name in new else recipes[name], item["method"])
    return plan, new


def inventory(root, jobs):
    missing = []
    inputs = None
    for file, name, method, seed in jobs:
        folder = experiment_folder(root, name, method, seed)
        result = folder / "result.json"
        if not result.is_file():
            missing.append((file, name, method, seed))
            continue
        if inputs is None:
            inputs = digest(features_dir(root) / "manifest.json")
        if read_json(folder / "settings.json")["spec"]["data"] != inputs:
            raise ValueError(f"Input version mismatch in {folder}")
        row = read_json(result)
        if (row["variant"], row["method"], row["seed"]) != (name, method, seed):
            raise ValueError(f"Run identity mismatch in {folder}")
        weights = folder / ("statistics.npz" if method == "weekday" else "best.pt")
        if digest(weights) != row["sha256"]:
            raise ValueError(f"Invalid weights in {folder}")
    print(f"{len(jobs) - len(missing)}/{len(jobs)} complete, {len(missing)} missing", flush=True)
    return missing


def save_or_compare(plan, new, *, write):
    # Check the entire set before creating any file. A previous partial write
    # can be resumed only if every pre-existing file is equivalent.
    outputs = [(DIRECTORY / (key + ".json"), value) for key, value in new.items()]
    outputs.append((HERE / "plan.json", plan))
    absent = []
    for path, value in outputs:
        if path.exists():
            if read_json(path) != value:
                raise ValueError(f"Existing design differs: {path}")
        elif not write:
            raise FileNotFoundError(path)
        else:
            absent.append((path, value))
    for path, value in absent:
        write_json(path, value, exclusive=True)


def cost(job):
    file, _, method, _ = job
    a, w, fit = materialize_config(read_json(file), method)
    lengths = w.steps if a.carry else (1, 1, 1)
    return fit.epochs * sum(n * (a.projection + n) * t for n, t in zip(a.widths, lengths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", nargs="?", default="status", choices=("status", "develop", "plan", "extra"))
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.jobs < 1:
        parser.error("Require a positive worker count")
    check_protocol()
    tasks = development_jobs(dict(eligible=ELIGIBLE))
    if len(tasks) != 500 or len({j[1:] for j in tasks}) != 500:
        raise ValueError("Unexpected study size")
    missing = inventory(root, tasks)
    if args.stage == "status":
        return
    if (root / "selection.json").exists():
        raise ValueError("Cannot change a sealed study")
    if args.stage == "develop":
        launch_jobs(root, missing, args.jobs)
        run_step(root, "ledger")
        return
    if missing:
        raise ValueError("Finish the entire development sweep before selecting designs")
    winners, _, ratio = choices(root, ELIGIBLE)
    if ratio > 1.05:
        raise ValueError("The largest neural model exceeds the parameter budget")
    configs = {key: read_json(DIRECTORY / (key + ".json")) for key in NAMES}
    plan, new = construct(configs, winners)
    save_or_compare(plan, new, write=args.stage == "plan")
    followup = extra_jobs(plan, winners, tasks)
    print("selected", winners, "ratio", ratio, "additional jobs", len(followup), flush=True)
    if args.stage == "extra":
        launch_jobs(root, sorted(inventory(root, followup), key=cost, reverse=True), args.jobs)
        run_step(root, "preflight")
        run_step(root, "ledger")


if __name__ == "__main__":
    main()
