"""Descriptive tables shared by 1201-n1 and 1301-u1, with checks against frozen estimates.

Run on a verified evaluation folder after the registered analysis. No refitting or ranking.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

NAMES = {
    "single": "単一LSTM",
    "shared": "三階層・共有",
    "independent": "三階層・独立",
    "weekday": "曜日・時刻統計",
}
SEEDS = [37, 73, 127, 211, 317, 419, 521]
SCALES = {"short": "短期", "medium": "中期", "long": "長期"}
ROUTES = {
    ("test", "observed"): "第1経路・通常観測",
    ("test", "drop_context"): "第1経路・端末情報を半減",
    ("test", "block"): "第1経路・毎週6時間欠測",
    ("replication", "observed"): "第2経路・通常観測",
}
PATTERNS = {
    "regular": "出勤中心",
    "hybrid": "在宅併用",
    "study": "学生",
    "shift": "交替勤務",
}
FIELDS = [
    "seeds",
    "people",
    "delays",
    "identities",
    "intervals",
    "comparisons",
    "joint",
]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def only(rows, **where):
    return [r for r in rows if all(r[k] == str(v) for k, v in where.items())]


def one(rows, **where):
    (row,) = only(rows, **where)
    return row


def avg(rows, k):
    values = [float(r[k]) for r in rows if r[k] != ""]
    if values and (
        len(values) != len(rows) or not all(math.isfinite(x) for x in values)
    ):
        raise ValueError(f"Inconsistent observations for {k}")
    return statistics.mean(values) if values else None


def shown_accuracy(rows):
    shown = sum(int(r["shown"]) for r in rows)
    valid = sum(round(float(r["correct_and_shown"]) * int(r["n"])) for r in rows)
    if valid > shown or not all(
        (r["display_acc"] != "") == bool(int(r["shown"])) for r in rows
    ):
        raise ValueError("Inconsistent display denominator")
    return valid / shown if shown else None


def fmt(x, d=2, factor=1, sign=False, group=False):
    if x is None or x == "":
        return "—"
    return format(
        factor * float(x),
        ("+" if sign else "") + ("," if group else "") + "." + str(d) + "f",
    ).replace("-", "−")


def points(x):
    return fmt(x, factor=100, sign=True)


def ci(row, scale=100):
    return (
        "［"
        + fmt(row["lo"], 2 if scale == 100 else 4, scale, scale == 100)
        + "，"
        + fmt(row["hi"], 2 if scale == 100 else 4, scale, scale == 100)
        + "］"
    )


def markdown(header, rows):
    return "\n".join(
        [
            "|" + header + "|",
            "|" + "---|" * (header.count("|") + 1),
            *["|" + "|".join(r) + "|" for r in rows],
        ]
    )


def primary(data):
    return [
        r
        for r in data
        if r["part"] == "test"
        and r["condition"] == "observed"
        and r.get("selected", "1") == "1"
    ]


def load(folder):
    meta = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
    if meta["version"] not in ("1201-n1", "1301-u1"):
        raise ValueError("Expected one of the two independent cohorts")
    tables = {}
    for name in FIELDS:
        path = folder / (name + ".csv")
        if digest(path) != meta["files"][path.name]:
            raise ValueError("Different evaluation file")
        with path.open(encoding="utf-8", newline="") as f:
            tables[name] = list(csv.DictReader(f))
    return meta["version"], tables


def methods(source):
    for m, name in NAMES.items():
        rows = only(source, method=m)
        if (
            sorted(int(r["seed"]) for r in rows) != ([0] if m == "weekday" else SEEDS)
            or len({(r["view"], r["objective"]) for r in rows}) != 1
        ):
            raise ValueError("Different selection, absent or repeated seed")
        yield m, name, rows


def routes(data):
    outcome = []
    for (part, condition), label in ROUTES.items():
        where = {"part": part, "condition": condition, "metric": "macro"}
        selected = only(data["seeds"], part=part, condition=condition, selected=1)
        values = []
        for m, _, rows in methods(selected):
            score = avg(rows, "macro")
            stored = one(data["intervals"], method=m, selected=1, **where)
            if not math.isclose(
                score, float(stored["estimate"]), rel_tol=0, abs_tol=1e-12
            ):
                raise ValueError("Different average over seeds")
            values.append(score)
        diff = one(
            data["comparisons"],
            comparison="chosen",
            contrast="independent-best",
            **where,
        )
        if not math.isclose(
            float(diff["estimate"]),
            values[2] - max(values[0], values[1], values[3]),
            abs_tol=1e-12,
        ):
            raise ValueError("Different best control")
        outcome.append(
            [label, *[fmt(v, 4) for v in values], points(diff["estimate"]), ci(diff)]
        )
    return markdown("観測条件|単一|共有|独立|統計|差（ポイント）|95%区間", outcome)


def detect(tab):
    rows = []
    for m, name, group in methods(tab["seeds"]):
        entry = one(tab["intervals"], method=m, metric="macro")
        std = (
            statistics.stdev(float(r["macro"]) for r in group)
            if len(group) > 1
            else None
        )
        if std is not None and not math.isclose(
            std, float(entry["seed_sd"]), abs_tol=1e-12
        ):
            raise ValueError("Different between-seed SD")
        rows.append(
            [
                name,
                fmt(entry["estimate"], 4),
                ci(entry, 1),
                fmt(std, 4),
                *[fmt(avg(group, k), 4) for k in SCALES],
                fmt(avg(group, "ap"), 4),
            ]
        )
    return markdown(
        "方式|Macro-F1|95%区間|シード間SD|短期F1|中期F1|長期F1|平均適合率", rows
    )


def alerts(tab):
    rows = []
    for _, name, group in methods(tab["seeds"]):
        rates = [
            fmt(avg(group, k), 2, 100)
            for k in ("any_fpr", "within24", "new_within24", "already_on")
        ]
        rows.append(
            [
                name,
                rates[0],
                fmt(avg(group, "false_per_720")),
                *rates[1:],
                fmt(avg(group, "capped_h")),
            ]
        )
    return markdown(
        "方式|平常時の誤報率 %|平常720時間あたりの誤報開始|初日検出 %|初日の新規発報 %|開始前から発報 %|長期遅延 h",
        rows,
    )


def duration(tab):
    rows = []
    for scale, label in SCALES.items():
        groups = list(methods(only(tab["delays"], horizon=scale)))
        (events,) = {r["events"] for _, _, g in groups for r in g}
        rows.append(
            [
                label,
                fmt(events, 0, group=True),
                *[
                    fmt(avg(g, "detection_rate"), 2, 100)
                    + " / "
                    + fmt(avg(g, "capped_mean_h"))
                    for _, _, g in groups
                ],
            ]
        )
    return markdown("長さ|事例数|単一|共有|独立|統計", rows)


def adaptation(tab):
    rows = []
    for _, name, g in methods(tab["seeds"]):
        rows.append(
            [
                name,
                *[
                    fmt(avg(g, k), 2, 100)
                    for k in ("base_fpr", "first_week_fpr", "last_week_fpr")
                ],
                fmt(avg(g, "assessable"), 0),
                fmt(avg(g, "censored")),
                fmt(avg(g, "capped_d")),
            ]
        )
    return markdown(
        "方式|基準の誤報率 %|第1週 %|第4週 %|評価可能人数|未回復人数|回復日数", rows
    )


def outputs(tab):
    rows = []
    for _, name, g in methods(tab["seeds"]):
        rows.append(
            [
                name,
                *[fmt(avg(g, k), 2, 100) for k in ("place", "behavior")],
                *[fmt(avg(g, k), 4) for k in ("mae_now", "mae_daily", "mae")],
            ]
        )
    return markdown("方式|拠点 %|行動 %|現在のMAE|日次のMAE|全体のMAE", rows)


def exposure(tab):
    rows = []
    for axis, label in [("place", "拠点"), ("behavior", "行動")]:
        for _, name, g in methods(
            only(tab["identities"], axis=axis, truth="confirmed")
        ):
            rows.append(
                [
                    label,
                    name,
                    fmt(avg(g, "n"), 0, group=True),
                    fmt(avg(g, "unseen"), 0),
                    fmt(avg(g, "display_rate"), 2, 100),
                    fmt(shown_accuracy(g), 2, 100),
                    fmt(avg(g, "correct_and_shown"), 2, 100),
                ]
            )
    return markdown(
        "対象|方式|回答数|未知ID|表示率 %|表示時の正答率 %|全回答中の正しい表示 %", rows
    )


def cost(tab):
    rows = []
    for _, name, g in methods(tab["seeds"]):
        rows.append(
            [
                name,
                *[
                    fmt(avg(g, k), 0, group=True)
                    for k in ("parameters", "train_only", "encoder_mac", "table_cells")
                ],
                *[fmt(avg(g, k), 2) for k in ("train_s", "calibration_s", "infer_s")],
                fmt(avg(g, "infer_s"), 1, 1e6 / 105120),
            ]
        )
    return markdown(
        "方式|係数数|学習時の追加係数|積和数|表の要素数|学習 s|校正 s|推論 s|1人時間あたり μs",
        rows,
    )


def profiles(tab):
    rows = []
    groups = only(
        tab["joint"], group="pattern", scope="macro", contrast="independent-best"
    )
    for pattern, label in PATTERNS.items():
        entry = one(groups, level=pattern)
        persons = sorted({r["person"] for r in only(tab["people"], pattern=pattern)})
        if len(persons) != 3:
            raise ValueError("Expected three distinct people per profile")
        scores = [[], [], [], []]
        gaps = []
        for person in persons:
            values = [
                avg(g, "macro")
                for _, _, g in methods(only(tab["people"], person=person))
            ]
            for store, v in zip(scores, values, strict=True):
                store.append(v)
            gaps.append(values[2] - max(values[0], values[1], values[3]))
        means = list(map(statistics.mean, scores))
        gap = means[2] - max(means[0], means[1], means[3])
        if not math.isclose(gap, float(entry["difference"]), abs_tol=1e-12):
            raise ValueError(
                "Pattern score must use the same fixed best comparator rule"
            )
        rows.append(
            [
                label,
                *[fmt(v, 4) for v in means],
                points(gap),
                points(entry["joint_lo"]) + " 〜 " + points(entry["joint_hi"]),
                str(sum(d > 0 for d in gaps)) + "/3",
            ]
        )
    return markdown(
        "生活型|単一|共有|独立|統計|差（ポイント）|同時95%区間|独立型が上回った人数",
        rows,
    )


def render(version, data):
    tab = {k: primary(rows) for k, rows in data.items()}
    sections = [
        f"# {version} の方式別成績",
        (
            "最終年は2034年。各経路12人、1人8,760時間、計105,120人時間。開発成績で固定した4方式を比べた。"
            "再帰方式は各7シードを平均し、統計方式は決定的な1試行を示す。以下の数値は丸める前に集計した。"
        ),
        "## 2経路と追加欠測",
        (
            "各人について短期、中期、長期の陽性F1を等しく平均し、12人で平均した。右の2列は独立型から3対照の最高値を引いた差。"
            "人物とシードを対応させた5,000回の復元抽出で対照を選び直した。主判定は1行目のみ。"
        ),
        routes(data),
        "以下は全て第1経路・通常観測について示す。",
        "## 時間尺度別の検出成績",
        detect(tab),
        (
            "95%区間は個別のパーセンタイル区間。シード間の標準偏差は不偏分散の平方根。開発での設定選択や再学習の不確かさは含まない。"
            "平均適合率は順位に基づく補助指標で、閾値適用後の陽性的中率とは異なる。"
        ),
        "## 誤報と発生時の検出",
        alerts(tab),
        (
            "誤報率は全尺度が陰性の時間にいずれかの警報が出た割合を人物ごとに計算した平均。誤報開始は平常時に陰性から発報へ変化した回数を合計し、平常720時間に換算した。"
            "初日検出は長期の逸脱が始まってから24時間以内に長期の発報があった割合。新規発報は直前の時点が発報中ならそのまま続いた分を除く。"
        ),
        duration(tab),
        (
            "各欄は事例の検出率（%）と遅延（時間）の順。最初の1時間の終わりに検出すると1時間になる。見逃した事例は長さを遅延として含めた。"
            "短期では事例自体が1時間しかない場合があり、遅延だけでは検出できたか分からない。"
        ),
        "## 生活習慣が変わった後の誤報",
        adaptation(tab),
        (
            "本人の習慣が変わり終えた日を起点とし、56日前から29日前までの平常時の誤報率を基準にした。"
            "7日間の誤報率が基準＋2ポイント以下になった最初の日を数える。最短は7日。判定可能な窓がない人は除き、未回復なら28日とした。人数もシード平均。"
            "その後の再上昇はあり得る。モデルの再学習に必要な日数を示す尺度ではない。"
        ),
        "## 拠点、行動、主観回答",
        outputs(tab),
        (
            "本人確認のある時刻に限り、第1候補を必ず選んだときのID一致率を求めた。未知のIDも分母に含む。"
            "主観は1〜5の実回答がある項目の平均絶対誤差。5項目を等しく平均し、さらに現在と日次を等重みで平均した。"
        ),
        exposure(tab),
        (
            "本人確認のある時刻に、確認日数や信頼度などの表示条件を満たした割合も別に求めた。表示時の正答率はシードを通して正しい表示の延べ件数を全表示の延べ件数で割った。"
            "表示がなければ横線を置く。シミュレーション上の表示条件であり、端末実機での利用率を意味しない。"
        ),
        "## 生活型別",
        profiles(tab),
        (
            "差は生活型ごとに各方式を3人で平均した後で最良対照を選ぶ。右端は1人ずつ最良対照を選び直したときの人数。"
            "同時区間は生活型、尺度、対照の48比較をまとめたもの。各型が3人しかいないため、個別の優劣の解釈には注意を要する。"
        ),
        "## 計算量と時間",
        cost(tab),
        (
            "採用条件の1試行あたりの経過時間。学習と校正を分け、推論では年間の一括処理を計時した。積和数は1人時間あたりの時系列エンコーダの行列積の見積もり。"
            "統計方式の表の要素数と同一単位ではない。文章ベクトルの生成、配信、端末表示は含めない。CPU上で複数試行を並行実行した値で、対話処理の応答時間とは異なる。"
        ),
    ]
    return "\n\n".join(sections) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evaluation", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    text = render(*load(args.evaluation))
    if args.output.exists() and args.output.read_text(encoding="utf-8") != text:
        raise ValueError("Different summary already exists")
    if not args.output.exists():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(args.output.name, digest(args.output))
