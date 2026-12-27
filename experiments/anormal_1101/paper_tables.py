"""Make Markdown and LuaLaTeX tables only from verified final results.

Usage after the tables export:
    python -m experiments.anormal_1101.paper_tables "$LAB/tables" "$LAB/manuscript"

This reader does not fit models, select thresholds, or pool the two 2034 branches.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

from .common import CLOCK, HOURS, PEOPLE, PROTOCOL, read_json

METHODS = ("single", "shared", "independent", "weekday")
LABELS = dict(zip(METHODS, ("単一LSTM", "三階層・共有", "三階層・独立", "曜日・時刻統計")))
SCALES = dict(zip(CLOCK, ("短期", "中期", "長期")))
PRIMARY = ("test", "observed")
CASES = (
    (*PRIMARY, "本条件"),
    ("replication", "observed", "別経路"),
    ("test", "drop_context", "端末情報の追加欠測"),
    ("test", "block", "毎週6時間の欠測"),
)


def read_csv(directory, kind):
    with (directory / (kind + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def one(rows, **wanted):
    selected = [r for r in rows if all(r[k] == str(v) for k, v in wanted.items())]
    if len(selected) != 1:
        raise ValueError(f"Expected one row matching {wanted}, got {len(selected)}")
    return selected[0]


def number(value):
    v = float(value)
    if not math.isfinite(v):
        raise ValueError("A non-finite result cannot be reported")
    return v


def same(a, b):
    if not math.isclose(number(a), number(b), rel_tol=0.0, abs_tol=1e-10):
        raise ValueError(f"Result mismatch: {a} and {b}")


def show(value, precision=4, factor=1):
    return "—" if value in ("", None) else f"{factor * number(value):.{precision}f}"


def signed(value):
    return f"{100 * number(value):+.2f}".replace("-", "−")


def band(row, *, points=False):
    return "～".join((signed if points else show)(row[k]) for k in ("lo", "hi"))


def measure(intervals, case, contrast, scope="macro", unit="person_seed"):
    row = one(
        intervals, part=case[0], condition=case[1], unit=unit, scope=scope, contrast=contrast
    )
    if number(row["lo"]) > number(row["hi"]):
        raise ValueError("Interval endpoints reversed")
    return row


def gap(intervals, case, unit="person_seed"):
    values = {m: number(measure(intervals, case, m, unit=unit)["estimate"]) for m in METHODS}
    control = max(PROTOCOL["controls"], key=values.get)
    row = measure(intervals, case, "independent-best", unit=unit)
    same(values["independent"] - values[control], row["estimate"])
    return control, row


def validate(directory, intervals, means):
    stamp = read_json(directory / "verification.json")
    verdict = read_json(directory / "verdict.json")
    if stamp["status"] != "passed" or not stamp["hourly_checked"] or not stamp["raw_checked"]:
        raise ValueError("Export the full rechecked tables first")
    if stamp["hours_per_model"] != len(PEOPLE) * HOURS["test"]:
        raise ValueError("The final evaluation period is incomplete")
    target = PROTOCOL["target_absolute"]
    same(verdict["absolute_target"], target)
    expected_variants = {}
    for part, condition, _ in CASES:
        case = part, condition
        for m in METHODS:
            expected = 1 if m == "weekday" else len(PROTOCOL["locked_seeds"])
            row = one(means, method=m, part=part, condition=condition)
            if not re.fullmatch(r"r[0-9]{2}", row["variant"]):
                raise ValueError("Unregistered variant name")
            if row["variant"] != expected_variants.setdefault(m, row["variant"]):
                raise ValueError("Model variant differs between evaluation conditions")
            macro = measure(intervals, case, m)
            if int(row["runs"]) != expected or int(macro["seeds"]) != expected:
                raise ValueError("The locked number of runs was not met")
            if (macro["seed_sd"] == "") != (expected == 1):
                raise ValueError("Unexpected seed variation")
            same(row["macro"], sum(number(row[h]) for h in CLOCK) / len(CLOCK))
            for key in ("macro", *CLOCK):
                same(row[key], measure(intervals, case, m, key)["estimate"])
        control, info = gap(intervals, case)
        if case == PRIMARY:
            if control != verdict["best_control"]:
                raise ValueError("Inconsistent best control")
            for field, source in (("difference", "estimate"), ("lo", "lo"), ("hi", "hi")):
                same(stamp[field], info[source])
                same(verdict[field], info[source])
            if (
                verdict["point_target"] != (number(info["estimate"]) >= target)
                or verdict["positive_lower"] != (number(info["lo"]) > 0)
                or verdict["target_lower"] != (number(info["lo"]) >= target)
            ):
                raise ValueError("The decision conflicts with the registered criterion")
    return verdict


def panels(directory):
    intervals = read_csv(directory, "intervals")
    means = read_csv(directory, "primary_runs_mean")
    verdict = validate(directory, intervals, means)
    timing = read_csv(directory, "timing_intervals")
    warm = read_csv(directory, "warm")
    primary, aux, speed, cases, paired = [], [], [], [], []
    for m in METHODS:
        name = LABELS[m]
        r = one(means, method=m, part="test", condition="observed")
        stat = measure(intervals, PRIMARY, m)
        primary.append([
            name, r["variant"], show(r["macro"]), show(stat["seed_sd"]), band(stat),
            *[show(r[k]) for k in CLOCK],
        ])
        aux.append([
            name, *[show(r[k], 2, 100) for k in ("place", "behavior", "any_fpr")],
            *[show(r[k]) for k in ("mae_now", "mae_daily", "mae")],
        ])
        lat = one(warm, method=m, batch=1)
        if lat["variant"] != r["variant"]:
            raise ValueError("Timing and accuracy refer to different settings")
        speed.append([
            name, show(r["parameters"], 0), show(r["encoder_mac"], 0),
            show(r["train_s"], 1), show(r["calibration_s"], 1),
            show(lat["wall_us_median"], 1), show(lat["wall_us_p95"], 1),
        ])

        def timed(scope, metric, method=m):
            return one(
                timing, contrast=method, scope=scope, metric=metric, part="test", condition="observed"
            )["estimate"]

        paired.append([
            name, *[show(timed(h, "detection_rate"), 1, 100) for h in CLOCK],
            *[show(timed(h, "capped_mean_h"), 2) for h in CLOCK],
            show(timed("change", "capped_d"), 1), show(timed("change", "censored"), 1, 100),
        ])
    for part, condition, label in CASES:
        case = part, condition
        control, row = gap(intervals, case)
        cases.append([
            label, LABELS[control], show(measure(intervals, case, "independent")["estimate"]),
            show(measure(intervals, case, control)["estimate"]), signed(row["estimate"]),
            band(row, points=True),
        ])
    paired_hours = gap(intervals, PRIMARY, unit="person_seed_week")[1]
    status = "達成した" if verdict["point_target"] else "達成しなかった"
    lower = (
        "5ポイント以上" if verdict["target_lower"]
        else "0より大きく5ポイント未満" if verdict["positive_lower"]
        else "0以下"
    )
    conclusion = (
        f"本条件では、独立型と最良対照（{LABELS[verdict['best_control']]}）の差は"
        f"{signed(verdict['difference'])}ポイントで、点推定での5ポイントの目標を{status}。"
        f"差の95%区間は{band(verdict, points=True)}ポイントで、下限は{lower}だった。"
        "目標達成の判定には表示用に丸める前の値を使った。"
        f"週単位のブロックも復元抽出した感度分析の95%区間は{band(paired_hours, points=True)}ポイントだった。"
    )
    return conclusion, [
        ("primary", "本条件の検出精度", ["方式", "条件", "Macro-F1", "標準偏差", "95%区間", "短期", "中期", "長期"],
         primary, "各人の陽性F1を3尺度で等重みに平均した。標準偏差は7シード間の値。統計方式は1回だけ評価した。"),
        ("contrast", "最良対照との差", ["評価条件", "最良対照", "独立", "対照", "差", "差の95%区間"],
         cases, "差の単位はポイント。人物とシードを対応させて5,000回復元抽出し、毎回最良の対照を選び直した。"
         "別経路と2種類の追加欠測は主判定に合算していない。"),
        ("outcomes", "本人確認と主観尺度の推定精度", ["方式", "拠点", "行動", "偽陽性率", "現在MAE", "日次MAE", "両者平均"],
         aux, "拠点・行動は回答を得た時点の強制選択の一致率。偽陽性率は3尺度とも陰性の時間に一つ以上の警報を出した割合。"
         "これら3列は%で示す。主観尺度は1～5の回答に対する平均絶対誤差。"),
        ("latency", "期間内検出率と検出遅延、習慣変化への適応",
         ["方式", "短期%", "中期%", "長期%", "短期h", "中期h", "長期h", "適応日数", "未回復%"],
         paired, "検出までの時間は初回に検出すれば1時間、未検出なら当該期間末で打ち切った。"
         "適応は通常時の7日移動偽陽性率が変化前の基準に2ポイント加えた値以下に戻るまでの日数。"
         "28日で打ち切り、評価できた人物について未回復の割合を併記した。"),
        ("cost", "計算量と所要時間", ["方式", "係数数", "積和演算", "学習秒", "校正秒", "中央値", "95%点"],
         speed, "積和演算はニューラル方式の符号化部の概算。学習と校正は1試行あたりの平均秒数。"
         "推論時間は開発期間の1時点ずつを処理した単一スレッドの実測値で、単位はマイクロ秒。"
         "統計方式の係数数には曜日・時刻別の集計表を含めていない。"),
    ]


def format_tables(conclusion, tables):
    title = "合成生活ログ1101-v1の最終評価"
    md = [f"# {title}", "", conclusion, ""]
    tex = [r"\subsubsection{" + title + "}", "", conclusion, ""]
    for key, caption, headers, values, note in tables:
        if any(len(row) != len(headers) for row in values):
            raise ValueError("Table dimensions differ")
        md.extend([f"## {caption}", "", "| " + " | ".join(headers) + " |",
                   "|---|" + "---:|" * (len(headers) - 1)])
        md.extend("| " + " | ".join(row) + " |" for row in values)
        md.extend(["", note, ""])
        tex.extend([
            r"\begin{table}[tbp]", r"  \centering", r"  \caption{" + caption + "}",
            r"  \label{tab:anormal-1101-" + key + "}",
            r"  \small", r"  \setlength{\tabcolsep}{3pt}",
            r"  \begin{tabular}{l" + "r" * (len(headers) - 1) + "}",
            r"    \hline",
            "    " + " & ".join(headers) + r" \\",
            r"    \hline",
        ])
        tex.extend("    " + " & ".join(row) + r" \\" for row in values)
        tex.extend([
            r"    \hline", r"  \end{tabular}", r"  \par\smallskip",
            r"  \begin{minipage}{0.98\linewidth}\footnotesize", "    " + note,
            r"  \end{minipage}", r"\end{table}", "",
        ])
    return "\n".join(md), "\n".join(tex).replace("%", r"\%").replace("−", "$-$")


def export(source, dest):
    content = format_tables(*panels(Path(source) / "evaluation"))
    folder = Path(dest)
    folder.mkdir(exist_ok=True, parents=True)
    files = [folder / ("results-1101." + suffix) for suffix in ("md", "tex")]
    if any(path.exists() for path in files):
        raise FileExistsError("Choose a new destination for the result tables")
    for path, text in zip(files, content):
        with path.open("x", encoding="utf-8") as stream:
            stream.write(text)
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    for filename in export(args.tables, args.destination):
        print(filename)
