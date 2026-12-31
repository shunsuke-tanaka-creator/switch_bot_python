"""Test rendering and guardrails with temporary, one-day toy count arrays only."""

import re

import numpy as np
import pytest

from experiments.anormal_1101 import paper_tables as paper
from experiments.anormal_1101.common import HOURS, PEOPLE, read_json, write_json
from experiments.anormal_1101.scoring import save_rows, verdict
from experiments.anormal_1101.uncertainty import comparisons


@pytest.fixture
def folder(tmp_path):
    data = tmp_path / "tables" / "evaluation"
    data.mkdir(parents=True)
    intervals, means, times, latency = [], [], [], []
    counts = np.zeros((4, 7, 12, 1, 3, 4), dtype=np.int64)
    for index, m in enumerate(paper.METHODS):
        counts[index] = [index, 2, 3 - index, 19]
        latency.append(dict(method=m, variant="r01", batch=1, wall_us_median=10, wall_us_p95=13))
        for scope, metric in [
            *((h, k) for h in paper.CLOCK for k in ("detection_rate", "capped_mean_h")),
            ("change", "capped_d"),
            ("change", "censored"),
        ]:
            times.append(dict(
                part="test", condition="observed", contrast=m,
                scope=scope, metric=metric, estimate=0.25 if metric in ("detection_rate", "censored") else 7,
            ))
    for part, condition, _ in paper.CASES:
        key = dict(part=part, condition=condition)
        observed = comparisons(counts, replicates=16)
        intervals.extend(dict(**key, unit="person_seed", **row) for row in observed)
        if (part, condition) == paper.PRIMARY:
            intervals.extend(
                dict(**key, unit="person_seed_week", **row)
                for row in comparisons(counts, block=True, replicates=16)
            )
        for method in paper.METHODS:
            cell = next(r for r in observed if r["scope"] == "macro" and r["contrast"] == method)
            score = cell["estimate"]
            means.append(dict(
                **key, method=method, variant="r01", runs=cell["seeds"],
                macro=score, short=score, medium=score, long=score,
                place=0.7, behavior=0.5, any_fpr=0.2, mae_now=1.2, mae_daily=1, mae=1.1,
                parameters=100, encoder_mac=None if method == "weekday" else 750, train_s=9, calibration_s=2,
            ))
    for filename, rows in (
        ("intervals", intervals), ("primary_runs_mean", means),
        ("timing_intervals", times), ("warm", latency),
    ):
        save_rows(data / (filename + ".csv"), rows)
    result = verdict(intervals)
    write_json(data / "verdict.json", result)
    write_json(data / "verification.json", dict(
        status="passed", hourly_checked=True, raw_checked=True,
        hours_per_model=len(PEOPLE) * HOURS["test"],
        **{k: result[k] for k in ("difference", "lo", "hi")},
    ))
    return data


def test_typeset_preserves_negative_gaps_and_single_statistical_fit(folder, tmp_path):
    destination = tmp_path / "rendered"
    md, tex = paper.export(folder.parent, destination)
    text, latex = md.read_text(), tex.read_text()
    assert "達成しなかった" in text and "曜日・時刻統計" in text
    assert "−" in text and "$-$" in latex
    assert latex.count(r"\begin{table}") == latex.count(r"\end{table}") == 5
    assert not re.search(r"(?<!\\)%", latex)
    assert "| 曜日・時刻統計 | r01 | 0.7500 | — |" in text
    with pytest.raises(FileExistsError):
        paper.export(folder.parent, destination)


@pytest.mark.parametrize("field,invalid", [
    ("raw_checked", False), ("hourly_checked", False), ("difference", 1), ("hours_per_model", 8),
])
def test_reject_inconsistent_verification(folder, field, invalid):
    path = folder / "verification.json"
    write_json(path, dict(read_json(path), **{field: invalid}))
    with pytest.raises(ValueError):
        paper.panels(folder)


def test_reject_a_changed_method_or_repeated_rows(folder):
    intervals = paper.read_csv(folder, "intervals")
    means = paper.read_csv(folder, "primary_runs_mean")
    with pytest.raises(ValueError, match="one row"):
        paper.validate(folder, intervals, means + [means[0]])
    means[-1]["variant"] = "r02"
    with pytest.raises(ValueError, match="variant"):
        paper.validate(folder, intervals, means)


def test_rounding_does_not_decide_the_verdict():
    assert paper.signed(0.049999) == "+5.00"
    assert paper.signed(-0.0129) == "−1.29"
    with pytest.raises(ValueError):
        paper.show(float("nan"))
