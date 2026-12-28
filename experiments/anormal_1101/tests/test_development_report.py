"""Development selection reuses counts while excluding reserved seeds."""

import numpy as np
import pytest

from experiments.anormal_1101.common import (
    CAL_END,
    DEV_END,
    PEOPLE,
    PROTOCOL,
    write_json,
)
from experiments.anormal_1101.development_report import (
    compact,
    intervals,
    leave_out,
    load_counts,
)
from experiments.anormal_1101.network import MODES
from experiments.anormal_1101.trial import experiment_folder
from experiments.anormal_1101.uncertainty import f1_values


def _write(root, name, method, tp, seed, positives=100, change=0.0):
    counts = np.zeros((len(PEOPLE), 3, 4), dtype=int)
    counts[..., 0] = np.asarray(tp)[:, None]
    counts[..., 1] = 100 - counts[..., 0]
    counts[..., 2] = positives - counts[..., 0]
    counts[..., 3] = DEV_END - CAL_END - counts.sum(-1)
    data = {
        "variant": name,
        "method": method,
        "seed": seed,
        "parameters": 120,
        "train_s": 100,
        "dev": {"counts": counts.tolist(), "macro": f1_values(counts).mean() + change},
    }
    folder = experiment_folder(root, name, method, seed)
    folder.mkdir(exist_ok=True, parents=True)
    write_json(folder / "result.json", data)


def _data(root):
    for method in MODES:
        for seed in [0] if method == "weekday" else PROTOCOL["development_seeds"]:
            _write(root, "a", method, [60] * len(PEOPLE), seed)
            tp = [84] + [59] * (len(PEOPLE) - 1) if method == "independent" else [55] * len(PEOPLE)
            _write(root, "b", method, tp, seed)
    # Even a perfect extra seed is not allowed to improve candidate b.
    _write(root, "b", "single", [100] * len(PEOPLE), 211)
    return {
        "eligible": {key: ["a", "b"] for key in MODES},
        "expected_winners": {**dict.fromkeys(MODES, "a"), "independent": "b"},
    }


def test_selected_intervals_mix_designs_and_reselect_by_other_people(tmp_path):
    groups, selected, ranking = load_counts(tmp_path, _data(tmp_path))
    out = compact(intervals(groups, selected))
    assert out["single"]["estimate"] == pytest.approx(0.6)
    assert out["independent-best"]["estimate"] == pytest.approx((24 - 11) / 1200)
    assert out["weekday"]["seeds"] == 1
    rows = [r for r in leave_out(groups, ranking) if r["method"] == "independent"]
    assert rows[0]["omitted"] == PEOPLE[0]
    assert rows[0]["selected"] == "a" and rows[0]["omitted_score"] == pytest.approx(0.6)
    assert rows[1]["selected"] == "b" and rows[1]["omitted_score"] == pytest.approx(0.59)


def test_reconstruction_requires_correct_counts_and_common_targets(tmp_path):
    plan = _data(tmp_path)
    _write(tmp_path, "b", "weekday", [55] * len(PEOPLE), 0, change=0.003)
    with pytest.raises(ValueError, match="counts"):
        load_counts(tmp_path, plan)
    _write(tmp_path, "b", "weekday", [55] * len(PEOPLE), 0, positives=101)
    with pytest.raises(ValueError, match="positives"):
        load_counts(tmp_path, plan)
