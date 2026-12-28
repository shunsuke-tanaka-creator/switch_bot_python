"""Joint bands use shared seeds and take extrema over all rows and controls."""

import numpy as np
import pytest

from experiments.anormal_1101.common import PEOPLE, PROTOCOL
from experiments.anormal_1101.condition_bands import (
    CONTROLS,
    LEVELS,
    MODES,
    Row,
    joint,
    measures,
    partition,
)


def _example(k, n=3):
    a = np.random.default_rng(k).uniform(size=(4, 3, n))
    a[MODES.index("weekday")] = a[MODES.index("weekday"), 0]
    return Row("pattern", str(k), "macro", n, n * 5, a)


@pytest.mark.parametrize("stratify", [False, True])
def test_common_half_width_covers_all_direct_comparisons(stratify):
    rows = [_example(k) for k in (37, 58)]
    reps = 301
    table = list(joint(rows, n=reps, separate_people=stratify))
    rng = np.random.default_rng(PROTOCOL["bootstrap"]["seed"])
    draws = [rng.integers(3, size=(reps, 3)) for _ in range(2 if stratify else 1)]
    seeds = rng.integers(3, size=(reps, 3))
    maxima = np.zeros(reps)
    for i, r in enumerate(rows):
        for control in CONTROLS:
            delta = r.values[MODES.index("independent")] - r.values[MODES.index(control)]
            direct = delta[seeds[:, :, None], draws[i if stratify else 0][:, None, :]].mean((1, 2))
            maxima = np.maximum(maxima, abs(direct - delta.mean()))
    width = np.quantile(maxima, 0.95)
    for record in table:
        assert record["comparisons"] == 6
        assert record["joint_lo"] == pytest.approx(record["difference"] - width)
        assert record["joint_hi"] == pytest.approx(record["difference"] + width)
        assert record["difference"] == pytest.approx(record["independent"] - record["reference"])
    for level in ("37", "58"):
        selected = [r for r in table if r["level"] == level]
        assert selected[-1]["contrast"] == "independent-best"
        assert selected[-1]["joint_lo"] == min(r["joint_lo"] for r in selected[:-1])
        assert selected[-1]["joint_hi"] == min(r["joint_hi"] for r in selected[:-1])


def test_sparse_observation_group_is_listed_without_changing_the_other_denominators():
    patterns = [_example(i) for i in range(4)]
    rows = [
        Row(k, str(i), "macro", 2, 300, _example(i, len(PEOPLE)).values)
        for k, n in LEVELS.items()
        for i in range(n)
    ]
    last = rows[-1]
    rows[-1] = Row(last.group, last.level, last.scope, 2, 60, _example(4, 5).values)
    ps, settings, membership = partition(patterns + rows)
    assert len(ps) == 4 and len(settings) == sum(LEVELS.values()) - 1
    assert membership[-1]["table"] == "not_all_participants_represented"
    assert membership[-1]["people"] == 5 and membership[-1]["positive_people"] == 2
    with pytest.raises(ValueError, match="roster"):
        partition(patterns + rows[:-1])


def test_scores_include_zero_positives_and_reject_seed_variance_in_statistics():
    counts = np.zeros((4, 3, 3, 3, 4), int)
    counts[:, :, 0, :, 0] = 1
    counts[:, :, 1, 0, 0] = 1
    counts[:, :, 2, :, 3] = 1
    macro, short, medium, _ = measures(counts)
    assert macro[2] == 1 and short[2] == 2 and medium[2] == 1
    assert macro[1].mean() == pytest.approx(4 / 9)
    row = _example(2)
    row.values[MODES.index("weekday"), 1, 0] = 8
    with pytest.raises(ValueError, match="deterministic"):
        list(joint([row]))
