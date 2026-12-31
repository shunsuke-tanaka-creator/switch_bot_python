import numpy as np
import pytest

from experiments.anormal_1101 import decision
from experiments.anormal_1101.common import VERSION
from experiments.anormal_1101.metrics import choose_thresholds
from experiments.anormal_1101.network import MODES
from experiments.anormal_1101.scoring import add_intervals, save_rows
from experiments.anormal_1101.uncertainty import comparisons


def test_filter_has_no_lookahead_or_mixing_and_matches_scalar_recurrence():
    p = np.random.default_rng(0).random((3, 109, 3), dtype=np.float32)
    values = decision.candidates(p)
    np.testing.assert_array_equal(values[0], p)
    for k, half in enumerate(decision.HALF_LIFE):
        a = 2 ** (-1 / half)
        state = float(p[0, 0, k])
        for t, x in enumerate(p[0, :, k]):
            for array, c in zip(values, decision.COEFFICIENT):
                assert array[0, t, k] == pytest.approx(np.clip(x + c * (x - state), 0, 1), abs=2e-7)
            state = a * state + (1 - a) * float(x)
    other = p.copy()
    other[1:] = 0
    other[0, 22:] = 1
    for value, changed in zip(values, decision.candidates(other)):
        np.testing.assert_array_equal(value[0, :22], changed[0, :22])
    with pytest.raises(ValueError):
        decision.candidates(np.full((2, 1, 3), np.nan))


def test_exact_ties_prefer_unfiltered_and_all_choices_are_causal():
    p = np.full((4, 100, 3), 0.75, np.float32)
    y = np.ones_like(p, dtype=bool)
    conf = decision.calibrate(y, p)
    assert conf["chosen"] == [0, 0, 0]
    assert conf["cuts"][0] == [0.75] * 3
    p[:, 40:] = 0
    conf["chosen"] = [2, 1, 0]
    flags = decision.decisions(p, conf)
    for k, rule in enumerate(("accent", "smooth", "raw")):
        np.testing.assert_array_equal(flags["calibrated"][:, :, k], flags[rule][:, :, k])
    assert np.all(flags["raw"][:, :40])
    cut, _ = choose_thresholds(y, p)
    np.testing.assert_array_equal(cut, conf["cuts"][0])


def synthetic_panels(seeds, days=4):
    rng = np.random.default_rng(982)
    values = rng.integers(0, 17, size=(len(MODES), seeds, 12, days, 3, 4))
    values[MODES.index("weekday")] = values[MODES.index("weekday"), 0]
    counts = {}
    for i, method in enumerate(MODES):
        cells = values[i, : 1 if method == "weekday" else seeds].sum(axis=2)
        counts[method] = {rule: list(cells) for rule in decision.PROCEDURES}
    return values, counts


def test_paired_estimates_match_primary_method_and_cannot_duplicate_statistic():
    values, counts = synthetic_panels(3)
    rows = decision.describe(counts, "raw")
    compared = comparisons(values)
    for row in compared:
        key = (row["scope"], row["contrast"])
        if key not in rows:
            continue
        point, samples = rows[key]
        assert point == pytest.approx(row["estimate"])
        np.testing.assert_allclose(np.percentile(samples, [2.5, 97.5]), [row["lo"], row["hi"]])
    counts["weekday"]["raw"].append(counts["weekday"]["raw"][0])
    with pytest.raises(ValueError, match="Unpaired"):
        decision.describe(counts, "raw")


def test_arithmetic_average_is_one_estimator_and_resamples_people_only():
    _, counts = synthetic_panels(1)
    rows = list(decision.intervals(counts))
    assert len(rows) == 80
    assert all(x["change_lo"] == 0 == x["change_hi"] for x in rows)
    assert any(x["lo"] < x["hi"] for x in rows)


def test_primary_crosscheck_uses_participant_intervals_and_all_four_cases(tmp_path):
    from collections import defaultdict

    primary = tmp_path / "primary"
    primary.mkdir()
    a = defaultdict(list)
    out = []
    values, counts = synthetic_panels(3)
    for part, case in decision.CASES:
        add_intervals(a, values, part, case)
        for row in decision.intervals(counts):
            out.append(dict(part=part, condition=case, pool="individual", **row))
    save_rows(primary / "intervals.csv", a["intervals"])
    save_rows(tmp_path / "intervals.csv", out)
    decision.check_raw(tmp_path, primary)
    out[0]["estimate"] += 0.001
    save_rows(tmp_path / "intervals.csv", out)
    with pytest.raises(AssertionError):
        decision.check_raw(tmp_path, primary)


def test_cannot_create_cutoffs_after_a_heldout_branch_exists(tmp_path):
    (tmp_path / "corpus" / VERSION / "replication").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="before creating"):
        decision.lock_policy(tmp_path)
    assert not (tmp_path / decision.POLICY).exists()
