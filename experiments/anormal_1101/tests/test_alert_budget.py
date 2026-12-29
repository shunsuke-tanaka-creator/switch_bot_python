"""Check the empirical CDF against a direct enumeration over raw hours."""

from itertools import product

import numpy as np
import pytest

from experiments.anormal_1101.alert_budget import study, thresholds


def brute(y, scores, grid):
    # Enumerate descending thresholds. Derive every utility and constraint from counts.
    quiet = ~y.any(axis=2)
    for candidate in product(grid[::-1], repeat=3):
        pred = scores >= np.array(candidate)
        tp = (y & pred).sum(1)
        f1 = 2 * tp / np.maximum(1, y.sum(1) + pred.sum(1))
        rates = (pred.any(2) & quiet).sum(1) / quiet.sum(1)
        yield candidate, f1, rates


def test_complete_grid_constraints_and_objective_match_enumeration():
    rng = np.random.default_rng(95)
    y = rng.random((4, 91, 3)) < [0.1, 0.23, 0.4]
    grid = np.array([0.2, 0.5, 0.8, 1.01], np.float32)
    scores = rng.choice(np.r_[grid[:-1], np.float32(0), np.float32(1)], y.shape)
    scores[0, :, 0] = scores[0, :, 1]  # Overlap prevents summing marginal FPRs.
    y[1, :, 2] = False
    caps = (0, 10, 35, 60, 100)
    decisions = thresholds.fit(y, scores, cuts=grid, caps=caps)
    raw = list(brute(y, scores, grid))
    candidates = np.array([c for c, _, _ in raw])
    utility = np.array([f for _, f, _ in raw])
    costs = np.array([f for _, _, f in raw])
    mean = utility.mean(1)
    for cap in caps:
        for rule in thresholds.RULES:
            actual = decisions[rule, cap]
            for i in range(len(y)):
                if rule == "personal":
                    reward = utility[:, i]
                elif rule == "shrink":
                    reward = (utility[:, i] + mean) / 2
                else:
                    reward = mean
                cost = {"pooled": costs.mean(1), "each": costs.max(1)}.get(
                    rule, costs[:, i]
                )
                valid = cost <= cap / 100 + 1e-12
                best = np.where(valid, reward.sum(1), -1).argmax()
                np.testing.assert_array_equal(actual[i], candidates[best])


def test_equal_scores_trigger_and_empty_horizons_break_ties_towards_silence():
    truth = np.zeros((1, 3, 3), bool)
    truth[0, 1, 0] = True
    score = np.zeros_like(truth, dtype=np.float32)
    score[0, 1, 0] = 0.5
    grid = np.array([0.3, 0.5, 1.01], np.float32)
    decisions = thresholds.fit(truth, score, cuts=grid, caps=(0,))
    for rule in thresholds.RULES:
        np.testing.assert_array_equal(decisions[rule, 0][0], grid[[1, 2, 2]])


def test_unknown_predecessors_and_switching_horizons_do_not_inflate_starts():
    y = np.zeros((2, 7, 3), bool)
    y[0, 3, 2] = True
    flags = np.zeros_like(y)
    flags[0, :3, 1] = flags[0, 2:4, 2] = flags[0, 4, 0] = True
    flags[0, 6, :] = flags[1, 1, 0] = True
    rate, starts = study.burden(y, flags)
    np.testing.assert_allclose(rate, [5 / 6, 1 / 7])
    np.testing.assert_allclose(starts, [1000 / 5, 1000 / 6])


def test_missing_calibration_denominator_and_bad_score_rejected():
    y = np.ones((5, 3), bool)
    s = np.zeros(y.shape, np.float32)
    with pytest.raises(ValueError, match="jointly normal"):
        thresholds.summaries(y, s, thresholds.CUTS)
    y[:] = False
    s[1, 0] = np.nan
    with pytest.raises(ValueError, match="Expected binary"):
        thresholds.summaries(y, s, thresholds.CUTS)


def test_existing_result_cannot_be_silently_replaced(tmp_path):
    p = tmp_path / "seal.json"
    study.fix(p, {"frozen": 1})
    study.fix(p, {"frozen": 1})
    with pytest.raises(ValueError):
        study.fix(p, {"frozen": 2})
    study.save(tmp_path, "report.csv", [{"value": 6}])
    with pytest.raises(ValueError):
        study.save(tmp_path, "report.csv", [{"value": 7}])
