"""Score calibration must stay causal and independent of the registered verdict."""

import json

import numpy as np
import pytest

from experiments.anormal_1101 import score_history as history
from experiments.anormal_1101.common import VERSION
from experiments.anormal_1101.metrics import choose_thresholds


def test_exact_lag_windows_same_day_and_same_week_are_exclusive_and_shrunk():
    x = np.arange(2 * 1780 * 3, dtype=float).reshape(2, 1780, 3)
    h = history.history(x)
    np.testing.assert_array_equal(h[:, :, 0], x)
    assert np.all(h[:, 0, 1:] == 0)
    for t in (1, 5, 6, 24, 165, 168, 500, 672, 1300, 1750):
        for j, w in enumerate(history.WINDOWS, 1):
            np.testing.assert_array_equal(h[:, t, j], x[:, max(t - w, 0) : t].mean(1))
        for pos, stride, width in ((-2, 24, 7), (-1, 168, 8)):
            indices = list(range(t - stride, -1, -stride))[:width]
            expected = x[:, indices].sum(1) / (4 + len(indices))
            np.testing.assert_allclose(h[:, t, pos], expected)


def test_history_has_no_information_from_the_future_or_the_other_participant():
    rng = np.random.default_rng(205)
    x = rng.normal(size=(3, 1430, 3))
    a = history.history(x)
    x[:, 825:, :] = -148
    x[1] = 3
    b = history.history(x)
    np.testing.assert_array_equal(a[[0, 2], :825], b[[0, 2], :825])
    np.testing.assert_array_equal(a[[0, 2], 825, 1:], b[[0, 2], 825, 1:])
    for name, width in zip(history.LEARNED, history.DIM, strict=True):
        for k, mat in enumerate(history.matrices(a, name)):
            assert mat.shape == (3 * 1430, width)
            col = k if name in ("mixed", "personal") else 0
            np.testing.assert_array_equal(mat[:, col], a[:, :, 0, k].ravel())
    for j in range(3):
        x = a.copy()
        x[:, :, :, j] += 2
        for name in ("point", "own"):
            left, right = history.matrices(a, name), history.matrices(x, name)
            np.testing.assert_array_equal(left[(j + 1) % 3], right[(j + 1) % 3])


def test_quarter_split_keeps_regression_independent_of_second_quarter_and_portable():
    rng = np.random.default_rng(101)
    p = rng.uniform(size=(2, 181 * 24, 3)).astype("f4")
    truth = rng.uniform(size=p.shape) < p**2
    cut = choose_thresholds(truth, p)[0].tolist()
    model = history.calibrate(truth, p, cut)
    changed = truth.copy()
    changed[:, history.FIRST :] ^= True
    alternative = history.calibrate(
        changed, p, choose_thresholds(changed, p)[0].tolist()
    )
    for k in ("center", "scale", "weights"):
        assert model[k] == alternative[k]
    assert (
        model["cuts"]["recent"]
        == choose_thresholds(truth[:, history.FIRST :], p[:, history.FIRST :])[
            0
        ].tolist()
    )
    assert model["cuts"]["recent"] != alternative["cuts"]["recent"]
    restored = json.loads(json.dumps(model, allow_nan=False))
    new = rng.uniform(size=(2, 256, 3)).astype("f4")
    baseline = dict(history.decisions(new, restored))
    assert tuple(baseline) == history.RULES
    np.testing.assert_array_equal(baseline["raw"], new >= np.array(cut, np.float32))
    for name, flags in history.decisions(new[:, :103], model):
        np.testing.assert_array_equal(baseline[name][:, :103], flags)
    for name, params in restored["weights"].items():
        assert len(params) == 3
        for param in params:
            assert len(param["coef"]) == history.DIM[history.LEARNED.index(name)] + 1
            assert param["gradient"] <= 2e-5
    with pytest.raises(ValueError, match="calibration"):
        history.calibrate(truth, p[:, :2000], cut)


def test_bounds_and_refuse_retraining_when_final_exists(tmp_path):
    for bad in (np.nan, 1.3, -1):
        with pytest.raises(ValueError, match="probabilities"):
            history.logits(np.full((1, 5, 3), bad))
    np.testing.assert_allclose(
        history.logits([[[0, 0.5, 1]]]), [[[-8, 0, 8]]], atol=1e-10
    )
    with pytest.raises(ValueError, match="both classes"):
        history.logistic(np.ones((10, 3)), np.ones(10, bool))
    (tmp_path / "corpus" / VERSION / "replication").mkdir(parents=True)
    for pilot in (True, False):
        with pytest.raises(RuntimeError, match="after final"):
            history.lock(tmp_path, pilot)
        assert not history.policy_file(tmp_path, pilot).exists()
