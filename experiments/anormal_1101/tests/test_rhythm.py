"""Signal extraction is invariant to a future suffix and never sees hidden states."""

import numpy as np
import pytest

from experiments.anormal_1101.features import COL, D
from experiments.anormal_1101.rhythm import (
    DIM,
    MEASURES,
    _movement,
    fit_baseline,
    measure,
    standardize,
    summarize,
    summary_views,
)
from research.data import F


def _observations(n=1):
    x = np.zeros((n, 12, F), np.float32)
    stats = np.stack((np.zeros(D), np.ones(D))).astype(np.float32)

    def put(name, vector):
        x[:, :, COL[name]] = vector
        x[:, :, COL[name] + D] = 1

    put("observed_session", 1)
    put("key_count", np.log1p(5))
    put("mean_interval", (3 * 0.2 + 3.2) / 4 / 60)
    put("max_interval", 3.2 / 60)
    put("pause_count", np.log1p(1))
    put("delete_count", np.log1p(1))
    put("steps", np.log1p(np.arange(n * 12).reshape(n, 12)))
    put("health_age", 0.04)
    return x, stats


def test_pace_does_not_treat_one_pause_as_typing():
    x, stats = _observations()
    x[0, 1, COL["pause_count"]] = np.log1p(2)
    x[0, 2, COL["max_interval"] + D] = 0
    x[0, 3, COL["observed_session"]] = 0
    y = measure(x, stats)
    assert np.exp(y[0, 0]) == pytest.approx(200, rel=1e-5)
    np.testing.assert_allclose(y[0, 1:3], np.sqrt([1 / 5, 1 / 4]))
    assert np.isnan(y[1:4, 0]).all()
    assert y[3, 4] == 0
    assert np.isnan(y[3, MEASURES.index("steps")])


def test_step_reset_and_unobserved_steps_are_not_motion():
    steps = np.arange(80, dtype=np.float32) * 10
    ok = np.ones(80, bool)
    ok[5:56] = False
    steps[60] = 0
    rate = _movement(steps, ok, 286)
    assert np.isnan(rate[[0, 2, 6, 56, 60]]).all()
    np.testing.assert_allclose(rate[[1, 3, 4, 57]], np.log1p(120))
    x, stats = _observations()
    x[0, 3, COL["health_age"]] = 0.4
    x[0, 2, D + COL["steps"]] = 0
    sig = measure(x, stats)
    assert np.isnan(sig[[0, 2, 3], MEASURES.index("walk_rate")]).all()
    assert sig[4, MEASURES.index("walk_rate")] == pytest.approx(np.log1p(12))


def test_missing_signals_stay_neutral_after_fitting():
    all_absent = np.full((672, len(MEASURES)), np.nan, np.float32)
    missing = all_absent.copy()
    missing[:, [5, 7, 8]] = 0.4
    y = standardize(missing, fit_baseline(all_absent, True))
    assert y.shape == (672, DIM)
    assert np.isfinite(y).all()
    assert np.sum(y[:, -len(MEASURES) :]) == 672 * 3
    assert (y[:, :5] == 0).all()
    np.testing.assert_array_equal(standardize(all_absent, fit_baseline(missing, False)), 0)


def test_reference_is_fit_on_prefix_and_uses_clock_offset():
    signal = np.arange(168 * 14, dtype=np.float32)[:, None] % 168
    stats = fit_baseline(signal[:2100], True)
    full = standardize(signal, stats)
    np.testing.assert_array_equal(standardize(signal[2113:], stats, 2113), full[2113:])
    assert not np.array_equal(standardize(signal[2113:], stats), full[2113:])


def test_suffix_cannot_change_input_and_year_boundary_uses_only_28h_pad():
    x, stats = _observations(24 * 5)
    # A mock clipping transform should not affect continuity at the split.
    x[:, :, COL["steps"]] = np.log1p(np.arange(x.shape[0] * 12).reshape(-1, 12) % 288)
    x[48:52, :, COL["steps"] + D] = 0
    split, pad = 72, 28
    full = summary_views(measure(x, stats))
    prefix = summary_views(measure(x[:split], stats))
    suffix = summary_views(measure(x[split - pad :], stats, split - pad))
    for name in full:
        rate = 12 if name == "micro" else 1
        np.testing.assert_allclose(prefix[name], full[name][: split * rate], equal_nan=True)
        np.testing.assert_allclose(suffix[name][pad * rate :], full[name][split * rate :], equal_nan=True)
    with pytest.raises(ValueError):
        summarize(measure(x, stats)[:-1], 288)


def test_no_text_or_hidden_truth_in_signal():
    x, stats = _observations()
    new = x.copy()
    for k in ("commit_chars", "text_chars"):
        new[..., [COL[k], COL[k] + D]] = 1
    new[..., 2 * D :] = 2.0
    np.testing.assert_allclose(measure(new, stats), measure(x, stats), equal_nan=True)


def test_daily_innovations_cannot_see_across_the_clock_or_person():
    from experiments.anormal_1101.windows import Windows, pooled_innovations

    with pytest.raises(ValueError):
        Windows(pooled=True)
    x = np.zeros((2, 96, 6), np.float16)
    x[0, 48, 0] = 3
    x[0, 48, 4] = 1
    x[0, 49, 0] = -1
    x[0, 49, 4] = 1
    x[0, :, 1] = 5  # Invalid channels must not contribute.
    base = pooled_innovations(x)
    assert not base[0, :48].any() and not base[1].any()
    assert not base[:, :, 1].any()
    np.testing.assert_allclose(base[0, 49], [np.sqrt(2), 0, np.sqrt(2), 0, 1, 0], atol=1e-3)
    np.testing.assert_array_equal(base[0, 72], [-1, 0, 1, 0, 1, 0])
    assert not base[0, 73:].any()
    np.testing.assert_array_equal(pooled_innovations(x[:, :56]), base[:, :56])
    np.testing.assert_array_equal(pooled_innovations(x[:, 56 - 23 :])[:, 23:], base[:, 56:])
