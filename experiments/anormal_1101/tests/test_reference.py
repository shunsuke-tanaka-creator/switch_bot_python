import numpy as np
import pytest

from experiments.anormal_1101.reference import SPAN, WEEK, recenter


@pytest.mark.parametrize("first", [1, 5, 49])
def test_lagged_reference_uses_only_supported_weekday_observations(first):
    n = 70 * WEEK
    z = np.full((2, n, 6), 1, dtype=np.float32)
    z[1, :, :2] = 3
    z[0, :WEEK, 4] = 0
    old = z.copy()
    out = recenter(z, first)
    m = first * WEEK
    np.testing.assert_allclose(out[0, m, :2], [1, 1 - 1 / 5])
    np.testing.assert_allclose(out[0, m + WEEK, :2], [1 - 1 / 5, 1 - 2 / 6])
    np.testing.assert_allclose(out[1, m, :2], [3 - 3 / 5] * 2)
    np.testing.assert_allclose(out[1, -1, :2], [3 - 3 * SPAN / (SPAN + 4)] * 2)
    assert (out[0, :WEEK, 0] == 0).all()
    assert np.array_equal(out[:, :, 2:4], np.abs(out[:, :, :2]))
    assert np.array_equal(z, old)
    assert np.array_equal(z[:, :, 4:], out[:, :, 4:])
    offset = 4 * WEEK
    sliced = recenter(z[:, offset:], first)
    pad = (SPAN + first - 1) * WEEK
    np.testing.assert_array_equal(sliced[:, pad:], out[:, offset + pad :])
    z[0, m + 1 :] = 0
    z[1] = 0
    np.testing.assert_array_equal(recenter(z, first)[0, : m + 1], out[0, : m + 1])


@pytest.mark.parametrize("gap", [0, 1, 5, 49])
@pytest.mark.parametrize("width", [24, 72, 168])
def test_history_at_branch_matches_past_uninterrupted_history(gap, width):
    from experiments.anormal_1101.windows import Windows, pooled_lookback, pooled_views

    cfg = Windows(rhythm=True, pooled=True, pool_hours=width, anchor_gap=gap)
    rng = np.random.default_rng(12028)
    known = rng.random((2, WEEK * 70, 3)) < 0.65
    value = (rng.normal(size=known.shape) * known).astype(np.float16)
    x = np.concatenate((value, np.abs(value), known), -1)
    size = 2 * WEEK
    complete = pooled_views(x, cfg, size)
    prefix_and_branch = x[:, -size - pooled_lookback(cfg) :]
    incremental = pooled_views(prefix_and_branch, cfg, size)
    for a, b in zip(complete, incremental):
        np.testing.assert_array_equal(a, b)
    x[:, -1] = 0
    modified = pooled_views(x, cfg, size)
    for a, b in zip(complete, modified):
        np.testing.assert_array_equal(a[:, :-1], b[:, :-1])
