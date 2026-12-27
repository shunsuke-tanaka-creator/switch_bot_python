"""Orthogonal time factors and carry-in to new chronological partitions."""

import numpy as np
import pytest

from experiments.anormal_1101.windows import Windows, pooled_innovations


def test_lags_are_independent_of_phase_except_in_original_joint_treatment():
    assert not Windows().phase_enabled
    assert Windows(annual=True).phase_enabled
    for lags in (True, False):
        for calendar in (True, False):
            win = Windows(annual=lags, calendar=calendar)
            assert win.phase_enabled == calendar
            h, d = win.offsets()
            assert len(h) == 24 and len(d) == 28 + 16 * int(lags)
            assert d.min() == 0 and d.max() == 24 * (378 if lags else 27)


@pytest.mark.parametrize("width", [24, 72, 168])
def test_preceding_hours_match_contiguous_partition(width):
    rng = np.random.default_rng(77)
    x = rng.normal(size=(2, 1800, 6)).astype(np.float32)
    x[:, :, 4:] = x[:, :, 4:] > 0
    x[0, 1000:1250, 4:] = 0
    ref = pooled_innovations(x, width)
    pad = 24 * 9
    origin = 1300
    end = x[:, origin - pad - (width - 1) :]
    replay = pooled_innovations(end, width)[:, width - 1 :]
    np.testing.assert_array_equal(replay, ref[:, origin - pad :])
    assert not ref[0, 1200].any()
    x[:, origin + 3 :] = 0
    np.testing.assert_array_equal(ref[:, : origin + 3], pooled_innovations(x, width)[:, : origin + 3])
    with pytest.raises(ValueError):
        pooled_innovations(x, 0)
    with pytest.raises(ValueError):
        Windows(rhythm=False, pooled=False, pool_hours=72)
