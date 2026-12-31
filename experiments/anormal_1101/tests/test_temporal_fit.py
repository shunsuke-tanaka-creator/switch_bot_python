import numpy as np
import pytest

from experiments.anormal_1101.temporal_fit import change_weight, recent_context


def test_weight_starts_at_flip_and_preserves_class_mass():
    labels = np.zeros((3, 250, 3), bool)
    labels[0, 48:146, 2] = True
    labels[1, :, 2] = True
    labels[2, :, 0] = True
    w = change_weight(labels, 3)
    assert np.all(w[:, :, :2] == 1)
    assert np.all(w[1:] == 1)
    assert w[0, 47, 2] < w[0, 146, 2] > w[0, 147, 2] > w[0, 240, 2]
    assert w[0, 48, 2] > w[0, 49, 2] > w[0, 145, 2]
    for state in [False, True]:
        values = w[0, labels[0, :, 2] == state, 2]
        assert values.mean() == pytest.approx(1)
    assert np.all(change_weight(labels, 0) == 1)
    with pytest.raises(ValueError):
        change_weight(labels, -0.1)


def test_series_are_cropped_in_sync_without_rewriting_inputs():
    values = np.arange(2 * 28 * 3).reshape(2, 28, 3)
    batch = dict(x=(values, values, values), signals=(values, values, -values))
    rng = np.random.default_rng(3713)
    state = rng.bit_generator.state
    assert recent_context(batch, rng, 0) == 28 and rng.bit_generator.state == state
    k = recent_context(batch, rng, 1)
    assert k in (2, 4, 7, 14)
    for name, sign in [("x", 1), ("signals", -1)]:
        a, b, c = batch[name]
        assert a is values and b is values
        np.testing.assert_array_equal(c, sign * values[:, -k:])
    with pytest.raises(ValueError):
        recent_context(batch, rng, float("nan"))
