import numpy as np
import pytest

from experiments.anormal_1101.cadence import diagnostics as d
from experiments.anormal_1101.cadence import reports


def test_radius_uses_simultaneous_paired_not_independent_draws():
    differences = np.random.default_rng(2).uniform(-0.1, 0.1, (6, 3, 12, 7))
    weights = d.rc.paired_weights(128)
    simple = []
    for w in weights:
        scores = (differences * w.reshape(12, 7)).sum((2, 3))
        simple.append(np.abs(scores - differences.mean((2, 3))).max())
    expected = np.quantile(simple, 0.95)
    assert d.half_width(differences, weights) == pytest.approx(expected)
    duplicate = np.repeat(differences, 3, axis=0)
    assert d.half_width(duplicate, weights) == pytest.approx(expected)
    with pytest.raises(ValueError):
        d.half_width(differences[:, :2], weights)


def test_interval_labels_match_generator_at_every_boundary():
    groups = list(d.exposures())
    d.validate_partition(groups)
    by_key = {k: v for _, k, v in groups}
    total = (13 * 28 + 1) * 24
    assert by_key["first_block"][0].sum() == 28 * 24
    assert by_key["days_1_2"][0].sum() == (12 * 2 + 1) * 24
    assert by_key["days_3_7"][0].sum() == 12 * 5 * 24
    assert by_key["days_8_28"][0].sum() == 12 * 21 * 24
    assert by_key["days_1_2"][0, -1]
    with pytest.raises(ValueError):
        d.validate_partition(groups[:-1])
    values = sum(float(k) * v for name, k, v in groups if name == "retention")
    for i, pid in enumerate(d.rc.PEOPLE):
        rate = reports.rates(pid, "test", "changing", total * 12)
        np.testing.assert_array_equal(rate, np.repeat(values[i], 12))


def test_within_slice_f1_retains_negative_only_people():
    y = np.zeros((3, 4, 3), bool)
    y[0, 0, 0] = True
    y[2] = True
    mask = np.ones((3, 4), bool)
    mask[2] = False
    hits = np.stack((y, y))
    hits[1, 0, 0] = False
    hits[1, 1, 1:3] = True
    meta, row = d.summarize(y, mask, hits)
    assert (meta["hours"], meta["people"], meta["short_people"]) == (8, 2, 1)
    assert row["short"] == 0.25
    assert row["macro"] == pytest.approx(1 / 12)
    assert row["any_fpr"] == 0.125
    with pytest.raises(ValueError):
        d.summarize(y, ~np.ones_like(mask), hits)
