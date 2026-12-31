"""Paired truncation and change-rate checks for a score-side probe."""

import numpy as np
import pytest

from experiments.anormal_1101.duration_probe import periods, rows, visible


def test_original_observations_are_not_changed():
    series = (np.ones((5, 12, 1)), np.zeros((5, 24, 1)), np.arange(140).reshape(5, 28, 1))
    batch = {"x": series, "signals": tuple(x + 1000 for x in series), "person": np.arange(5)}
    out = visible(batch, 4)
    assert out["x"][0] is batch["x"][0] and out["signals"][1] is batch["signals"][1]
    assert out["person"] is batch["person"]
    np.testing.assert_array_equal(out["x"][2], batch["x"][2][:, 24:])
    np.testing.assert_array_equal(out["signals"][2] - 1000, out["x"][2])
    assert batch["x"][2].shape == (5, 28, 1)
    with pytest.raises(ValueError):
        visible(batch, 29)
    with pytest.raises(ValueError):
        visible(dict(batch, signals=out["signals"]), 3)


def test_missing_ages_and_equal_person_weights():
    y = np.zeros((3, 48, 3), bool)
    y[0, 1:25, 2] = True
    y[1, -2:, 2] = True
    p = np.zeros_like(y, float)
    p[1, -2:, 2] = 0.5
    base = np.zeros_like(y, float)
    results = list(rows(y, list(periods(y)), p, base, 0.5))
    by_age = {(r["phase"], r["first_day"]): r for r in results[3:]}
    r = by_age["start", 1]
    assert (r["n"], r["people"], r["alert_rate"], r["change_rate"]) == (26, 2, 0.5, 0.5)
    assert by_age["start", 2]["alert_rate"] is None
    assert by_age["end", 1]["n"] == 23
    assert results[2]["f1"] == pytest.approx(1 / 3)
    assert results[2]["macro"] == pytest.approx(1 / 9)
