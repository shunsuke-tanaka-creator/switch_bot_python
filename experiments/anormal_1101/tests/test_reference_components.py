import numpy as np
import pytest

from experiments.anormal_1101 import reference_components as components
from experiments.anormal_1101 import rhythm
from experiments.anormal_1101.common import PEOPLE


def make_stats():
    rng = np.random.default_rng(91)
    stats = rng.uniform(-1, 1, (len(PEOPLE), 168, 2, len(rhythm.MEASURES))).astype("f4")
    stats[:, :, 1] = 1
    return stats


def test_level_and_weekly_variation_are_disjoint():
    stats = make_stats()
    profiles = components.decompose(stats)
    assert set(profiles) == set(components.CELLS)
    for key, data in profiles.items():
        np.testing.assert_array_equal(data[:, :, 1], stats[:, :, 1])
        mean = profiles["self" if key in ("self", "shape") else "peers"][:, :, 0].mean(
            1, dtype=float
        )
        var = profiles["peers" if key in ("shape", "peers") else "self"][
            :, :, 0
        ].astype(float)
        np.testing.assert_allclose(data[:, :, 0].mean(1, dtype=float), mean, atol=1e-7)
        np.testing.assert_allclose(
            data[:, :, 0] - mean[:, None], var - var.mean(1, keepdims=True), atol=1e-7
        )


def test_population_size_matched_donor_offsets_are_not_forecast_rows():
    stats = make_stats()
    stats[:, :, 0] = np.arange(len(PEOPLE))[:, None, None]
    rows = {
        item["rule"]: item
        for item in components.offsets(stats)
        if item["measure"] == "all"
    }
    assert len(rows) == 7
    assert all(rows[k]["mean"] == 0 for k in ("self", "shape", "clock"))
    assert rows["peers"]["mean"] == rows["level"]["mean"] == 1
    assert rows["any_two"]["mean"] == pytest.approx(
        np.mean(
            [
                abs((j + k) / 2 - i)
                for i in range(12)
                for j in range(12)
                for k in range(j + 1, 12)
                if j != i and k != i
            ]
        )
    )
    assert "any_two" not in components.CELLS


def test_interaction_order_and_guards(tmp_path):
    with pytest.raises(ValueError, match="primary"):
        components.run(tmp_path, "test")
    cells = {}
    for method, seed, _ in components.job_list():
        for rule in components.CELLS:
            score = {"self": 0.8, "level": 0.5, "shape": 0.7, "peers": 0.35}[rule]
            cells[method, rule, seed] = np.tile(
                np.rint([100 * score, 100 * (1 - score), 100 * (1 - score), 0]),
                (12, 1, 3, 1),
            )
    for r in components.interaction(cells):
        assert r["first_alone"] == pytest.approx(-0.3)
        assert r["second_alone"] == pytest.approx(-0.1)
        assert r["difference"] == pytest.approx(-0.05)
