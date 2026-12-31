"""Check the algebra and pairing of input by topology effects."""

import numpy as np
import pytest

from experiments.anormal_1101.freeze import check_cells
from experiments.anormal_1101.scoring import input_by_topology
from experiments.anormal_1101.uncertainty import interaction


def test_constant_two_by_two_matches_simple_gaps():
    def counts(n):
        # Precision and recall both n/100, hence F1 n/100.
        return np.broadcast_to([n, 100 - n, 100 - n, n], (3, 12, 1, 3, 4))

    rows = interaction(counts(80), counts(60), counts(68), counts(55), replicates=157)
    assert [r["scope"] for r in rows] == ["macro", "short", "medium", "long"]
    for row in rows:
        assert row["proposal_gain"] == pytest.approx(0.20)
        assert row["control_gain"] == pytest.approx(0.13)
        assert row["gap_augmented"] == pytest.approx(0.12)
        assert row["gap_base"] == pytest.approx(0.05)
        assert all(row[k] == pytest.approx(0.07) for k in ("difference", "lo", "hi"))


def test_same_paired_gain_has_exactly_zero_interval():
    rng = np.random.default_rng(195)
    a, b = rng.integers(1, 24, size=(2, 3, 12, 11, 3, 4))
    for row in interaction(a, b, a, b, replicates=232):
        assert abs(row["difference"]) + abs(row["lo"]) + abs(row["hi"]) < 1e-13


def test_require_all_neural_combinations_but_use_statistic_once():
    plan = dict(
        interactions=[dict(name="delta", base="old", augmented="new", control="weekday", seeds=[37, 73])]
    )
    roster = [
        dict(method=m, variant=v, seed=s)
        for m in ("independent", "weekday")
        for v in ["old", "new"]
        for s in ([0] if m == "weekday" else [37, 73])
    ]
    check_cells(plan, roster)
    data = {(r["method"], r["variant"], r["seed"]): np.ones((2, 3, 3, 4), int) for r in roster}
    assert all(row["difference"] == 0 for row in input_by_topology(plan, data))
    with pytest.raises(ValueError, match="Missing locked"):
        check_cells(plan, roster[1:])
    with pytest.raises(ValueError, match="Missing locked"):
        check_cells(plan, roster[:-1])
    plan["interactions"][0]["seeds"] = [37, 37]
    with pytest.raises(ValueError, match="duplicate"):
        check_cells(plan, roster)
