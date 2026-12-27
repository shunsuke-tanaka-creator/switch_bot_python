import numpy as np
import pytest

from experiments.anormal_1101.scoring import ablate, input_by_topology
from experiments.anormal_1101.uncertainty import simultaneous


def test_shared_draws_and_maximum_centered_effect():
    effects = np.random.default_rng(14).uniform(-0.5, 0.5, size=(4, 3, 5))
    seed = 123
    rng = np.random.default_rng(seed)
    p = rng.integers(0, 5, (1000, 5))
    s = rng.integers(0, 3, (1000, 3))
    draws = effects[:, s[:, :, None], p[:, None, :]].mean((-1, -2))
    expected = np.quantile(np.abs(draws - effects.mean((1, 2))[:, None]).max(0), 0.95)
    width = simultaneous(effects, seed=seed, replicates=1000)
    assert width == pytest.approx(expected, abs=1.0e-12)
    assert width >= simultaneous(effects[:2], seed=seed, replicates=1000)
    assert simultaneous(effects * 0) == 0
    with pytest.raises(ValueError):
        simultaneous(effects[0])


def test_distinct_families_exclude_primary_and_repeat_only_the_statistic():
    counts = {}
    rng = np.random.default_rng(14)
    for name in ("first", "second", "third"):
        for method, seeds in (("independent", [37, 73, 127]), ("weekday", [0])):
            for seed in seeds:
                counts[method, name, seed] = rng.integers(0, 9, (5, 10, 3, 4))
    plan = dict(
        contrasts=[
            dict(name=v, full=["independent", v], reduced=["weekday", v])
            for v in ("first", "second", "third")
        ],
        interactions=[
            dict(name=v, control="weekday", base="first", augmented=v) for v in ("second", "third")
        ],
    )
    contrasts = ablate(plan, counts)
    interactions = input_by_topology(plan, counts)
    assert all(r["joint_n"] == 3 for r in contrasts)
    assert len(interactions) == 8
    for row in interactions:
        if row["scope"] == "macro":
            assert row["joint_n"] == 2
            assert row["joint_lo"] <= row["difference"] <= row["joint_hi"]
        else:
            assert row["joint_lo"] is None and row["joint_hi"] is None


def test_factorial_effects_keep_the_sign_and_distinguish_deterministic_seeds():
    from experiments.anormal_1101.freeze import check_cells
    from experiments.anormal_1101.network import MODES
    from experiments.anormal_1101.scoring import factorial_effects

    counts = {}
    plan = dict(factorials=[])
    work = []
    for m in MODES:
        plan["factorials"].append(
            dict(
                name="levels_" + m,
                method=m,
                both="11",
                first_only="10",
                second_only="01",
                neither="00",
                first="A",
                second="B",
            )
        )
        for seed in [0] if m == "weekday" else [37, 73, 127]:
            for v, correct in (("00", 1), ("01", 4), ("10", 3), ("11", 8)):
                counts[m, v, seed] = np.broadcast_to(
                    [correct, 10 - correct, 10 - correct, correct], (6, 1, 3, 4)
                )
                work.append(dict(method=m, variant=v, seed=seed))
    check_cells(plan, work)
    plan["factorials"][-1]["seeds"] = [0]
    check_cells(plan, work)
    with pytest.raises(ValueError, match="Missing locked"):
        check_cells(plan, work[:-1])
    out = factorial_effects(plan, counts)
    assert len(out) == 16
    for r in out:
        assert r["first_alone"] == pytest.approx(0.2)
        assert r["second_alone"] == pytest.approx(0.3)
        assert r["first_with_second"] == pytest.approx(0.4)
        assert r["second_with_first"] == pytest.approx(0.5)
        assert r["difference"] == pytest.approx(0.2)
        if r["scope"] == "macro":
            assert r["joint_n"] == (1 if r["method"] == "weekday" else 3)
            assert r["joint_lo"] == pytest.approx(0.2)
