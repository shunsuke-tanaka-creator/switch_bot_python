"""Counterexamples for paired gaps, disagreement timings and source validation."""

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.anormal_1101.across_people import (
    PLAN,
    arms,
    capture,
    identifiers,
    panels,
)
from experiments.anormal_1101.across_people import analysis as a


def test_review_imports_and_roster():
    allowed = {"numpy", "argparse", "csv", "json", "pathlib", "hashlib", "__future__"}
    tree = ast.parse(Path(a.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not node.level and node.module in allowed
        if isinstance(node, ast.Import):
            assert all(n.name in allowed for n in node.names)
    assert len({p for v in PLAN["cohorts"] for p in identifiers(v)}) == 36
    for d, n in zip(["r39", "chosen"], [10, 22], strict=True):
        assert list(arms(d)) == list(a.roster(d))
        assert len(list(arms(d))) == n
        assert list(arms(d))[-1] == ("weekday", 0)
    with pytest.raises(ValueError):
        identifiers("1101-k1")


def test_phases_no_calendar_wrap_or_leakage_between_people():
    y = np.asarray([[1, 1, 1, 0, 0, 0, 1, 0, 1], [0, 0, 0, 1, 1, 0, 0, 0, 0]], bool)
    period = a.phases(np.repeat(y[:, :, None], 3, axis=2), [1, 2, 4])
    assert period[0, :, 0].tolist() == [0, 1, 1, 2, 3, 3, 0, 2, 0]
    assert period[0, :, 1].tolist() == [0, 0, 1, 2, 2, 3, 0, 2, 0]
    assert period[1, :, 1].tolist() == [3, 3, 3, 0, 0, 2, 2, 3, 3]
    assert period[1, :, 2].tolist() == [3, 3, 3, 0, 0, 2, 2, 2, 2]
    with pytest.raises(ValueError):
        a.phases(y[:, :, None], [0])


def test_cells_keep_all_hours_and_distinguish_independent_from_control():
    random = np.random.default_rng(73)
    y, ind, ctl = random.random((3, 4, 71, 3)) < 0.32
    period = a.phases(y, [1, 4, 24])
    counts = a.disagreements(period, ind, ctl)
    for i, k, p, c in np.ndindex(4, 3, 4, 4):
        assert counts[i, k, p, c] == np.sum(
            (period[i, :, k] == p)
            & (ind[i, :, k] == (c // 2))
            & (ctl[i, :, k] == (c % 2))
        )
    assert counts.sum() == y.size
    with pytest.raises(ValueError):
        a.disagreements(period[:2], ind, ctl)


def test_components_symmetry_zero_and_direction():
    g = np.random.default_rng(17)
    t1, t0, b1, b0 = g.integers(0, 10, size=(4, 6, 5))
    p = t0 + t1
    d = a.components(p, t1, b1, t0, b0)
    np.testing.assert_allclose(d, -a.components(p, t0, b0, t1, b1), rtol=0, atol=1e-14)
    expected = (
        a.f1(p, t1, b0) - a.f1(p, t0, b0) + a.f1(p, t1, b1) - a.f1(p, t0, b1)
    ) / 2
    np.testing.assert_allclose(d[..., 0], expected, rtol=0, atol=1e-14)
    assert a.f1(0, 0, 0) == 0
    np.testing.assert_array_equal(a.components(0, 0, 0, 0, 0), np.zeros(2))
    assert a.components(4, 2, 3, 1, 2)[0] > 0 and a.components(4, 2, 3, 1, 2)[1] < 0


def test_matched_draws_are_reused_as_joint_seed_and_person_indices():
    arr = np.random.default_rng(79).random((4, 2, 3, 4, 2))
    persons = np.array([[2, 1, 0], [1, 1, 1]], float) / 3
    seeds = np.array([[0, 1], [0.5, 0.5]])
    result = a.paired(arr, persons, seeds)
    np.testing.assert_allclose(result[0], arr.mean(axis=(1, 2)))
    np.testing.assert_allclose(result[1], arr[:, 1, [0, 0, 1]].mean(axis=1))
    np.testing.assert_allclose(result[2], result[0])
    with pytest.raises(ValueError):
        a.paired(arr, persons[:1], seeds)
    rng = np.random.default_rng(13)
    ix = np.random.default_rng(13).integers(5, size=(8, 5))
    np.testing.assert_array_equal(
        a.draws(rng, 5, 8), [np.bincount(z, minlength=5) / 5 for z in ix]
    )


def test_local_winner_is_stricter_and_ties_follow_order():
    panels = np.array(
        [[[0.9, 0.1, 0.5, 0.3]], [[0.1, 0.9, 0.5, 0.3]], [[0.5, 0.5, 0.5, 0.5]]]
    ).transpose(0, 2, 1)
    gap, w = a.margins(panels)
    np.testing.assert_allclose(gap[:, 0], [-0.4, -0.4, 0])
    assert w[:, 0].tolist() == [0, 1, 0]
    pooled, top = a.margins(panels.mean(axis=0, keepdims=True))
    assert pooled[0, 0] == 0 and top[0, 0] == 0 and gap.mean() < pooled[0, 0]


def demo():
    p = identifiers("1201-n1")
    y = np.zeros((12, 8, 3), dtype=bool)
    y[:, 2:5, :] = True
    rows = []
    flags = []
    for m, s in arms("r39"):
        value = "default" if m == "weekday" else "original"
        rows.append(
            {
                "method": m,
                "seed": s,
                "key": f"{m}-pooled-{value}-{s}",
                "design": "r39",
                "prior_scores": [1] * 4 if m == "independent" else [0] * 4,
            }
        )
        flags.append(y if m == "independent" else np.zeros_like(y))
    output = {k: [] for k in ["scores", "people", "pairs", "cells"]}
    return (p, rows, y, np.stack(flags)), output


def test_reconstruct_perfect_solution_without_counting_statistic_replicates():
    data, output = demo()
    stats, delta = a.collect("1201-n1", "test", "r39", data, output)
    assert stats.shape == (4, 3, 12, 4) and delta.shape == (3, 3, 12, 4, 2)
    assert (
        (stats[2] == 1).all()
        and (delta[..., 0] == 1).all()
        and (delta[..., 1] == 0).all()
    )
    assert len(output["people"]) == 120
    assert [r["seed"] for r in output["people"] if r["method"] == "weekday"] == [0] * 12
    summary = a.hours(output["cells"])
    assert sum(r["person_hours"] for r in summary) == 3 * 3 * 12 * 8
    assert sum(r["independent_only"] for r in summary) == 3 * 3 * 12 * 3
    data[1][0]["prior_scores"] = [0.2] * 4
    with pytest.raises(AssertionError):
        a.collect("1201-n1", "test", "r39", data, output)


def test_no_variant_switch_or_repeated_ids():
    lock = {"winners": {"shared": ["clock", "change"]}}
    assert panels.config("1201-n1", "chosen", "shared", lock) == ["clock", "change"]
    assert panels.config("1201-n1", "r39", "shared", lock) == ["pooled", "original"]
    assert panels.config("1301-u1", "r39", "weekday", lock) == ["pooled", "default"]
    assert panels.config("1101-v1", "r39", "weekday", lock) == "r39"
    with pytest.raises(ValueError):
        panels.match([{"a": "x"}, {"a": "x"}], a="x")
    with pytest.raises(ValueError):
        capture.fingerprint(np.ones((3, 1, 2), float))
    value = np.zeros((12, 8760, 3), np.float32)
    assert len(capture.fingerprint(value)) == 64
    value[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        capture.fingerprint(value)


def test_refuse_different_panel_hash_before_unpacking(tmp_path):
    name = "1101-v1-test.npz"
    (tmp_path / name).write_bytes(b"changed")
    d = {
        "version": "1101-v1",
        "plan": a.digest(a.HERE / "plan.json"),
        "files": {name: "x"},
    }
    (tmp_path / "1101-v1.json").write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        a.unpack(tmp_path, "1101-v1", "test")
