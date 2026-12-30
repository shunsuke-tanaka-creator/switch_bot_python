"""Check the NumPy-only reader separately from the full training environment."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from experiments.anormal_1101 import metrics, outcomes
from experiments.anormal_1101.cadence import contrasts as units
from experiments.anormal_1101.cohort import PLAN, contrasts, recheck, training


def test_review_does_not_import_experiment_or_ml_packages():
    stdlib = {
        "argparse",
        "csv",
        "hashlib",
        "json",
        "math",
        "pathlib",
        "__future__",
        "numpy",
    }
    tree = ast.parse(Path(recheck.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(name.name in stdlib for name in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.module in stdlib and not node.level
    keys = list(recheck.roster(PLAN))
    assert ["-".join(k) for k in keys] == [
        training.task_name(k) for k in training.roster()
    ]


def test_review_recomputes_macro_f1_from_raw_intersections():
    rng = np.random.default_rng(9)
    y = rng.random((12, 40, 3)) < 0.12
    hit = rng.random((4, 12, 40, 3)) < 0.1
    y[4, :, 0] = False
    hit[:, 4, :, 0] = False
    f1, fp = recheck.scores(y, hit)
    assert np.all(f1[:, 4, 0] == 0)
    for i, alarms in enumerate(hit):
        expected = metrics.statistics(metrics.confusions(y, alarms))
        recheck.close(f1[i], expected["f1"])
        recheck.close(
            fp[i],
            metrics.statistics(metrics.confusions(y.any(2), alarms.any(2)))["fpr"],
        )


def test_review_event_timing_and_first_hour():
    hits = np.zeros((3, 1, 50, 3), bool)
    hits[0, 0, 2:9, 2] = True
    hits[1, 0, 27, 2] = True
    expected = recheck.delays([[(4, 35)]], hits)
    recheck.close(expected, [[1, 1, 1, 1, 0], [24, 1, 1, 0, 1], [31, 0, 0, 0, 0]])
    for row, mask in zip(expected, hits, strict=True):
        (event,) = outcomes.event_outcomes(
            [[{"start": 4, "stop": 35, "scale": 2, "name": "example"}]], mask
        )
        assert row[0] == event["capped_h"]
        assert row[3] == event["already_on"]


def test_review_checks_packed_order_and_predictions(tmp_path):
    keys = list(recheck.roster(PLAN))[:2]
    y = np.ones((12, 24, 3), bool)
    hit = np.broadcast_to(y, (2, *y.shape)).copy()
    hit[0, 0, 3, 0] = False
    path = tmp_path / "compact.npz"
    data = {
        "flags": np.packbits(hit, axis=2, bitorder="little"),
        "names": ["-".join(k) for k in keys],
        "people": PLAN["participants"],
        "hours": 24,
        "truth": np.packbits(y[None], axis=2, bitorder="little"),
    }
    np.savez(path, **data)
    decoded = recheck.decisions(path, keys, y, PLAN["participants"])
    np.testing.assert_array_equal(decoded, hit)
    with pytest.raises(ValueError, match="Mismatched"):
        recheck.decisions(path, keys[::-1], y, PLAN["participants"])
    with pytest.raises(AssertionError):
        recheck.decisions(path, keys, ~y, PLAN["participants"])


def test_direct_resampling_matches_weighted_sums_and_reselects_best(monkeypatch):
    monkeypatch.setitem(PLAN, "bootstrap", 131)
    weights = contrasts.weights()
    pairs = recheck.pairs(PLAN)
    rng = np.random.default_rng(15)
    samples = {}
    winners = {}
    dist = {}
    for m in recheck.METHODS:
        a = "default" if m == "weekday" else "change"
        score = rng.uniform(0.45, 0.68, (1 if m == "weekday" else 7, 12))
        data = np.broadcast_to(score[:, :, None], (*score.shape, len(units.MEASURES)))
        dist[m], _ = units.summarize(data, weights)
        winners[m] = ["clock", a]
        samples[m, "clock", a] = recheck.distribution(score, pairs)
    reference = dict(contrasts.gaps(dist))
    for name, contrast, mean, draws in recheck.contrasts(samples, winners, PLAN):
        assert name == "chosen"
        recheck.close(reference[contrast].mean[0], mean)
        recheck.close(reference[contrast].draws[:, 0], draws)


def test_manifest_scope_is_limited_to_review_folder(tmp_path):
    path = tmp_path / "x"
    path.write_bytes(b"example")
    folder = tmp_path / "review"
    folder.mkdir()
    with pytest.raises(ValueError, match="Changed"):
        recheck.verify(folder, {"../x": recheck.sha(path)})


def test_all_endpoint_measurements_match_per_person():
    """One execution per person, including missed and ongoing events."""
    from experiments.anormal_1101.cadence import analysis

    generator = np.random.default_rng(107)
    y = generator.random((12, 240, 3)) < 0.11
    episodes = [[(10, 39), (40, 90), (120, 155), (167, 231)] for _ in y]
    y[:, :, 2] = False
    for participant, events in zip(y, episodes, strict=True):
        for a, b in events:
            participant[a:b, 2] = True
    hit = generator.random((3, *y.shape)) < 0.065
    hit[2, :, :40, 2] = False
    hit[0, 0, 9:16, 2] = True
    hit[1, 0, 9:34, 2] = False
    hit[1, 0, 34, 2] = True
    result = recheck.measurements(y, episodes, hit)
    truth = {
        "y": y,
        "episodes": [
            [{"start": a, "stop": b, "scale": 2, "name": "test"} for a, b in events]
            for events in episodes
        ],
    }
    for i, flags in enumerate(hit):
        reference, _, _ = analysis.measure(truth, flags)
        for j, metric in enumerate(units.MEASURES):
            recheck.close(reference[:, j], result[i, :, recheck.METRICS.index(metric)])
    with pytest.raises(ValueError, match="Missing per-person"):
        recheck.measurements(y, episodes[:-1], hit)


def test_direct_effects_match_86_joint_intervals_and_reject_a_changed_bound(
    monkeypatch,
):
    from experiments.anormal_1101.cohort import forecast

    monkeypatch.setitem(PLAN, "bootstrap", 47)
    rng = np.random.default_rng(810)
    winners = {
        m: ["pooled", "weak" if m == "weekday" else "original"] for m in recheck.METHODS
    }
    pair = recheck.pairs(PLAN)
    matrix = {}
    independent = {}
    for part, condition in forecast.branches():
        arms = forecast.cases({"winners": winners}, part, condition)
        values = {k: rng.uniform(0.05, 0.9, (12, len(units.MEASURES))) for k, _ in arms}
        matrix[part, condition] = values
        for j, metric in enumerate(units.MEASURES):
            groups = {}
            for key, row in values.items():
                groups.setdefault(key[:3], []).append(row[:, j])
            independent[part, condition, metric] = {
                k: recheck.distribution(z, pair) for k, z in groups.items()
            }
    intervals, comparisons, effects = contrasts.comparisons(matrix, winners)
    assert len(intervals) == 56 * 11 and len(comparisons) == 64 * 11
    records = recheck.keyed(
        effects, ("part", "factor", "fixed", "contrast", "method", "metric")
    )
    width = recheck.match_effects(records, independent, winners)
    assert 0 < width < 1
    row = next(r for r in records.values() if r["metric"] == "macro")
    row["joint_lo"] += 0.0001
    with pytest.raises(AssertionError):
        recheck.match_effects(records, independent, winners)
    reference = recheck.keyed(
        comparisons, ("part", "condition", "comparison", "contrast", "metric")
    )
    for (part, condition, metric), scores in independent.items():
        for name, label, point, resampled in recheck.contrasts(
            scores, winners, PLAN, metric
        ):
            recheck.verify_ci(
                point, resampled, reference[part, condition, name, label, metric]
            )
