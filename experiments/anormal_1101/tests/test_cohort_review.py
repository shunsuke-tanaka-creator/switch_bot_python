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
