"""Check N1 development selection, frozen input partitioning and recovery checks."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.anormal_1101 import trial
from experiments.anormal_1101.cohort import PLAN, prediction
from experiments.anormal_1101.cohort import development as dev
from experiments.anormal_1101.cohort import training as tr
from experiments.anormal_1101.common import CAL_END, DEV_END, PEOPLE, digest, write_json


def test_ties_use_plan_order_even_after_shuffling():
    tasks = list(tr.roster())
    np.random.default_rng(33).shuffle(tasks)
    chosen, rows = dev.choose({key: 0.625 for key in tasks})
    assert chosen == {
        m: ["pooled", "default" if m == "weekday" else "original"]
        for m in PLAN["methods"]
    }
    assert len(rows) == 24 and sum(r["selected"] for r in rows) == 4
    assert len(dev.finalists(chosen)) == 22
    assert all((r["seed_sd"] is None) == (r["method"] == "weekday") for r in rows)


def test_high_single_seed_is_not_selected_instead_of_higher_mean():
    values = {k: 0.5 for k in tr.roster()}
    for k in list(values):
        if k[:3] == ("independent", "clock", "change"):
            values[k] = 0.6
        if k == ("single", "clock", "local", 37) or k == (
            "weekday",
            "clock",
            "strong",
            0,
        ):
            values[k] = 0.7
    values["independent", "pooled", "local", 37] = 1.0
    chosen, _ = dev.choose(values)
    assert chosen == {
        "single": ["clock", "local"],
        "shared": ["pooled", "original"],
        "independent": ["clock", "change"],
        "weekday": ["clock", "strong"],
    }
    assert [k for k in dev.finalists(chosen) if k[0] == "weekday"] == [
        ("weekday", "clock", "strong", 0)
    ]
    with pytest.raises(ValueError):
        dev.finalists({**chosen, "independent": ["clock", "typo"]})


@pytest.mark.parametrize("changed", [None, -0.1, 1.1, float("nan")])
def test_calibration_roster_must_be_complete(changed):
    scores = {k: 0.72 for k in tr.roster()}
    key = next(iter(scores))
    if changed is None:
        scores.pop(key)
    else:
        scores[key] = changed
    with pytest.raises(ValueError, match="132"):
        dev.choose(scores)


def test_no_access_to_dev_before_training_seal(tmp_path, monkeypatch):
    monkeypatch.setattr(
        dev.study,
        "proof",
        lambda root: (_ for _ in ()).throw(ValueError("missing seal")),
    )
    with pytest.raises(ValueError, match="missing seal"):
        dev.evaluate(tmp_path, 1)
    assert not list(tmp_path.iterdir())


def fake_values(n, screen=False):
    dims = prediction.RAW | (prediction.SCREEN if screen else {})
    values = {
        k: np.zeros((len(PEOPLE), n, *shape), np.float32) for k, shape in dims.items()
    }
    if screen:
        values["fresh"] = values["fresh"].astype(bool)
        values["display"][:] = -1
        values["weather"][:] = -1
    return values


def test_no_incomplete_fallback_for_missing_hours_or_ui():
    v = fake_values(4, True)
    assert len(prediction.signatures(v, 4, True)) == 9
    v["display"][2, 3, 1] = 1
    with pytest.raises(ValueError, match="suggestion"):
        prediction.signatures(v, 4, True)
    with pytest.raises(ValueError, match="Partial"):
        prediction.signatures(v, 4, False)
    v = fake_values(4)
    v["prob"][0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="hours"):
        prediction.signatures(v, 4, False)
    v["prob"][0, 0, 0] = 1.001
    with pytest.raises(ValueError, match="probability"):
        prediction.signatures(v, 4, False)
    with pytest.raises(ValueError, match="hours"):
        prediction.signatures(v, 5, False)


def test_forecast_artifact_links_model_and_all_five_outputs(tmp_path):
    key = next(tr.roster())
    src = dev.source("weights")
    path, file = prediction.paths(tmp_path, key)
    values = fake_values(DEV_END - CAL_END)
    signatures = prediction.signatures(values, DEV_END - CAL_END, False)
    subset = {k: values[k] for k in prediction.KEEP}
    trial.save_predictions(file, subset)
    info = {
        "case": prediction.expected(key, src, False),
        "archive": digest(file),
        "values": signatures,
    }
    write_json(path, info)
    assert prediction.verify(tmp_path, key, src, False) == info
    with pytest.raises(ValueError, match="outdated"):
        prediction.verify(tmp_path, key, dev.source("changed"), False)
    subset["prob"][2, 7, 1] = 0.02
    trial.save_predictions(file, subset)
    with pytest.raises(ValueError, match="archive"):
        prediction.verify(tmp_path, key, src, False)
    info["archive"] = digest(file)
    write_json(path, info)
    with pytest.raises(ValueError, match="mismatch"):
        prediction.verify(tmp_path, key, src, False)


def test_registered_segments_only():
    assert prediction.segment("dev", "observed") == 4416
    assert prediction.segment("test", "block") == 8760
    assert prediction.segment("replication", "observed") == 8760
    for part, condition in (
        ("train", "observed"),
        ("dev", "block"),
        ("replication", "block"),
        ("test", "alt"),
    ):
        with pytest.raises(ValueError):
            prediction.segment(part, condition)
