"""Causality, neutral keyboard checks, personal maps and UI abstention thresholds."""

from datetime import timedelta

import numpy as np
import pytest

from experiments.anormal_1101.common import CAL_END, PEOPLE
from experiments.anormal_1101.keyboard import label_row, prompt, replay
from experiments.anormal_1101.runtime import accepted, map_predictions, timestamp
from research.discovery_map import DiscoveryMap
from research.questions import render_context_check


def test_feedback_chronology_and_axis_isolation():
    hour = CAL_END + 20
    pid = PEOPLE[0]
    profile = dict(maps={axis: DiscoveryMap(axis).to_dict() for axis in ("place", "behavior")})
    at = timestamp(hour)
    label = label_row(pid, "place", "place_new", hour, 65)
    records = [dict(hour=hour, row=label)]
    original = np.eye(32)[0]

    def vector(h):
        assert hour == h
        return {"place": original}

    assert replay(profile, records, at, vector) == profile
    assert replay(profile, records, at + timedelta(seconds=65), vector) == profile
    after = replay(profile, records, at + timedelta(seconds=66), vector)
    assert after["maps"]["place"]["nodes"][0]["count"] == 1
    mapping = DiscoveryMap.from_dict(after["maps"]["place"])
    assert mapping.predict(original)["candidate_id"] == "place_new"
    assert after["maps"]["behavior"] == profile["maps"]["behavior"]
    assert not profile["maps"]["place"]["nodes"]
    assert replay(profile, records, at + timedelta(hours=1), vector) == after
    for axis, answer in [("place", "unknown"), ("task", "unknown"), ("place", "moving")]:
        events = [dict(hour=hour, row=label_row(pid, axis, answer, hour))]
        assert replay(profile, events, at + timedelta(hours=1), vector) == profile
    with pytest.raises(ValueError):
        label_row(pid, "place", "task_id", hour)
    with pytest.raises(ValueError):
        label_row("001", "place", "place_id", hour)


def test_uses_existing_keyboard_options_without_revealing_prediction():
    t = CAL_END
    rows = [label_row("1104", "task", "task_123", t - d * 24) for d in (1, 2, 3)]
    at = timestamp(t)
    assert prompt(rows, at, "task", read=lambda _: "1") == "task_123"
    assert prompt(rows, at, "place", read=lambda _: "") is None
    for axis in ("place", "task"):
        question = render_context_check(rows, at, axis)
        assert question["kind"] == axis + "Check"
        values = [opt["value"] for opt in question["options"]]
        assert "unknown" in values and ("moving" in values) == (axis == "place")
        assert ("task_123" in values) == (axis == "task")
        assert question["presentation"]["candidate_id"] is None


def test_vectorized_display_matches_runtime():
    mapping = DiscoveryMap("behavior")
    vectors = np.eye(32)
    catalog = {"task_a": 2, "task_b": 1, "task_c": 3}
    for i, (key, days) in enumerate(catalog.items()):
        for day in range(days):
            mapping.observe(vectors[i], timestamp(CAL_END + 100 * i + 24 * day).isoformat(), key)
    rng = np.random.default_rng(33)
    x = np.vstack([vectors[:4], vectors[:4].repeat(10, 0) + rng.normal(0, 0.06, (40, 32))])
    for validation in [dict(n=1, accuracy=1.0), dict(n=20, accuracy=0.5), dict(n=9, accuracy=0.44)]:
        cand, gated = map_predictions(mapping, x, validation, catalog)
        for row, c, g in zip(x, cand, gated):
            pred = mapping.predict(row)
            key = pred["candidate_id"]
            assert c == (list(catalog).index(key) if key else -1)
            assert g == (c if accepted(mapping.nodes.get(key, {}), pred["margin"], validation) else -1)
        if validation["accuracy"] == 0.5:
            assert list(gated[:4]) == [0, -1, 2, -1]
        else:
            assert (gated == -1).all()
