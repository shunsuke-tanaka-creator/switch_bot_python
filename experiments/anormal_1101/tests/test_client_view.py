"""Offline interop cases for communication-keyboard. No database, HTTP or device access."""

import json
from copy import deepcopy
from datetime import datetime, timedelta

import numpy as np
import pytest

import lifelog_server
from experiments.anormal_1101.client_audit import feature_difference, overview, validate
from experiments.anormal_1101.client_policy import visible_questions
from experiments.anormal_1101.client_view import (
    ROTATION,
    day,
    frames,
    received,
    timestamp,
    typing_summary,
)
from experiments.anormal_1101.events import expand
from experiments.anormal_1101.generate import simulate_shard
from research.data import JST

T = datetime(2031, 1, 1, tzinfo=JST)


@pytest.fixture(scope="module")
def synthetic():
    return simulate_shard("1101", "2031")[:2]


def test_same_example_as_keyboard_research_contract_tests_and_strict_pause_boundary():
    times = [T + timedelta(seconds=s) for s in [0, 0.5, 4]]
    assert typing_summary(times, 1, T + timedelta(seconds=6)) == {
        "typing_speed_cpm": 45.0,
        "backspace_rate": 1 / 3,
        "mean_key_interval_ms": 2000.0,
        "session_duration_sec": 6.0,
        "backspace_count": 1,
        "total_typed_characters": 3,
        "pause_count": 1,
        "long_pause_duration_sec": 3.5,
    }
    assert typing_summary([], 3, T) == {
        "total_typed_characters": 0,
        "backspace_count": 3,
    }
    assert "typing_speed_cpm" not in typing_summary([T], 0, T)
    assert "mean_key_interval_ms" not in typing_summary([T], 0, T)
    assert (
        typing_summary([T, T + timedelta(seconds=2)], 0, T + timedelta(seconds=5))[
            "pause_count"
        ]
        == 0
    )
    assert timestamp(T) == "2031-01-01T00:00:00.000+0900"
    with pytest.raises(ValueError):
        timestamp(datetime(2031, 1, 1))


def test_rotated_session_matches_discovery_and_preserves_the_last_receipt(synthetic):
    s, q = synthetic
    long = np.flatnonzero(
        np.add.reduceat(s["interval_ms"], s["key_ptr"][:-1]) + 2000 > 60000
    )
    assert len(long)
    d = int(s["session_bin"][long[0]]) // 288
    rows = expand("1101", "2031", s, q, first_hour=d * 24)
    sessions = [r for r in rows if r["kind"] == "session"]
    wire = list(frames(rows))
    projected = [packet for packet in wire if packet["kind"] == "session"]
    assert len(projected) > len(sessions)
    for packet in projected:
        p = packet["body"]
        assert "received_at" not in p and "event_id" not in p
        duration = datetime.fromisoformat(p["ended_at"]) - datetime.fromisoformat(
            p["started_at"]
        )
        assert duration <= ROTATION
        if p["close_reason"] == "interval":
            assert duration == ROTATION and "context" not in p
        else:
            c = p["context"]
            if "battery_state" in c:
                assert (
                    c["measurement_updated_at"]["battery_state"]
                    == c["measurement_updated_at"]["battery_level"]
                )
            assert all(v["title"] == "" for v in c.get("calendar_events", []))
    reconstructed = [
        e
        for packet in projected
        for e in packet["body"]["events"]
        if e["type"] != "meta"
    ]
    original = [e for r in sessions for e in r["payload"]["events"]]
    assert reconstructed == [{**e, "time": timestamp(e["time"])} for e in original]
    assert sum(p["body"]["typing"]["backspace_count"] for p in projected) == sum(
        e["type"] == "delete" for e in original
    )
    assert sum(p["body"]["typing"]["total_typed_characters"] for p in projected) == sum(
        (e["type"] == "key") - (e["type"] == "delete") for e in original
    )
    assert feature_difference(rows, None, T + timedelta(days=d))[1] == 0


def test_answers_are_separate_from_measurements_and_only_time_of_receipt_is_server_supplied(
    synthetic,
):
    s, q = synthetic
    rows = expand("1101", "2031", s, q, hours=24 * 14)
    packets = list(frames(rows))
    clock = lifelog_server.now
    converted = list(validate(packets))
    assert clock is lifelog_server.now
    assert len(converted) == len(packets)
    answers = {r["id"]: r["payload"] for r in converted if r["kind"] == "narrative"}
    assert {p["question"]["kind"] for p in answers.values()} == {
        "currentState",
        "nightReflection",
        "activityCheck",
        "placeCheck",
        "taskCheck",
        "weatherMood",
    }
    assert all(row["kind"] != "switchbot_observation" for row in converted)
    for row in converted:
        p = row["payload"]
        if row["kind"] == "research_event":
            data = p["payload"]
            q = answers[data["question_id"]]
            if p["kind"] == "context_label":
                assert (
                    data["axis"]
                    == {"placeCheck": "place", "taskCheck": "task"}[
                        q["question"]["kind"]
                    ]
                )
                assert data["class_id"] == q["answer"]["label"]
                assert datetime.fromisoformat(data["end"]) == datetime.fromisoformat(
                    q["detected_at"]
                )
                assert datetime.fromisoformat(data["end"]) - datetime.fromisoformat(
                    data["start"]
                ) == timedelta(minutes=5)
        if row["kind"] == "narrative" and p["question"]["kind"] in (
            "currentState",
            "nightReflection",
        ):
            assert p["answer"]["label"] in ("current_state", "daily_reflection")
            assert all(
                1 <= v <= 5 for v in json.loads(p["answer"]["free_text"]).values()
            )
    bad = deepcopy(packets[0])
    bad["body"]["received_at"] = bad["received_at"]
    with pytest.raises(ValueError):
        received(bad)
    with pytest.raises(ValueError):
        list(frames([dict(rows[0], participant="001")]))


def test_question_display_limit_spends_slots_even_when_ignored_and_resets_at_midnight():
    at = np.array([8, 8.5, 9, 10, 11, 12, 13, 23.5, 24, 25]) * 3600
    q = {
        "hour": (at // 3600 - 1).astype(int),
        "shift": (at % 3600).astype(int),
        "kind": np.array([0, 4, 0, 3, 0, 4, 2, 1, 4, 4]),
    }
    mask = visible_questions(q)
    assert np.flatnonzero(mask).tolist() == [0, 3, 4, 5, 8, 9]
    q["choice"] = np.arange(len(at))
    q["response_s"] = np.full(len(at), -1)
    np.testing.assert_array_equal(visible_questions(q), mask)
    with pytest.raises(ValueError):
        visible_questions({**q, "hour": q["hour"][::-1]})


def test_audit_covers_every_long_session_and_protects_real_ids(synthetic, tmp_path):
    s, q = synthetic
    info, sample = overview(s, q, 365)
    assert info["over_60s"] > 0
    assert info["under_defaults"] <= 4 * 365
    lengths = np.add.reduceat(s["interval_ms"], s["key_ptr"][:-1]) + 2000
    assert set(s["session_bin"][lengths > 60000] // 288) <= set(sample)
    for person in ("001", "p001", "1002", "../1101"):
        with pytest.raises(ValueError):
            day(tmp_path, person, T.date())
