"""Synthetic counter observations; no participant input text is used."""

from copy import deepcopy
from datetime import timedelta

import pytest

from research.data import dt
from research.insights import (
    exercise_candidates,
    persist_state_step_snapshots,
    persist_step_snapshot,
    step_observations,
    step_shortage,
)
from research.topology import VERSION as TOPOLOGY_VERSION


NOW = dt("2026-11-30T16:00:00+09:00")


def observed(
    at,
    steps,
    *,
    identity=None,
    participant="p001",
    device="phone-a",
    state="pattern:lab-analysis",
    bound=True,
):
    identity = identity or f"{participant}:{device}:{state}:{at.isoformat()}"
    payload = dict(
        step_count=steps,
        measurement_at=at.isoformat(),
        session_at=at.isoformat(),
        source_session_id=identity,
        device_id=device,
    )
    rows = [
        dict(
            kind="step_snapshot",
            id=identity,
            participant=participant,
            at=at.isoformat(),
            payload=payload,
        )
    ]
    if bound:
        rows.append(
            dict(
                kind="state_step_snapshot",
                id=identity,
                participant=participant,
                at=at.isoformat(),
                payload=dict(
                    payload,
                    state_id=state,
                    state_version=TOPOLOGY_VERSION,
                    state_observed_at=at.isoformat(),
                    place=dict(id="place_lab", name="研究室"),
                    action=dict(id="task_analysis", name="分析"),
                    state_features=dict(input=0.5, corrections=0.1, pauses=0.2),
                ),
            )
        )
    return rows


def history(days=5, steps=4000, **kwargs):
    rows = []
    for day in range(1, days + 1):
        rows.extend(observed(NOW - timedelta(days=day), steps, **kwargs))
    return rows


@pytest.mark.parametrize("days,stage", [(3, "provisional"), (5, "formal")])
def test_one_snapshot_per_day_accumulates_observed_cumulative_baseline(days, stage):
    rows = history(days) + observed(NOW, 1000)
    before = deepcopy(rows)
    result = step_shortage(rows, NOW, participant="p001")

    assert result["status"] == "available"
    assert result["measurement_basis"] == "state_conditioned_daily_cumulative"
    assert result["baseline_days"] == days
    assert result["baseline_stage"] == stage
    assert result["usual_steps"] == 4000
    assert result["today_steps"] == 1000
    assert result["shortage_steps"] == 3000
    assert result["low"] is True
    assert result["carry_evidence_kind"] == "positive_daily_counter"
    assert [(item["action"], item["mets"], item["minutes"]) for item in result["candidates"]] == [
        ("walking", 3.0, 30),
        ("brisk_walking", 4.3, 25),
        ("stair_climbing", 8.0, 15),
        ("cycling", 6.8, 15),
    ]
    assert rows == before


def test_latest_actual_same_day_counter_replaces_older_bound_counter():
    anchor = NOW - timedelta(hours=2)
    rows = history()
    rows += observed(anchor, 1000, identity="state-anchor")
    rows += observed(NOW, 3500, identity="latest-counter", bound=False)

    result = step_shortage(rows, NOW, participant="p001")

    assert result["status"] == "available"
    assert result["today_steps"] == 3500
    assert result["evidence_id"] == "latest-counter"
    assert result["state_evidence_id"] == "state-anchor"
    assert result["low"] is False
    assert result["candidates"] == []


def test_same_day_counter_remains_observed_without_extrapolation_after_fifteen_minutes():
    measured = NOW - timedelta(hours=2)
    rows = []
    for day in range(1, 6):
        rows += observed(measured - timedelta(days=day), 4000)
    rows += observed(measured, 1000)

    result = step_shortage(rows, NOW, participant="p001")

    assert result["status"] == "available"
    assert result["today_steps"] == 1000
    assert result["measurement_at"] == measured.isoformat()
    assert result["measurement_freshness"] == "same_day"
    assert result["low"] is True


def test_yesterday_counter_does_not_create_today_observation():
    result = step_shortage(history(), NOW, participant="p001")

    assert result["status"] == "insufficient_data"
    assert result["reason"] == "today_step_measurement_missing"
    assert result["low"] is False


def test_historical_counters_after_current_measurement_clock_are_not_baseline():
    rows = history(steps=4000)
    for day in range(1, 6):
        rows += observed((NOW - timedelta(days=day)).replace(hour=20), 9000)
    rows += observed(NOW, 1000)

    result = step_shortage(rows, NOW, participant="p001")

    assert result["status"] == "available"
    assert result["usual_steps"] == 4000
    assert result["baseline_days"] == 5
    assert result["shortage_steps"] == 3000


def test_only_later_historical_observations_do_not_invent_comparable_history():
    rows = []
    for day in range(1, 6):
        rows += observed((NOW - timedelta(days=day)).replace(hour=20), 9000)
    rows += observed(NOW, 1000)

    result = step_shortage(rows, NOW, participant="p001")

    assert result["status"] == "insufficient_data"
    assert result["low"] is False
    assert result["baseline_days"] == 0


def test_latest_bound_counter_per_day_is_used_once():
    rows = history(steps=4000)
    for day in range(1, 6):
        earlier = NOW - timedelta(days=day, hours=2)
        rows += observed(earlier, 3000)
    rows += observed(NOW, 1000)

    result = step_shortage(rows, NOW, participant="p001")

    assert result["status"] == "available"
    assert result["usual_steps"] == 4000
    assert result["baseline_days"] == 5


@pytest.mark.parametrize(
    "other",
    [
        dict(participant="p002"),
        dict(device="phone-b"),
        dict(state="pattern:home-rest"),
    ],
)
def test_other_participant_device_or_state_cannot_complete_baseline(other):
    rows = history(days=2)
    for day in range(3, 8):
        rows += observed(NOW - timedelta(days=day), 9000, **other)
    rows += observed(NOW, 1000)

    result = step_shortage(rows, NOW, participant="p001")

    assert result["status"] == "insufficient_data"
    assert result["baseline_days"] == 2
    assert result["low"] is False


def test_latest_device_cannot_borrow_another_devices_state_anchor():
    rows = history()
    rows += observed(NOW - timedelta(minutes=5), 1000, device="phone-a")
    rows += observed(NOW, 800, device="phone-b", bound=False)

    result = step_shortage(rows, NOW, participant="p001")

    assert result["status"] == "insufficient_data"
    assert result["reason"] == "today_state_assignment_missing"
    assert result["low"] is False


@pytest.mark.parametrize("device", [None, "", "   ", 42])
def test_missing_device_identity_cannot_pool_unknown_devices_across_days(device):
    rows = history(device=device) + observed(NOW, 1000, device=device)

    result = step_shortage(rows, NOW, participant="p001")

    assert result["status"] == "insufficient_data"
    assert result["reason"] == "step_device_identity_missing"
    assert result["low"] is False
    assert result["device_id"] == device
    assert result["measurement_basis"] == "state_conditioned_daily_cumulative"
    assert result["measurement_at"] == NOW.isoformat()
    assert result["today_steps"] == 1000
    assert result["evidence_id"]


def test_same_day_counter_decrease_is_not_mistaken_for_a_shortage():
    rows = history()
    rows += observed(NOW - timedelta(minutes=5), 4500)
    rows += observed(NOW, 1000)

    result = step_shortage(rows, NOW, participant="p001")

    assert result["status"] == "insufficient_data"
    assert result["reason"] == "daily_step_counter_decreased"
    assert result["low"] is False


def test_unbound_historical_counters_do_not_create_state_history():
    rows = history(bound=False) + observed(NOW, 1000)

    result = step_shortage(rows, NOW, participant="p001")

    assert result["status"] == "insufficient_data"
    assert result["baseline_days"] == 0
    assert result["low"] is False


def test_observed_zero_does_not_assert_device_carry():
    rows = history() + observed(NOW, 0)

    result = step_shortage(rows, NOW, participant="p001")

    assert result["status"] == "insufficient_data"
    assert result["reason"] == "device_carry_not_observed"
    assert result["low"] is False


@pytest.mark.parametrize(
    "baseline_steps,today_steps,low",
    [
        ([4000] * 5, 3000, True),
        ([4000] * 5, 3001, False),
        ([1000] * 5, 500, True),
        ([1000] * 5, 501, False),
        ([1000, 3000, 4000, 4000, 4000], 3000, False),
        ([1000, 3000, 4000, 4000, 4000], 2999, True),
    ],
)
def test_shortage_thresholds_preserve_p25_strictness_and_500_steps_and_25_percent(
    baseline_steps, today_steps, low
):
    rows = []
    for day, steps in enumerate(baseline_steps, 1):
        rows += observed(NOW - timedelta(days=day), steps)
    rows += observed(NOW, today_steps)

    result = step_shortage(rows, NOW, participant="p001")

    assert result["status"] == "available"
    assert result["low"] is low
    assert result["minimum_shortage_steps"] == 500
    assert result["minimum_shortage_fraction"] == 0.25


@pytest.mark.parametrize(
    "context",
    [
        None,
        {"step_count": 1000, "measurement_updated_at": []},
        {"step_count": 1000, "measurement_updated_at": {"step_count": "invalid"}},
        {"step_count": True, "measurement_updated_at": {"step_count": NOW.isoformat()}},
        {"step_count": -1, "measurement_updated_at": {"step_count": NOW.isoformat()}},
        {"step_count": float("inf"), "measurement_updated_at": {"step_count": NOW.isoformat()}},
    ],
)
def test_invalid_optional_step_context_does_not_break_ingestion_or_create_observations(context):
    from lifelog.store import Store

    payload = dict(
        session_id="invalid-counter",
        ended_at=NOW.isoformat(),
        device_id="phone-a",
        context=context,
    )
    store = Store(":memory:")
    try:
        assert persist_step_snapshot(store, "p001", "invalid-counter", payload) is False
        assert not store.rows("p001")
        assert step_observations(
            [dict(kind="session", id="invalid-counter", at=NOW.isoformat(), participant="p001", payload=payload)],
            NOW,
        ) == []
    finally:
        store.close()


def test_previous_day_measurement_is_not_stored_as_new_day_daily_counter():
    from lifelog.store import Store

    ended = NOW.replace(hour=0, minute=5)
    measured = ended - timedelta(minutes=10)
    payload = dict(
        ended_at=ended.isoformat(),
        device_id="phone-a",
        context=dict(step_count=9000, measurement_updated_at=dict(step_count=measured.isoformat())),
    )
    store = Store(":memory:")
    try:
        assert persist_step_snapshot(store, "p001", "midnight", payload) is False
    finally:
        store.close()


def typing_window(at, device="phone-a"):
    return dict(
        id=f"window:{device}:{at.isoformat()}",
        at=at - timedelta(minutes=10),
        end=at,
        device=device,
        mode="kana",
        inserts=40,
        correction_rate=0.0,
        pause_rate=0.2,
    )


def test_delayed_sync_can_bind_observed_historical_context_without_changing_sources():
    from lifelog.store import Store

    measured = NOW - timedelta(days=1)
    window = typing_window(measured - timedelta(minutes=1))
    store = Store(":memory:")
    try:
        raw = observed(measured, 4000, bound=False)[0]
        store.save(raw["kind"], raw["id"], "p001", measured, raw["payload"])
        store.save(
            "context_inference",
            "historical-context",
            "p001",
            window["end"],
            dict(
                place=dict(id="place_lab", name="研究室"),
                task=dict(id="task_analysis", name="分析"),
            ),
        )
        sources_before = deepcopy(store.rows("p001"))
        assert persist_state_step_snapshots(store, "p001", NOW, windows=[window]) == 1
        assert persist_state_step_snapshots(store, "p001", NOW, windows=[window]) == 0
        rows = store.rows("p001")
        assert [row for row in rows if row["kind"] != "state_step_snapshot"] == sources_before
        bound = next(row for row in rows if row["kind"] == "state_step_snapshot")
        assert bound["payload"]["step_count"] == 4000
        assert bound["payload"]["measurement_at"] == measured.isoformat()
        assert bound["payload"]["received_at"] == NOW.isoformat()
        assert bound["payload"]["place"]["id"] == "place_lab"
    finally:
        store.close()


def test_state_binding_requires_same_device_typing_window():
    from lifelog.store import Store

    measured = NOW - timedelta(minutes=1)
    store = Store(":memory:")
    try:
        raw = observed(measured, 1000, device="phone-a", bound=False)[0]
        store.save(raw["kind"], raw["id"], "p001", measured, raw["payload"])
        store.save(
            "context_inference",
            "context",
            "p001",
            measured,
            dict(place=dict(id="place_lab"), task=dict(id="task_analysis")),
        )
        other_device = typing_window(measured, device="phone-b")
        assert persist_state_step_snapshots(store, "p001", NOW, windows=[other_device]) == 0
        same_device = typing_window(measured, device="phone-a")
        assert persist_state_step_snapshots(store, "p001", NOW, windows=[same_device]) == 1
    finally:
        store.close()


def test_malformed_explicit_snapshot_cannot_borrow_valid_session_source_for_binding():
    from lifelog.store import Store

    measured = NOW - timedelta(minutes=1)
    source_id = "shared-source"
    store = Store(":memory:")
    try:
        store.save(
            "session",
            source_id,
            "p001",
            measured,
            dict(
                session_id=source_id,
                device_id="phone-a",
                ended_at=measured.isoformat(),
                context=dict(
                    step_count=1000,
                    measurement_updated_at=dict(step_count=measured.isoformat()),
                ),
                events=[],
            ),
        )
        store.save(
            "step_snapshot",
            source_id,
            "p001",
            measured,
            dict(
                source_session_id=source_id,
                device_id="phone-a",
                step_count=1000,
                measurement_at="malformed",
                session_at=measured.isoformat(),
            ),
        )
        store.save(
            "context_inference",
            "context",
            "p001",
            measured,
            dict(place=dict(id="place_lab"), task=dict(id="task_analysis")),
        )

        assert persist_state_step_snapshots(
            store, "p001", NOW, windows=[typing_window(measured)]
        ) == 0
        assert not [row for row in store.rows("p001") if row["kind"] == "state_step_snapshot"]
    finally:
        store.close()


def test_candidate_request_cannot_exceed_four_choices():
    assert len(exercise_candidates(3000, limit=7)) == 4


@pytest.mark.parametrize("original_steps", [None, 1234])
def test_altered_session_retry_derives_only_from_immutable_accepted_source(
    tmp_path, monkeypatch, original_steps
):
    from fastapi.testclient import TestClient
    from lifelog.store import Store
    from lifelog_server import create_app

    monkeypatch.setattr("lifelog_server.now", lambda: NOW)
    ended = NOW - timedelta(minutes=2)
    original = dict(
        session_id="accepted-session",
        participant_id="p001",
        device_id="phone-a",
        started_at=(ended - timedelta(seconds=30)).isoformat(),
        ended_at=ended.isoformat(),
        close_reason="keyboard_hidden",
        events=[],
        typing=dict(total_typed_characters=0),
        context=None if original_steps is None else dict(
            step_count=original_steps,
            measurement_updated_at=dict(step_count=ended.isoformat()),
        ),
    )
    store = Store(":memory:")
    app = create_app(
        dict(
            ble_enabled=False,
            research_models=str(tmp_path / "models"),
            allowed_clients=["127.0.0.1"],
        ),
        store,
    )
    client = TestClient(app, client=("127.0.0.1", 50000))
    try:
        if original_steps is None:
            first = client.post("/api/sessions", json=original)
            assert first.status_code == 200 and first.json()["inserted"] is True
        else:
            # A previously accepted session may predate snapshot derivation.
            store.save("session", original["session_id"], "p001", ended, original)
        before = deepcopy(next(row for row in store.rows("p001") if row["kind"] == "session"))
        retry = deepcopy(original)
        retry["ended_at"] = (NOW - timedelta(minutes=1)).isoformat()
        retry["context"] = dict(
            step_count=9000,
            measurement_updated_at=dict(step_count=retry["ended_at"]),
        )

        response = client.post("/api/sessions", json=retry)

        assert response.status_code == 200 and response.json()["inserted"] is False
        assert next(row for row in store.rows("p001") if row["kind"] == "session") == before
        snapshots = [row for row in store.rows("p001") if row["kind"] == "step_snapshot"]
        if original_steps is None:
            assert snapshots == []
        else:
            assert len(snapshots) == 1
            assert snapshots[0]["payload"]["step_count"] == original_steps
            assert snapshots[0]["payload"]["measurement_at"] == ended.isoformat()
            assert snapshots[0]["payload"]["session_at"] == ended.isoformat()
    finally:
        client.close()
        store.close()


def test_real_detector_issues_sparse_history_proposal_through_pending_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from lifelog.store import Store
    from lifelog_server import create_app

    monkeypatch.setattr("research.service.utc", lambda: NOW)
    store = Store(":memory:")
    app = create_app(
        dict(
            ble_enabled=False,
            research_enabled=True,
            research_architecture="legacy",
            research_models=str(tmp_path / "models"),
            allowed_clients=["127.0.0.1"],
        ),
        store,
    )
    for row in history() + observed(NOW, 1000):
        store.save(row["kind"], row["id"], row["participant"], dt(row["at"]), row["payload"])
    store.save(
        "research_event",
        "exercise-opt-in",
        "p001",
        NOW - timedelta(days=1),
        dict(kind="preferences", payload=dict(exercise_proposals_enabled=True)),
    )
    client = TestClient(app, client=("127.0.0.1", 50000))
    try:
        first = client.get("/api/questions/pending/p001")
        assert first.status_code == 200
        proposal = first.json()
        assert proposal["kind"] == "exerciseProposal"
        assert proposal["pmtt"]["measurement_basis"] == "state_conditioned_daily_cumulative"
        assert proposal["pmtt"]["usual_steps"] == 4000
        assert proposal["pmtt"]["today_steps"] == 1000
        assert len(proposal["pmtt"]["candidates"]) == 4
        assert client.get("/api/questions/pending/p001").json()["id"] == proposal["id"]
        persisted = [row for row in store.rows("p001") if row["kind"] == "question_issued"]
        assert [row["id"] for row in persisted] == [proposal["id"]]
    finally:
        client.close()
        store.close()


# 追加: 状態結合がない初期の3日でも、共有予算の既定値で暫定の4候補を発行する。
def test_discovery_unconditioned_exercise_reservation_and_opt_out(tmp_path):
    from lifelog.store import Store
    from research.service import Engine
    store = Store(":memory:")
    try:
        engine = Engine(store, dict(research_architecture="discovery", research_models=str(tmp_path)))
        measurements = history(3, bound=False) + observed(NOW, 1000, bound=False)
        measurements += observed(NOW-timedelta(days=1)+timedelta(minutes=1), 8000, bound=False)
        measurements += history(4, steps=200, device="other", bound=False)
        for r in measurements:
            store.save(r["kind"], r["id"], "p001", dt(r["at"]), r["payload"])
        proposal = engine.pending("p001", NOW)
        assert proposal["kind"] == "exerciseProposal" and "暫定" in proposal["prompt"]
        pmtt = proposal["pmtt"]
        assert pmtt["measurement_basis"] == "daily_cumulative" and pmtt["state"] == {}
        assert pmtt["provisional"] and pmtt["baseline_days"] == 3 and pmtt["shortage_steps"] == 3000
        assert [(v["mets"], v["minutes"]) for v in pmtt["candidates"]] == [(3, 30), (4.3, 25), (8, 15), (6.8, 15)]
        assert engine.pending("p001", NOW)["id"] == proposal["id"]
        assert {e["evidence_role"] for e in engine.pmtt("p001")["edges"] if e.get("evidence_role")} == {"measurement", "baseline"}
        store.save("research_event", "off", "p001", NOW, dict(kind="preferences", payload=dict(exercise_proposals_enabled=False)))
        assert engine.pending("p001", NOW) is None
        preview = engine.proposal_preview("p001", at=NOW+timedelta(hours=1))
        assert not preview["gates"]["exercise_proposals_enabled"]["passed"] and preview["question"]["kind"] != "exerciseProposal"
    finally:
        store.close()


def test_session_uploads_create_sparse_state_history_and_auditable_proposal_end_to_end(
    tmp_path, monkeypatch
):
    from fastapi.testclient import TestClient
    from lifelog.store import Store
    from lifelog_server import create_app

    clock = [NOW - timedelta(days=5)]
    monkeypatch.setattr("lifelog_server.now", lambda: clock[0])
    monkeypatch.setattr("research.service.utc", lambda: clock[0])
    store = Store(":memory:")
    app = create_app(
        dict(
            ble_enabled=False,
            research_enabled=True,
            research_architecture="legacy",
            research_models=str(tmp_path / "models"),
            allowed_clients=["127.0.0.1"],
        ),
        store,
    )
    client = TestClient(app, client=("127.0.0.1", 50000))
    try:
        store.save(
            "research_event",
            "exercise-opt-in",
            "p001",
            NOW - timedelta(days=6),
            dict(kind="preferences", payload=dict(exercise_proposals_enabled=True)),
        )
        session_ids = []
        for days_ago in range(5, -1, -1):
            clock[0] = NOW - timedelta(days=days_ago)
            measured = clock[0] - timedelta(minutes=5)
            started = clock[0] - timedelta(minutes=10)
            session_id = f"uploaded-day-{days_ago}"
            session_ids.append(session_id)
            # These are synthetic context-engine outputs, not replacements for
            # the real typing-window, topology, detector or queue computation.
            store.save(
                "context_inference",
                f"context-day-{days_ago}",
                "p001",
                clock[0],
                dict(
                    place=dict(id="place_lab", name="研究室"),
                    task=dict(id="task_analysis", name="分析"),
                ),
            )
            response = client.post(
                "/api/sessions",
                json=dict(
                    session_id=session_id,
                    participant_id="p001",
                    device_id="phone-a",
                    started_at=started.isoformat(),
                    ended_at=measured.isoformat(),
                    close_reason="keyboard_hidden",
                    events=[
                        dict(
                            type="kana",
                            time=(started + timedelta(seconds=index)).isoformat(),
                            data=dict(input_mode="kana"),
                        )
                        for index in range(40)
                    ],
                    typing=dict(total_typed_characters=40),
                    context=dict(
                        step_count=1000 if days_ago == 0 else 4000,
                        measurement_updated_at=dict(step_count=measured.isoformat()),
                    ),
                ),
            )
            assert response.status_code == 200
            assert response.json()["inserted"] is True

        rows = store.rows("p001")
        sessions = [row for row in rows if row["kind"] == "session"]
        raw = [row for row in rows if row["kind"] == "step_snapshot"]
        bound = [row for row in rows if row["kind"] == "state_step_snapshot"]
        assert len(sessions) == len(raw) == len(bound) == 6
        assert {row["id"] for row in raw} == {row["id"] for row in bound} == set(session_ids)
        assert len({row["payload"]["state_id"] for row in bound}) == 1
        assert {row["payload"]["device_id"] for row in bound} == {"phone-a"}
        immutable_sources = deepcopy(
            [row for row in rows if row["kind"] in ("session", "context_inference")]
        )

        response = client.get("/api/questions/pending/p001")
        assert response.status_code == 200
        proposal = response.json()
        assert proposal["kind"] == "exerciseProposal"
        evidence = proposal["pmtt"]
        assert evidence["measurement_basis"] == "state_conditioned_daily_cumulative"
        assert evidence["baseline_stage"] == "formal"
        assert evidence["baseline_days"] == 5
        assert evidence["usual_steps"] == 4000
        assert evidence["today_steps"] == 1000
        assert evidence["shortage_steps"] == 3000
        assert len(evidence["candidates"]) == 4
        assert evidence["evidence_id"] == evidence["state_evidence_id"] == "uploaded-day-0"
        assert {value["evidence_id"] for value in evidence["baseline_observations"]} == {
            f"uploaded-day-{day}" for day in range(1, 6)
        }
        assert client.get("/api/questions/pending/p001").json()["id"] == proposal["id"]

        graph_response = client.get("/api/research/p001/pmtt")
        assert graph_response.status_code == 200
        graph = graph_response.json()
        proposal_node = f"proposal:{proposal['id']}"
        nodes = {node["id"]: node for node in graph["nodes"]}
        assert nodes[proposal_node]["kind"] == "ExerciseProposal"
        support = [
            edge for edge in graph["edges"]
            if edge["target"] == proposal_node and edge["kind"] == "supports"
        ]
        assert {
            (edge["evidence_role"], edge["source"]) for edge in support
        } == {
            ("measurement", "step_snapshot:uploaded-day-0"),
            ("state", "state_step_snapshot:uploaded-day-0"),
            *{
                ("baseline", f"state_step_snapshot:uploaded-day-{day}")
                for day in range(1, 6)
            },
        }
        assert all(edge["source"] in nodes for edge in support)
        assert [
            row for row in store.rows("p001")
            if row["kind"] in ("session", "context_inference")
        ] == immutable_sources
    finally:
        client.close()
        store.close()
