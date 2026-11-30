"""Synthetic queue and HTTP delivery checks; no participant text is used."""

from copy import deepcopy
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from lifelog.store import Store
from lifelog_server import create_app
from research.data import dt
from research.insights import exercise_candidates
from research.questions import QuestionQueue


PARTICIPANT = "p001"
AT = dt("2026-11-30T16:00:00+09:00")


def available_exercise():
    return dict(
        status="available",
        low=True,
        provisional=True,
        baseline_stage="provisional",
        baseline_days=3,
        baseline_occurrences=3,
        context=dict(
            state_id="pattern:lab-analysis",
            place_id="place_lab",
            place_name="研究室",
            action_id="task_analysis",
            action_name="分析",
            observed_at=AT.replace(hour=9, minute=50).isoformat(),
        ),
        measurement_basis="state_conditioned_daily_cumulative",
        measurement_at=AT.replace(hour=10, minute=15).isoformat(),
        measurement_age_seconds=20700,
        measurement_freshness="same_day",
        usual_steps=4000,
        lower_quartile_steps=3800,
        today_steps=1000,
        shortage_steps=3000,
        minimum_shortage_steps=500,
        minimum_shortage_fraction=0.25,
        cadence_steps_per_minute=100,
        walking_equivalent_minutes=30,
        candidates=exercise_candidates(3000),
        evidence_id="raw-today",
        state_evidence_id="state-today",
        carry_evidence_id="raw-today",
        carry_evidence_kind="positive_daily_counter",
        comparison_horizon="10:15:00",
        device_id="phone",
        baseline_observations=[
            dict(evidence_id=f"state-history-{day}") for day in range(3)
        ],
    )


class FixedInsights:
    def __init__(self):
        self.exercise = available_exercise()
        self.fatigue = {}
        self.aliases = {}

    def snapshot(self, *args):
        return dict(
            fatigue=deepcopy(self.fatigue),
            typing={},
            exercise=deepcopy(self.exercise),
            patterns=dict(aliases=deepcopy(self.aliases)),
        )


def event(store, kind, at, payload, identifier=None):
    store.save(
        "research_event",
        identifier or f"{kind}:{at.isoformat()}",
        PARTICIPANT,
        at,
        dict(kind=kind, payload=payload),
    )


def preferences(store, **values):
    event(
        store,
        "preferences",
        AT - timedelta(days=1),
        dict(exercise_proposals_enabled=True, **values),
    )


def previous_question(store, identifier, at, kind="weatherMood", completed=True):
    question = dict(
        id=identifier,
        kind=kind,
        expiresAt=(at + timedelta(minutes=30)).isoformat(),
    )
    store.save("question_issued", identifier, PARTICIPANT, at, question)
    if completed:
        store.save(
            "narrative", identifier, PARTICIPANT, at + timedelta(seconds=1),
            dict(question=dict(kind=kind), answer=dict(label="declined")),
        )


@pytest.fixture
def queue_setup():
    store = Store(":memory:")
    insights = FixedInsights()
    yield store, insights, QuestionQueue(store, insights)
    store.close()


def test_enabled_exercise_uses_default_shared_budget_and_preserves_evidence(queue_setup):
    store, insights, queue = queue_setup
    preferences(store)
    before = store.rows(PARTICIPANT)
    preview = queue.preview(
        PARTICIPANT, AT, before, insights.snapshot(), before,
    )
    assert preview["question"]["kind"] == "exerciseProposal"
    assert store.rows(PARTICIPANT) == before
    question = queue.pending(PARTICIPANT, AT)
    assert question["kind"] == "exerciseProposal"
    assert queue.pending(PARTICIPANT, AT + timedelta(minutes=1)) == question
    assert len([r for r in store.rows(PARTICIPANT) if r["kind"] == "question_issued"]) == 1
    assert "10:15計測の日累積歩数は1000歩" in question["prompt"]
    assert "09:50に観測された" in question["prompt"]
    assert "3日分の暫定値" in question["prompt"]
    assert "100歩/分" in question["prompt"]
    assert len(question["options"]) == 6  # Four activities, decline, stop.
    for name in (
        "measurement_basis", "measurement_at", "measurement_age_seconds",
        "measurement_freshness", "state_evidence_id", "baseline_observations",
        "carry_evidence_kind", "comparison_horizon", "device_id",
    ):
        assert question["pmtt"][name] == insights.exercise[name]


def test_sample_preview_revalidates_a_real_reservation_using_real_evidence(queue_setup):
    store, insights, queue = queue_setup
    preferences(store)
    question = queue.pending(PARTICIPANT, AT)
    real_rows = store.rows(PARTICIPANT)
    sample_insight = dict(
        fatigue={}, typing={}, exercise=dict(status="insufficient_data", low=False),
    )
    preview = queue.preview(
        PARTICIPANT, AT + timedelta(minutes=1), [], sample_insight, real_rows,
    )
    assert preview["question"] == question
    assert preview["gates"]["exercise_pending_evidence"]["passed"]
    assert store.rows(PARTICIPANT) == real_rows


def test_default_budget_fatigue_candidate_does_not_starve_enabled_exercise(queue_setup):
    store, insights, queue = queue_setup
    preferences(store)
    insights.fatigue = dict(high=True, acute=True)
    assert queue.pending(PARTICIPANT, AT)["kind"] == "exerciseProposal"


def test_exercise_remains_explicit_opt_in(queue_setup):
    store, _, queue = queue_setup
    assert queue.pending(PARTICIPANT, AT)["kind"] != "exerciseProposal"


@pytest.mark.parametrize(
    "setting", ["questions_enabled", "interventions_enabled"],
)
def test_exercise_respects_shared_opt_out(queue_setup, setting):
    store, _, queue = queue_setup
    preferences(store, **{setting: False})
    question = queue.pending(PARTICIPANT, AT)
    assert question is None or question["kind"] != "exerciseProposal"


@pytest.mark.parametrize("hour", [0, 7, 22, 23])
def test_exercise_respects_active_hours_and_night_priority(queue_setup, hour):
    store, _, queue = queue_setup
    preferences(store)
    at = AT.replace(hour=hour)
    question = queue.pending(PARTICIPANT, at)
    if hour < 8:
        assert question is None
    else:
        assert question["kind"] == "nightReflection"


def test_exercise_respects_fresh_calendar_suppression(queue_setup):
    store, _, queue = queue_setup
    preferences(store)
    store.save(
        "session", "calendar", PARTICIPANT, AT - timedelta(minutes=1),
        dict(
            context=dict(
                measurement_updated_at=dict(calendar_events=AT.isoformat()),
                calendar_events=[
                    dict(
                        start=(AT - timedelta(minutes=5)).isoformat(),
                        end=(AT + timedelta(minutes=5)).isoformat(),
                    ),
                ],
            ),
        ),
    )
    assert queue.pending(PARTICIPANT, AT) is None


@pytest.mark.parametrize("ascending", [False, True])
def test_latest_idle_calendar_supersedes_older_busy_session_regardless_of_row_order(
    queue_setup, ascending,
):
    store, insights, queue = queue_setup
    preferences(store)
    for identifier, ended_at, events in (
        (
            "older-busy", AT - timedelta(minutes=10),
            [dict(
                start=(AT - timedelta(minutes=15)).isoformat(),
                end=(AT + timedelta(minutes=15)).isoformat(),
            )],
        ),
        ("latest-idle", AT - timedelta(minutes=1), []),
    ):
        store.save(
            "session", identifier, PARTICIPANT, ended_at,
            dict(
                ended_at=ended_at.isoformat(),
                context=dict(
                    measurement_updated_at=dict(calendar_events=ended_at.isoformat()),
                    calendar_events=events,
                ),
            ),
        )
    rows = sorted(store.rows(PARTICIPANT), key=lambda row: dt(row["at"]), reverse=not ascending)
    preview = queue.preview(PARTICIPANT, AT, rows, insights.snapshot(), rows)
    assert preview["gates"]["calendar_suppressed"]["passed"]
    assert preview["question"]["kind"] == "exerciseProposal"


@pytest.mark.parametrize(
    "context",
    [
        ["invalid-context"],
        dict(measurement_updated_at=["invalid-updates"]),
        dict(measurement_updated_at=dict(calendar_events=["invalid-timestamp"])),
        dict(
            measurement_updated_at=dict(calendar_events=AT.isoformat()),
            calendar_events=dict(start="invalid", end="invalid"),
        ),
        dict(
            measurement_updated_at=dict(calendar_events=AT.isoformat()),
            calendar_events=[None, dict(start="invalid", end=AT.isoformat()), {}],
        ),
    ],
)
def test_malformed_optional_calendar_context_does_not_crash_or_suppress(
    queue_setup, context,
):
    store, _, queue = queue_setup
    preferences(store)
    store.save(
        "session", "malformed-calendar", PARTICIPANT, AT - timedelta(minutes=1),
        dict(ended_at="invalid-optional-time", context=context),
    )
    assert queue.pending(PARTICIPANT, AT)["kind"] == "exerciseProposal"


@pytest.mark.parametrize("condition", ["gap", "night_reserve", "intervention_limit"])
def test_exercise_respects_budget_gap_and_intervention_cap(queue_setup, condition):
    store, _, queue = queue_setup
    preferences(store)
    if condition == "gap":
        previous_question(
            store, "recent", AT - timedelta(minutes=31), completed=False,
        )
    elif condition == "night_reserve":
        for i in range(3):
            previous_question(store, f"routine-{i}", AT - timedelta(hours=4 - i))
    else:
        for i in range(2):
            previous_question(
                store, f"offer-{i}", AT - timedelta(hours=4 - i), kind="breakCheck",
            )
    rows = store.rows(PARTICIPANT)
    preview = queue.preview(PARTICIPANT, AT, rows, queue.insights.snapshot(), rows)
    question = preview["question"]
    assert question is None or question["kind"] != "exerciseProposal"
    expected_gate = {
        "gap": "gap",
        "night_reserve": "daily_budget",
        "intervention_limit": "intervention_limit",
    }[condition]
    assert preview["gates"][expected_gate]["passed"] is False
    assert store.rows(PARTICIPANT) == rows


def test_exercise_same_day_state_cooldown_survives_answer_and_new_measurement(queue_setup):
    store, insights, queue = queue_setup
    preferences(store)
    first = queue.pending(PARTICIPANT, AT)
    store.save(
        "narrative", first["id"], PARTICIPANT, AT + timedelta(seconds=1),
        dict(question=dict(kind="exerciseProposal"), answer=dict(label="declined")),
    )
    insights.exercise["evidence_id"] = "new-measurement"
    second = queue.pending(PARTICIPANT, AT + timedelta(minutes=61))
    assert second is None or second["kind"] != "exerciseProposal"


def test_same_day_state_cooldown_follows_growing_map_merge_aliases(queue_setup):
    store, insights, queue = queue_setup
    preferences(store)
    first = queue.pending(PARTICIPANT, AT)
    store.save(
        "narrative", first["id"], PARTICIPANT, AT + timedelta(seconds=1),
        dict(question=dict(kind="exerciseProposal"), answer=dict(label="declined")),
    )
    old_state = insights.exercise["context"]["state_id"]
    insights.aliases = {
        old_state: "pattern:intermediate",
        "pattern:intermediate": "pattern:merged",
    }
    insights.exercise["context"]["state_id"] = "pattern:merged"
    insights.exercise["evidence_id"] = "new-counter"
    second = queue.pending(PARTICIPANT, AT + timedelta(minutes=61))
    assert second is None or second["kind"] != "exerciseProposal"


def test_previous_day_alias_does_not_consume_todays_state_cooldown(queue_setup):
    store, insights, queue = queue_setup
    preferences(store)
    store.save(
        "question_issued", "yesterday-offer", PARTICIPANT, AT - timedelta(days=1),
        dict(
            kind="exerciseProposal",
            eventType="exercise:2026-11-29:pattern:old",
            pmtt=dict(state=dict(state_id="pattern:old")),
            expiresAt=(AT - timedelta(hours=23)).isoformat(),
        ),
    )
    insights.aliases = {"pattern:old": insights.exercise["context"]["state_id"]}
    assert queue.pending(PARTICIPANT, AT)["kind"] == "exerciseProposal"


def test_pending_exercise_follows_aliases_without_changing_its_evidence(queue_setup):
    store, insights, queue = queue_setup
    preferences(store)
    first = queue.pending(PARTICIPANT, AT)
    old_state = insights.exercise["context"]["state_id"]
    insights.aliases = {old_state: "pattern:merged"}
    insights.exercise["context"]["state_id"] = "pattern:merged"
    assert queue.pending(PARTICIPANT, AT + timedelta(minutes=1)) == first


def test_new_state_can_receive_one_proposal_within_shared_limits(queue_setup):
    store, insights, queue = queue_setup
    preferences(store)
    first = queue.pending(PARTICIPANT, AT)
    store.save(
        "narrative", first["id"], PARTICIPANT, AT + timedelta(seconds=1),
        dict(question=dict(kind="exerciseProposal"), answer=dict(label="declined")),
    )
    insights.exercise["context"]["state_id"] = "pattern:home-reading"
    insights.exercise["evidence_id"] = "new-state-counter"
    second = queue.pending(PARTICIPANT, AT + timedelta(minutes=61))
    assert second["kind"] == "exerciseProposal"
    assert second["eventType"] != first["eventType"]


@pytest.mark.parametrize(
    "change", ["recovered", "state", "evidence", "state_evidence", "missing"],
)
def test_pending_exercise_revalidates_its_evidence_before_delivery(queue_setup, change):
    store, insights, queue = queue_setup
    preferences(store)
    queue.pending(PARTICIPANT, AT)
    if change == "recovered":
        insights.exercise["low"] = False
    elif change == "state":
        insights.exercise["context"]["state_id"] = "pattern:another-state"
    elif change == "evidence":
        insights.exercise["evidence_id"] = "later-raw-counter"
    elif change == "state_evidence":
        insights.exercise["state_evidence_id"] = "later-state-anchor"
    else:
        insights.exercise["status"] = "insufficient_data"
    assert queue.pending(PARTICIPANT, AT + timedelta(minutes=1)) is None


def test_deferred_exercise_waits_thirty_minutes_and_stop_disables_it(queue_setup):
    store, _, queue = queue_setup
    preferences(store)
    question = queue.pending(PARTICIPANT, AT)
    event(
        store, "question_state", AT + timedelta(seconds=1),
        dict(question_id=question["id"], state="deferred"),
    )
    assert queue.pending(PARTICIPANT, AT + timedelta(minutes=15)) is None
    assert queue.pending(PARTICIPANT, AT + timedelta(minutes=31)) == question
    event(
        store, "question_state", AT + timedelta(minutes=32),
        dict(question_id=question["id"], state="stop"),
    )
    assert queue.pending(PARTICIPANT, AT + timedelta(minutes=33)) is None


def test_exercise_is_returned_by_the_production_pending_http_route(tmp_path, monkeypatch):
    store = Store(":memory:")
    preferences(store)
    app = create_app(
        dict(
            ble_enabled=False, research_enabled=True,
            allowed_clients=["testclient"], research_models=str(tmp_path),
        ),
        store,
    )
    app.state.research.questions = QuestionQueue(store, FixedInsights())
    monkeypatch.setattr("research.service.utc", lambda: AT)
    # No lifespan is needed: this checks the installed production route without
    # starting unrelated training or inference workers.
    client = TestClient(app)
    try:
        first = client.get(f"/api/questions/pending/{PARTICIPANT}")
        assert first.status_code == 200
        assert first.json()["kind"] == "exerciseProposal"
        second = client.get(f"/api/questions/pending/{PARTICIPANT}")
        assert second.status_code == 200
        assert second.json()["id"] == first.json()["id"]
        issued = [r for r in store.rows(PARTICIPANT) if r["kind"] == "question_issued"]
        assert len(issued) == 1
        assert issued[0]["payload"] == first.json()
    finally:
        client.close()
        store.close()
