"""Synthetic, keyboard-shaped questions, answers, labels and edits. No device data."""
from datetime import timedelta
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from lifelog_server import Store, create_app
from research.context_data import catalog, annotations
from research.context_learning import annotation_fingerprint, fingerprint
from research.data import ACTIVITIES, ACTIVITY_LABELS, dt
from research.discovery_learning import annotation_digest, source_rows
from research.questions import render_context_check
from research.task_categories import categories


P = "keyboard-test"
PATH = f"/api/research/{P}"
T = dt("2026-11-18T12:00:00+09:00")


def event(kind, event_id, body, now=T, p=P):
    return dict(schema_version="research-v2", kind=kind, event_id=event_id,
                participant_id=p, occurred_at=now.isoformat(), payload=body)


def label(key, at, qid=None):
    body = dict(axis="task", class_id=key, start=(at - timedelta(minutes=5)).isoformat(),
                end=at.isoformat())
    if qid:
        body["question_id"] = qid
    return event("context_label", "context-answer-" + (qid or (key + at.isoformat())), body, at)


def category(key, code="desk_work", qid=None, event_id="c1", at=T):
    body = dict(class_id=key, activity=code)
    if qid is not None:
        body["question_id"] = qid
    return event("task_category", event_id, body, at)


def config(tmp_path, **extra):
    return dict(research_enabled=True, ble_enabled=False, allowed_clients=["testclient"],
                research_models=str(tmp_path / "models"), **extra)


def session(store, end):
    store.save("session", end.isoformat(), P, end, dict(
        started_at=(end - timedelta(minutes=3)).isoformat(), ended_at=end.isoformat(),
        events=[], context=dict(calendar_events=[], measurement_updated_at={})))


@pytest.fixture
def api(tmp_path, monkeypatch, request):
    clock = [T]
    monkeypatch.setattr("research.service.utc", lambda: clock[0])
    store = Store(tmp_path / "test.sqlite")
    app = create_app(config(tmp_path, research_architecture=getattr(request, "param", "legacy")), store)
    # Do not start the production background tasks.
    client = TestClient(app)
    yield client, store, clock
    client.close()
    store.close()


def offer(api):
    client, store, clock = api
    clock[0] -= timedelta(days=1)
    session(store, clock[0] - timedelta(minutes=20))
    place = client.get(f"/api/questions/pending/{P}").json()
    assert place["kind"] == "placeCheck"
    assert "unclassifiedTaskIDs" not in place
    clock[0] = T
    session(store, T - timedelta(minutes=20))
    task = client.get(f"/api/questions/pending/{P}").json()
    assert task["kind"] == "taskCheck"
    key = next(o["value"] for o in task["options"] if o["label"] == "新しいタスク")
    assert task["unclassifiedTaskIDs"] == [key]
    assert "unknown" not in task["unclassifiedTaskIDs"]
    return task, key


def get(client):
    result = client.get(PATH + "/task-categories")
    assert result.status_code == 200, result.text
    assert result.json()["participantID"] == P
    return result.json()["tasks"]


def post(client, body, status=200):
    result = client.post(PATH + "/events", json=body)
    assert result.status_code == status, result.text
    return result.json()


@pytest.mark.parametrize("reverse", [False, True])
def test_keyboard_full_flow_and_outbox_order(api, reverse):
    client, store, clock = api
    q, key = offer(api)
    qid = q["id"]
    answer = label(key, dt(q["detectedAt"]), qid)
    choice = category(key, qid=qid)
    first, second = (choice, answer) if reverse else (answer, choice)
    assert post(client, first)["inserted"]
    if reverse:
        assert not get(client)
        assert client.get(f"/api/questions/pending/{P}").json()["id"] == qid
    else:
        assert get(client)[0]["activity"] is None
    assert post(client, second)["inserted"]
    assert get(client)[0]["activity"] == "desk_work"
    assert get(client)[0]["id"] == key
    assert not post(client, choice)["inserted"]
    post(client, category(key, "reading", qid), 422)
    issued = [r for r in store.rows(P) if r["kind"] == "question_issued"]
    assert len(issued) == 2
    assert client.get(f"/api/questions/pending/{P}").status_code == 204
    assert get(client)[0]["description"].startswith("デスクワーク（#")
    # A correction wins over a later-arriving response to this old offer.
    clock[0] = T + timedelta(minutes=10)
    post(client, category(key, "study", event_id="edit", at=clock[0]))
    clock[0] += timedelta(minutes=1)
    post(client, category(key, "meeting", qid, "late", clock[0]))
    assert get(client)[0]["activity"] == "study"
    assert categories(store.rows(P), T) == {key: "desk_work"}
    clock[0] += timedelta(minutes=1)
    post(client, category(key, "unclassified", event_id="clear", at=clock[0]))
    assert get(client)[0]["activity"] is None
    assert annotations(store.rows(P), clock[0])[0]["class_id"] == key


def test_same_category_distinct_ids_no_model_or_history_mutation(api, tmp_path):
    client, store, clock = api
    # Two independent IDs, each observed over two different days.
    for days in (1, 0):
        for index, key in enumerate(("task_XXXX", "task_YYYY")):
            post(client, label(key, T - timedelta(days=days, minutes=index * 10 + 10)))
    clock[0] += timedelta(minutes=1)
    before = store.rows(P)
    for key in ("task_XXXX", "task_YYYY"):
        post(client, category(key, event_id="tag-" + key, at=clock[0]))
    after = store.rows(P)
    assert before == [r for r in after if r["payload"]["kind"] == "context_label"]
    assert catalog(before, clock[0]) == catalog(after, clock[0])
    assert source_rows(before) == source_rows(after)
    for digest in (fingerprint, annotation_fingerprint, annotation_digest):
        assert digest(before) == digest(after)
    tasks = get(client)
    assert {t["id"] for t in tasks} == {"task_XXXX", "task_YYYY"}
    assert {t["activity"] for t in tasks} == {"desk_work"}
    assert len({t["description"].split("・")[0] for t in tasks}) == 2
    assert all(t["id"] not in t["description"] for t in tasks)
    captured = render_context_check(after, clock[0], "task")
    assert all(o["label"].startswith("デスクワーク") for o in captured["options"][:2])
    assert len(captured["unclassifiedTaskIDs"]) == 1  # new task only
    assert not {"task_XXXX", "task_YYYY"}.intersection(captured["unclassifiedTaskIDs"])
    snapshot = client.get(PATH + "/context").json()
    assert {n["activity"] for n in snapshot["nodes"]["task"]} == {"desk_work"}
    assert not snapshot["nodes"]["place"]
    # A fresh reader restores the result entirely from the append-only record.
    replica = Store(tmp_path / "test.sqlite")
    try:
        assert categories(replica.rows(P), clock[0]) == {"task_XXXX": "desk_work", "task_YYYY": "desk_work"}
    finally:
        replica.close()


def test_only_offered_or_confirmed_ids_and_fixed_options(api):
    client, store, clock = api
    q, key = offer(api)
    invalid = [
        category(key), category("unknown"), category("moving"), category("place_1"),
        category("task_bad id"), category("task_", "desk_work"), category("task_fake", qid=q["id"]),
        category(key, qid="wrong"), category(key, "unclassified", q["id"]),
        category(key, "other", q["id"]), category(key, qid=""), category(key, "読書", q["id"]),
    ]
    extra = category(key, qid=q["id"])
    extra["payload"]["free_text"] = "not permitted"
    for attempt in invalid + [extra]:
        post(client, attempt, 422)
    post(client, label("unknown", T, q["id"]))
    post(client, category(key, qid=q["id"]), 422)
    assert not get(client)
    store.save("context_candidate", "k", P, T, dict(axis="task", class_id="task_inferred", anchor=T.isoformat()))
    post(client, category("task_inferred"), 422)
    assert not get(client)
    assert len(ACTIVITY_LABELS) == len(ACTIVITIES) == 24
    post(client, label("task_manual", T))
    for code in ACTIVITIES:
        clock[0] += timedelta(seconds=1)
        post(client, category("task_manual", code, event_id=code, at=clock[0]))
        assert get(client)[0]["activity"] == code


def test_participant_and_preview_isolation(api):
    client, store, clock = api
    post(client, label("task_same", T))
    post(client, category("task_same"))
    assert client.get("/api/research/another/task-categories").json()["tasks"] == []
    assert client.get(PATH + "/task-categories?data_mode=combined").status_code == 422
    assert client.post(PATH + "/events?data_mode=combined", json=category("task_same")).status_code == 422
    assert client.get(PATH + "-sample/task-categories").status_code == 422
    for p in ("another", P + "-sample"):
        body = dict(category("task_same"), participant_id=p)
        assert client.post(f"/api/research/{p}/events", json=body).status_code == 422
        post(client, body, 422)
    body = dict(label("task_same", T), participant_id="another")
    assert client.post("/api/research/another/events", json=body).status_code == 200
    assert client.get("/api/research/another/task-categories").json()["tasks"][0]["activity"] is None
    assert not categories(store.rows(P) + store.rows("another"), clock[0])


def test_forwarder_does_not_publish_rejected_category_locally(tmp_path, monkeypatch):
    store = Store(":memory:")
    app = create_app(config(tmp_path, research_upstream="http://test.invalid"), store)
    responses = [422, 200]
    def upstream(request):
        assert request.method == "POST" and str(request.url) == "http://test.invalid" + PATH + "/events"
        return httpx.Response(responses.pop(0), json={"inserted": True})
    client_type = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client_type(
        transport=httpx.MockTransport(upstream), trust_env=False, **kwargs))
    try:
        client = TestClient(app)
        post(client, category("task_fake"), 422)
        assert not store.rows(P)
        post(client, category("task_remote", qid="only-on-primary"))
        assert len(store.rows(P)) == 1
    finally:
        store.close()


@pytest.mark.parametrize("api", ["legacy", "discovery"], indirect=True)
def test_actual_swift_encoded_outbox_contract(api, monkeypatch):
    """The fixture was emitted by TaskCategoryTests on the iOS Simulator."""
    client, store, clock = api
    ids = iter(["test-q0", "test-q1"])
    monkeypatch.setattr("research.questions.uuid4", lambda: next(ids))
    q, key = offer(api)
    fixture = Path(__file__).with_name("fixtures") / "keyboard-task-wire.json"
    choice, answer = json.loads(fixture.read_text())
    assert q["id"] == choice["payload"]["question_id"] == answer["payload"]["question_id"]
    assert key == choice["payload"]["class_id"] == answer["payload"]["class_id"]
    # The keyboard made the choice on time but both uploads arrive after expiry.
    clock[0] += timedelta(hours=2)
    assert post(client, choice)["inserted"] and not get(client)
    assert post(client, answer)["inserted"]
    assert get(client)[0]["activity"] == "desk_work"
    assert not post(client, choice)["inserted"]
    assert not post(client, answer)["inserted"]
    assert len([r for r in store.rows(P) if r["kind"] == "research_event"]) == 2
    view = client.get(PATH + "/context").json()
    assert view["nodes"]["task"][0]["activity"] == "desk_work"
    if view.get("architecture") == "discovery":
        assert view["task_role"] == "behavior_wire_alias"


def test_expired_unknown_and_superseded_confirmations(api):
    client, store, clock = api
    q, key = offer(api)
    for stamp in (T - timedelta(seconds=1), dt(q["expiresAt"])):
        post(client, category(key, qid=q["id"], at=stamp), 422)
    early = category(key, qid=q["id"])
    post(client, early)
    post(client, label("unknown", T, q["id"]))
    assert not get(client)
    assert not categories(store.rows(P), T)
    # An unrelated later confirmation of the same ID cannot activate this choice.
    clock[0] += timedelta(minutes=15)
    post(client, label(key, clock[0]))
    assert get(client)[0]["activity"] is None
    chosen = category(key, event_id="manual", at=clock[0])
    post(client, chosen)
    assert get(client)[0]["activity"] == "desk_work"
    clock[0] += timedelta(minutes=1)
    correction = label("task_corrected", clock[0] - timedelta(minutes=1))
    correction["occurred_at"] = clock[0].isoformat()
    post(client, correction)
    assert [r["id"] for r in get(client)] == ["task_corrected"]
    assert not categories(store.rows(P), clock[0])
    assert not post(client, chosen)["inserted"]
    post(client, category(key, "reading", event_id="manual", at=clock[0]), 422)


def test_merge_does_not_reassign_categories_or_break_offline_replay(api):
    client, store, clock = api
    post(client, label("task_A", T - timedelta(minutes=10)))
    post(client, label("task_B", T))
    first = category("task_A")
    post(client, first)
    clock[0] += timedelta(minutes=1)
    post(client, event("context_merge", "merge", dict(axis="task", source_id="task_A",
                                                      target_id="task_B"), clock[0]))
    assert [(x["id"], x["activity"]) for x in get(client)] == [("task_B", None)]
    assert not post(client, first)["inserted"]
    post(client, category("task_A", event_id="too-late", at=clock[0]), 422)
    assert not categories(store.rows(P), clock[0])


def test_reusing_pending_question_after_edit_preserves_original_evidence(api):
    client, store, clock = api
    key = "task_XXXX"
    for days in (3, 2):
        post(client, label(key, T - timedelta(days=days)))
    clock[0] -= timedelta(days=1)
    session(store, clock[0] - timedelta(minutes=20))
    endpoint = f"/api/questions/pending/{P}"
    assert client.get(endpoint).json()["kind"] == "placeCheck"
    clock[0] = T
    session(store, T - timedelta(minutes=20))
    q = client.get(endpoint).json()
    assert q["kind"] == "taskCheck" and key in q["unclassifiedTaskIDs"]
    snapshot = [r for r in store.rows(P) if r["kind"].startswith("question_")]
    clock[0] += timedelta(minutes=1)
    post(client, category(key, "study", event_id="manual", at=clock[0]))
    latest = client.get(endpoint).json()
    assert key not in latest["unclassifiedTaskIDs"]
    assert latest["options"] == q["options"] and latest["id"] == q["id"]
    preview = client.get(PATH + "/proposal-preview").json()["question"]
    assert preview["id"] == q["id"] and "unclassifiedTaskIDs" not in preview
    assert snapshot == [r for r in store.rows(P) if r["kind"].startswith("question_")]


def test_forwarding_proxy_roundtrip_with_missing_local_question(api, tmp_path, monkeypatch):
    primary, _, _ = api
    q, key = offer(api)
    # The Mac is a collecting proxy, not the owner of the question queue.
    store = Store(":memory:")
    app = create_app(config(tmp_path, research_upstream="http://testserver"), store)
    factory = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: factory(
        transport=httpx.ASGITransport(app=primary.app, client=("testclient", 50000)), **kwargs))
    proxy = TestClient(app)
    try:
        assert not store.rows(P)
        assert proxy.get(f"/api/questions/pending/{P}").json()["id"] == q["id"]
        choice = category(key, qid=q["id"])
        assert post(proxy, choice)["inserted"] and not get(proxy)
        assert post(proxy, label(key, T, q["id"]))["inserted"]
        assert get(proxy) == get(primary)
        assert get(proxy)[0]["activity"] == "desk_work"
        assert not post(proxy, choice)["inserted"]
        post(proxy, category(key, "study", q["id"]), 422)
        assert [r["kind"] for r in store.rows(P)] == ["research_event", "research_event"]
    finally:
        proxy.close()
        store.close()
