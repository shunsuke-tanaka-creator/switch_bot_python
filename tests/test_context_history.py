"""An isolated, synthetic record store for context history and worker tests."""
from datetime import timedelta
import time

from fastapi.testclient import TestClient
import httpx
import pytest

from lifelog_server import Store, create_app
from research.context_history import save_assignments
from research.data import dt

AT = dt("2026-01-14T00:00:00+09:00")
URL = "/api/research/test/context/history"


def application(tmp_path, **settings):
    return create_app(
        dict(ble_enabled=False, allowed_clients=["testclient"], research_models=str(tmp_path),
             research_architecture="discovery", **settings),
        Store(tmp_path / "synthetic.sqlite3"),
    )


def post_event(client, key, at, kind, **payload):
    result = client.post("/api/research/test/events", json=dict(
        participant_id="test", event_id=key, occurred_at=at.isoformat(), kind=kind, payload=payload,
    ))
    assert result.status_code == 200, result.text
    return result.json()["inserted"]


def test_retained_history_seek_reopen_and_privacy(tmp_path, monkeypatch):
    app = application(tmp_path)
    store = app.state.store
    for i in range(320):
        t = AT - timedelta(minutes=i // 2)
        store.save("context_inference", str(i), "test", t, dict(
            at=t.isoformat(), mode="live", status="ready",
            place=dict(id=f"place_{i}", source="model", status="estimated", text="DO_NOT_SEND"),
            task=dict(candidate_id="task_one", status="candidate", source="model"),
            model=dict(experiment_id="model-A", features=["DO_NOT_SEND"]),
            current=dict(mood=3), feature_vector=["DO_NOT_SEND"]))
    for i, kwargs in enumerate([dict(mode="review"), dict(data_mode="combined"), dict(contains_sample=True),
                               dict(model=dict(contains_sample=True)), dict(data_mode="sample")]):
        store.save("context_inference", f"excluded-{i}", "test", AT, dict(status="DO_NOT_SEND", **kwargs))
    store.save("context_review", "review", "test", AT, dict(original_live=[dict(status="DO_NOT_SEND")]))
    store.save("context_inference", "foreign", "other", AT, dict(status="DO_NOT_SEND"))
    store.save("session", "text", "test", AT, dict(text="DO_NOT_SEND"))
    store.save("narrative", "answer", "test", AT, dict(free_text="DO_NOT_SEND"))
    store.close()
    reopened = application(tmp_path)
    store = reopened.state.store

    def forbidden(*args, **kwargs):
        pytest.fail("History must not scan all records, call a model, or load the context snapshot")

    monkeypatch.setattr(store, "rows", forbidden)
    monkeypatch.setattr(reopened.state.research, "context_snapshot", forbidden)
    monkeypatch.setattr(reopened.state.research.context, "infer", forbidden)
    with TestClient(reopened) as client:
        seen, params = [], dict(limit=47)
        while True:
            response = client.get(URL, params=params)
            assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
            assert "DO_NOT_SEND" not in response.text and "current" not in response.text
            page = response.json()
            assert page["worker_enabled"] is False
            for item in page["items"]:
                seen.append(item["place"]["id"])
                assert item["model_id"] == "model-A" and item["recorded_at"] is None
                assert item["task"] == dict(candidate_id="task_one", source="model", status="candidate")
            if not page["next_cursor"]:
                break
            if "cursor" not in params:
                # A late page arriving during the scan belongs on the next refresh.
                store.save("context_inference", "late", "test", AT-timedelta(minutes=87), dict(status="late"))
                token = page["next_cursor"]
                assert client.get(URL.replace("/test/", "/other/"), params=dict(cursor=token)).status_code == 422
                assert client.get(URL, params=dict(source="answers", cursor=token)).status_code == 422
            params["cursor"] = page["next_cursor"]
        assert seen == [f"place_{i ^ 1}" for i in range(320)]
        current = client.get(URL, params=dict(day="2026-01-14")).json()
        assert [e["place"]["id"] for e in current["items"]] == ["place_1", "place_0"]
        assert client.get(URL, params=dict(day="2026-01-15")).json()["items"] == []
        assert client.get(URL.replace("test/", "test-sample/")).status_code == 422
        for invalid in [dict(source="review"), dict(data_mode="combined"), dict(day="2026-02-30"),
                        dict(day="20260101"), dict(limit=0), dict(limit=101), dict(cursor="bad"),
                        dict(cursor="1:9"), dict(cursor="9999999999999999999:1")]:
            assert client.get(URL, params=invalid).status_code == 422


def test_answer_intervals_renames_merges_and_review_never_change_original(tmp_path, monkeypatch):
    now = AT + timedelta(days=2)
    monkeypatch.setattr("research.service.utc", lambda: now)
    app = application(tmp_path)
    with TestClient(app) as client:
        store = app.state.store
        store.save("context_inference", "then", "test", AT, dict(
            at=AT.isoformat(), architecture="discovery", model_id="original",
            place=dict(id="place_before", name="以前の名前", status="estimated", source="model"),
            behavior=dict(id=None, status="unknown", source="model")))
        before = client.get(URL).json()
        args = dict(axis="place", start=(AT-timedelta(minutes=5)).isoformat(), end=AT.isoformat())
        for i, key in enumerate(["place_before", "place_after", "unknown", "moving"]):
            t = AT+timedelta(minutes=i+1)
            assert post_event(client, str(i), t, "context_label", class_id=key, **args)
            assert not post_event(client, str(i), t, "context_label", class_id=key, **args)
        post_event(client, "name", now, "context_name", axis="place", class_id="place_before", name="後の名前")
        post_event(client, "merge", now, "context_merge", axis="place",
                   source_id="place_before", target_id="place_after")
        assert client.post("/api/research/test/context/review/2026-01-14").status_code == 200
        after = client.get(URL).json()
        assert before == after
        item, = after["items"]
        assert item["place"]["id"] == "place_before" and item["place"]["name"] == "以前の名前"
        assert item["task"] == dict(id=None, status="unknown", source="model")
        answers = client.get(URL, params=dict(source="answers", day="2026-01-14")).json()["items"]
        assert [v["place"]["id"] for v in answers] == [None, None, "place_after", "place_before"]
        assert [v["place"]["status"] for v in answers] == ["moving", "unknown", "confirmed", "confirmed"]
        assert all(v["task"] is None and dt(v["start"]) < dt(v["end"]) == AT for v in answers)


def test_real_adoption_trace_matches_map_and_preserves_prior_models(tmp_path, monkeypatch):
    from research.discovery_map import DiscoveryMap
    from research.discovery_learning import source_rows

    app = application(tmp_path, discovery_epochs=1, discovery_hidden=4, context_device="cpu")
    engine, store = app.state.research, app.state.store
    start = AT - timedelta(days=8) + timedelta(hours=9, minutes=55)
    for day in range(8):
        for hour in range(4):
            t = start + timedelta(days=day, hours=hour)
            store.save("session", f"s-{day}-{hour}", "test", t,
                       dict(started_at=(t-timedelta(minutes=2)).isoformat(), ended_at=t.isoformat(),
                            received_at=t.isoformat(), events=[dict(type="key", time=t.isoformat(), data={})]))
    end = start + timedelta(minutes=5)
    store.save("research_event", "known", "test", end, dict(
        kind="context_label", payload=dict(axis="place", class_id="place_known",
                                           start=start.isoformat(), end=end.isoformat())))
    monkeypatch.setattr(engine, "preview_at", lambda *args: AT)
    actual = {}
    original = DiscoveryMap.observe

    def observe(self, value, at, identity=None):
        key = original(self, value, at, identity)
        actual[at, self.axis] = key
        return key

    monkeypatch.setattr(DiscoveryMap, "observe", observe)
    result = engine.train("test")
    assert result["promoted"] and result["status"] == "trained"
    state = engine.discovery.load("test")[0]
    assert "context_assignments" not in result
    assert not any(r["kind"] == "context_assignment" for r in source_rows(store.rows("test")))
    with TestClient(app) as client:
        def training():
            return client.get(URL, params=dict(source="training", limit=100)).json()["items"]

        first = training()
        assert len(first) == result["train_n"] == len(actual) // 2
        assert {e["at"] for e in first} == set(result["example_times"]["train"])
        for item in first:
            assert item["model_id"] == result["experiment_id"]
            assert item["recorded_at"] and dt(item["trained_through"]) == AT
            for wire, axis in [("place", "place"), ("task", "behavior")]:
                value = item[wire]
                assert (value["id"] or value["candidate_id"]) == actual[item["at"], axis]
        assert first[-1]["place"]["id"] == "place_known"
        assert first[-1]["task"]["status"] == "candidate"
        assert client.get(URL).json()["items"] == []
        save_assignments(store, "test", state)
        for change in [dict(contains_sample=True), dict(data_mode="combined"), dict(promoted=False)]:
            save_assignments(store, "test", dict(state, report=dict(result, experiment_id="excluded", **change)))
        assert training() == first
        # Identical synthetic observations one hour later: same scores, a separate run.
        monkeypatch.setattr(engine, "preview_at", lambda *args: AT + timedelta(hours=1))
        second = engine.train("test", force=True)
        assert second["promoted"] and second["experiment_id"] != result["experiment_id"]
        all_items = training()
        assert len(all_items) == 2 * len(first)
        assert [x for x in all_items if x["model_id"] == result["experiment_id"]] == first


def test_worker_records_original_model_axis_before_human_override(tmp_path, monkeypatch):
    monkeypatch.setattr("research.service.utc", lambda: AT)
    app = application(tmp_path, research_enabled=True)
    store, engine = app.state.store, app.state.research
    store.save("research_event", "override", "test", AT, dict(
        kind="context_label", payload=dict(axis="task", class_id="task_confirmed",
            start=(AT - timedelta(minutes=5)).isoformat(), end=AT.isoformat())))
    # Isolate the real worker, label overlay and persistence from the ML tests above.
    monkeypatch.setattr(engine, "train", lambda *args: {})
    monkeypatch.setattr(engine.discovery, "infer", lambda *args, **kwargs: dict(
        at=AT.isoformat(), architecture="discovery", model_id="live",
        place=None, task=dict(id=None, candidate_id="task_before", status="candidate", source="model")))
    with TestClient(app) as client:
        for _ in range(100):
            page = client.get(URL).json()
            if page["items"]:
                break
            time.sleep(.01)
        item, = page["items"]
        assert page["worker_enabled"] and dt(item["recorded_at"]) == AT
        assert item["before_confirmation"]["task"]["candidate_id"] == "task_before"
        assert item["task"]["id"] == "task_confirmed" and item["task"]["source"] == "self_report"
        assert item["place"] is None


def test_history_is_forwarded_to_research_host(tmp_path, monkeypatch):
    seen = []
    def handler(request):
        seen.append((request.url.path, dict(request.url.params)))
        return httpx.Response(200, json=dict(items=[], source="training", worker_enabled=True))
    original = httpx.AsyncClient
    monkeypatch.setattr("research.service.httpx.AsyncClient",
                        lambda **kw: original(transport=httpx.MockTransport(handler), **kw))
    app = application(tmp_path, research_upstream="http://upstream.invalid")
    with TestClient(app) as client:
        params = dict(source="training", day="2026-01-14", limit="2", cursor="3:2")
        assert client.get(URL, params=params).json()["worker_enabled"]
        assert seen == [(URL, params)]
