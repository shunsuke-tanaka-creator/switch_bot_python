"""Synthetic weekly-task timelines. No personal data, trained model, or network."""
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from lifelog.store import Store
from lifelog_server import create_app
from research.data import dt
from research.context_data import annotations
from research.weekly_routine import candidate, KIND, OPTIONS
from research.discovery_learning import source_rows

P = "weekly-fixture"
AT = dt("2026-10-27T11:00:00+09:00")  # Tuesday
DAY = AT.replace(hour=10)
URL = f"/api/questions/pending/{P}"
NEW = URL + "?weekly_routine=true"


def row(kind, when, body, key=None):
    return dict(id=key or (kind+when.isoformat()), participant=P, kind=kind, at=when.isoformat(), payload=body)


def task(when, key, **extra):
    return row("research_event", when, dict(kind="context_label", payload=dict(
        axis="task", class_id=key, start=(when-timedelta(minutes=5)).isoformat(), end=when.isoformat()), **extra),
        key+when.isoformat())


def keyboard(when, purpose="normal"):
    return row("session", when, dict(ended_at=when.isoformat(), started_at=when.isoformat(),
        events=[dict(time=when.isoformat(), type="kana", data=dict(purpose=purpose))]))


def fixture():
    return [task(DAY-timedelta(weeks=w), "task_lab") for w in (1,2,4)] + [
        task(DAY, "task_other"), keyboard(DAY-timedelta(minutes=10)), keyboard(DAY+timedelta(minutes=22))]


def pick(rows, at=AT):
    return candidate(rows, at)[0]


def save(store, rows):
    for r in rows:
        store.save(r["kind"], r["id"], r["participant"], dt(r["at"]), r["payload"])


def test_weekly_learns_identity_not_category():
    rows=fixture()
    rows += [row("research_event", AT-timedelta(minutes=i), dict(kind="task_category",
             payload=dict(class_id=k, activity="desk_work"))) for i,k in enumerate(["task_lab","task_other"])]
    r=pick(rows)
    assert r["task_id"]=="task_lab" and r["weeks"]==3 and "火曜日" in r["prompt"]
    assert "未実施" not in r["prompt"] and "task_lab" not in r["prompt"]
    rows += [row("research_event", DAY, dict(kind="context_name", payload=dict(axis="task",
             class_id="task_lab",name="研究報告")), "name")]
    assert "研究報告" in pick(rows)["prompt"]


@pytest.mark.parametrize("alter", [
    lambda rows: rows[1:],  # insufficient distinct dates
    lambda rows: [rows[1]]*3 + rows[3:],  # repeated detections in a single week
    lambda rows: rows[:3] + rows[4:],  # no identified alternative
    lambda rows: rows[:-1],  # one-sided recording
    lambda rows: rows[:4]+[keyboard(DAY-timedelta(minutes=10),"assessment"),rows[-1]],
    lambda rows: rows+[task(DAY+timedelta(minutes=1),"task_lab")],
    lambda rows: rows+[row("context_inference",DAY,dict(task=dict(candidate_id="task_lab")))],
    lambda rows: [dict(rows[0], payload=dict(rows[0]["payload"], received_at=(AT+timedelta(hours=1)).isoformat()))]+rows[1:],
    lambda rows: [dict(rows[0],participant="another")]+rows[1:],
    lambda rows: [task(DAY-timedelta(weeks=1,hours=3), "task_lab")]+rows[1:],
    lambda rows: rows + [row("research_event", AT, dict(kind="context_merge",payload=dict(axis="task",source_id="task_lab",target_id="task_other")))],
    lambda rows: rows + [row("research_event", AT, dict(kind="context_label",payload=dict(axis="task",class_id="unknown",start=(DAY-timedelta(weeks=2,minutes=5)).isoformat(),end=(DAY-timedelta(weeks=2)).isoformat())))],
])
def test_no_false_prompt(alter):
    assert pick(alter(fixture())) is None


@pytest.mark.parametrize("now", [DAY+timedelta(minutes=20),AT+timedelta(days=1),AT.replace(hour=22)])
def test_time_limits(now):
    assert not pick(fixture(),now)


@pytest.fixture
def api(tmp_path,monkeypatch):
    clock=[AT]
    monkeypatch.setattr("research.service.utc",lambda:clock[0])
    monkeypatch.setattr("lifelog_server.now",lambda:clock[0])
    store=Store(tmp_path/"synthetic.sqlite")
    app=create_app(dict(research_enabled=True,research_architecture="discovery",research_models=str(tmp_path/"models"),
                        ble_enabled=False,allowed_clients=["testclient"]),store)
    # No production startup, BLE/health/ML provider calls; inject neutral model outputs.
    app.state.research.questions.insights.snapshot=lambda *args:dict(fatigue={},typing={},exercise={})
    save(store,fixture())
    with_client=TestClient(app)
    yield with_client,store,clock
    with_client.close()
    store.close()


@pytest.mark.parametrize("value",list(OPTIONS))
def test_keyboard_http_answer_no_duplicate_or_training(api,value):
    client,store,clock=api
    with ThreadPoolExecutor(4) as ex:
        results=list(ex.map(lambda _:client.get(NEW).json(),range(4)))
    q=results[0]
    assert q["kind"]==KIND and len({r["id"] for r in results})==1
    assert client.get(URL).status_code==204  # legacy app won't decode an unknown kind
    assert [o["value"] for o in q["options"]] == list(OPTIONS)
    assert len([r for r in store.rows(P) if r["kind"]=="question_issued"])==1
    prior=store.rows(P)
    before=annotations(prior,AT)
    selected=source_rows(prior)
    body=dict(participant_id=P, event_id=q["id"], question=dict(kind=KIND,prompt=q["prompt"]),
              answer=dict(label=value), detected_at=q["detectedAt"],answered_at=AT.isoformat())
    assert client.post("/api/narrative-events",json=body).json()=={"inserted":1}
    assert client.post("/api/narrative-events",json=body).json()=={"inserted":0}
    assert client.post("/api/narrative-events",json=dict(body,participant_id="someone_else")).status_code==422
    assert client.post("/api/narrative-events",json=dict(body,answer=dict(label="invalid"))).status_code==422
    other=next(v for v in OPTIONS if v!=value)
    assert client.post("/api/narrative-events",json=dict(body,answer=dict(label=other))).status_code==409
    assert client.get(NEW).status_code==204
    assert annotations(store.rows(P),AT)==before and source_rows(store.rows(P))==selected
    clock[0]+=timedelta(minutes=65)
    assert client.get(NEW).json()["kind"]=="weatherMood"


def test_pending_rechecked_when_task_detected_late(api):
    client,store,clock=api
    assert client.get(NEW).json()["kind"]==KIND
    save(store,[task(AT,"task_lab")])
    assert client.get(NEW).status_code==204


def test_regular_slots_legacy_client_and_daily_cap(api):
    client,store,clock=api
    clock[0]=DAY-timedelta(minutes=9)
    assert client.get(NEW).json()["kind"]=="weatherMood"  # no morning warning
    clock[0]=AT
    assert client.get(NEW).json()["kind"]==KIND
    clock[0]=AT+timedelta(hours=2)
    assert client.get(NEW).json()["kind"]=="currentState"
    clock[0]=AT.replace(hour=22)
    assert client.get(NEW).json()["kind"]=="nightReflection"
    assert len([r for r in store.rows(P) if r["kind"]=="question_issued"])==4


def test_no_new_kind_for_legacy_client(api):
    client,store,clock=api
    assert client.get(URL).json()["kind"]=="placeCheck"


def test_opt_out(api):
    client,store,clock=api
    save(store,[row("research_event",AT,dict(kind="preferences",payload=dict(questions_enabled=False)))])
    assert client.get(NEW).status_code==204


def test_verify_only_no_new_slots_cross_participant_and_late_data(api):
    client,store,clock=api
    verify=NEW+"&weekly_question_id="
    assert client.get(verify+"unknown").status_code==204
    assert not [r for r in store.rows(P) if r["kind"]=="question_issued"]
    q=client.get(NEW).json()
    assert client.get(verify+q["id"]).json()==q
    assert client.get(verify.replace(P, "other")+q["id"]).status_code==204
    save(store,[task(AT, "task_lab")])
    assert client.get(verify+q["id"]).status_code==204
    clock[0]+=timedelta(hours=2)
    assert client.get(verify+q["id"]).status_code==204
    assert len([r for r in store.rows(P) if r["kind"]=="question_issued"])==1


def test_busy_and_low_budget_suppress(api):
    client,store,clock=api
    event=dict(start=(AT-timedelta(minutes=5)).isoformat(),end=(AT+timedelta(minutes=5)).isoformat())
    r=keyboard(AT);r["payload"]["context"]=dict(calendar_events=[event],measurement_updated_at=dict(calendar_events=AT.isoformat()))
    save(store,[r])
    assert client.get(NEW).status_code==204
    clock[0]+=timedelta(minutes=6)
    save(store,[row("research_event",AT,dict(kind="preferences",payload=dict(daily_limit=0)))])
    assert client.get(NEW).status_code==204


def test_proxy_forwards_caps_probe_and_ack_only_on_primary(api,tmp_path,monkeypatch):
    import httpx
    primary,authoritative,clock=api
    store=Store(tmp_path/"replica.sqlite")
    app=create_app(dict(research_enabled=True,research_models=str(tmp_path/"replica-models"),
                        research_upstream="http://fixture",ble_enabled=False,allowed_clients=["testclient"]),store)
    proxy=TestClient(app)
    factory=httpx.AsyncClient
    up=httpx.ASGITransport(app=primary.app,client=("testclient",50001))
    monkeypatch.setattr(httpx,"AsyncClient",lambda **kw:factory(transport=up,**kw))
    try:
        q=proxy.get(NEW).json()
        probe=NEW+"&weekly_question_id="+q["id"]
        assert proxy.get(probe).json()["id"]==q["id"]
        body=dict(participant_id=P,event_id=q["id"],question=dict(kind=KIND,prompt=q["prompt"]),
                  answer=dict(label="routine_done"),detected_at=q["detectedAt"],answered_at=AT.isoformat())
        # An unavailable primary must never be acknowledged or mirrored as success.
        def offline(_):
            raise httpx.ConnectError("synthetic outage")
        monkeypatch.setattr(httpx,"AsyncClient",lambda **kw:factory(transport=httpx.MockTransport(offline),**kw))
        assert proxy.post("/api/narrative-events",json=body).status_code==503
        assert not store.rows(P)
        monkeypatch.setattr(httpx,"AsyncClient",lambda **kw:factory(transport=up,**kw))
        assert proxy.post("/api/narrative-events",json=body).json()=={"inserted":1}
        assert proxy.post("/api/narrative-events",json=body).json()=={"inserted":0}
        assert proxy.get(probe).status_code==204
        assert len(store.rows(P))==1 and len([r for r in authoritative.rows(P) if r["kind"]=="narrative"])==1
        assert not pick([r for r in store.rows(P) if r["kind"]=="narrative"])
    finally:
        proxy.close(); store.close()



def test_parent_poll_cannot_preempt_recent_keyboard_weekly_slot(api):
    client,store,clock=api
    clock[0]=DAY-timedelta(minutes=9)
    assert client.get(NEW).json()["kind"]=="weatherMood"
    assert len([r for r in store.rows(P) if r["kind"]=="weekly_keyboard_seen"])==1
    clock[0]=AT
    assert client.get(URL).json()["kind"]=="currentState"
    # Avoid asking while currentState is pending. When it expires, the same
    # receiver can ask without creating an extra daily slot.
    clock[0]=AT+timedelta(minutes=61)
    save(store,[keyboard(clock[0]-timedelta(minutes=5))])
    assert client.get(NEW).json()["kind"]==KIND
    assert len([r for r in store.rows(P) if r["kind"]=="weekly_keyboard_seen"])==1



def test_intervention_optout_withdraws_issued_proposal(api):
    client,store,clock=api
    q=client.get(NEW).json()
    save(store,[row("research_event",AT,dict(kind="preferences",payload=dict(interventions_enabled=False)))])
    assert client.get(NEW+"&weekly_question_id="+q["id"]).status_code==204
