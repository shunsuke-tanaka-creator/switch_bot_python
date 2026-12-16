"""Optional, participant-scoped display metadata. Never a map or activity target."""

from .data import ACTIVITY_LABELS, dt
from .topology import available_rows
from .context_data import catalog, node_descriptions, node_profiles


def categories(rows, at, *, profiles=None):
    """Replay a single participant's annotations, not predictions or activityCheck.

    Two outbox files can be delivered in either order. A question-bound choice
    is inert until the matching task was actually confirmed. The question's
    observation date orders automatic choices so a late upload cannot overwrite
    a more recent manual correction. Neither name nor axis aliases are changed.
    """
    events = available_rows((
        r for r in rows
        if r["kind"] == "research_event"
        and r["payload"]["kind"] in ("context_label", "task_category")
    ), dt(at))
    if len({r.get("participant") for r in events}) > 1:
        # No cross-participant projection in a combined preview, even on ID collision.
        return {}
    answers = {}
    for r in events:
        event = r["payload"]
        body = event["payload"]
        if event["kind"] == "context_label" and body["axis"] == "task" and body.get("question_id"):
            answers[body["question_id"]] = body

    latest = {}
    for r in events:
        event = r["payload"]
        if event["kind"] != "task_category":
            continue
        body = event["payload"]
        key, code = body["class_id"], body["activity"]
        qid = body.get("question_id")
        if qid:
            answer = answers.get(qid)
            if not answer or answer["class_id"] != key:
                continue
        # ID breaks ties deterministically even after an out-of-order re-import.
        rank = (dt(answers[qid]["end"] if qid else r["at"]), not qid, dt(r["at"]), r["id"])
        if key not in latest or rank > latest[key][0]:
            latest[key] = (rank, code)
    if not latest:
        return {}
    if profiles is None:
        profiles = node_profiles(rows, at)["task"]
    # A superseded interval or merged-away source should no longer display a
    # category. A merge never silently reassigns a source category to its target.
    return {key: code for key, (_, code) in latest.items()
            if code in ACTIVITY_LABELS and profiles.get(key, {}).get("confirmed_count")}


def confirmed_tasks(rows, at):
    """Only surviving confirmations, including those not frequent enough to ask about."""
    rows = [r for r in rows if r["kind"] in ("research_event", "context_candidate")]
    profiles = node_profiles(rows, at)["task"]
    nodes = catalog(rows, at)[0]["task"]
    active = {k: n for k, n in nodes.items() if profiles[k]["confirmed_count"]}
    codes = categories(rows, at, profiles=profiles)
    descriptions = node_descriptions("task", active, profiles, codes)
    ordered = sorted(active, key=lambda k: (-profiles[k]["last_confirmed_at"].timestamp(), k))
    return [
        dict(id=key, description=descriptions[key]["label"], activity=codes.get(key))
        for key in ordered
    ]


def valid_reference(rows, payload, at, occurred_at):
    """Check the ID against this participant's confirmed list or actual offer.

    A locally saved answer may arrive after its follow-up. An early category
    is stored but not projected until the matching task confirmation arrives.
    """
    key = payload["class_id"]
    qid = payload.get("question_id")
    if not qid:
        return any(t["id"] == key for t in confirmed_tasks(rows, at))
    question = next((r["payload"] for r in rows
                     if r["kind"] == "question_issued" and r["id"] == qid), None)
    # Local selection must have happened while the question was active. A
    # delayed upload after expiry is fine; the capture time is what matters.
    if not (question and question.get("kind") == "taskCheck"
            and question.get("expiresAt")
            and dt(question["detectedAt"]) <= dt(occurred_at) < dt(question["expiresAt"])
            and key in (question.get("unclassifiedTaskIDs") or [])
            and any(o["value"] == key for o in question["options"])):
        return False
    for r in rows:
        if r["kind"] != "research_event" or r["payload"]["kind"] != "context_label":
            continue
        answer = r["payload"]["payload"]
        if answer.get("question_id") == qid and (
            answer["axis"] != "task" or answer["class_id"] != key
        ):
            return False
    return True
