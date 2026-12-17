"""Append-only place/task assignments and read-only views of the original records."""
from datetime import date, datetime, time, timedelta, timezone
import json

from lifelog.time import stamp
from .data import JST, dt
from .sample_registry import is_sample_participant


KINDS = {"live": "context_inference", "answers": "research_event",
         "training": "context_assignment"}


def save_assignments(store, participant, state):
    """Save the actual assignments of an adopted real checkpoint, not a replay.

    Only the active checkpoint carries this optional trace. A retry (including
    after a restart) sees the same immutable ID for each model/observation pair.
    """
    report = state["report"]
    assignments = state.get("context_assignments")
    if (not assignments or is_sample_participant(participant)
            or report.get("data_mode") != "real" or report.get("contains_sample", True)
            or report.get("promoted") is not True):
        return
    model_id = report["experiment_id"]
    recorded_at = datetime.now(timezone.utc).isoformat()
    values = []
    for assignment in assignments:
        at = dt(assignment["at"])
        payload = dict(assignment, model_id=model_id, architecture="discovery",
                       version=report["version"], trained_through=report["trained_through"],
                       recorded_at=recorded_at, mode="training", data_mode="real",
                       contains_sample=False)
        values.append((participant, model_id + ":" + at.isoformat(), stamp(at),
                       json.dumps(payload, ensure_ascii=False)))
    # Same append-only records/export contract as Store.save; one transaction per map.
    with store.lock, store.db:
        store.db.executemany(
            """INSERT OR IGNORE INTO records(participant,kind,id,at,payload)
               VALUES(?,'context_assignment',?,?,?)""", values,
        )


def _axis(value):
    if not isinstance(value, dict):
        return None
    return {key: value[key] for key in ("id", "candidate_id", "status", "source", "name", "model_id")
            if key in value and (value[key] is None or isinstance(value[key], str))}


def _project(row, source):
    # Never return the model report, text, features, GPS, or a present-day alias.
    payload = json.loads(row["payload"])
    if source == "answers":
        label = payload["payload"]
        key = label["class_id"]
        special = key in ("unknown", "moving")
        item = dict(at=row["at"], recorded_at=payload.get("received_at"),
                    start=label["start"], end=label["end"], place=None, task=None)
        item[label["axis"]] = dict(id=None if special else key, source="self_report",
                                   status=key if special else "confirmed")
        return item
    report = payload.get("model") or {}
    item = dict(at=payload.get("at") or row["at"], recorded_at=payload.get("recorded_at"),
                available_at=payload.get("available_at"), architecture=payload.get("architecture", "legacy"),
                version=payload.get("version") or report.get("version"),
                model_id=payload.get("model_id") or report.get("experiment_id"),
                trained_through=payload.get("trained_through") or report.get("trained_through"),
                status=payload.get("model_status") or payload.get("status"),
                place=_axis(payload.get("place")), task=_axis(payload.get("task", payload.get("behavior"))))
    prior = payload.get("before_confirmation") or {}
    if prior:
        item["before_confirmation"] = {axis: _axis(prior[axis]) for axis in ("place", "task")
                                       if axis in prior}
    return item


def history_page(store, participant, source, day, limit, cursor):
    """Seek by (timestamp, seq), pinned to the first page even during late sync.

    For answers the date is the day the person answered, not the end of the
    target interval. Both endpoints are returned, without merging later answers.
    """
    where = ["participant=?", "kind=?",
             "coalesce(json_extract(payload,'$.data_mode'),'real')='real'",
             "coalesce(json_extract(payload,'$.contains_sample'),0)=0"]
    params = [participant, KINDS[source]]
    if source == "answers":
        where.append("json_extract(payload,'$.kind')='context_label'")
    elif source == "training":
        where.append("json_extract(payload,'$.mode')='training'")
    else:
        where.extend(["coalesce(json_extract(payload,'$.mode'),'live')='live'",
                      "coalesce(json_extract(payload,'$.model.data_mode'),'real')='real'",
                      "coalesce(json_extract(payload,'$.model.contains_sample'),0)=0"])
    if day:
        start = datetime.combine(date.fromisoformat(day), time(), JST)
        where.extend(["at>=?", "at<?"])
        params.extend([stamp(start), stamp(start + timedelta(days=1))])
    with store.lock:
        if cursor:
            snapshot, seq = map(int, cursor.split(":"))
            if not 0 < seq <= snapshot <= 2**63-1:
                raise ValueError("Invalid history cursor")
            anchor = store.db.execute(
                "SELECT at FROM records WHERE seq=? AND " + " AND ".join(where),
                [seq, *params],
            ).fetchone()
            if not anchor:
                raise ValueError("Invalid history cursor")
            where.append("(at,seq)<(?,?)")
            params.extend([anchor["at"], seq])
        else:
            snapshot = store.db.execute("SELECT coalesce(max(seq),0) FROM records").fetchone()[0]
        # Force the kind-specific index: SQLite may otherwise scan every sensor
        # and typing record for a date just to find a handful of answers.
        rows = store.db.execute(
            "SELECT at,seq,payload FROM records INDEXED BY records_history WHERE " + " AND ".join(where)
            + " AND seq<=? ORDER BY at DESC,seq DESC LIMIT ?",
            [*params, snapshot, limit+1],
        ).fetchall()
    next_cursor = f"{snapshot}:{rows[limit-1]['seq']}" if len(rows) > limit else None
    return dict(source=source, day=day, next_cursor=next_cursor,
                items=[_project(row, source) for row in rows[:limit]])
