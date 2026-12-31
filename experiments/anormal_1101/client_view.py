"""Read-only projection of 1101-v1 into communication-keyboard field names.

This module has no HTTP or DB client. Every receipt time is outside the
simulated client body. Only synthetic IDs and the registered years are valid.
The projection cannot recover key identities, flick directions or actual kana.
See docs/keyboard.md before using the numeric typing summary.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from .common import BRANCH_YEAR, PEOPLE, SPLITS, VERSION, corpus, load_npz
from .events import expand

ROTATION = timedelta(seconds=60)
PROMPTS = {
    "currentState": "今の状態を教えてください",
    "nightReflection": "今日全体を振り返ってください",
    "placeCheck": "今いる拠点は？",
    "taskCheck": "今のタスクは？",
    "activityCheck": "今は何をしていますか？",
    "weatherMood": "今の気分を天気でいうと？",
}
TYPES = {"currentState": "current_state", "nightReflection": "daily_reflection"}
ROUTES = {
    "session": "/api/sessions",
    "narrative": "/api/narrative-events",
    "heartbeat": "/api/heartbeats",
    "research_event": "/api/research/{pid}/events",
}


def timestamp(t):
    if isinstance(t, str):
        t = datetime.fromisoformat(t)
    if t.utcoffset() is None:
        raise ValueError("A timestamp with an offset is required")
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03}{t:%z}"


def utc_string(t):
    return (
        datetime.fromisoformat(t)
        .astimezone(UTC)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def typing_summary(typed, backspaces, end):
    """Match TypingMetrics.snapshot, given character-input times, not all raw taps."""
    n = len(typed)
    result = {"backspace_count": backspaces, "total_typed_characters": n}
    if n == 0:
        return result
    span = (typed[-1] - typed[0]).total_seconds()
    intervals = [(b - a).total_seconds() for a, b in itertools.pairwise(typed)]
    pauses = [delta for delta in intervals if delta > 2]
    result.update(
        backspace_rate=backspaces / n,
        session_duration_sec=max(0.0, (end - typed[0]).total_seconds()),
        pause_count=len(pauses),
        long_pause_duration_sec=sum(pauses, 0.0),
    )
    if span > 0:
        result["typing_speed_cpm"] = n / (span / 60)
    if intervals:
        result["mean_key_interval_ms"] = 1000 * sum(intervals) / len(intervals)
    return result


def device_context(original):
    context = dict(original)
    fields = {k: timestamp(v) for k, v in original["measurement_updated_at"].items()}
    if "battery_state" in context:
        fields["battery_state"] = fields["battery_level"]
    if "calendar_events" in context:
        # Titles are deliberately not collected in the study.
        context["calendar_events"] = [
            {"title": "", "start": timestamp(v["start"]), "end": timestamp(v["end"])}
            for v in original["calendar_events"]
        ]
    context["updated_at"] = timestamp(original["updated_at"])
    context["measurement_updated_at"] = fields
    return context


def sessions(original):
    """Split one compact burst. Only the last segment carries its final snapshot.

    A synthetic delete in events.expand is timestamped 1 ms after its tap.
    Treat that tap as a backspace, not as typed text. Other tap times are a
    proxy for character input. Never infer kana, direction or key ID from text.
    """
    start, end = (
        datetime.fromisoformat(original[key]) for key in ("started_at", "ended_at")
    )
    timed = [(datetime.fromisoformat(e["time"]), e) for e in original["events"]]
    if not timed or any(
        a > b
        for a, b in zip(
            [start] + [t for t, _ in timed], [t for t, _ in timed] + [end], strict=True
        )
    ):
        raise ValueError("Unordered session")
    deletion_taps = {
        t - timedelta(milliseconds=1) for t, e in timed if e["type"] == "delete"
    }
    if not deletion_taps <= {t for t, e in timed if e["type"] == "key"}:
        raise ValueError("Unknown synthetic deletion convention")
    # Preserve the original last timestamp even when the last tap precedes a rotation.
    if start + ROTATION < end:
        timed.append((end, {"type": "meta", "data": {}}))
    i = part = 0
    while i < len(timed):
        stop = min(start + ROTATION, end)
        finished = stop == end
        typed, items, deletions = [], [], 0
        while i < len(timed) and timed[i][0] <= stop:
            t, event = timed[i]
            if event["type"] == "key" and t not in deletion_taps:
                typed.append(t)
            deletions += int(event["type"] == "delete")
            items.append(
                {
                    "time": timestamp(t),
                    "type": event["type"],
                    "data": dict(event["data"]),
                }
            )
            i += 1
        if not items:
            raise ValueError("Unexpected empty segment")
        suffix = "" if finished else f"-interval-{part}"
        body = {
            "session_id": original["session_id"] + suffix,
            "participant_id": original["participant_id"],
            "device_id": original["device_id"],
            "started_at": timestamp(start),
            "ended_at": timestamp(stop),
            "close_reason": "keyboard_hidden" if finished else "interval",
            "events": items,
            "typing": typing_summary(typed, deletions, stop),
        }
        if finished:
            body["context"] = device_context(original["context"])
        yield body
        if i < len(timed):
            part += 1
            start = timed[i][0]


def narrative(p, recent):
    kind = p["question"]["kind"]
    at = datetime.fromisoformat(p["question_shown_at"])
    phase = "night"
    for a, b, label in ((5, 11, "morning"), (11, 17, "afternoon"), (17, 21, "evening")):
        if a <= at.hour < b:
            phase = label
    answer = dict(p["answer"])
    if kind in TYPES:
        scores = json.loads(answer["free_text"])
        if any(type(n) is not int or not 1 <= n <= 5 for n in scores.values()):
            raise ValueError("Unknown rating or a skipped item padded with zero")
        answer.update(
            label=TYPES[kind],
            free_text=json.dumps(scores, sort_keys=True, separators=(",", ":")),
        )
    return {
        "event_id": p["event_id"],
        "participant_id": p["participant_id"],
        "source": "keyboard",
        "event_type": "synthetic",
        "detected_at": timestamp(p["detected_at"]),
        "question_shown_at": timestamp(p["question_shown_at"]),
        "answered_at": timestamp(p["answered_at"]),
        "context": {
            "time_of_day": phase,
            "typing_active": recent,
            "calendar_busy": False,
        },
        "question": {"kind": kind, "prompt": PROMPTS[kind]},
        "answer": answer,
        "snooze_count": 0,
    }


def annotation(p, at):
    payload = p["payload"]
    kind = p["kind"]
    if kind not in ("context_label", "weather_mood"):
        raise ValueError("Unexpected annotation")
    prefix, sep, index = p["event_id"].rpartition(
        "-label" if kind == "context_label" else "-mood"
    )
    if not sep or not index.isdigit():
        raise ValueError("Invalid synthetic annotation ID")
    qid = f"{prefix}-q{index}"
    data = {**payload, "question_id": qid}
    if kind == "context_label":
        for key in ("start", "end"):
            data[key] = utc_string(payload[key])
    return {
        "schema_version": "research-v2",
        "event_id": (
            "context-answer-" if kind == "context_label" else "answer-annotation-"
        )
        + qid,
        "participant_id": p["participant_id"],
        "occurred_at": timestamp(at),
        "kind": kind,
        "payload": data,
    }


def frames(rows: Iterable[dict]):
    """Project the synthetic client portion only. SwitchBot is an independent source."""
    participant = None
    recent = []
    for row in rows:
        pid, kind, p = row["participant"], row["kind"], row["payload"]
        participant = participant or pid
        if (
            pid != participant
            or pid not in PEOPLE
            or p["participant_id"] != pid
            or not p["event_id"].startswith(VERSION + "-")
        ):
            raise ValueError(
                "Expected records from one registered fictional participant"
            )
        if kind == "session":
            recent.append(datetime.fromisoformat(p["ended_at"]))
            packets = sessions(p)
        elif kind == "heartbeat":
            payload = {
                k: p[k]
                for k in (
                    "event_id",
                    "participant_id",
                    "logging_enabled",
                    "questions_enabled",
                )
            }
            packets = [
                {
                    **payload,
                    "source": "keyboard",
                    "occurred_at": utc_string(p["occurred_at"]),
                }
            ]
        elif kind == "narrative":
            at = datetime.fromisoformat(p["question_shown_at"])
            nearby = any(
                at - timedelta(minutes=5) < t <= at for t in reversed(recent[-4:])
            )
            packets = [narrative(p, nearby)]
        elif kind == "research_event":
            packets = [annotation(p, row["at"])]
        elif kind == "switchbot_observation":
            continue
        else:
            raise ValueError("Unexpected stream")
        for packet in packets:
            yield {
                "dataset": VERSION,
                "kind": kind,
                "route": ROUTES[kind].format(pid=pid),
                "received_at": p["received_at"],
                "body": packet,
            }


def received(frame):
    """Recreate a model-side record after the simulated server stamps receipt."""
    p, kind = frame["body"], frame["kind"]
    pid = p["participant_id"]
    if (
        frame["dataset"] != VERSION
        or pid not in PEOPLE
        or frame["route"] != ROUTES[kind].format(pid=pid)
    ):
        raise ValueError("Invalid synthetic frame")
    field = {"session": "ended_at", "narrative": "answered_at"}.get(kind, "occurred_at")
    at = datetime.fromisoformat(p[field])
    if "received_at" in p or datetime.fromisoformat(frame["received_at"]) < at:
        raise ValueError("Untrusted or premature receipt")
    return {
        "participant": pid,
        "kind": kind,
        "id": p["session_id" if kind == "session" else "event_id"],
        "at": at.isoformat(timespec="milliseconds"),
        "payload": {**p, "received_at": frame["received_at"]},
    }


def day(root, person, selected, *, replication=False):
    split = (
        "replication"
        if replication
        else "test"
        if selected.year == 2034
        else str(selected.year)
    )
    if (
        split not in SPLITS
        or BRANCH_YEAR[split] != selected.year
        or person not in PEOPLE
    ):
        raise ValueError("Unknown synthetic case")
    path = corpus(root, person, split)
    first = (selected - date(selected.year, 1, 1)).days * 24
    s, q = [load_npz(path / name) for name in ("stream.npz", "answers.npz")]
    return frames(expand(person, split, s, q, first_hour=first, hours=24))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("person", choices=PEOPLE)
    parser.add_argument("day", type=date.fromisoformat)
    parser.add_argument("out", type=Path)
    parser.add_argument("--replication", action="store_true")
    args = parser.parse_args()
    output = day(args.root, args.person, args.day, replication=args.replication)
    with args.out.open("x", encoding="utf-8") as handle:
        for frame in output:
            handle.write(json.dumps(frame, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
