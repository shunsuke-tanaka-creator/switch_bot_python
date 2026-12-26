"""Lossless expansion of the compact event representation for DiscoveryTimeline."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from research.data import JST

from .answers import AXES, KINDS, score_fields
from .common import BRANCH_YEAR, PEOPLE, SPLITS, VERSION, corpus, load_npz
from .sensors import METRICS, SENSOR_OFFSET


def expand(pid, split, stream, questions=None, *, first_hour=0, hours=24):
    """Use occurrence time for rows and actual receipt stamps in the payload.

    Rows are research input records, not live HTTP requests. We keep key timing
    and corrections, but do not invent kana-to-key mappings for synthetic text.
    """
    if pid not in PEOPLE:
        raise ValueError("Only synthetic participants can be expanded")
    origin = datetime(BRANCH_YEAR[split], 1, 1, tzinfo=JST)
    base = f"{VERSION}-{split}-{pid}"

    def stamp(seconds):
        return (origin + timedelta(seconds=float(seconds))).isoformat(timespec="milliseconds")

    def event(kind, suffix, second, lag, **values):
        identifier = f"{base}-{suffix}"
        return dict(
            kind=kind,
            id=identifier,
            participant=pid,
            at=stamp(second),
            payload=dict(
                participant_id=pid, event_id=identifier, received_at=stamp(second + int(lag)), **values
            ),
        )

    left = max(0, first_hour * 12)
    right = min(len(stream["heartbeat"]), (first_hour + hours) * 12)
    rows = []
    for b in range(left, right):
        at = (b + 1) * 300 - SENSOR_OFFSET
        for k, channel in enumerate(("heartbeat", "door", "room")):
            reading = int(stream[channel][b])
            if reading < 0:
                continue
            lag = stream["periodic_lag"][b, k]
            if k == 0:
                rows.append(
                    event(
                        "heartbeat",
                        f"h{b}",
                        at,
                        lag,
                        occurred_at=stamp(at),
                        source="sample",
                        logging_enabled=bool(reading),
                        questions_enabled=True,
                        interventions_enabled=False,
                    )
                )
            else:
                rows.append(
                    event(
                        "switchbot_observation",
                        f"d{k}-{b}",
                        at,
                        lag,
                        name="玄関" if k == 1 else "寝室",
                        state="open" if reading else "close",
                        occurred_at=stamp(at),
                    )
                )
    start, end = np.searchsorted(stream["session_bin"], [left, right])
    for i in range(start, end):
        b = int(stream["session_bin"][i])
        second = (b + 1) * 300 - int(stream["end_offset"][i])
        update = second - 15
        fields = {}
        context = dict(updated_at=stamp(update), measurement_updated_at=fields)
        for j, metric in enumerate(METRICS):
            value = stream["metrics"][i, j]
            if np.isfinite(value):
                context[metric] = float(value)
                when = update
                if 4 <= j <= 6:
                    when -= (b - int(stream["walk_bin"][i])) * 300
                fields[metric] = stamp(when)
        charging = stream["charging"][i]
        if charging >= 0:
            context["battery_state"] = "charging" if charging else "unplugged"
        if stream["schedule_known"][i]:
            day = b // 288
            fields["calendar_events"] = stamp(update)
            context["calendar_events"] = [
                dict(start=stamp(day * 86400 + int(a) * 3600), end=stamp(day * 86400 + int(z) * 3600))
                for a, z in stream["calendar"][day]
                if a >= 0
            ]
        a, z = stream["key_ptr"][i : i + 2]
        gaps = stream["interval_ms"][a:z].cumsum()
        times = second - 1 - (gaps[-1] - gaps) / 1000
        deletions = int(stream["deletions"][i])
        delete_after = set(np.linspace(0, len(times) - 1, deletions, dtype=int))
        events = []
        for k, t in enumerate(times):
            events.append(dict(time=stamp(t), type="key", data={}))
            if k in delete_after:
                events.append(dict(time=stamp(t + 0.001), type="delete", data={"target": "composition"}))
        text = str(stream["text"][i])
        if text:
            events.append(dict(time=stamp(second - 0.5), type="commit", data={"text": text}))
        rows.append(
            event(
                "session",
                f"s{b}",
                second,
                stream["receipt_lag"][i],
                session_id=f"{base}-s{b}",
                device_id=f"{pid}-simulator",
                started_at=stamp(times[0] - 1),
                ended_at=stamp(second),
                close_reason="sample_generation",
                events=events,
                typing=dict(
                    total_typed_characters=len(times),
                    backspace_count=deletions,
                    backspace_rate=deletions / len(times),
                    session_duration_sec=float(second - times[0] + 1),
                ),
                context=context,
                provenance=VERSION,
            )
        )
    if questions is not None:
        q = questions
        for i in np.flatnonzero((q["hour"] >= first_hour) & (q["hour"] < first_hour + hours)):
            if q["response_s"][i] < 0:
                continue
            k = int(q["kind"][i])
            ask = (int(q["hour"][i]) + 1) * 3600 + int(q["shift"][i])
            after = int(q["response_s"][i])
            lag = int(q["received_s"][i]) - after
            key = str(q["choice"][i])
            answer = dict(free_text=json.dumps(score_fields(q["scores"][i]))) if k < 2 else dict(label=key)
            rows.append(
                event(
                    "narrative",
                    f"q{i}",
                    ask + after,
                    lag,
                    question_shown_at=stamp(ask),
                    detected_at=stamp(ask),
                    answered_at=stamp(ask + after),
                    question={"kind": KINDS[k]},
                    answer=answer,
                )
            )
            if k in (2, 3) and key:
                rows.append(
                    event(
                        "research_event",
                        f"label{i}",
                        ask + after,
                        lag,
                        action="keyboard",
                        payload=dict(
                            axis=AXES[k - 2], class_id=key, start=stamp(ask - 300), end=stamp(ask)
                        ),
                        provenance=VERSION,
                    )
                )
                rows[-1]["payload"]["kind"] = "context_label"
            if k == 5:
                rows.append(
                    event(
                        "research_event",
                        f"mood{i}",
                        ask + after,
                        lag,
                        occurred_at=stamp(ask),
                        payload=dict(weather=key),
                        provenance=VERSION,
                    )
                )
                rows[-1]["payload"]["kind"] = "weather_mood"
    return sorted(rows, key=lambda r: r["at"])


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("root", type=Path)
    arg.add_argument("--person", required=True, choices=PEOPLE)
    arg.add_argument("--split", choices=SPLITS, default="2031")
    arg.add_argument("--first-hour", type=int, default=0)
    arg.add_argument("--hours", type=int, default=24)
    args = arg.parse_args()
    path = corpus(args.root, args.person, args.split)
    for row in expand(
        args.person,
        args.split,
        load_npz(path / "stream.npz"),
        load_npz(path / "answers.npz"),
        first_hour=args.first_hour,
        hours=args.hours,
    ):
        print(json.dumps(row, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
