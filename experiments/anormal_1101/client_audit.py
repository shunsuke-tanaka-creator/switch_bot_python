"""Verify the offline keyboard projection and compare both forms at the model boundary.

No network calls or database connections. The server's normal time checks are
exercised in an isolated process with the simulated receipt as the clock.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

import lifelog_server
from research import events as workflow
from research import service
from research.data import JST, F
from research.discovery_data import DiscoveryTimeline, answer_history

from .client_policy import LIMIT, visible_questions
from .client_view import ROTATION, frames, received
from .common import (
    BRANCH_YEAR,
    FINALS,
    HERE,
    HOURS,
    PEOPLE,
    PREFIX,
    VERSION,
    corpus,
    load_npz,
    read_json,
    verify_files,
    write_json,
)
from .contract import FrozenLookup
from .encode import text_map
from .events import expand
from .scoring import save_rows

SOURCES = HERE / "docs" / "keyboard-source.json"
RECEIVERS = {
    "session": lifelog_server.Session,
    "narrative": lifelog_server.Narrative,
    "research_event": workflow.ResearchEvent,
    "heartbeat": service.Heartbeat,
}


class RecordedClock(datetime):
    at: datetime

    @classmethod
    def now(cls, tz=None):
        if tz is None:
            raise ValueError("Timezone is required")
        return cls.at.astimezone(tz)


def validate(packets):
    """Pass actual serialized bodies into the server models. Restore all clocks on exit."""
    with (
        patch.object(lifelog_server, "now", lambda: RecordedClock.at),
        patch.object(service, "utc", lambda: RecordedClock.at),
        patch.object(workflow, "datetime", RecordedClock),
    ):
        for packet in packets:
            RecordedClock.at = datetime.fromisoformat(packet["received_at"])
            body = packet["body"]
            encoded = json.dumps(body, ensure_ascii=False, allow_nan=False)
            RECEIVERS[packet["kind"]].model_validate_json(encoded)
            if packet["kind"] == "session":
                duration = datetime.fromisoformat(
                    body["ended_at"]
                ) - datetime.fromisoformat(body["started_at"])
                if not timedelta(0) <= duration <= ROTATION:
                    raise ValueError("Unexpected session duration")
                if any(
                    not isinstance(v, str)
                    for e in body["events"]
                    for v in e["data"].values()
                ):
                    raise ValueError("SessionEvent.data expects only strings")
            yield received(packet)


def overview(stream, q, days):
    """Count all sessions and displays, then choose a fixed audit sample independent of predictions."""
    lengths = np.add.reduceat(stream["interval_ms"], stream["key_ptr"][:-1]) + 2000
    long = lengths > int(ROTATION.total_seconds() * 1000)
    hour = (q["hour"] + 1) * 3600 + q["shift"]
    shown = visible_questions(q)
    answered = q["response_s"] >= 0
    totals = np.bincount(hour // 86400, minlength=days)
    checks = {0, days - 1, 90, 181, 273}
    checks.update(int(b) // 288 for b in stream["session_bin"][long])
    for k in range(6):
        where = np.flatnonzero((q["kind"] == k) & answered)
        if len(where):
            checks.add(int(q["hour"][where[0]]) // 24)
    if min(checks) < 0 or max(checks) >= days:
        raise ValueError("Audit sample outside period")
    return {
        "days": days,
        "sessions": len(lengths),
        "over_60s": int(long.sum()),
        "maximum_ms": int(lengths.max()),
        "opportunities": len(hour),
        "days_over_display_cap": int((totals > LIMIT).sum()),
        "under_defaults": int(shown.sum()),
        "answered": int(answered.sum()),
        "answers_under_defaults": int((shown & answered).sum()),
    }, sorted(checks)


def feature_difference(rows, encoder, origin):
    """Compare the original rows with the projected records for the same stand-alone day."""
    packets = list(frames(rows))
    recovered = list(validate(packets))
    recovered.extend(row for row in rows if row["kind"] == "switchbot_observation")
    left, right = answer_history(rows), answer_history(recovered)
    if len(left.labels) != len(right.labels):
        raise ValueError("Missing assessment")
    for a, b in zip(left.labels, right.labels, strict=True):
        if (a.at, a.available, a.scope, a.activity, a.id) != (
            b.at,
            b.available,
            b.scope,
            b.activity,
            b.id,
        ):
            raise ValueError("Different label or receipt")
        np.testing.assert_array_equal(a.values, b.values)
    before = DiscoveryTimeline(rows, left)
    after = DiscoveryTimeline(recovered, right)
    before.encoder = after.encoder = encoder
    largest = 0.0
    step = timedelta(minutes=5)
    for h in range(24):
        cutoff = origin + timedelta(hours=h + 1)
        for j in range(12):
            t = cutoff - j * step
            x = before.features(t - step, t, cutoff)
            y = after.features(t - step, t, cutoff)
            if x.shape != (F,) or not np.isfinite(y).all():
                raise ValueError("Invalid input")
            largest = max(largest, float(np.abs(x - y).max()))
    if largest > 1e-6:
        raise ValueError(f"Client round trip changed a feature by {largest}")
    return Counter(p["kind"] for p in packets), largest, len(left.labels)


def run(root, *, final=False, source=None):
    info = read_json(SOURCES)
    if source:
        verify_files(source, info["sha256"])
    if final and not (root / "evaluation" / VERSION / "verdict.json").is_file():
        raise ValueError("Complete primary scoring before the post-test audit")
    encoder = FrozenLookup(text_map(root, finals=final))
    part = "final" if final else "prefix"
    folder = root / "diagnostics" / "keyboard" / part
    folder.mkdir(exist_ok=True, parents=True)
    records = []
    for year in FINALS if final else PREFIX:
        for pid in PEOPLE:
            path = corpus(root, pid, year)
            s, q = [load_npz(path / f"{key}.npz") for key in ("stream", "answers")]
            counts, selected = overview(s, q, HOURS[year] // 24)
            totals, largest, labels = Counter(), 0.0, 0
            for d in selected:
                origin = datetime(BRANCH_YEAR[year], 1, 1, tzinfo=JST) + timedelta(
                    days=d
                )
                rows = expand(pid, year, s, q, first_hour=d * 24, hours=24)
                amounts, error, seen = feature_difference(rows, encoder, origin)
                largest = max(largest, error)
                totals.update(amounts)
                labels += seen
            report = {
                "person": pid,
                "split": year,
                **counts,
                "audited_days": len(selected),
                "bins": len(selected) * 288,
                "labels": labels,
                **{f"validated_{key}": totals[key] for key in RECEIVERS},
                "max_error": largest,
            }
            records.append(report)
            print(pid, year, len(selected), "days", largest, flush=True)
    measures = {
        key: sum(r[key] for r in records)
        for key in records[0]
        if key not in ("person", "split", "maximum_ms", "max_error")
    }
    result = {
        "status": "passed",
        "part": part,
        "keyboard_commit": info["commit"],
        "feature_width": F,
        "max_error": max(r["max_error"] for r in records),
        "maximum_ms": max(r["maximum_ms"] for r in records),
        **measures,
    }
    save_rows(folder / "people.csv", records)
    write_json(folder / "audit.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--keyboard", type=Path, help="Optional local source tree at the pinned commit"
    )
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    print(run(args.root, final=args.final, source=args.keyboard))
