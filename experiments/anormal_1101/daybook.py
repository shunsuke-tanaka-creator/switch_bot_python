"""Read one registered synthetic calendar day without loading the model.

Uses NumPy and the Python standard library. Does not feed descriptive fields
into training. Group by the time of the event, keeping later receipt times
visible. Ground truth and latent contexts require an explicit opt-in.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from .common import (
    BRANCH_YEAR, CLOCK, FINALS, PEOPLE, VERSION, corpus, digest, load_npz, read_json, write_json,
)
from .scenario import BEHAVIORS, PLACES, identity
from .sensors import METRICS, SENSOR_OFFSET

JST = timezone(timedelta(hours=9))
PERIODIC = ("heartbeat", "door", "room")
KINDS = ("currentState", "nightReflection", "placeCheck", "taskCheck", "activityCheck", "weatherMood")
SCALES = ("mood", "fatigue", "stress", "concentration", "sleepiness")


def branch_for(day, scenario):
    if day.year == 2034:
        if scenario not in FINALS:
            raise ValueError("Choose test or replication explicitly for 2034")
        return scenario
    part = str(day.year)
    if scenario is not None or part not in BRANCH_YEAR:
        raise ValueError("Use a registered date and specify a branch only for 2034")
    return part


def observations(stream, answers, day):
    """Event-time records, including actual availability and explicit nulls."""
    base = datetime(day.year, 1, 1, tzinfo=JST)
    d = (day - base.date()).days

    def stamp(seconds):
        return (base + timedelta(seconds=int(seconds))).isoformat()

    periodic, sessions, prompts = [], [], []
    for i in range(d * 288, (d + 1) * 288):
        at = (i + 1) * 300 - SENSOR_OFFSET
        row = dict(at=stamp(at))
        for col, key in enumerate(PERIODIC):
            value = int(stream[key][i])
            row[key] = value if value >= 0 else None
            row[key + "_received"] = stamp(at + int(stream["periodic_lag"][i, col])) if value >= 0 else None
        periodic.append(row)
    blocks = [[int(a), int(b)] for a, b in stream["calendar"][d] if a >= 0]
    for i in np.flatnonzero(stream["session_bin"] // 288 == d):
        pos = int(stream["session_bin"][i])
        end = (pos + 1) * 300 - int(stream["end_offset"][i])
        a, b = stream["key_ptr"][i : i + 2]
        metrics = {
            name: float(v) if np.isfinite(v) else None
            for name, v in zip(METRICS, stream["metrics"][i], strict=True)
        }
        charge = int(stream["charging"][i])
        sessions.append(dict(
            ended=stamp(end),
            received=stamp(end + int(stream["receipt_lag"][i])),
            text=str(stream["text"][i]),
            interval_ms=stream["interval_ms"][a:b].tolist(),
            deletions=int(stream["deletions"][i]),
            calendar_hours=blocks if stream["schedule_known"][i] else None,
            charging=bool(charge) if charge >= 0 else None,
            **metrics,
        ))
    for i in np.flatnonzero(answers["hour"] // 24 == d):
        at = (int(answers["hour"][i]) + 1) * 3600 + int(answers["shift"][i])
        lag, rt = int(answers["received_s"][i]), int(answers["response_s"][i])
        scores = {k: int(v) or None for k, v in zip(SCALES, answers["scores"][i], strict=True)}
        kind = int(answers["kind"][i])
        prompts.append(dict(
            target=stamp(at),
            responded=stamp(at + rt) if rt >= 0 else None,
            received=stamp(at + lag) if lag >= 0 else None,
            kind=KINDS[kind],
            choice=str(answers["choice"][i]) or None,
            scores=scores if kind < 2 else None,
        ))
    return {"sensors": periodic, "keyboard": sessions, "answers": prompts}


def examiner(source, pid, day):
    first = (day - date(day.year, 1, 1)).days * 24
    base = datetime(day.year, 1, 1, tzinfo=JST)
    hours = []
    for h in range(first, first + 24):
        place, task = int(source["place"][h]), int(source["task"][h])
        hours.append(dict(
            start=(base + timedelta(hours=h)).isoformat(),
            end=(base + timedelta(hours=h + 1)).isoformat(),
            anormal=dict(zip(CLOCK, map(int, source["y"][h]), strict=True)),
            place=PLACES[place],
            place_id=identity(pid, "place", place),
            task=BEHAVIORS[task],
            task_id=identity(pid, "task", task),
            planned=bool(source["planned"][h // 24]),
            uncarried=bool(source["uncarried"][h]),
            unobserved=bool(source["unobserved"][h]),
            outage=bool(source["outage"][h]),
        ))
    return hours


def read_day(root, pid, day, *, scenario=None, include_truth=False):
    branch = branch_for(day, scenario)
    directory = corpus(root, pid, branch)
    key = "final" if branch in FINALS else "prefix"
    index = read_json(directory.parent.parent / (key + ".json"))
    meta = directory / "manifest.json"
    if index[str(meta.relative_to(root))] != digest(meta):
        raise ValueError("Incorrect synthetic manifest")
    record = read_json(meta)
    if record["branch"] != branch or record["participant"] != pid or record["version"] != VERSION:
        raise ValueError("Mismatched person, date or version")

    def checked(name):
        path = directory / name
        if digest(path) != record["files"][name]:
            raise ValueError(f"Data checksum mismatch: {name}")
        return load_npz(path)

    header = dict(dataset=VERSION, participant=pid, date=day.isoformat(), branch=branch)
    observed = observations(checked("stream.npz"), checked("answers.npz"), day)
    result = {"observations.json": {**header, **observed}}
    if include_truth:
        result["truth.json"] = dict(**header, hours=examiner(checked("truth.npz"), pid, day))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("person", choices=PEOPLE)
    p.add_argument("date", type=date.fromisoformat)
    p.add_argument("output", type=Path)
    p.add_argument("--scenario", choices=FINALS)
    p.add_argument("--include-truth", action="store_true")
    a = p.parse_args()
    records = read_day(a.root, a.person, a.date, scenario=a.scenario, include_truth=a.include_truth)
    a.output.mkdir(exist_ok=False, parents=True)
    for name, record in records.items():
        write_json(a.output / name, record, exclusive=True)
        print(a.output / name)


if __name__ == "__main__":
    main()
