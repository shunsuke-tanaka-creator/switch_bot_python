"""Sparse artificial keyboard answers. They never appear in the sensor stream."""

from __future__ import annotations

from datetime import date

import numpy as np

from research.data import SCALES
from research.weather_mood import CLASSES

from .common import BRANCH_YEAR, rng_for
from .scenario import (
    ACTIVITY,
    BEHAVIORS,
    CHAT,
    HOBBY,
    MEET,
    PLACES,
    REST,
    SLEEP,
    WALK,
    WORK,
    identity,
)

KINDS = ("currentState", "nightReflection", "placeCheck", "taskCheck", "activityCheck", "weatherMood")
AXES = ("place", "task")


def pending(person, split, session_bins, end_offset, receipt_lag):
    """At most 7 synthetic prompts per day. Place and behavior alternate."""
    rng = rng_for(person.pid, split, 41)
    days = int((date(BRANCH_YEAR[split] + 1, 1, 1) - date(BRANCH_YEAR[split], 1, 1)).days)
    available = (session_bins + 1) * 300 - end_offset + receipt_lag
    usable = available <= (session_bins // 12 + 1) * 3600
    seen = np.bincount(session_bins[usable] // 12, minlength=24 * days).reshape(-1, 24) > 0
    first = date(BRANCH_YEAR[split], 1, 1).toordinal()
    for day, have in enumerate(seen):
        # Only the priority ordering is randomised in advance. Check coverage at that hour.
        target = rng.choice([9, 14, 18])
        for h, scope in [(9, 0), (14, 0), (18, 0), (21, 1)]:
            if not have[h]:
                continue
            if h == target:
                # The activity question must already have been possible 10 minutes earlier.
                stop = (day * 24 + h + 1) * 3600 - 600
                i, j = np.searchsorted(session_bins, [day * 288 + h * 12, day * 288 + h * 12 + 10])
                if np.any(available[i:j] <= stop):
                    yield day * 24 + h, 4, -600
            yield day * 24 + h, scope, 0
        mood_hour = int(rng.choice([11, 12, 15, 16]))
        if have[mood_hour]:
            yield day * 24 + mood_hour, 5, 0
        start = int(rng.integers(7, 21))
        for h in range(start, min(23, start + 4)):
            if have[h] and h not in (9, 14, 18, 21, mood_hour):
                yield day * 24 + h, 2 + (first + day) % 2, 0
                break


def responses(person, split, sensor, *, task, place, factors):
    rng = rng_for(person.pid, split, 42)
    age = np.arange(len(task)) % 24
    focus, use, motion = factors.T
    busy = ((task == WORK) | (task == MEET)).astype(float)
    leisure = np.isin(task, [WALK, REST, HOBBY, CHAT]).astype(float)
    # Mood, fatigue, stress, concentration, sleepiness. The same drives influence
    # behaviour and EMA, but episode identities and detection targets are absent.
    offsets = np.random.default_rng([int(person.pid), 515]).normal(0, 0.23, 5)
    baseline = np.column_stack(
        (
            3.06 + 0.44 * focus + 0.32 * leisure - 0.14 * busy + 0.12 * motion,
            1.98 + 0.92 * (age / 23) ** 2 - 0.67 * focus + 0.21 * busy + 0.17 * motion,
            2.31 - 0.63 * focus + 0.41 * busy + 0.18 * use - 0.21 * leisure,
            3.02 + 0.83 * focus + 0.41 * busy - 0.11 * leisure,
            2.23 + 0.78 * (age >= 20) + 0.47 * (age <= 8) - 0.68 * focus - 0.11 * use,
        )
    )
    state = baseline + offsets + np.repeat(rng.normal(0, 0.32, (len(task) // 24, 5)), 24, axis=0)
    out = []
    for hour, kind, shift in sorted(
        pending(person, split, sensor["session_bin"], sensor["end_offset"], sensor["receipt_lag"]),
        key=lambda row: (row[0], row[2]),
    ):
        accepted = rng.random() < 0.81 - 0.12 * busy[hour] - 0.07 * (kind == 1)
        scores = np.zeros(5, np.int8)
        choice = ""
        if accepted:
            if kind in (0, 1):
                if kind == 1:
                    start = hour // 24 * 24
                    awake = task[start : hour + 1] != SLEEP
                    value = 0.69 * state[start : hour + 1][awake].mean(0) + 0.31 * state[hour]
                else:
                    value = state[hour]
                scores = np.rint(value + rng.normal(0, 0.57, 5)).clip(1, 5).astype(np.int8)
                scores[rng.random(5) < 0.095] = 0
            elif kind in (2, 3):
                idx = int(place[hour] if kind == 2 else task[hour])
                choice = identity(person.pid, AXES[kind - 2], idx) if rng.random() > 0.08 else "unknown"
            elif kind == 4:
                choice = ACTIVITY[task[hour]]
                if person.pattern == "study" and task[hour] == WORK:
                    choice = "study"
            elif kind == 5:
                # A separate four-way self-report, never a conversion of EMA scores.
                z = np.array(
                    [
                        focus[hour] + 0.5 * leisure[hour],
                        0.64,
                        -0.5 - 0.75 * focus[hour],
                        -0.96 + 0.40 * busy[hour] - 0.48 * focus[hour] + 0.25 * use[hour],
                    ]
                )
                choice = CLASSES[int(np.argmax(z + rng.gumbel(size=4)))]
        rt = int(rng.integers(7, 63) if kind in (0, 1) else rng.integers(2, 15)) if accepted else -1
        lag = int(rng.integers(1, 31) if rng.random() < 0.93 else rng.integers(3900, 27 * 3600))
        out.append((hour, kind, shift, rt, lag + rt if accepted else -1, choice, scores))
    keys = ("hour", "kind", "shift", "response_s", "received_s", "choice", "scores")
    types = (np.int32, np.int8, np.int16, np.int16, np.int32, str, np.int8)
    return {key: np.asarray(col, typ) for key, typ, col in zip(keys, types, zip(*out))}


def causal_histories(rows, n_hours):
    """Two 40-dimensional histories as in Timeline.baseline. Both times must precede t."""
    hour, kind = rows["hour"], rows["kind"]
    at = (hour + 1) * 3600 + rows["shift"]
    receipt = at + rows["received_s"]
    # An activity response at most 30min before the clock edge can condition an EMA.
    activity = np.full(n_hours, -1, np.int16)
    active = (
        (kind == 4) & (rows["received_s"] >= 0) & (rows["shift"] >= -1800) & (receipt < (hour + 1) * 3600)
    )
    activities = sorted(set(ACTIVITY) | {"study"})
    activity[hour[active]] = np.array([activities.index(x) for x in rows["choice"][active]], np.int16)
    result = np.zeros((n_hours, 2, 4, 10), np.float32)
    time = np.arange(n_hours)
    weekday = (date(2031, 1, 1).weekday() + (time + 1) // 24) % 7
    for scope in range(2):
        valid = (kind == scope) & (rows["received_s"] >= 0)
        # First integer clock edge STRICTLY AFTER the later time, using a zero-based edge index.
        release = np.maximum(at[valid], receipt[valid]) // 3600
        answers = rows["scores"][valid].astype(np.float32)
        values = np.concatenate((answers, (answers > 0).astype(np.float32)), axis=1)
        for i, grouping in enumerate((np.zeros_like(time), (time + 1) % 24, weekday, activity)):
            labels = grouping[hour[valid]]
            for label in np.unique(labels):
                if label < 0:
                    continue
                take = labels == label
                order = np.argsort(release[take])
                prefix = np.vstack([np.zeros(10), values[take][order].cumsum(axis=0)])
                pos = time[grouping == label]
                result[pos, scope, i] = prefix[np.searchsorted(release[take][order], pos, side="right")]
    count = result[..., 5:]
    result[..., :5] = np.where(count >= 3, result[..., :5] / np.maximum(1, count), 3)
    result[..., 5:] = count >= 3
    return result.reshape(n_hours, 2, 40)


def axis_catalog(pid, axis):
    table = PLACES if axis == "place" else BEHAVIORS
    return {identity(pid, axis, i): name for i, name in enumerate(table) if name != "moving"}


def score_fields(scores):
    return {k: int(v) for k, v in zip(SCALES, scores) if v > 0}
