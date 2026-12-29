"""Retain 12 per-person fields as of each hourly decision, strictly after receipt."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..answers import AXES
from ..common import PEOPLE, corpus, load_npz
from ..prepare import training_catalog

FIRST, HALF, END = 90 * 24, 181 * 24, 365 * 24
WEEK = 7 * 24
FIELDS = 12
SPLITS = {"first": (0, FIRST), "second": (FIRST, HALF), "dev": (HALF, END)}


class Memory(NamedTuple):
    # Hours relative to the evaluation period, -1 if there is no value.
    source: np.ndarray
    value: np.ndarray
    age: np.ndarray

    def delayed(self):
        """Move availability forward, keep indices of the original forecasts."""
        output = []
        for array, blank in zip(self, (-1, 0, WEEK), strict=True):
            delayed = np.full_like(array, blank)
            delayed[:, WEEK:] = array[:, :-WEEK]
            output.append(delayed)
        return Memory(*output)

    def strata(self):
        age = self.age.min(axis=-1)
        return {
            "first_six": age < 6,
            "through_day": (age >= 6) & (age < 24),
            "older": age >= 24,
        }


def remember(hour, release, answer, n):
    """A late reply cannot displace an already received, more recent target."""
    if (
        not hour.shape == release.shape == answer.shape
        or min(hour.ndim, release.ndim, answer.ndim) != 1
        or n < 1
        or np.any(hour < 0)
        or np.any(hour >= n)
        or np.any(release <= hour)
        or not np.isfinite(answer).all()
        or len(np.unique(hour)) != len(hour)
    ):
        raise ValueError(
            "One known answer per time and field, with strictly later availability"
        )
    times = np.arange(n)
    available = np.full(n, -1, np.int32)
    valid = release < n
    np.maximum.at(available, release[valid], hour[valid])
    source = np.maximum.accumulate(available)
    start, levels = np.full(n, n), np.zeros(n, np.float32)
    start[hour] = release
    levels[hour] = answer
    age = times - start[source]
    present = (source >= 0) & (age >= 0) & (age < WEEK)
    return Memory(
        np.where(present, source, -1),
        np.where(present, levels[source], 0),
        np.where(present, age, WEEK).astype(np.int16),
    )


def for_person(q, catalog, start, stop):
    """Opaque IDs are compared for equality only, separately for place and activity."""
    t = q["hour"].astype(np.int64)
    lag = q["received_s"].astype(np.int64)
    at = (t + 1) * 3600 + q["shift"]
    valid = (t >= start) & (t < stop) & (lag >= 0)
    first = np.maximum(t + 1, np.maximum(at, at + lag) // 3600)
    answerable = valid & (first < stop)
    memories = []
    labels = []

    def add(mask, values):
        row = remember(t[mask] - start, first[mask] - start, values, stop - start)
        memories.append(row)
        labels.append(int(mask.sum()))

    for kind in range(2):
        for col in q["scores"].T:
            mask = answerable & (q["kind"] == kind) & (col > 0)
            add(mask, col[mask])
    for k, axis in enumerate(AXES, 2):
        mask = (
            answerable
            & (q["kind"] == k)
            & ~np.isin(q["choice"], ["", "unknown", "moving"])
        )
        keys = {item: i for i, item in enumerate(catalog[axis])}
        add(mask, np.asarray([keys.get(v, -2) for v in q["choice"][mask]], np.int16))
    return Memory(
        *(np.stack(group, axis=-1) for group in zip(*memories, strict=True))
    ), labels


def read(root, part):
    if part not in SPLITS:
        raise ValueError("Use a 2033 window")
    rows, meta = [], {}
    start, stop = SPLITS[part]
    for pid in PEOPLE:
        q = load_npz(corpus(root, pid, "2033") / "answers.npz")
        memory, valid = for_person(q, training_catalog(root, pid), start, stop)
        rows.append(memory)
        meta[pid] = {
            "updates": valid,
            "hours_with_value": (memory.source >= 0).sum(0).tolist(),
        }
    result = Memory(*(np.stack(col) for col in zip(*rows, strict=True)))
    return result, meta


def feedback(pred, memory):
    """Arrival, content, past discrepancies. Only responses known before this hour."""
    source, values, age = memory
    n, t, d = source.shape
    if d != FIELDS or not values.shape == age.shape == source.shape:
        raise ValueError("Twelve separately retained fields required")
    valid = source >= 0
    if (
        np.any(source >= np.arange(t)[None, :, None])
        or np.any(age < 0)
        or not np.array_equal(valid, age < WEEK)
    ):
        raise ValueError("Invalid feedback time")
    weights = np.where(valid, np.exp2(-age.astype(float) / 24), 0)
    point = np.maximum(0, source)
    ema = pred["ema"].reshape(n, t, 10)
    ids = pred["ids"]
    previous = np.take_along_axis(ema, point[:, :, :10], axis=1)
    candidates = np.take_along_axis(ids, point[:, :, 10:], axis=1)
    confirmed = values[:, :, 10:]
    same = (confirmed >= 0) & (confirmed == ids)
    wrong = (confirmed < 0) | (confirmed != candidates)
    innovation = (values[:, :, :10] - previous) * weights[:, :, :10]
    level = np.concatenate([values[:, :, :10] - 3, same], axis=2) * weights
    error = np.concatenate(
        [innovation, np.abs(innovation), wrong * weights[:, :, 10:]], axis=2
    )
    return weights, level, error
