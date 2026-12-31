"""Causal 98-d features in research.data.FEATURES order.

All twelve 5-minute bins in an hour are stamped at that hour's release.
Historical bins are immutable. A late session can still be the most recent
available measurement in a future hour, but never revises a prediction.
"""

from __future__ import annotations

from datetime import date

import numpy as np

from research.data import BASE, TEXT_DIM, F, text_vector

from .sensors import SENSOR_OFFSET

COL = {k: i for i, k in enumerate(BASE)}
D = len(BASE)
PERIODIC = ("heartbeat", "door", "room")
CONTEXT = ("steps", "distance", "flights", "energy", "speed", "stride", "asymmetry", "battery")


def _last_arrived(n, bins, receipt):
    """Largest occurrence index whose event time AND reception time have passed."""
    first = np.maximum(bins, ((receipt - 1) // 3600) * 12)
    last = np.full(n + 1, -1, np.int32)
    np.maximum.at(last, np.minimum(first, n), np.arange(len(bins), dtype=np.int32))
    return np.maximum.accumulate(last[:-1])


def hours_to_features(stream, start_day: date, embedding=None):
    n = len(stream["heartbeat"])
    if n % 12:
        raise ValueError("An integral number of hours is required")
    steps = np.arange(n, dtype=np.int64)
    edge = (steps + 1) * 300
    observed = np.zeros((n, F), np.float32)

    def put(name, values, mask=None):
        j = COL[name]
        rows = slice(None) if mask is None else mask
        observed[rows, j] = values if np.ndim(values) == 0 else values[rows]
        observed[rows, j + D] = 1

    for i, channel in enumerate(PERIODIC):
        states = stream[channel]
        have = np.flatnonzero(states >= 0)
        event = edge[have] - SENSOR_OFFSET
        last = _last_arrived(n, have, event + stream["periodic_lag"][have, i])
        if len(have) == 0:
            if channel == "heartbeat":
                coverage = np.zeros(n, bool)
            continue
        age = edge - event[last]
        put(channel + "_age", np.minimum(24, age / 3600), last >= 0)
        known = (last >= 0) & (age <= (300 if i == 0 else 120))
        reading = states[have[last]]
        if i == 0:
            coverage = known & (reading == 1)
            put("collection_enabled", reading, known)
        else:
            put(channel + "_open", reading, known)

    bins = stream["session_bin"].astype(np.int64)
    end = (bins + 1) * 300 - stream["end_offset"]
    receipt = end + stream["receipt_lag"]
    ok = receipt <= (bins // 12 + 1) * 3600
    fresh = bins[ok]
    coverage[fresh] = True
    for name in ("key_count", "delete_count", "observed_session", "commit_chars"):
        put(name, 0, coverage)
    if len(bins):
        ptr, gaps = stream["key_ptr"], stream["interval_ms"]
        count = np.diff(ptr)
        strings = stream["text"]
        chars = np.char.str_len(strings)
        for name, val in (
            ("key_count", np.log1p(count)),
            ("delete_count", np.log1p(stream["deletions"].astype(float))),
            ("observed_session", np.ones(len(count))),
            ("commit_chars", np.log1p(chars)),
            ("pause_count", np.log1p(np.add.reduceat(gaps > 2000, ptr[:-1]))),
            ("mean_interval", np.add.reduceat(gaps, ptr[:-1]) / ((count - 1) * 60000.0)),
            ("max_interval", np.maximum.reduceat(gaps, ptr[:-1]) / 60000.0),
        ):
            j = COL[name]
            observed[fresh, j] = val[ok]
            observed[fresh, j + D] = 1
        with_text = np.flatnonzero(ok & (chars > 0))
        j = COL["text_chars"]
        observed[bins[with_text], j] = np.log1p(chars[with_text])
        observed[bins[with_text], j + D] = 1
        if len(with_text):
            lookup = text_vector if embedding is None else embedding.__getitem__
            observed[bins[with_text], -TEXT_DIM:] = np.stack([lookup(s) for s in strings[with_text]])
        last = _last_arrived(n, bins, receipt)
        valid = last >= 0
        age = edge - end[last]
        put("observation_age", np.minimum(24, age / 3600), valid)
        age += 15
        put("context_age", np.minimum(24, age / 3600), valid)
        valid &= age <= 7200
        put("health_age", age / 3600, valid)
        for j, name in enumerate(CONTEXT):
            value = stream["metrics"][last, j]
            mask = valid & np.isfinite(value)
            if 4 <= j <= 6:
                mask &= age + (bins[last] - stream["walk_bin"][last]) * 300 <= 7200
            put(name, np.log1p(value), mask)
        charge = stream["charging"][last]
        put("charging", charge, valid & (charge >= 0))
        active = stream["schedule_known"][last] & valid
        day = bins[last] // 288
        # Hours 11..24 overflow int8 when multiplied by twelve bins per hour.
        blocks = stream["calendar"][day].astype(np.int16)
        time = (steps + 1) - day * 288
        busy = ((blocks[:, :, 0] * 12 <= time[:, None]) & (time[:, None] < blocks[:, :, 1] * 12)).any(1)
        put("calendar_busy", busy, active)
        put("calendar_count", np.log1p((blocks[:, :, 0] >= 0).sum(1)), active)
    hour = ((steps + 1) % 288) / 12
    week = (start_day.weekday() + (steps + 1) // 288) % 7
    for f, trig in (("sin", np.sin), ("cos", np.cos)):
        put("hour_" + f, trig(hour * np.pi / 12))
        put("weekday_" + f, trig(week * 2 * np.pi / 7))
    put("elapsed", 1)
    if not np.isfinite(observed).all():
        raise FloatingPointError("Invalid observed feature")
    return observed.reshape(-1, 12, F)


def join_streams(streams):
    """Carry event and receipt times across calendar years, preserving offsets and gaps."""
    if len(streams) == 1:
        return streams[0]
    start, keys = 0, 0
    columns = {k: [] for k in streams[0]}
    for i, stream in enumerate(streams):
        for key, values in stream.items():
            if key == "key_ptr":
                values = values[int(i > 0) :] + keys
            if key in ("session_bin", "walk_bin"):
                values = values + start
            columns[key].append(values)
        start += len(stream["heartbeat"])
        keys += len(stream["interval_ms"])
    return {key: np.concatenate(values) for key, values in columns.items()}
