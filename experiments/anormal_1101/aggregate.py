"""Causal feature reduction. These functions have no access to simulator-private fields."""

from __future__ import annotations

from datetime import date

import numpy as np

from research.data import TEXT_DIM, F

from .features import COL, D

COUNT = [COL[n] for n in ("key_count", "delete_count", "commit_chars", "pause_count", "text_chars")]
CLOCK = [COL[n] for n in ("hour_sin", "hour_cos", "weekday_sin", "weekday_cos")]
AGE = [COL[n] for n in ("observation_age", "heartbeat_age", "door_age", "room_age", "context_age")]


def _rolling_sum(x, width):
    total = np.vstack([np.zeros(x.shape[1]), x.cumsum(0, dtype=np.float64)])
    return (total[1:] - total[np.maximum(np.arange(1, len(total)) - width, 0)]).astype(np.float32)


def reduce_observations(x, width=None):
    """Masked means, accumulated log-counts, text pooling, and coverage, in the same order.

    x is (hours, 12, 98) for within-hour bins or (hours, 98) for
    rolling past complete hours. No striding from the end of the array.
    """
    if width is None:
        last = x[:, -1]

        def add(v):
            return v.sum(1)

        size = x.shape[1]
    else:
        last = x

        def add(v):
            return _rolling_sum(v, width)

        size = np.minimum(1 + np.arange(len(x)), width)[:, None]
    result = np.zeros((len(x), F), np.float32)
    valid = x[..., D : 2 * D] > 0
    divisor = add(valid.astype(np.float32))
    result[:, :D] = add(x[..., :D] * valid) / np.maximum(divisor, 1)
    result[:, D : 2 * D] = np.clip(add(x[..., D : 2 * D]) / size, 0, 1)
    result[:, COUNT] = np.log1p(np.maximum(add(np.expm1(x[..., COUNT])), 0))
    result[:, CLOCK + AGE] = last[:, CLOCK + AGE]
    result[:, np.array(AGE) + D] = last[:, np.array(AGE) + D]
    result[:, COL["elapsed"]] = add(x[..., COL["elapsed"] : COL["elapsed"] + 1]).ravel()
    if width is None:
        result[:, COL["max_interval"]] = x[..., COL["max_interval"]].max(1)
    else:
        values = x[:, COL["max_interval"]]
        padded = np.pad(values, (width - 1, 0))
        result[:, COL["max_interval"]] = np.lib.stride_tricks.sliding_window_view(padded, width).max(-1)
    result[:, -TEXT_DIM:] = add(x[..., -TEXT_DIM:]) / np.maximum(divisor[:, COL["text_chars"], None], 1)
    return result


def moments(x):
    """Estimate a per-person, per-resolution transform on training data only."""
    values = x.reshape(-1, F)
    observed = values[:, D : 2 * D] > 0
    counts = observed.sum(0).clip(min=1)
    center = np.sum(values[:, :D] * observed, 0, dtype=np.float64) / counts
    var = np.sum((values[:, :D] - center) ** 2 * observed, 0, dtype=np.float64) / counts
    scale = np.maximum(np.sqrt(var), 1e-4)
    # Keep state flags and clock values meaningful; tag resolution separately in the network.
    unit = CLOCK + [COL[n] for n in ("collection_enabled", "charging", "calendar_busy", "elapsed")]
    center[unit] = 0
    scale[unit] = 1
    scale[COL["elapsed"]] = max(1, values[:, COL["elapsed"]].max())
    return np.stack([center, scale]).astype(np.float32)


def transform(x, stats):
    center, scale = stats
    z = x.copy()
    norm = np.clip((x[..., :D] - center) / scale, -6, 6)
    z[..., :D] = norm * (x[..., D : 2 * D] > 0)
    z[..., 2 * D :] *= np.sqrt(TEXT_DIM)
    return z


def year_phase(origin: date, hours: int):
    """Calendar information known at the hour edge, including leap days."""
    t = np.datetime64(origin) + (np.arange(hours) + 1).astype("timedelta64[h]")
    day = t.astype("datetime64[D]")
    year = day.astype("datetime64[Y]")
    month = day.astype("datetime64[M]")
    result = []
    for part in (year, month):
        elapsed = (day - part.astype("datetime64[D]")).astype(float)
        duration = (
            (part + np.timedelta64(1, "Y" if part is year else "M")).astype("datetime64[D]")
            - part.astype("datetime64[D]")
        ).astype(float)
        phase = 2 * np.pi * elapsed / duration
        result.extend([np.sin(phase), np.cos(phase)])
        if part is year:
            result.extend([np.sin(phase * 2), np.cos(phase * 2)])
    return np.array(result, np.float32).T.copy()
