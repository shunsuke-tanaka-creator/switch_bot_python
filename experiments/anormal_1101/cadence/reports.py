"""Question display and reporting schedules for the extra cohort.

No truth, assessment content, user role or prediction is used in the filter.
The device-side simulator determines opportunities to transmit. The server-side
mask has only two inputs: bin timestamps and *arrived* session timestamps.
"""

from __future__ import annotations

import numpy as np

from ..common import FINALS, PEOPLE, PREFIX, SPLITS
from ..sensors import SENSOR_OFFSET
from . import PLAN


def _random(pid, period, channel):
    return np.random.default_rng(
        [PLAN["exposure_seed"], PEOPLE.index(pid), SPLITS.index(period), channel]
    )


def rates(pid, period, schedule, bins):
    """Probabilities outside active sessions, indexed in local five-minute bins."""
    if period in PREFIX:
        if schedule not in PLAN["training"]:
            raise ValueError("Use a training schedule only in the prefix")
        if schedule != "varied":
            return np.ones(bins)
        block = np.arange(bins) // (288 * PLAN["days_train"])
        values = PLAN["rates_train"]
        rng = _random(pid, period, 1)
        shuffled = [rng.permutation(values) for _ in range(int(block[-1]) // len(values) + 1)]
        return np.concatenate(shuffled)[block]
    if period not in FINALS or schedule not in PLAN["regimes"]:
        raise ValueError("Unregistered acquisition schedule")
    if schedule in ("all", "active"):
        return np.full(bins, float(schedule == "all"))
    values = np.asarray(PLAN["rates_test"])
    bucket = np.arange(bins) // (288 * PLAN["days_test"])
    return values[(bucket + PEOPLE.index(pid)) % len(values)]


def device(stream, pid, period, schedule):
    """An open session at the original pulse time is a property of the simulator alone."""
    original = stream["heartbeat"]
    if not len(original) or len(original) % 12:
        raise ValueError("Use complete hours")
    timing = stream["end_offset"].astype(np.int64)
    if np.any(timing + 2 < SENSOR_OFFSET):
        raise ValueError("A session might only open after the heartbeat")
    bins = stream["session_bin"].astype(np.int64)
    if np.any((bins < 0) | (bins >= len(original))) or len(bins) != len(timing):
        raise ValueError("Invalid active bin")
    active = np.zeros(len(original), dtype=bool)
    active[bins] = True
    probability = rates(pid, period, schedule, len(original))
    probability[active] = PLAN["active_keep"] if schedule == "loss" else 1.0
    keep = _random(pid, period, 2).random(len(original)) < probability
    return np.where(keep, original, -1).astype(original.dtype)


def timely(heartbeat, session_bin, end_offset, receipt_lag):
    """Gate a pulse on the session received by that bin's hourly deadline.

    Filtering is irreversible. A late session retained for normal context
    features does not cause a previously ignored heartbeat to be used later.
    The original per-pulse receipt-lag check is still applied by features.py.
    """
    b = np.asarray(session_bin, dtype=np.int64)
    delta = np.asarray(end_offset, dtype=np.int64)
    lag = np.asarray(receipt_lag, dtype=np.int64)
    if (
        b.ndim != 1
        or b.shape != delta.shape
        or delta.shape != lag.shape
        or np.any((b < 0) | (b >= len(heartbeat)))
        or np.any((delta < 0) | (delta >= 300) | (lag < 0))
    ):
        raise ValueError("Invalid session clock")
    arrival = (b + 1) * 300 - delta + lag
    arrived = arrival <= (b // 12 + 1) * 3600
    keep = np.zeros(len(heartbeat), dtype=bool)
    keep[b[arrived]] = True
    return np.where(keep, heartbeat, -1).astype(heartbeat.dtype)


def observe(stream, pid, period, training, regime=None):
    if training not in PLAN["training"] or (regime is None) != (period in PREFIX):
        raise ValueError("Use a training arm and an appropriate split")
    raw = stream["heartbeat"]
    transmitted = device(stream, pid, period, training if regime is None else regime)
    if training == "timely":
        used = timely(transmitted, stream["session_bin"], stream["end_offset"], stream["receipt_lag"])
    else:
        used = transmitted
    for x, y in ((transmitted, raw), (used, transmitted)):
        if np.any((x != -1) & (x != y)):
            raise AssertionError("Cannot impute, change or restore pulses")
    counts = dict(
        bins=len(raw),
        original=int((raw >= 0).sum()),
        transmitted=int((transmitted >= 0).sum()),
        retained=int((used >= 0).sum()),
    )
    return dict(stream, heartbeat=used), counts
