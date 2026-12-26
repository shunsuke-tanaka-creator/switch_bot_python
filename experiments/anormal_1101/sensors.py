"""Compact, typed event streams generated from a realised schedule (without labels)."""

from __future__ import annotations

import numpy as np

from .common import rng_for
from .messages import Messages
from .scenario import HOBBY, HOME, PREP, SLEEP, TRAVEL, WALK, WORK

# Each bin ends at (index+1)*300 seconds since local Jan 1. Freshness is
# tested against these times, including the last bin ending at midnight.
SENSOR_OFFSET = 36
METRICS = (
    "step_count",
    "walking_distance_m",
    "flights_climbed",
    "active_energy_kcal",
    "walking_speed_mps",
    "walking_step_length_m",
    "walking_asymmetry_pct",
    "battery_level",
)
PER_HOUR = np.array([0.15, 235, 960, 117, 58, 100, 950, 2350, 142, 213, 61, 426])
SESSION_PROB = np.array([0, 0.102, 0.154, 0.221, 0.098, 0.117, 0.098, 0.056, 0.155, 0.216, 0.166, 0.092])
# Per-5-minute probability. A person can type repeatedly within the same hour.


def _bursts(rng, days, rate, minimum, maximum):
    out = np.zeros(days * 288, bool)
    for day in np.flatnonzero(rng.random(days) < rate):
        i = int(day) * 288 + int(rng.integers(288))
        out[i : i + int(rng.integers(minimum, maximum + 1))] = True
    return out


def _lag(rng, n, rare):
    delay = rng.integers(1, 24, size=n)
    slow = rng.random(n) < rare
    delay[slow] += rng.integers(55, 3 * 3600, slow.sum())
    return delay.astype(np.int16)


def _keyboard(person, split, task, place, drives, phone, month):
    rng = rng_for(person.pid, split, 20)
    lang = Messages(person, split)
    mobile = (task == WALK) | (task == TRAVEL)
    work = task == WORK
    physical = person.pattern == "shift" or person.work == "field"
    baseline = SESSION_PROB[task] * person.use * np.where(work & physical, 0.61, 1)
    rate = np.clip(baseline * np.exp(drives[:, 1]), 0, 0.72)
    # No cause, episode identifier or answer drives the contents of a message.
    bins = np.flatnonzero((rng.random(len(phone)) < np.repeat(rate, 12)) & phone)
    hrs = bins // 12
    n = len(bins)
    text_draw = rng.random(n) < (0.37 + 0.06 * work[hrs] + 0.09 * (task[hrs] == 9))
    messages = []
    previous = -1
    for i in range(n):
        h = int(hrs[i])
        # One committed conversation per hour. A second app launch does not invent
        # a different lunch, meeting or journey in the middle of the same episode.
        if text_draw[i] and h != previous:
            messages.append(lang(int(task[h]), int(place[h]), h % 24, month[h // 24], h // 24))
            previous = h
        else:
            messages.append("")
    chars = np.fromiter(map(len, messages), dtype=np.int16)
    # Sessions without a commit include edits, navigation, and unfinished composition.
    nkey = np.where(chars, np.ceil(chars * rng.uniform(0.78, 1.8, n)), rng.integers(3, 29, n))
    nkey = np.maximum(2, nkey).astype(np.int32)
    pace = drives[hrs, 0]
    prob = np.clip(
        person.error * np.exp(-0.87 * pace + 0.22 * mobile[hrs] + rng.normal(0, 0.27, n)), 0.004, 0.36
    )
    ndelete = rng.binomial(nkey, prob).astype(np.int16)
    nkey += ndelete
    ptr = np.r_[0, nkey.cumsum()].astype(np.int32)
    which = np.repeat(np.arange(n), nkey)
    base = person.ms * np.exp(
        -0.55 * pace + 0.12 * mobile[hrs] - 0.04 * work[hrs] + rng.normal(0, 0.14, n)
    )
    gaps = np.clip(base[which] * rng.lognormal(0, 0.43, len(which)), 42, 1580)
    rest = rng.random(len(which)) < np.clip(0.035 * np.exp(-pace[which] * 0.76), 0.004, 0.24)
    gaps[rest] += rng.uniform(2020, 6840, rest.sum())
    gaps[ptr[:-1]] = 0
    duration = np.add.reduceat(gaps, ptr[:-1])
    gaps *= np.minimum(1, 150_000 / np.maximum(1, duration))[which]
    return dict(
        session_bin=bins.astype(np.int32),
        end_offset=rng.integers(35, 134, n, dtype=np.int16),
        receipt_lag=_lag(rng, n, 0.072),
        key_ptr=ptr,
        interval_ms=np.rint(gaps).astype(np.int16),
        deletions=ndelete,
        text=np.array(messages),
    ), np.array(lang.pairs, dtype=np.int32).reshape(-1, 2)


def _activity(person, split, task, place, drives, phone_carried, screen, initial_charge):
    rng = rng_for(person.pid, split, 21)
    n = len(phone_carried)
    # Motion is clustered in individual bursts within each hour, then capped at 155 steps/min.
    per_hour = PER_HOUR[task] * person.pace * np.exp(drives[:, 2])
    if person.pattern == "shift" or person.work == "field":
        per_hour[task == WORK] *= 3.1
    if person.hobby in ("photo", "run"):
        per_hour[(task == HOBBY) & (place != HOME)] *= 3.7
    per_hour *= rng.lognormal(-0.07, 0.38, len(task))
    part = rng.gamma(0.60, 1, size=(len(task), 12))
    part /= part.sum(1, keepdims=True)
    steps = rng.poisson((part * per_hour[:, None]).ravel()).clip(0, 775)
    actual_steps = steps.reshape(-1, 12).sum(1).astype(np.int16)
    observed = steps * phone_carried
    stride = np.clip(person.stride + rng.normal(0, 0.026, n) + 0.017 * drives[:, 2].repeat(12), 0.43, 1.02)
    increments = np.column_stack(
        [
            observed,
            observed * stride,
            rng.binomial(1, np.minimum(0.28, observed / 1260)),
            observed * rng.uniform(0.029, 0.053, n),
        ]
    )
    totals = increments.reshape(-1, 288, 4).cumsum(1).reshape(-1, 4)
    speed = stride * np.clip(1.55 + observed * 0.0010 + rng.normal(0, 0.13, n), 0.7, 2.55)
    asym = np.clip(rng.lognormal(np.log(2.3), 0.49, n), 0.1, 26)
    walk = np.column_stack((speed, stride, asym))
    latest = np.maximum.accumulate(np.where(observed >= 12, np.arange(n), -999))
    walked = walk[latest.clip(0)].copy()
    walked[(np.arange(n) - latest > 12) | (latest // 288 != np.arange(n) // 288)] = np.nan
    home = (place == HOME).repeat(12)
    night = (task == SLEEP).repeat(12)
    charging = (home & night) | (home & _bursts(rng, n // 288, 0.45, 6, 24))
    delta = np.where(
        charging,
        rng.uniform(0.022, 0.052, n),
        -rng.uniform(0.0016, 0.0045, n) - 0.0023 * screen - 0.0000014 * observed,
    )
    level = np.empty(n, np.float32)
    last = float(initial_charge)
    for j, diff in enumerate(delta):
        last = min(1.0, max(0.015, last + diff))
        level[j] = last
    return np.column_stack([totals, walked, level]).astype(np.float32), charging, actual_steps, latest


def generate_stream(person, split, *, task, place, factors, month, calendar, initial_charge=0.92):
    """Only realised causes are accepted here, never private scenario tags or truth labels."""
    rng = rng_for(person.pid, split, 22)
    nh, days = len(task), len(task) // 24
    n = nh * 12
    outage = _bursts(rng, days, 0.13, 3, 48)
    no_keys = _bursts(rng, days, 0.20, 5, 40)
    uncarried = np.zeros(nh, bool)
    for d in np.flatnonzero(rng.random(days) < 0.15):
        options = np.flatnonzero(place[d * 24 : (d + 1) * 24] != HOME)
        if len(options) > 0:
            i = int(d) * 24 + int(rng.choice(options))
            uncarried[i : min(int(d + 1) * 24, i + int(rng.integers(1, 6)))] = True
    # BLE observations are independent of the phone; logging-disabled is distinct from a gap.
    carried = ~uncarried.repeat(12)
    phone = carried & ~no_keys & ~outage
    hb = np.where(no_keys, 0, 1).astype(np.int8)
    hb[outage | ~carried | (rng.random(n) < 0.027)] = -1
    entry = place == HOME
    bedroom = entry & ((task == SLEEP) | (task == PREP))
    stream = {"heartbeat": hb, "calendar": calendar}
    for name, where in (("door", entry), ("room", bedroom)):
        crossed = np.flatnonzero(np.diff(where.astype(int), prepend=int(where[0])) != 0)
        contact = np.zeros(n, np.int8)
        contact[crossed * 12 + rng.integers(0, 2, len(crossed))] = 1
        contact[rng.random(n) < (0.002 if name == "door" else 0.007)] = 1
        contact[outage | _bursts(rng, days, 0.21, 6, 75) | (rng.random(n) < 0.059)] = -1
        stream[name] = contact
    stream["periodic_lag"] = np.stack([_lag(rng, n, 0.016) for _ in range(3)], axis=1)
    data, pairs = _keyboard(person, split, task, place, factors, phone, month)
    bins = data["session_bin"]
    screen = np.zeros(n, bool)
    screen[bins] = True
    health, charging, true_steps, walk_bin = _activity(
        person, split, task, place, factors, carried, screen, initial_charge
    )
    fields = health[bins].copy()
    # Drop whole HealthKit groups together sometimes. Also simulate stale/revoked individual values.
    missing = rng.random(fields.shape) < 0.021
    missing[:, :7] |= (_bursts(rng, days, 0.19, 6, 122)[bins] | (rng.random(len(bins)) < 0.065))[:, None]
    fields[missing] = np.nan
    data["metrics"] = fields
    data["walk_bin"] = walk_bin[bins].astype(np.int32)
    data["charging"] = np.where(np.isnan(fields[:, -1]), -1, charging[bins].astype(np.int8))
    data["schedule_known"] = (rng.random(len(bins)) > 0.09) & ~_bursts(rng, days, 0.08, 12, 180)[bins]
    stream.update(data)
    audit = dict(
        reply_pairs=pairs,
        outage=outage.reshape(-1, 12).sum(1).astype(np.int8),
        uncarried=uncarried,
        actual_steps=true_steps,
        unobserved=uncarried | ~phone.reshape(-1, 12).any(1),
        last_charge=np.float32(health[-1, -1]),
    )
    return stream, audit
