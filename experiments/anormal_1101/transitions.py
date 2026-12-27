"""Supplementary rates by elapsed time since an observed change of the target.

These groups are diagnostics. They use score-side information and must never be model inputs.
All times here are integer hours since the corresponding transition, starting at one.
"""

from __future__ import annotations

import numpy as np

from .common import CLOCK


def elapsed(truth):
    """The first uninterrupted spell is left censored, so its age remains zero."""
    y = np.asarray(truth, bool)
    if y.ndim != 3 or y.shape[-1] != len(CLOCK) or y.shape[1] < 1:
        raise ValueError("Expected people × hours × three horizons")
    t = np.arange(y.shape[1], dtype=np.int32)[None, :, None]
    change = np.zeros_like(y)
    change[:, 1:] = y[:, 1:] != y[:, :-1]
    start = np.maximum.accumulate(np.where(change, t, -1), axis=1)
    return np.where(start >= 0, t - start + 1, 0)


def intervals(truth):
    """Precompute masks once, shared across all variants, methods and seeds.

    Exclude censored ages only from the transition-specific analysis. End the
    count as soon as the target changes again, even in the middle of a day.
    """
    age = elapsed(truth)
    for k, (width, length) in enumerate(((1, 3), (1, 12), (24, 21))):
        active = truth[:, :, k].astype(bool)
        yield k, "negative", 0, 0, ~active
        yield k, "positive", 0, 0, active
        for side, state in (("after_start", active), ("after_end", ~active)):
            for i in range(length):
                a, b = i * width + 1, (i + 1) * width
                valid = state & (age[:, :, k] >= a) & (age[:, :, k] <= b)
                yield k, side, a, b, valid


def profile(masks, flags):
    """Average within participant before taking the equally weighted group mean."""
    records = []
    for k, phase, lo, hi, valid in masks:
        hours = valid.sum(1)
        eligible = hours > 0
        hit = (flags[:, :, k] & valid).sum(1)
        records.append(
            dict(
                horizon=CLOCK[k],
                phase=phase,
                first_hour=lo,
                last_hour=hi,
                n=int(hours.sum()),
                people=int(eligible.sum()),
                alerts=int(hit.sum()),
                alert_rate=float((hit[eligible] / hours[eligible]).mean()) if eligible.any() else None,
            )
        )
    return records
