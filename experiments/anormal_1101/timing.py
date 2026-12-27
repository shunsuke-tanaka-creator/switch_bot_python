"""Secondary, paired analyses of delay, recovery and continuous false alarms.

All support is defined by the simulated truth, independently of whether a method
detected the episode. No row here changes model selection or the primary test.
"""

from __future__ import annotations

import numpy as np

from .common import CLOCK, PEOPLE
from .supplement import assemble, describe, resampling


def persistent_hours(mask, minimum=24):
    """Count all hours in each uninterrupted run reaching the minimum length."""
    x = np.asarray(mask, bool)
    if x.ndim != 1 or minimum < 1:
        raise ValueError("Expected one person's timeline and a positive duration")
    boundaries = np.flatnonzero(np.diff(np.r_[False, x, False]))
    lengths = boundaries[1::2] - boundaries[::2]
    return lengths[lengths >= minimum].sum()


def components(y, flags, events, recovery):
    """Each metric stores [person, total / count components]. Never pool over random seeds."""
    truth = np.asarray(y, bool)
    alarms = np.asarray(flags, bool)
    if truth.shape != alarms.shape or truth.ndim != 3 or truth.shape[2] != 3:
        raise ValueError("Expected aligned three-horizon flags")
    n = len(truth)
    results = {}

    def record(scope, name, lower, numerator, denominator):
        results[scope, name, lower] = np.stack([numerator, denominator], axis=1).astype(float)

    for scale, clock in enumerate(CLOCK):
        # Short spells may end after one hour. Count only detections during each
        # event, even when the chosen time limit exceeds its actual duration.
        by_person = {pid: [] for pid in PEOPLE[:n]}
        for row in events:
            if row["horizon"] == clock:
                by_person[row["person"]].append(row)
        count = [len(items) for items in by_person.values()]

        def reduce_metric(fn):
            return [sum(fn(row) for row in items) for items in by_person.values()]

        record(clock, "detection_rate", False, reduce_metric(lambda x: x["detected"]), count)
        record(clock, "new_onset_rate", False, reduce_metric(lambda x: x["onset_h"] is not None), count)
        record(clock, "capped_mean_h", True, reduce_metric(lambda x: x["capped_h"]), count)
        record(
            clock,
            "fraction_before_detection",
            True,
            reduce_metric(lambda x: (x["first_h"] - 1) / x["duration_h"] if x["detected"] else 1.0),
            count,
        )
        for limit in ((1, 2), (1, 4, 8), (24, 72, 168))[scale]:
            hits = reduce_metric(lambda x: x["detected"] and x["first_h"] <= limit)
            record(clock, f"within_{limit}h", False, hits, count)

    # A false alarm continuing beyond the end of a positive episode contributes
    # false hours but no new firing. First evaluation hour has no previous alarm.
    active = alarms.any(-1)
    quiet = ~truth.any(-1)
    first = active & ~np.pad(active[:, :-1], ((0, 0), (1, 0)), constant_values=False)
    hours = quiet.sum(1)
    record("any", "false_starts_per_720_normal_h", True, (first & quiet).sum(1) * 720, hours)
    record("any", "persistent_false_hour_rate", True, [persistent_hours(v) for v in active & quiet], hours)
    record("any", "pooled_false_hour_rate", True, (active & quiet).sum(1), hours)
    if [v["person"] for v in recovery] != list(PEOPLE[:n]):
        raise ValueError("Unexpected recovery IDs or ordering")
    eligible = [v["assessable"] for v in recovery]
    for key in ("capped_d", "censored"):
        record("change", key, True, [v[key] if v["assessable"] else 0 for v in recovery], eligible)
    return results


def timing_intervals(reports, seeds, n):
    """Adapt the effective sample to a fixed, common set of supported people.

    Resample subjects, pool their events or quiet hours, then average over the
    sampled seeds. Never treat repetitions of a deterministic model as seeds.
    """
    for identity in next(iter(reports.values())):
        grid = assemble({k: r[identity] for k, r in reports.items()}, seeds)
        scope, name, lower = identity
        if not np.isfinite(grid).all() or (grid < 0).any():
            raise ValueError("Invalid timing counts")
        den = grid[0, 0, :, 1]
        if not (grid[..., 1] == den).all():
            raise ValueError("Timing denominators differ between models")
        if not den.any():
            continue
        mask = den > 0
        wp, ws = resampling(int(mask.sum()), len(seeds), n)
        num = grid[:, :, mask, 0]
        point = num.sum(2) / den.sum()
        sample = np.einsum("bp,bs,msp->bm", wp, ws, num, optimize=True) / (wp @ den[mask])[:, None]
        for row in describe(point, sample, lower):
            yield dict(
                scope=scope,
                metric=name,
                lower_better=lower,
                people=int(mask.sum()),
                support=int(den.sum()),
                **row,
            )
