"""Maximize person-mean F1 at a given calibration false-positive ceiling.

The three horizon scores may be correlated. A 3-D empirical CDF counts a
jointly quiet hour once. It avoids an independence assumption and avoids
scanning the hourly series once per candidate.
"""

from __future__ import annotations

import numpy as np

from ..metrics import GRID, choose_thresholds, ratio

CAPS = (5, 10, 15, 20)
RULES = ("pooled", "each", "personal", "shrink")
CUTS = np.append(GRID, np.float32(1.01))


def summaries(y, p, cuts):
    """Rows are for one person. Return F1 and joint FPR, strictest cuts first."""
    if (
        p.shape != y.shape
        or p.ndim != 2
        or p.shape[1] != 3
        or not np.isin(y, (0, 1)).all()
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
        or cuts.ndim != 1
        or not np.isfinite(cuts).all()
        or not len(cuts)
        or cuts[-1] <= 1
        or np.any(np.diff(cuts) <= 0)
    ):
        raise ValueError(
            "Expected binary labels, scores in [0,1], increasing cuts ending above 1"
        )
    quiet = ~y.any(axis=1)
    if not quiet.any():
        raise ValueError("No jointly normal hours available for this person")
    n = len(cuts)
    # A score equal to a threshold triggers an alert at that threshold.
    passed = np.searchsorted(cuts, p, side="right")
    offsets = (passed + n * np.arange(3)).ravel()

    def above(weights):
        freq = np.bincount(offsets, weights=weights, minlength=3 * n).reshape(3, n)
        return freq.sum(1, keepdims=True) - freq.cumsum(1)

    f1 = ratio(2 * above(y.ravel()), y.sum(0)[:, None] + above(None))
    index = np.ravel_multi_index(passed[quiet].T, (n, n, n))
    joint = np.bincount(index, minlength=n**3).reshape(n, n, n)
    for axis in range(3):
        np.cumsum(joint, axis=axis, out=joint)
    normal = int(quiet.sum())
    rate = (normal - joint[::-1, ::-1, ::-1]) / normal
    return f1[:, ::-1], rate


def best(f1, rate, cuts, caps):
    """F1 is separable by horizon, but the constraint is not."""
    utility = f1[0, :, None, None] + f1[1, None, :, None] + f1[2, None, None, :]
    # Descending axes and the first maximum give the registered lexicographic tie break.
    selected = []
    for cap in caps:
        feasible = rate <= cap / 100 + 1e-12
        index = np.unravel_index(np.where(feasible, utility, -1).argmax(), rate.shape)
        if not feasible[index]:
            raise ValueError("No feasible choice, even with all alerts disabled")
        selected.append(cuts[::-1][list(index)])
    return np.stack(selected)


def fit(truth, scores, *, cuts=CUTS, caps=CAPS):
    """Calibrate from a single time block. Returns person x horizon cutoffs."""
    if (
        truth.shape != scores.shape
        or truth.ndim != 3
        or len(truth) == 0
        or not caps
        or len(set(caps)) != len(caps)
        or not all(0 <= c <= 100 for c in caps)
    ):
        raise ValueError("Expected person x time x horizon and distinct valid ceilings")
    common, _ = choose_thresholds(truth, scores)
    result = {("raw", None): np.tile(common, (len(truth), 1))}
    people = [summaries(y, p, cuts) for y, p in zip(truth, scores, strict=True)]
    means = np.mean([f for f, _ in people], axis=0)
    pooled = np.zeros_like(people[0][1])
    worst = np.zeros_like(pooled)
    local, shrink = [], []
    for f, rate in people:
        pooled += rate
        np.maximum(rate, worst, out=worst)
        local.append(best(f, rate, cuts, caps))
        shrink.append(best((f + means) / 2, rate, cuts, caps))
    shared = best(means, pooled / len(people), cuts, caps)
    guarded = best(means, worst, cuts, caps)
    for j, cap in enumerate(caps):
        result["pooled", cap] = np.tile(shared[j], (len(people), 1))
        result["each", cap] = np.tile(guarded[j], (len(people), 1))
        result["personal", cap] = np.stack([x[j] for x in local])
        result["shrink", cap] = np.stack([x[j] for x in shrink])
    return result
