"""An explicit distribution over time since onset; strictly left-to-right filtering."""

from __future__ import annotations

import numpy as np

GAINS = (1.0, 0.5, 0.25, 0.125, 0.0625)


def learn(y):
    """Estimate transition rates from past binary labels, never scenario parameters."""
    if y.ndim != 2 or y.dtype != bool or y.shape[1] < 2:
        raise ValueError("Need person by hour binary training labels")
    prev, after = y[:, :-1], y[:, 1:]
    onset = float(((~prev & after).sum() + 1) / ((~prev).sum() + 2))
    end = float(((prev & ~after).sum() + 1) / (prev.sum() + 2))
    # Unknown left-censored ages never enter the empirical age distribution.
    t = np.arange(y.shape[1])
    last_normal = np.maximum.accumulate(np.where(y, -1, t), axis=1)
    age = t - last_normal
    positive = y & (last_normal >= 0)
    observed = positive[:, :-1]
    if not observed.any():
        raise ValueError("No positive spell of known age with a next observation")
    width = int(np.ceil(1 / (24 * end)))
    n_bins = int(np.ceil(age[positive].max() / width))
    bins = (age - 1) // width
    risk = np.bincount(bins[:, :-1][observed], minlength=n_bins)
    exits = np.bincount(bins[:, :-1][observed & ~after], minlength=n_bins)
    rate = (exits + 2 * width * end) / (risk + 2 * width)
    hazards = np.r_[np.repeat(rate, width), end]
    occupancy = np.bincount(age[positive] - 1, minlength=len(hazards))
    return {
        "onset": onset,
        "end": end,
        "width": width,
        "hazards": hazards.tolist(),
        "initial": (occupancy / occupancy.sum()).tolist(),
        "at_risk": risk.tolist(),
        "exits": exits.tolist(),
    }


def carry(first, evidence, law, *, aging, gains=GAINS):
    """Posterior probability per participant × time × gain.

    Entry 0 is the initial estimate. evidence[:, t] is the log increment
    *at t*, so the first entry is not multiplied in twice. A final open-ended
    state retains the tail mass even beyond the oldest observed spell.
    """
    if (
        first.ndim != 1
        or evidence.ndim != 2
        or len(first) != len(evidence)
        or not evidence.shape[1]
        or not np.all(np.isfinite(evidence))
        or not np.all((first >= 0) & (first <= 1))
        or not 0 < law["onset"] < 1
    ):
        raise ValueError("Invalid initial probabilities, evidence, or transition law")
    initial = np.asarray(law["initial"] if aging else [1.0])
    hazard = np.asarray(law["hazards"] if aging else [law["end"]])
    if (
        not np.isclose(initial.sum(), 1, rtol=0, atol=1e-12)
        or np.any(initial < 0)
        or not np.all((hazard > 0) & (hazard < 1))
        or initial.shape != hazard.shape
    ):
        raise ValueError("Invalid conditional distribution or hazard vector")
    gains = np.asarray(gains, dtype=float)
    if gains.ndim != 1 or not gains.size or not np.all((gains > 0) & (gains <= 1)):
        raise ValueError("Invalid update strengths")
    n, length = evidence.shape
    weight = np.exp(np.clip(evidence.T, -8, 8)[:, :, None] * gains).reshape(length, -1)
    mass = np.empty_like(weight)
    mass[0] = np.repeat(first, len(gains))
    state = mass[0, :, None] * initial
    scratch = np.empty_like(state)
    # Move age index d to d+1 if positive; pool the tail in the last column.
    stay = 1 - hazard
    for k in range(1, length):
        np.multiply(state[:, :-1], stay[:-1], out=scratch[:, 1:])
        scratch[:, 0] = (1 - mass[k - 1]) * law["onset"]
        scratch[:, -1] += state[:, -1] * stay[-1]
        prior = scratch.sum(1)
        factor = weight[k] / ((1 - prior) + weight[k] * prior)
        np.multiply(scratch, factor[:, None], out=state)
        mass[k] = prior * factor
    if not np.all(np.isfinite(mass)) or mass.min() < -1e-10 or mass.max() > 1 + 1e-10:
        raise ArithmeticError("Posterior mass escaped [0,1]")
    return mass.clip(0, 1).reshape(length, n, -1).transpose(1, 0, 2)
