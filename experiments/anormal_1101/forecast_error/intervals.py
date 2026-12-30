"""Aligned, non-overlapping suffixes shared by statistical and recurrent models."""

from __future__ import annotations

import numpy as np
import torch

from ..rhythm import MEASURES

RULES = ("base", "direct", "paired", "error", "inclusive")
STEPS = (6, 4, 1)
HOURS = (1, 4, 24)
N = len(MEASURES)


def width(rule):
    if rule not in RULES:
        raise ValueError("Unknown E1 rule")
    return N * (0 if rule == "base" else 3 if rule == "direct" else 5)


def training_mask(y, rule):
    """The only point at which E1 predictions use labels, for supervising fits.

    Each mask is computed separately by person and scale. Requiring a complete
    target span even in inclusive avoids borrowing labels outside the split.
    """
    if rule not in RULES[2:]:
        raise ValueError("No prediction task for this rule")
    if y.ndim != 3 or y.shape[2] != 3 or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected three binary labels per training hour")
    keep = np.zeros_like(y, dtype=bool)
    for i, h in enumerate(HOURS):
        if h > y.shape[1]:
            continue
        hits = np.pad(np.cumsum(y[..., i], axis=1), ((0, 0), (1, 0)))
        keep[:, h - 1 :, i] = (rule == "inclusive") | (hits[:, h:] == hits[:, :-h])
    return keep


def before(series):
    """Keep only the part available to the corresponding predictor."""
    if len(series) != 3 or any(a.shape[1] <= b for a, b in zip(series, STEPS)):
        raise ValueError("Every interval needs a nonempty prefix")
    return tuple(a[:, :-b] for a, b in zip(series, STEPS, strict=True))


def summary(series, *, prefix=False):
    """Return masked signed means and observation rates, each (batch, 3, 16)."""
    if any(a.shape[-1] != 3 * N for a in series):
        raise ValueError("Expected the original r39 rhythm fields")
    use_torch = torch.is_tensor(series[0])
    stack = torch.stack if use_torch else np.stack
    means, rates = [], []
    parts = (
        before(series)
        if prefix
        else tuple(x[:, -step:] for x, step in zip(series, STEPS, strict=True))
    )
    for x in parts:
        observed = x[..., -N:]
        mass = observed.sum(1)
        total = (x[..., :N] * observed).sum(1)
        means.append(total / (mass.clamp_min(1) if use_torch else mass.clip(min=1)))
        rates.append(mass / x.shape[1])
    return stack(means, 1), stack(rates, 1)


def additional(rule, z, m, mu=None, p=None):
    cat = torch.cat if torch.is_tensor(z) else np.concatenate
    if rule == "direct":
        return cat((z, abs(z), m), -1)
    if rule not in RULES[2:] or mu is None or p is None:
        raise ValueError("Missing forecast")
    if rule == "paired":
        return cat((z, abs(z), m, mu, p), -1)
    d = (z - mu) * (m > 0)
    return cat((d, abs(d), m - p, mu, p), -1)
