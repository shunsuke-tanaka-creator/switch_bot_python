"""Observed-only rotating projections of signed hourly departures, on each past day."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .. import rhythm
from ..windows import RANGES, unpack

WIDTH = len(rhythm.MEASURES)
EXTRA = {"magnitude": 2 * WIDTH, "relative": 6 * WIDTH, "clock": 6 * WIDTH}
RULES = ("base", "repeat", *EXTRA)
FREQUENCIES = np.arange(1, 3) * (2 * np.pi / 24)


def recent_total(x):
    """Include the current hour. A partial first day only uses available observations."""
    total = np.empty((len(x) + 1, *x.shape[1:]), np.float64)
    total[0] = 0
    np.cumsum(x, axis=0, dtype=np.float64, out=total[1:])
    end = np.arange(1, len(total))
    return total[end] - total[np.maximum(0, end - 24)]


def coefficients(hourly, rule, *, offset=0):
    """One person. Output order is A1,A2 and, if requested, C1,C2,S1,S2."""
    if rule not in EXTRA or hourly.ndim != 2 or hourly.shape[1] != 3 * WIDTH:
        raise ValueError("Need one person's r39 hourly series and a C1 rule")
    z, _, present = np.split(hourly.astype(np.float64), 3, axis=-1)
    if (
        not np.isfinite(z).all()
        or not np.isin(present, (0, 1)).all()
        or np.any((present == 0) & (z != 0))
    ):
        raise ValueError("Expected finite masked innovations")
    count = recent_total(present)
    mean = recent_total(z) / np.maximum(count, 1)
    scale = np.where(count >= 2, np.sqrt(2 / np.maximum(count, 1)), 0)
    hour = (np.arange(len(z)) + offset) % 24
    phi = (hour[:, None] + 0.5) * FREQUENCIES

    def component(f):
        return np.stack(
            [
                (
                    recent_total(z * u[:, None])
                    - mean * recent_total(present * u[:, None])
                )
                * scale
                for u in f(phi).T
            ],
            axis=1,
        )

    c, s = component(np.cos), component(np.sin)
    amplitude = np.hypot(c, s)
    shrink = 5 / np.maximum(amplitude, 5)
    result = [np.minimum(amplitude, 5)]
    if rule != "magnitude":
        if rule == "relative":
            # Rotate by minus the end of each individual 24-hour window.
            theta = ((hour[:, None] + 1) * FREQUENCIES)[:, :, None]
            co, si = np.cos(theta), np.sin(theta)
            c, s = c * co + s * si, s * co - c * si
        result.extend((c * shrink, s * shrink))
    return (
        np.concatenate(result, axis=1).reshape(len(z), EXTRA[rule]).astype(np.float32)
    )


class ClockBank:
    """Attach only new day summaries. Keep the original modalities and response histories."""

    def __init__(self, source, rule, *, statistical=False, until="cal"):
        if (
            source.base
            or source.part != "prefix"
            or source.windows.anchor_gap != 1
            or not source.windows.pooled
            or source.windows.fixed_day
            or source.windows.steps != (12, 24, 28)
        ):
            raise ValueError("C1 expects the r39 training/development design")
        self.source_bank = source
        self.statistical = statistical
        if until not in ("cal", "dev"):
            raise ValueError("Only calibration or development is allowed")
        hourly = source.rhythm["hour"][:, : RANGES[until][1]]
        self.daily = np.empty((*hourly.shape[:2], EXTRA[rule]), np.float32)
        for i, person in enumerate(hourly):
            self.daily[i] = coefficients(person, rule)

    def __getattr__(self, name):
        return getattr(self.source_bank, name)

    def input(self, codes):
        result = self.source_bank.input(codes)
        person, end = unpack(codes)
        idx = end[:, None] - self.source_bank.offset_d
        # The existing training and scoring periods always have 28 days of warm-up.
        if idx.min() < 0 or idx.max() >= self.daily.shape[1]:
            raise ValueError("A complete day window is required")
        daily = self.daily[person[:, None], idx]
        if self.statistical:
            # statistics_input concatenates this covariate block once, unmodified.
            # Keep all original features. No change to the EMA and ID lookup tables.
            result["phase"] = np.concatenate(
                [
                    result["phase"],
                    daily[:, -1],
                    daily[:, -7:].mean(1),
                    daily[:, -14:].mean(1),
                ],
                axis=1,
            )
        else:
            a, b, c = result["signals"]
            result["signals"] = (a, b, np.concatenate([c, daily], axis=-1))
        return result


class ClockProjection(nn.Module):
    """Zero-start additive projection upstream of the unchanged day dropout."""

    def __init__(self, base, rule):
        super().__init__()
        if base.in_features != 3 * WIDTH or base.out_features != 40:
            raise ValueError("Unexpected base projection")
        self.original = base
        self.weight = nn.Parameter(torch.zeros(base.out_features, EXTRA[rule]))

    def forward(self, x):
        n = self.original.in_features
        if x.shape[-1] == n:
            return self.original(x)
        if x.shape[-1] != n + self.weight.shape[1]:
            raise ValueError("Wrong number of temporal components")
        return self.original(x[..., :n].contiguous()) + nn.functional.linear(
            x[..., n:], self.weight
        )


def augment(model, rule):
    model.signal_projection = ClockProjection(model.signal_projection, rule)
    return model


def describe(model, steps):
    info = model.describe(steps)
    added = model.signal_projection.weight.numel()
    info.update(additional_parameters=added)
    info["encoder_mac"] += steps[2] * added
    return info
