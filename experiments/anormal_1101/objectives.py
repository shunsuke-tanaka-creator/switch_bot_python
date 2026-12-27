"""Optional per-person stochastic batches and a differentiable F1 penalty."""

from __future__ import annotations

import numpy as np
import torch

from .rhythm import MEASURES


def batches(positions, size, seed, epoch, per_person):
    """Exactly one pass over the same clocks, no oversampling or discarded tails."""
    if size < 1 or positions.ndim != 2:
        raise ValueError("Need a person by time array and a positive batch size")
    rng = np.random.default_rng([seed, epoch])
    if not per_person:
        order = rng.permutation(positions.ravel())
        for i in range(0, len(order), size):
            yield order[i : i + size]
        return
    blocks = []
    for person in positions:
        order = rng.permutation(person)
        blocks.extend(order[i : i + size] for i in range(0, len(order), size))
    for i in rng.permutation(len(blocks)):
        yield blocks[i]


def soft_f1_loss(logits, truth):
    """Mean across horizons for one subject's batch. Cross entropy remains active."""
    p = logits.sigmoid()
    overlap = 2 * (p * truth).sum(0)
    den = (p + truth).sum(0).clamp_min(1.0e-8)
    return 1 - (overlap / den).mean()


def logistic_penalty(probability, truth, people):
    """Sum of per-horizon losses and derivative wrt logits for the full statistical fit.

    The control's logistic objective sums, rather than averages, the three losses.
    Input rows must be contiguous by participant and have equal block sizes.
    """
    if people < 1 or len(probability) % people or probability.shape != truth.shape:
        raise ValueError("Expected equal-size participant blocks")
    p = probability.reshape(people, -1, 3)
    y = truth.reshape(p.shape)
    numerator = 2 * (p * y).sum(1, dtype=np.float64)
    mass = (p + y).sum(1, dtype=np.float64).clip(min=1.0e-8)
    ratio = numerator / mass
    grad = ((ratio[:, None] - 2 * y) / mass[:, None]) * (p * (1 - p)) / people
    return float((1 - ratio).sum() / people), grad.reshape(probability.shape).astype(probability.dtype)


SUBSETS = {
    "typing": (
        "typing_pace",
        "edit_share",
        "pause_share",
        "length",
        "frequency",
        "session_sin",
        "session_cos",
    ),
    "motion": ("walk_rate", "steps", "stride", "speed"),
    "doors": ("outer_door", "inner_door", "door_sin", "door_cos"),
    "charging": ("charging",),
    "all": MEASURES,
}

GROUPS = tuple(k for k in SUBSETS if k != "all")
INDEX = tuple(next(i for i, name in enumerate(GROUPS) if m in SUBSETS[name]) for m in MEASURES)


def mask_deviations(signals, probability):
    """Neutralize deviations by group for a whole history; preserve availability.

    No inverse-probability scaling. A value retained during training is still
    in the original units relative to the participant's usual behavior.
    """
    n = len(MEASURES)
    if not 0 <= probability <= 1 or signals.ndim != 3 or signals.shape[-1] != n * 3:
        raise ValueError("Expected a probability and a sequence of personal deviations")
    selection = torch.rand(len(signals), 1, len(GROUPS), device=signals.device) >= probability
    keep = selection[:, :, INDEX]
    return torch.cat([signals[:, :, : 2 * n] * keep.repeat(1, 1, 2), signals[:, :, 2 * n :]], -1)
