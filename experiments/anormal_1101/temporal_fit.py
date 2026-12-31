"""Training-only weighting near a change and stochastic truncation of older observations."""

from __future__ import annotations

import numpy as np

from .transitions import elapsed


def change_weight(training_labels, strength, time_constant=48.0):
    """Emphasize the first hours following a change of the long label.

    Only training labels are used. The input permutation is applied *after*
    constructing weights within subjects. Normalize within each participant and
    class so this intervention cannot change the prevalence weights on average.
    """
    if not np.isfinite(strength) or not np.isfinite(time_constant) or strength < 0 or time_constant <= 0:
        raise ValueError("Invalid change weighting")
    y = np.asarray(training_labels, bool)
    age = elapsed(y)[..., 2]
    multiplier = 1 + strength * np.exp(-np.maximum(age - 1, 0) / time_constant) * (age > 0)
    state = y[..., 2]
    for part in (state, ~state):
        n = part.sum(1, keepdims=True)
        scale = (multiplier * part).sum(1, keepdims=True) / n.clip(min=1)
        multiplier /= np.where(part, scale, 1)
    weights = np.ones(y.shape, dtype=np.float32)
    weights[..., 2] = multiplier
    return weights


def recent_context(batch, rng, probability):
    """Use a batch-wide random suffix on some training updates.

    Retaining a contiguous suffix avoids synthetic state jumps. Use one length
    for all participants and both daily representations. Evaluation always uses
    the full available window. Do not consume random numbers with the option off.
    """
    if not 0 <= probability <= 1:
        raise ValueError("Probability must be in [0,1]")
    n = batch["x"][2].shape[1]
    if probability == 0 or n <= 2 or rng.random() >= probability:
        return n
    keep = int(rng.choice([d for d in (2, 4, 7, 14) if d < n]))
    for key in ("x", "signals"):
        if key not in batch:
            continue
        a, b, c = batch[key]
        if c.shape[1] != n:
            raise ValueError("Time resolution mismatch")
        batch[key] = a, b, c[:, -keep:]
    return keep
