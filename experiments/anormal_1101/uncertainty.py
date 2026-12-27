"""Paired intervals on the registered participant and random-seed units."""

from __future__ import annotations

import numpy as np

from .common import CLOCK, PROTOCOL
from .metrics import ratio
from .network import MODES


def draw_weights(rng, n, count):
    """Turn bootstrap indices into multiplicities, so all comparisons share each draw."""
    indices = rng.integers(n, size=(count, n))
    return (
        np.bincount((indices + np.arange(count)[:, None] * n).ravel(), minlength=count * n)
        .reshape(count, n)
        .astype(float)
        / n
    )


def block_weights(rng, n_days, count, width=7):
    """Sample whole circular weeks, with one truncated block to preserve exact sample size."""
    start = rng.integers(n_days, size=(count, (n_days + width - 1) // width))
    days = (start[:, :, None] + np.arange(width)).reshape(count, -1)[:, :n_days] % n_days
    return (
        np.bincount((days + np.arange(count)[:, None] * n_days).ravel(), minlength=count * n_days)
        .reshape(count, n_days)
        .astype(float)
    )


def f1_values(counts):
    # Counts are ordered TP, FP, FN, TN in the final axis.
    return ratio(2 * counts[..., 0], 2 * counts[..., 0] + counts[..., 1] + counts[..., 2])


def average_draws(scores, p, s):
    """Scores of shape [model, seed, person, horizon] or [draw, model, seed, person, horizon]."""
    if scores.ndim == 4:
        return np.einsum("bq,bp,mqph->bmh", s, p, scores, optimize=True)
    return np.einsum("bq,bp,bmqph->bmh", s, p, scores, optimize=True)


def bootstrap(counts, *, block=False, seed=None, replicates=None):
    """Input M x S x P x days x 3 x 4. No averaging across time before the confusion totals."""
    if counts.ndim != 6 or counts.shape[-2:] != (3, 4) or (counts < 0).any():
        raise ValueError("Expected model, seed, person, day, clock and confusion axes")
    m, s, p, d, h, k = counts.shape
    n = replicates or PROTOCOL["bootstrap"]["replicates"]
    rng = np.random.default_rng(PROTOCOL["bootstrap"]["seed"] if seed is None else seed)
    wp = draw_weights(rng, p, n)
    ws = draw_weights(rng, s, n)
    values = f1_values(counts.sum(axis=3))
    point = values.mean(axis=(1, 2))
    if not block:
        draws = average_draws(values, wp, ws)
    else:
        days = block_weights(rng, d, n)
        flat = np.ascontiguousarray(np.moveaxis(counts, 3, 0).reshape(d, -1), dtype=float)
        draws = np.empty((n, m, h))
        for i in range(0, n, 100):
            batch = days[i : i + 100]
            totals = (batch @ flat).reshape(len(batch), m, s, p, h, k)
            draws[i : i + len(batch)] = average_draws(
                f1_values(totals), wp[i : i + len(batch)], ws[i : i + len(batch)]
            )
    return point, draws


def percentile(samples):
    q = np.quantile(samples, [0.025, 0.975], axis=0)
    return {"lo": float(q[0]), "hi": float(q[1])}


def comparisons(counts, *, block=False, seed=None, replicates=None):
    """Re-select the best control every time. The statistical method has no seed variance."""
    if counts.shape[0] != len(MODES):
        raise ValueError("All controls are required")
    deterministic = counts[MODES.index("weekday")]
    if not np.all(deterministic == deterministic[:1]):
        raise ValueError("The weekday estimate must be a single deterministic fit")
    point, draws = bootstrap(counts, block=block, seed=seed, replicates=replicates)
    per_seed = f1_values(counts.sum(axis=3)).mean(2)
    proposal = MODES.index(PROTOCOL["proposal"])
    others = [MODES.index(k) for k in PROTOCOL["controls"]]
    output = []
    for scope in ["macro", *CLOCK]:

        def select(x):
            return x.mean(-1) if scope == "macro" else x[..., CLOCK.index(scope)]

        base, noise, rows = select(point), select(draws), select(per_seed)
        for j, method in enumerate(MODES):
            count = len(rows[j]) if method != "weekday" else 1
            sd = float(rows[j].std(ddof=1)) if count > 1 else None
            output.append(
                dict(
                    scope=scope,
                    contrast=method,
                    estimate=float(base[j]),
                    seeds=count,
                    seed_sd=sd,
                    **percentile(noise[:, j]),
                )
            )
            if j in others:
                output.append(
                    dict(
                        scope=scope,
                        contrast="independent-" + method,
                        estimate=float(base[proposal] - base[j]),
                        seeds=len(rows[j]),
                        seed_sd=float((rows[proposal] - rows[j]).std(ddof=1)),
                        **percentile(noise[:, proposal] - noise[:, j]),
                    )
                )
        gap = base[proposal] - np.max(base[others])
        boot = noise[:, proposal] - np.max(noise[:, others], axis=1)
        # A different winner can occur on each draw. Do not treat a fixed-control CI as this CI.
        output.append(
            dict(
                scope=scope,
                contrast="independent-best",
                estimate=float(gap),
                seeds=len(rows[proposal]),
                seed_sd=None,
                **percentile(boot),
            )
        )
    return output


def paired_effect(reference, ablated, *, seed=None, replicates=None):
    point, draws = bootstrap(np.stack([reference, ablated]), seed=seed, replicates=replicates)
    diff = point[0] - point[1]
    boot = draws[:, 0] - draws[:, 1]
    return dict(
        full=float(point[0].mean()),
        reduced=float(point[1].mean()),
        difference=float(diff.mean()),
        **percentile(boot.mean(-1)),
        **dict(zip(CLOCK, map(float, diff))),
        **{f"{c}_{tail}": v for k, c in enumerate(CLOCK) for tail, v in percentile(boot[:, k]).items()},
    )


def interaction(
    proposal_augmented, proposal_base, other_augmented, other_base, *, seed=None, replicates=None
):
    """2 by 2 paired change in the architecture gap across two ways to encode the data.

    All four fits share the person, seed and evaluation-time positions in each draw.
    Indices 0,1,2,3 respectively denote proposal+, proposal, control+, control.
    """
    cells = np.stack([proposal_augmented, proposal_base, other_augmented, other_base])
    point, draws = bootstrap(cells, seed=seed, replicates=replicates)
    result = []
    for i, label in enumerate(("macro", *CLOCK)):
        means = point.mean(-1) if i == 0 else point[:, i - 1]
        sampled = draws.mean(-1) if i == 0 else draws[:, :, i - 1]
        delta = sampled[:, 0] - sampled[:, 1] - sampled[:, 2] + sampled[:, 3]
        result.append(
            dict(
                scope=label,
                proposal_gain=float(means[0] - means[1]),
                control_gain=float(means[2] - means[3]),
                gap_base=float(means[1] - means[3]),
                gap_augmented=float(means[0] - means[2]),
                difference=float(means[0] - means[1] - means[2] + means[3]),
                **percentile(delta),
            )
        )
    return result


def simultaneous(differences, *, seed=None, replicates=None):
    """A common, unstudentized 95% bootstrap half-width for a family of Macro-F1 contrasts.

    Input is an array of paired effects [contrast, seed, person], with the same
    seed order and the same people in all contrasts. The shared maximum is taken
    after centering each resampled contrast at its own observed value.
    """
    values = np.asarray(differences, np.float64)
    if values.ndim != 3 or min(values.shape) < 1 or not np.all(np.isfinite(values)):
        raise ValueError("Need finite, nonempty contrast x seed x person effects")
    rules = PROTOCOL["bootstrap"]
    rng = np.random.default_rng(rules["seed"] if seed is None else seed)
    n = replicates or rules["replicates"]
    people = draw_weights(rng, values.shape[2], n)
    seeds = draw_weights(rng, values.shape[1], n)
    center = values.mean((1, 2), keepdims=True)
    noise = np.einsum("bq,bp,cqp->bc", seeds, people, values - center, optimize=True)
    maxima = np.abs(noise).max(1)
    return float(np.quantile(maxima, 0.95))
