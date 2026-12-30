"""Exact allocation of the shared-to-independent difference over all 24 orders."""

from itertools import combinations, permutations

import numpy as np

from .. import uncertainty as u
from ..common import CLOCK
from .gates import GATES, MASKS, flags

CANDIDATES = (*MASKS, "single", "weekday")
CONTROLS = ("single", "none", "weekday")
SAME_SIZE = tuple(
    (a, b) for a, b in combinations(MASKS, 2) if sum(flags(a)) == sum(flags(b))
)
CENTRAL = ("f", "g")


def canonical(gates):
    return "".join(k for k in GATES if k in gates) or "none"


def decomposition(scores):
    """scores[subset] may contain scalars or equally-shaped arrays of paired draws."""
    if set(scores) != set(MASKS):
        raise ValueError("Need all sixteen combinations")
    orders = list(permutations(GATES))
    increments = {k: [] for k in GATES}
    for order in orders:
        last = scores["none"]
        for position, k in enumerate(order, 1):
            v = scores[canonical(order[:position])]
            increments[k].append(v - last)
            last = v
    allocation = {k: np.mean(v, axis=0) for k, v in increments.items()}
    np.testing.assert_allclose(
        sum(allocation.values()), scores[GATES] - scores["none"], atol=1e-12, rtol=0
    )
    interactions = {}
    for a, b in combinations(GATES, 2):
        rest = [c for c in GATES if c not in (a, b)]
        terms = []
        for e in ("", *rest, "".join(rest)):
            effects = scores[canonical(e + a + b)] - scores[canonical(e + a)]
            effects = effects - scores[canonical(e + b)] + scores[canonical(e)]
            terms.append(effects)
        interactions[a + b] = np.mean(terms, axis=0)
    return allocation, interactions


def extended(values):
    return np.concatenate([values, values.mean(axis=-1, keepdims=True)], axis=-1)


def contrasts(scores):
    parts = {k: scores[k] for k in MASKS}
    alloc, joint = decomposition(parts)
    values = {("model", k): scores[k] for k in CANDIDATES}
    for a, b in SAME_SIZE:
        values["same_size", a + "-" + b] = scores[a] - scores[b]
    for k in CONTROLS:
        values["control", "ifgo-" + k] = scores[GATES] - scores[k]
    for k in alloc:
        values["allocation", k] = alloc[k]
    for k in joint:
        values["interaction", k] = joint[k]
    return values


def tables(counts, *, replicates=None):
    if set(counts) != set(CANDIDATES):
        raise ValueError("Incomplete G1 roster")
    a = np.stack([counts[k] for k in CANDIDATES])
    if not np.array_equal(a[-1], np.broadcast_to(a[-1, :1], a[-1].shape)):
        raise ValueError("Duplicated weekday trials must agree")
    mean, noise = u.bootstrap(a, replicates=replicates)
    per_seed = extended(u.f1_values(a.sum(axis=3)).mean(2))
    np.testing.assert_allclose(
        per_seed.mean(axis=1), extended(mean), rtol=0, atol=1e-12
    )
    point = dict(zip(CANDIDATES, extended(mean), strict=True))
    seeds = dict(zip(CANDIDATES, per_seed, strict=True))
    draws = dict(zip(CANDIDATES, extended(noise).transpose(1, 0, 2), strict=True))
    estimates, by_seed, samples = [contrasts(v) for v in (point, seeds, draws)]
    key = ("control", "ifgo-best")
    index = np.argmax(np.stack([point[k] for k in CONTROLS]), axis=0)
    best = [CONTROLS[i] for i in index]
    estimates[key] = point[GATES] - np.maximum.reduce([point[k] for k in CONTROLS])
    # Seed SD holds the best mean comparator per horizon fixed. Each replicate
    # reselects its strongest control for that horizon and separately for macro.
    by_seed[key] = seeds[GATES] - np.stack(
        [seeds[k][:, i] for i, k in enumerate(best)], axis=1
    )
    samples[key] = draws[GATES] - np.maximum.reduce([draws[k] for k in CONTROLS])
    deviations = np.stack(
        [samples[k][:, -1] - estimates[k][-1] for k in estimates if k[0] == "same_size"]
    )
    half = float(np.quantile(np.max(np.abs(deviations), axis=0), 0.95))
    intervals = []
    for (kind, name), y in estimates.items():
        group = (kind, name)
        v = by_seed[group]
        np.testing.assert_allclose(v.mean(axis=0), y, atol=1e-12, rtol=0)
        for i, scope in enumerate((*CLOCK, "macro")):
            joint = kind == "same_size" and scope == "macro"
            stat = group == ("model", "weekday")
            intervals.append(
                {
                    "kind": kind,
                    "label": name,
                    "scope": scope,
                    "best": best[i] if group == key else "",
                    "estimate": float(y[i]),
                    "seed_sd": None if stat else float(v[:, i].std(ddof=1)),
                    **u.percentile(samples[group][:, i]),
                    "joint_lo": float(y[i] - half) if joint else None,
                    "joint_hi": float(y[i] + half) if joint else None,
                }
            )
    return intervals, half
