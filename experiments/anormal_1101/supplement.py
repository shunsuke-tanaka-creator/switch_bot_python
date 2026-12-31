"""Paired participant/seed uncertainty for descriptive subgroups and secondary outcomes."""

from __future__ import annotations

import numpy as np

from .common import PROTOCOL
from .metrics import confusions, ratio, statistics
from .network import MODES
from .uncertainty import average_draws, draw_weights, f1_values, percentile


def assemble(reports, seeds):
    """The weekday control is a single fit; duplicate only its positions in a paired draw."""
    return np.stack([[reports[m, 0 if m == "weekday" else s] for s in seeds] for m in MODES])


def resampling(n_people, n_seeds, n):
    rng = np.random.default_rng(PROTOCOL["bootstrap"]["seed"])
    return draw_weights(rng, n_people, n), draw_weights(rng, n_seeds, n)


def describe(centers, draws, lower_better=False):
    """centers is [method, seed]. draws is [replicate, method]."""
    center = centers.mean(1)
    controls = [MODES.index(m) for m in PROTOCOL["controls"]]
    proposal = MODES.index("independent")
    for i, label in enumerate(MODES):
        n = 1 if label == "weekday" else centers.shape[1]
        yield dict(
            contrast=label,
            estimate=float(center[i]),
            seeds=n,
            seed_sd=float(centers[i].std(ddof=1)) if n > 1 else None,
            **percentile(draws[:, i]),
        )
    best = np.min if lower_better else np.max
    gap = center[proposal] - best(center[controls])
    differences = draws[:, proposal] - best(draws[:, controls], axis=1)
    yield dict(
        contrast="independent-best",
        estimate=float(gap),
        seeds=centers.shape[1],
        seed_sd=None,
        **percentile(differences),
    )


def group_intervals(observations, seeds, n):
    """Keep all observations of each represented participant together; no hour resampling."""
    for (group, level), first in next(iter(observations.values())).items():
        if group.startswith("family_"):
            # The case definition here concerns only one label, not all three.
            continue
        grid = assemble({k: v[group, level] for k, v in observations.items()}, seeds)
        positives = grid[..., 0] + grid[..., 2]
        if not (grid.sum(-1) == first.sum(-1)).all() or not (positives == positives[0, 0]).all():
            raise ValueError("Group membership changed across fits")
        people = grid.shape[2]
        wp, ws = resampling(people, len(seeds), n)
        frequency = f1_values(grid[..., :3, :])
        macro = frequency.mean(-1, keepdims=True)
        samples = average_draws(macro, wp, ws)[:, :, 0]
        yplus = first[:, :3, 0] + first[:, :3, 2]
        for row in describe(macro.mean(2)[:, :, 0], samples):
            yield dict(
                group=group,
                level=level,
                people=people,
                hours=int(first[:, 0, :].sum()),
                people_all_scales_positive=int((yplus > 0).all(1).sum()),
                **row,
            )


def side_components(truth, predictions, flags):
    """Unreduced answer counts and errors, plus per-person detection scores."""
    y = truth["y"].astype(bool)
    any_alarm = statistics(confusions(y.any(-1), flags.any(-1)))
    personal = np.stack((any_alarm["fpr"], any_alarm["f1"]), 1)
    ids = truth["ids"]
    valid_ids = (ids != -1).sum(1)
    same = ((predictions["ids"] == ids) & (ids >= 0)).sum(1)
    ema = truth["ema"]
    valid = ema > 0
    absolute = np.abs(predictions["ema"] - ema)
    observed = valid.sum(1).reshape(len(y), 10)
    total = (absolute * valid).sum(1, dtype=np.float64).reshape(len(y), 10)
    return personal, np.concatenate([same, total], axis=1), np.concatenate([valid_ids, observed], axis=1)


def answer_scores(num, den):
    """Pool responses across the sampled people before averaging scales and seeds."""
    values = ratio(num, den)
    shape = (*values.shape[:-1], 2, 5)
    valid = np.broadcast_to(den, values.shape)[..., 2:].reshape(shape) > 0
    components = ratio(values[..., 2:].reshape(shape).sum(-1), valid.sum(-1))
    return np.concatenate((values[..., :2], components, components.mean(-1, keepdims=True)), axis=-1)


def side_intervals(reports, seeds, n):
    personal, num, available = (assemble({k: v[i] for k, v in reports.items()}, seeds) for i in range(3))
    if not (available == available[0, 0]).all():
        raise ValueError("Denominators changed across methods")
    dim = personal.shape[2]
    wp, ws = resampling(dim, len(seeds), n)
    center = np.concatenate((personal.mean(2), answer_scores(num.sum(2), available.sum(2))), axis=-1)
    response = np.empty((n, len(MODES), 5))
    for start in range(0, n, 200):
        batch = wp[start : start + 200]
        errors = np.einsum("ip,mspk->imsk", batch, num, optimize=True)
        counts = (batch @ available[0, 0])[:, None, None, :]
        measurements = answer_scores(errors, counts)
        response[start : start + len(batch)] = np.einsum(
            "is,imsk->imk", ws[start : start + 200], measurements
        )
    draws = np.concatenate((average_draws(personal, wp, ws), response), axis=-1)
    columns = ("any_fpr", "f1_any", "place", "behavior", "mae_now", "mae_daily", "mae")
    for k, label in enumerate(columns):
        minimize = label == "any_fpr" or label.startswith("mae")
        for row in describe(center[..., k], draws[..., k], minimize):
            yield dict(metric=label, lower_better=minimize, **row)
