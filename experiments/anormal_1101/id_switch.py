"""Secondary, closed-set continuity/switch scores on simulation truth, by ID axis."""

from __future__ import annotations

import numpy as np

from .metrics import confusions, statistics


def switch_delays(actual, predicted):
    """For each real switch to a known ID, wait only through its uninterrupted run."""
    if actual.shape != predicted.shape or actual.ndim != 2:
        raise ValueError("Expected aligned participant by clock ID arrays")
    n = actual.shape[1]
    valid = actual >= 0
    new = np.zeros_like(valid)
    new[:, 1:] = valid[:, 1:] & valid[:, :-1] & (actual[:, 1:] != actual[:, :-1])
    correct = valid & (actual == predicted)
    last = np.ones_like(valid)
    last[:, :-1] = actual[:, :-1] != actual[:, 1:]
    i = np.arange(n)[None, :]

    def next_index(test):
        return np.minimum.accumulate(np.where(test, i, n)[:, ::-1], axis=1)[:, ::-1]

    ends = next_index(last)
    hits = next_index(correct)
    success = (hits <= ends)[new]
    capped = (np.minimum(ends, hits) - i + 1)[new]
    early = (predicted[:, :-1] == actual[:, 1:])[new[:, 1:]]
    return success, capped, early


def scores(latent, decisions):
    """Unknown and out-of-scope IDs delimit runs. Do not bridge across them."""
    if latent.shape != decisions.shape or latent.ndim != 3 or latent.shape[-1] != 2:
        raise ValueError("Expected two aligned ID spaces")
    results = []
    for j, name in enumerate(("place", "behavior")):
        true, guess = latent[:, :, j], decisions[:, :, j]
        known = (true[:, :-1] >= 0) & (true[:, 1:] >= 0)
        eligible = known.any(1)
        changed = true[:, :-1] != true[:, 1:]
        flagged = guess[:, :-1] != guess[:, 1:]
        hit, delay, early = switch_delays(true, guess)
        row = dict(
            axis=name,
            pairs=int(known.sum()),
            people=int(eligible.sum()),
            switches=len(hit),
            first_right=int(sum(hit)),
            already_predicted=int(sum(early)),
            success=float(hit.mean()) if len(hit) else None,
            delay_h=float(delay[hit].mean()) if hit.any() else None,
            capped_h=float(delay.mean()) if len(hit) else None,
        )
        for label, y, p in (("change", changed, flagged), ("same", ~changed, ~flagged)):
            f = statistics(confusions(y, p, known))["f1"][eligible]
            row[label + "_f1"] = float(f.mean()) if len(f) else None
        results.append(row)
    return results
