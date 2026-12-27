"""Auxiliary state-probe results on the exact same models, people and thresholds."""

from __future__ import annotations

import numpy as np

from .carry import PROBES
from .id_switch import scores as switches
from .metrics import summarize
from .outcomes import daily_counts, delay_summary, event_outcomes
from .uncertainty import paired_effect


def state_scores(key, data, cut, truth, audit, store, scalar_metrics):
    counts = {}
    for arm in ("reset", *PROBES):
        prefix = "" if arm == "reset" else "carry_" + arm + "_"
        predictions = {name: data[prefix + name] for name in ("ids", "ema", "prob")}
        flags = predictions["prob"] >= cut
        counts[arm] = daily_counts(truth["y"], flags)
        summary = summarize(truth, predictions, cut)
        if not np.array_equal(counts[arm].sum(1), summary["counts"]):
            raise ArithmeticError("Disagreement in state-probe totals")
        item = dict(key, state=arm)
        store["state_runs"].append(dict(item, **scalar_metrics(summary)))
        for row in switches(audit.latent, predictions["ids"]):
            store["state_switches"].append(dict(item, **row))
        for horizon, row in delay_summary(event_outcomes(audit.episodes, flags)).items():
            store["state_latency"].append(dict(item, horizon=horizon, **row))
    return counts


def effects(records):
    """For each cell the intervention differs from the matched reset rule at inference only."""
    for (method, variant), rows in records.items():
        seeds = sorted(rows)
        reference = np.stack([rows[s]["reset"] for s in seeds])
        for state in PROBES:
            held = np.stack([rows[s][state] for s in seeds])
            yield dict(
                method=method,
                variant=variant,
                state=state,
                seeds=len(seeds),
                **paired_effect(held, reference),
            )
