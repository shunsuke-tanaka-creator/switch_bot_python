"""Paired inference for the registered follow-up, retaining whole people and seeds."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from ..common import FINALS, PEOPLE, PROTOCOL
from ..uncertainty import draw_weights
from . import PLAN

METHODS = tuple(PLAN["methods"])
CONTROLS = tuple(PROTOCOL["controls"])
PROPOSAL = PROTOCOL["proposal"]
MEASURES = (
    "macro",
    "short",
    "medium",
    "long",
    "any_fpr",
    "long_fpr",
    "found",
    "within24",
    "capped_h",
    "new_within24",
    "already_on",
)
MINIMIZE = {"any_fpr", "long_fpr", "capped_h", "already_on"}
ARM_PAIRS = (("timely", "dense"), ("varied", "dense"), ("timely", "varied"))
READOUT_PAIRS = (
    ("multi", "raw"),
    ("multi", "history"),
    ("duration", "point"),
    ("history", "point"),
)
COLUMNS = ("arm", "part", "regime", "rule")


def conditions():
    return product(PLAN["training"], FINALS, PLAN["regimes"], PLAN["readouts"])


def cells():
    return product(conditions(), METHODS)


def weights(n_people, n_seeds, count):
    """The participant/seeds draw order is identical to the primary bootstrap."""
    rng = np.random.default_rng(PLAN["bootstrap_seed"])
    people = draw_weights(rng, n_people, count)
    seeds = draw_weights(rng, n_seeds, count)
    return (seeds[:, :, None] * people[:, None, :]).reshape(count, -1)


@dataclass
class Distribution:
    mean: np.ndarray
    draws: np.ndarray

    def __sub__(self, other):
        return Distribution(self.mean - other.mean, self.draws - other.draws)

    def rows(self, fields, sd=None):
        low, high = np.quantile(self.draws, [0.025, 0.975], axis=0)
        for j, name in enumerate(MEASURES):
            yield dict(
                fields,
                metric=name,
                estimate=float(self.mean[j]),
                lo=float(low[j]),
                hi=float(high[j]),
                seed_sd=None if sd is None else float(sd[j]),
            )


def summarize(data, w):
    """Rows are seeds, columns are people. Broadcast one deterministic fit only."""
    if data.ndim != 3 or data.shape[-1] != len(MEASURES) or not np.isfinite(data).all():
        raise ValueError("Expected finite seed × participant × metric inputs")
    if data.shape[0] == 1:
        ns, rem = divmod(w.shape[1], data.shape[1])
        if rem:
            raise ValueError("Incompatible bootstrap axes")
        sd = None
        sample = np.broadcast_to(data, (ns, *data.shape[1:]))
    else:
        sd = data.mean(1).std(0, ddof=1)
        sample = data
    draws = w @ sample.reshape(-1, data.shape[-1])
    return Distribution(data.mean((0, 1)), draws), sd


def best(controls):
    """Best in a metric may differ from best in Macro-F1. Re-select inside each draw."""
    minimize = np.array([name in MINIMIZE for name in MEASURES])

    def extreme(values):
        return np.where(minimize, np.min(values, axis=0), np.max(values, axis=0))

    return Distribution(
        extreme([x.mean for x in controls]), extreme([x.draws for x in controls])
    )


def named(key):
    return dict(zip(COLUMNS, key, strict=True))


def differences():
    for (arm, part, regime, rule), method in cells():
        for a, b in ARM_PAIRS:
            if arm == a:
                yield method, "arm", (a, part, regime, rule), (b, part, regime, rule)
        for a, b in READOUT_PAIRS:
            if rule == a:
                yield method, "rule", (arm, part, regime, a), (arm, part, regime, b)


def compare(samples):
    if set(samples) != set(cells()):
        raise ValueError("Incomplete condition or method roster")
    n = PROTOCOL["bootstrap"]["replicates"]
    w = weights(len(PEOPLE), len(PLAN["seeds"]), n)
    observed = {}
    intervals = []
    for key, method in cells():
        cell = samples[key, method]
        order = (0,) if method == "weekday" else tuple(PLAN["seeds"])
        if set(cell) != set(order):
            raise ValueError("All registered fits and only those fits are required")
        data = np.stack([cell[s] for s in order])
        if data.shape[1] != len(PEOPLE):
            raise ValueError("No participant can be dropped")
        distribution, sd = summarize(data, w)
        observed[key, method] = distribution
        fields = dict(named(key), method=method)
        intervals.extend(distribution.rows(fields, sd))
    for key in conditions():
        base = best([observed[key, m] for m in CONTROLS])
        fields = dict(named(key), method="independent-best")
        intervals.extend((observed[key, PROPOSAL] - base).rows(fields))
    effects = []
    for method, axis, a, b in differences():
        fields = dict(named(a), method=method, axis=axis, reference=named(b)[axis])
        effects.extend((observed[a, method] - observed[b, method]).rows(fields))
    return intervals, effects


def primary(intervals):
    """The anchor belongs to this follow-up only. Never replace the original result."""
    anchor = PLAN["anchor"]
    key = anchor["training"], anchor["part"], anchor["regime"], anchor["readout"]
    rows = [
        r
        for r in intervals
        if r["metric"] == "macro" and tuple(r[c] for c in COLUMNS) == key
    ]
    scores = {r["method"]: r for r in rows}
    if len(rows) != len(METHODS) + 1 or set(scores) != {*METHODS, "independent-best"}:
        raise ValueError("Incomplete primary follow-up contrast")
    rival = max(CONTROLS, key=lambda m: scores[m]["estimate"])
    gap = scores["independent-best"]
    if not np.isclose(
        gap["estimate"], scores[PROPOSAL]["estimate"] - scores[rival]["estimate"]
    ):
        raise ValueError("Wrong best comparator")
    return {
        "anchor": anchor,
        "best_control": rival,
        "macro": scores,
        "point_gap_pp": 100 * gap["estimate"],
        "interval_pp": [100 * gap["lo"], 100 * gap["hi"]],
        "five_point_gain": bool(gap["estimate"] >= 0.05),
        "replaces_main_study": False,
    }
