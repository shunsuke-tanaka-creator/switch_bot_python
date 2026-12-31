"""One sealed model on one full year, with event timing, ID maps and adaptation."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .. import condition_bands, metrics, outcomes
from ..cadence import analysis
from ..cadence import contrasts as units
from ..common import CLOCK, HOURS, PEOPLE, PROFILES
from ..network import MODES
from . import PLAN

STRATA = (
    "season",
    "hour",
    "weekday",
    "calendar",
    "habit",
    "visibility",
    "pattern",
    "month",
    "stress",
)


def inputs(labels, audit, part):
    y = labels["y"].astype(bool)
    if (
        y.shape != (len(PEOPLE), HOURS[part], 3)
        or labels["ids"].shape != (*y.shape[:2], 2)
        or labels["ema"].shape != (*y.shape[:2], 2, 5)
    ):
        raise ValueError("Expected a complete N1 final year")
    long = []
    for i, ledger in enumerate(audit.episodes):
        account = np.zeros_like(y[i])
        for event in ledger:
            a, b, c = event["start"], event["stop"], event["scale"]
            if not 0 <= a < b <= HOURS[part] or not 0 <= c < 3:
                raise ValueError("Invalid event time or horizon")
            account[a:b, c] = True
        if not np.array_equal(account, y[i]):
            raise ValueError("Missing or misplaced intervention")
        long.append(analysis.long_episodes(ledger, y[i, :, 2]))
    return dict(labels, y=y, episodes=long)


def burden(y, hit):
    """A continuing alert is one run, including when a genuine deviation ends."""
    active = hit.any(-1)
    normal = ~y.any(-1)
    opened = active & ~np.pad(active[:, :-1], ((0, 0), (1, 0)))
    count = int((normal & opened).sum())
    n = int(normal.sum())
    return {
        "normal_hours": n,
        "false_onsets": count,
        "false_per_720": outcomes.fraction(720 * count, n),
        "false_hours": int((normal & active).sum()),
    }


def seed_metadata(fit, record):
    return {
        "epoch": fit["epoch"],
        "parameters": fit["parameters"],
        "train_only": fit["local_parameters"],
        "recurrent": fit.get("recurrent"),
        "encoder_mac": fit.get("encoder_mac"),
        "table_cells": fit.get("table_cells"),
        "train_s": fit["train_s"],
        "cpu_train_s": fit["cpu_s"],
        "calibration_s": fit["calibration_s"],
        "calibration": fit["calibration"],
        "converged": fit.get("converged"),
        **{
            f"cut_{name}": value
            for name, value in zip(CLOCK, record["cut"], strict=True)
        },
        **record["timing"],
    }


def initial(part, condition, key, screen):
    return {
        "part": part,
        "condition": condition,
        "method": key[0],
        "view": key[1],
        "objective": key[2],
        "seed": key[3],
        "selected": int(screen),
    }


def measure(truth, audit, hit, values, screen):
    y = truth["y"]
    matrix, counts, long_events = analysis.measure(truth, hit)
    auxiliary = analysis.auxiliary(truth, values)
    ap = outcomes.ranking_metrics(y, values["prob"])
    changes = outcomes.adaptation(y, hit, audit.change)
    delays = outcomes.delay_summary(outcomes.event_outcomes(audit.episodes, hit))
    if len(counts) != len(PEOPLE) or any(d["events"] == 0 for d in delays.values()):
        raise ValueError("Incomplete outcomes")
    summary = {
        **dict(zip(units.MEASURES, matrix.mean(0).tolist(), strict=True)),
        **auxiliary,
        **ap,
        **burden(y, hit),
        **outcomes.adaptation_summary(changes),
    }
    if not np.isclose(summary["capped_h"], delays["long"]["capped_mean_h"]):
        raise ValueError("Long delay does not agree with event records")
    people = [
        {
            "person": p,
            "pattern": PROFILES[p].pattern,
            **t,
            **dict(zip(units.MEASURES, v.tolist(), strict=True)),
        }
        for p, t, v in zip(PEOPLE, counts, matrix, strict=True)
    ]
    reports = {
        "people": people,
        "long_events": long_events,
        "adaptation": changes,
        "delays": [{"horizon": k, **v} for k, v in delays.items()],
    }
    if screen:
        reports["identities"] = outcomes.identity_outcomes(
            truth["ids"], audit.latent, values
        )
        reports["states"], weather = outcomes.answer_outcomes(
            truth["ema"], values, audit.weather
        )
        reports["weather"] = [weather]
        for name in ("place", "behavior"):
            item = next(
                r
                for r in reports["identities"]
                if r["truth"] == "confirmed" and r["axis"] == name
            )
            if not np.isclose(summary[name], item["forced"]):
                raise ValueError("Different confirmed ID denominator")
    return summary, matrix, reports


def strata(results, cache, key, y, hit, masks):
    """Retain zero-support indicators and denominators. A missing group isn't a zero score."""
    counts = {}
    results["stratified"] = outcomes.stratified(y, hit, masks, per_person=counts)
    for (name, level), table in counts.items():
        if name in STRATA:
            cache[name, level][key[0], key[3]] = table[:, :3]


def simultaneous(cache):
    """One family of simultaneous intervals per condition and family of denominators.

    Patterns each contain three different people. Other masks are resampled together
    with the same participants. A group without all twelve people is descriptive only.
    """
    groups = defaultdict(list)
    for (name, level), records in cache.items():
        arrays = np.stack(
            [
                np.stack(
                    [records[m, 0 if m == "weekday" else s] for s in PLAN["seeds"]]
                )
                for m in MODES
            ]
        )
        expected = 3 if name == "pattern" else len(PEOPLE)
        if arrays.shape[2] != expected:
            continue
        ns = arrays.sum(-1)
        if np.any(ns != ns[0, 0, :, 0][None, None, :, None]):
            raise ValueError("Different stratum support by model or scale")
        hours = int(ns[0, 0, :, 0].sum())
        family = "patterns" if name == "pattern" else "common"
        for scope, values, n_positive in condition_bands.measures(arrays):
            groups[family].append(
                condition_bands.Row(name, level, scope, n_positive, hours, values)
            )
    for family, rows in groups.items():
        for r in condition_bands.joint(
            rows, separate_people=family == "patterns", n=PLAN["bootstrap"]
        ):
            yield {"family": family, **r}


def check_mean(scores, truth, pred, cut):
    # Independent calculation using the first experiment's scoring code.
    other = metrics.summarize(truth, pred, cut)
    for name in ("macro", "any_fpr", "place", "behavior", "mae"):
        if not np.isclose(scores[name], other[name], rtol=0, atol=1e-12):
            raise ArithmeticError(f"Different {name} denominator")
    np.testing.assert_allclose(
        [scores[k] for k in CLOCK], other["horizon"], rtol=0, atol=1e-12
    )
