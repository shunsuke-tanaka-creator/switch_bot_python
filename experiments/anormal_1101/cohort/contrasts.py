"""Whole-person, paired-seed inference. The primary gap uses development winners only."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..cadence import contrasts as units
from ..common import FINALS, PEOPLE, PROTOCOL
from ..network import MODES
from ..uncertainty import draw_weights
from . import PLAN, development, forecast
from . import training as tr

CONTROLS = tuple(PROTOCOL["controls"])
NEURAL = tuple(m for m in MODES if m != "weekday")


def weights():
    rng = np.random.default_rng(PLAN["bootstrap_seed"])
    people = draw_weights(rng, len(PEOPLE), PLAN["bootstrap"])
    seeds = draw_weights(rng, len(PLAN["seeds"]), PLAN["bootstrap"])
    return (seeds[:, :, None] * people[:, None, :]).reshape(PLAN["bootstrap"], -1)


def schemes(winners, condition):
    yield "chosen", {m: (m, *winners[m]) for m in MODES}
    if condition == "observed":
        for view in PLAN["inputs"]:
            for target in PLAN["neural"]:
                arms = {
                    m: (m, view, target if m in NEURAL else "default") for m in MODES
                }
                yield view + "-" + target, arms


def gaps(distributions):
    proposed = distributions["independent"]
    rivals = [distributions[m] for m in CONTROLS]
    for m in CONTROLS:
        yield "independent-" + m, proposed - distributions[m]
    yield "independent-best", proposed - units.best(rivals)


def comparisons(table, winners):
    """Do not select epochs or rank configurations on a final year."""
    intervals, comparisons = [], []
    w = weights()
    values = {}
    for part, condition in forecast.branches():
        expected = forecast.cases({"winners": winners}, part, condition)
        raw = table[part, condition]
        if set(raw) != {k for k, _ in expected}:
            raise ValueError("Missing or unexpected N1 results")
        cells = {key[:3]: selected for key, selected in expected}
        for cell, selected in cells.items():
            m, v, o = cell
            samples = np.stack([raw[(*cell, s)] for s in development.seeds(m)])
            if samples.shape != (
                len(development.seeds(m)),
                len(PEOPLE),
                len(units.MEASURES),
            ):
                raise ValueError("Participant or seed is missing")
            estimate, sd = units.summarize(samples, w)
            values[part, condition, *cell] = estimate
            fields = {
                "part": part,
                "condition": condition,
                "method": m,
                "view": v,
                "objective": o,
                "selected": int(selected),
                "seeds": len(samples),
            }
            intervals.extend(estimate.rows(fields, sd))
        for name, arms in schemes(winners, condition):
            group = {m: values[part, condition, *cell] for m, cell in arms.items()}
            for contrast, gap in gaps(group):
                labels = {
                    "part": part,
                    "condition": condition,
                    "comparison": name,
                    "contrast": contrast,
                }
                comparisons.extend(gap.rows(labels))
    return intervals, comparisons, effects(values, winners)


def changes(values, winners):
    for part in FINALS:

        def score(m, v, o, cond="observed", p=part):
            return values[p, cond, m, v, o]

        for view in PLAN["inputs"]:
            for a, b in (
                ("local", "original"),
                ("change", "local"),
                ("change", "original"),
            ):
                changes = {m: score(m, view, a) - score(m, view, b) for m in NEURAL}
                for m in NEURAL:
                    yield part, "objective", view, a + "-" + b, m, changes[m]
                yield (
                    part,
                    "objective",
                    view,
                    a + "-" + b,
                    "independent-shared",
                    changes["independent"] - changes["shared"],
                )
        for m in MODES:
            for objective in tr.options(m):
                yield (
                    part,
                    "input",
                    objective,
                    "clock-pooled",
                    m,
                    score(m, "clock", objective) - score(m, "pooled", objective),
                )
        for objective in PLAN["neural"]:
            a, b = (
                score(m, "clock", objective) - score(m, "pooled", objective)
                for m in ("independent", "shared")
            )
            yield part, "input", objective, "clock-pooled", "independent-shared", a - b
        for condition in PLAN["conditions"][part]:
            if condition == "observed":
                continue
            for m in MODES:
                v, o = winners[m]
                yield (
                    part,
                    "missing",
                    "chosen",
                    condition + "-observed",
                    m,
                    score(m, v, o, condition) - score(m, v, o),
                )


def effects(values, winners):
    """Also show max-deviation 95% bands for all secondary Macro-F1 effects together."""
    estimates = list(changes(values, winners))
    idx = units.MEASURES.index("macro")
    noise = np.column_stack(
        [obj.draws[:, idx] - obj.mean[idx] for *_, obj in estimates]
    )
    width = float(np.quantile(np.max(np.abs(noise), 1), 0.95))
    rows = []
    for part, factor, held, contrast, method, item in estimates:
        fields = {
            "part": part,
            "factor": factor,
            "fixed": held,
            "contrast": contrast,
            "method": method,
        }
        for r in item.rows(fields):
            r["joint_lo"] = r["estimate"] - width if r["metric"] == "macro" else None
            r["joint_hi"] = r["estimate"] + width if r["metric"] == "macro" else None
            r["joint_n"] = len(estimates) if r["metric"] == "macro" else None
            rows.append(r)
    return rows


def verdict(intervals, comparisons, winners):
    methods = defaultdict(dict)
    for row in intervals:
        if row["metric"] == "macro" and row["selected"]:
            methods[row["part"], row["condition"]][row["method"]] = row
    summary = []
    for part, condition in forecast.branches():
        rows = methods[part, condition]
        if set(rows) != set(MODES):
            raise ValueError("Missing selected method")
        control = max(CONTROLS, key=lambda key: rows[key]["estimate"])
        (gap,) = [
            r
            for r in comparisons
            if r["part"] == part
            and r["condition"] == condition
            and r["metric"] == "macro"
            and r["comparison"] == "chosen"
            and r["contrast"] == "independent-best"
        ]
        difference = rows["independent"]["estimate"] - rows[control]["estimate"]
        if not np.isclose(gap["estimate"], difference, atol=1e-12, rtol=0):
            raise ArithmeticError("Incorrect primary comparison")
        summary.append(
            {
                "primary": part == PLAN["primary"] and condition == "observed",
                "part": part,
                "condition": condition,
                "best": control,
                "macro": rows,
                "difference": gap["estimate"],
                "lo": gap["lo"],
                "hi": gap["hi"],
                "five_points": gap["estimate"] >= PLAN["goal_gap"],
                "interval_above_zero": gap["lo"] > 0,
            }
        )
    if sum(r["primary"] for r in summary) != 1:
        raise ValueError("Exactly one primary endpoint")
    return {"winners": winners, "comparisons": summary, "replaces_parent_study": False}
