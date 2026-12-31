"""Joint bootstrap intervals for pre-specified secondary condition tables, after scoring."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .common import CLOCK, PEOPLE, PROTOCOL, VERSION, load_npz, read_json
from .inference import CASES
from .metrics import confusions
from .network import MODES
from .outcomes import groups, side_information
from .prepare import features_dir
from .recheck import hourly_counts
from .scoring import save_rows
from .uncertainty import draw_weights, f1_values

CONTROLS = tuple(PROTOCOL["controls"])
SEEDS = PROTOCOL["locked_seeds"]
LEVELS = {"season": 4, "hour": 5, "weekday": 7, "calendar": 3, "habit": 4, "visibility": 11}


@dataclass(frozen=True)
class Row:
    group: str
    level: str
    scope: str
    positive_people: int
    hours: int
    values: np.ndarray  # method, seed, person

    @property
    def key(self):
        return self.group, self.level, self.scope


def joint(rows, *, separate_people=False, n=None):
    """Maximal centered deviation across every row and every paired control."""
    if not rows or len({r.key for r in rows}) != len(rows):
        raise ValueError("Need a non-empty set of distinct rows")
    scores = np.stack([r.values for r in rows])
    nr, methods, seeds, people = scores.shape
    if methods != len(MODES) or not np.isfinite(scores).all():
        raise ValueError("All four method scores are required")
    stat = scores[:, MODES.index("weekday")]
    if np.any(stat != stat[:, :1]):
        raise ValueError("The statistical fit is deterministic")
    n = n or PROTOCOL["bootstrap"]["replicates"]
    rng = np.random.default_rng(PROTOCOL["bootstrap"]["seed"])
    # The four disjoint pattern subgroups are the only strata resampled separately.
    wp = [draw_weights(rng, people, n) for _ in range(nr if separate_people else 1)]
    ws = draw_weights(rng, seeds, n)
    deltas = scores[:, [MODES.index("independent")]] - scores[:, [MODES.index(m) for m in CONTROLS]]
    center = deltas.mean(axis=(2, 3))
    max_abs = np.zeros(n)
    for i, data in enumerate(deltas):
        noise = np.einsum(
            "bq,bp,cqp->bc",
            ws,
            wp[i if separate_people else 0],
            data - center[i, :, None, None],
            optimize=True,
        )
        max_abs = np.maximum(max_abs, np.abs(noise).max(axis=1))
    width = float(np.quantile(max_abs, 0.95))
    for i, r in enumerate(rows):
        best = int(center[i].argmin())
        for j, label in enumerate((*CONTROLS, "best")):
            col = best if label == "best" else j
            delta = center[i, col]
            ref = CONTROLS[col]
            yield {
                "group": r.group,
                "level": r.level,
                "scope": r.scope,
                "people": people,
                "hours": r.hours,
                "positive_people": r.positive_people,
                "contrast": "independent-" + label,
                "control": ref,
                "independent": r.values[MODES.index("independent")].mean(),
                "reference": r.values[MODES.index(ref)].mean(),
                "difference": delta,
                "joint_lo": delta - width,
                "joint_hi": delta + width,
                "comparisons": int(center.size),
            }


def measures(counts):
    """Return primary Macro-F1 and scale scores with their person support."""
    values = f1_values(counts)
    positives = counts[0, 0, ..., 0] + counts[0, 0, ..., 2] > 0
    yield "macro", values.mean(-1), int(positives.all(1).sum())
    for j, clock in enumerate(CLOCK):
        yield clock, values[..., j], int(positives[:, j].sum())


def scenario_rows(folder):
    baseline = {}
    for part, condition in CASES:
        path = folder / f"hourly-{part}-{condition}.npz"
        grid = hourly_counts(path, PROTOCOL)
        hours = int(grid[0, 0, :, 0].sum())
        for scope, values, positive in measures(grid):
            yield Row(part, condition, scope, positive, hours, values)
            if (part, condition) == CASES[0]:
                baseline[scope] = values
            elif part == "test":
                yield Row("change", condition, scope, positive, hours, values - baseline[scope])


def masked_rows(root, folder):
    catalog = read_json(features_dir(root) / "catalog.json")
    metadata = side_information(root, "test", catalog)
    panel = load_npz(folder / "hourly-test-observed.npz")
    idx = {
        (method, int(seed)): i
        for i, (method, seed) in enumerate(zip(panel["method"], panel["seed"]))
    }
    order = [[idx[m, 0 if m == "weekday" else seed] for seed in SEEDS] for m in MODES]
    y, alerts = panel["truth"], panel["fired"]
    for group, label, mask in groups(root, "test", "observed", metadata):
        if group not in LEVELS and group != "pattern":
            continue
        valid = np.broadcast_to(mask, y.shape[:2])
        counts = confusions(y, alerts, valid[..., None], axis=2)[np.asarray(order)]
        present = valid.any(1)
        scope, scores, positive = next(measures(counts[:, :, present]))
        yield Row(group, label, scope, positive, int(valid.sum()), scores)


def partition(rows):
    if Counter(r.group for r in rows) != Counter({**LEVELS, "pattern": 4}):
        raise ValueError("Condition roster changed")
    patterns, settings, membership = [], [], []
    for r in rows:
        people = r.values.shape[-1]
        if r.group == "pattern":
            if people != 3:
                raise ValueError("Expected three people of each pattern")
            patterns.append(r)
        elif people == len(PEOPLE):
            settings.append(r)
        membership.append(
            {
                "group": r.group,
                "level": r.level,
                "people": people,
                "positive_people": r.positive_people,
                "hours": r.hours,
                "table": "patterns"
                if r.group == "pattern"
                else ("settings" if people == len(PEOPLE) else "not_all_participants_represented"),
            }
        )
    return patterns, settings, membership


def lookup(folder, name, keys):
    with (folder / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {tuple(r[k] for k in keys.split()): r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate row in " + name)
    return result


def verify(folder, scenarios, strata):
    base = lookup(folder, "intervals", "part condition unit scope contrast")
    missing = lookup(folder, "missing_effects", "method condition")
    sub = lookup(folder, "group_intervals", "part condition group level contrast")
    for r in scenarios + strata:
        if not r.values.shape[-1]:
            continue
        for j, m in enumerate(MODES):
            if r.group in ("test", "replication"):
                value = base[r.group, r.level, "person_seed", r.scope, m]["estimate"]
            elif r.group == "change":
                # missing_effects.csv uses original minus degraded.
                value = -float(missing[m, r.level]["difference" if r.scope == "macro" else r.scope])
            else:
                record = sub["test", "observed", r.group, r.level, m]
                if tuple(
                    int(record[k]) for k in ("hours", "people", "people_all_scales_positive")
                ) != (r.hours, r.values.shape[-1], r.positive_people):
                    raise ValueError("Incorrect group membership")
                value = record["estimate"]
            if not np.isclose(r.values[j].mean(), float(value), rtol=0, atol=1e-12):
                raise ValueError(f"Score mismatch for {r.key}, {m}")


def export(root, dest):
    folder = root / "evaluation" / VERSION
    scenarios = list(scenario_rows(folder))
    masks = list(masked_rows(root, folder))
    if len(scenarios) != 24:
        raise ValueError("Expected four cases and two missing-data changes")
    verify(folder, scenarios, masks)
    patterns, settings, members = partition(masks)
    tables = {
        "scenarios": list(joint(scenarios)),
        "patterns": list(joint(patterns, separate_people=True)),
        "settings": list(joint(settings)),
        "membership": members,
    }
    dest.mkdir(parents=True, exist_ok=False)
    for name, items in tables.items():
        save_rows(dest / (name + ".csv"), items)
        print(name, len(items))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    export(args.root, args.dest)
