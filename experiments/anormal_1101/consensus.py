"""Where do all neural fits fail together on development?

Count each person-hour once per scope. Counts are descriptive and are not part
of the equal-person primary score. Intersecting masks must not be added.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .common import (
    CAL_END,
    CLOCK,
    FIT_END,
    PEOPLE,
    PROTOCOL,
    corpus,
    load_npz,
    read_json,
)
from .metrics import ratio
from .network import NEURAL
from .prepare import features_dir
from .scenario import FAMILIES
from .scoring import save_rows
from .trial import experiment_folder
from .windows import targets


def decompose(y, hits, selected, positive):
    """Correctness of paired fits. Separate common errors from seed-unstable errors."""
    if hits.shape[0] != 3 or hits.ndim != 4 or hits.shape[2:] != y.shape:
        raise ValueError("Need three methods, seeds, people, hours")
    if selected.shape != y.shape:
        raise ValueError("The subgroup must align with each evaluated hour")
    errors = hits[:, :, selected & (y == positive)] != positive
    wrong = errors.all(axis=1)
    right = ~errors.any(axis=1)
    within = ~(wrong | right)
    mixed = within.any(axis=0)
    same_error = wrong.all(axis=0)
    same_correct = right.all(axis=0)
    by_model = ~(mixed | same_error | same_correct)
    people = (selected & (y == positive)).any(axis=1).sum()
    record = dict(
        total=int(errors.shape[-1]),
        people=int(people),
        all_wrong=int(same_error.sum()),
        all_right=int(same_correct.sum()),
        unstable_seed=int(mixed.sum()),
        stable_split=int(by_model.sum()),
        errors_per_fit=float(errors.sum() / np.prod(hits.shape[:2])),
    )
    if (
        sum(record[k] for k in ("all_wrong", "all_right", "unstable_seed", "stable_split"))
        != record["total"]
    ):
        raise ArithmeticError("Nonexhaustive error counts")
    for i, method in enumerate(NEURAL):
        record[method + "_error"] = float(errors[i].mean()) if errors.shape[-1] else None
        record[method + "_unique_right"] = int((right[i] & (wrong.sum(0) == 2)).sum())
        record[method + "_unique_wrong"] = int((wrong[i] & (right.sum(0) == 2)).sum())
    record["fraction_common"] = (
        float(ratio(record["all_wrong"], record["errors_per_fit"])) if record["errors_per_fit"] else None
    )
    return record


def cases(truth, family, fresh, k):
    yield "all", "all", np.ones_like(fresh)
    yield "current", "session", fresh
    yield "current", "no_session", ~fresh
    n = truth.sum(axis=2) - truth[:, :, k]
    yield "overlap", "other_scales", n > 0
    yield "overlap", "no_other_scale", n == 0
    for j, row in enumerate(FAMILIES["prefix"][k]):
        yield "family", row[0], family[:, :, k] == j


def run(root, variant):
    destination = root / "diagnostics" / variant / "consensus.csv"
    if destination.exists():
        return destination
    directory = features_dir(root)
    y = targets(root, "dev", read_json(directory / "catalog.json"))["y"].astype(bool)
    fresh = np.load(directory / "fresh.npy", mmap_mode="r")[:, CAL_END:].astype(bool)
    kind = np.stack(
        [load_npz(corpus(root, p, "2033") / "truth.npz")["family"][CAL_END - FIT_END :] for p in PEOPLE]
    )
    if not np.array_equal(y, kind >= 0):
        raise ValueError("Intervention families do not match development labels")
    decisions = []
    for method in NEURAL:
        outputs = []
        for seed in PROTOCOL["development_seeds"]:
            path = experiment_folder(root, variant, method, seed)
            threshold = np.asarray(read_json(path / "result.json")["threshold"], np.float32)
            scores = load_npz(path / "dev.npz")["prob"]
            outputs.append(scores >= threshold)
        decisions.append(outputs)
    hits = np.asarray(decisions)
    rows = []
    for k, clock in enumerate(CLOCK):
        for category, level, selected in cases(y, kind, fresh, k):
            for positive in (True, False):
                if category == "family" and not positive:
                    continue
                counts = decompose(y[:, :, k], hits[:, :, :, :, k], selected, positive)
                rows.append(
                    dict(
                        variant=variant,
                        horizon=clock,
                        group=category,
                        level=level,
                        positive=int(positive),
                        **counts,
                    )
                )
    destination.parent.mkdir(exist_ok=True, parents=True)
    save_rows(destination, rows)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    for name in args.names:
        print(run(args.root, name))
