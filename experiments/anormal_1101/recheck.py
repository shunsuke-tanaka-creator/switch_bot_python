"""Recompute the primary comparison with just Python and NumPy.

Independent of the training package, PyTorch, models and prediction code.
Use --lab for a second cross-check directly against the hourly forecasts and truth.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
METHODS = ("single", "shared", "independent", "weekday")
COMPARISONS = ("single", "shared", "weekday")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def table(folder, name):
    with (Path(folder) / (name + ".csv")).open(encoding="utf-8", newline="") as infile:
        return [
            row
            for row in csv.DictReader(infile)
            if row["part"] == "test" and row["condition"] == "observed"
        ]


def from_individuals(records, protocol, hours=8760):
    """Read TP, FP, FN, TN. Require a complete rectangular set, not a subset."""
    seeds = protocol["locked_seeds"]
    people = protocol["participants"]
    scales = protocol["horizons"]
    grid = np.full((4, len(seeds), len(people), len(scales), 4), -1, dtype=np.int64)
    for r in records:
        method = METHODS.index(r["method"])
        person = people.index(r["person"])
        k = scales.index(r["horizon"])
        seed = int(r["seed"])
        if method == 3 and seed != 0:
            raise ValueError("Unexpected statistical seed")
        s = slice(None) if method == 3 else seeds.index(seed)
        if np.any(grid[method, s, person, k] != -1):
            raise ValueError("Duplicate record")
        grid[method, s, person, k] = [int(r[v]) for v in ("tp", "fp", "fn", "tn")]
    if (grid < 0).any() or (grid.sum(-1) != hours).any():
        raise ValueError("Missing record or wrong denominator")
    positives = grid[..., 0] + grid[..., 2]
    if not np.all(positives == positives[0, 0]):
        raise ValueError("Positive-hour counts disagree")
    return grid


def hourly_counts(path, protocol, hours=8760):
    """Independent validation of published primary binary decisions and hour-by-hour labels."""
    with np.load(path, allow_pickle=False) as z:
        y = z["truth"]
        flags = z["fired"]
        names = z["method"]
        seeds = z["seed"]
        if (
            z["participants"].tolist() != protocol["participants"]
            or z["horizons"].tolist() != protocol["horizons"]
        ):
            raise ValueError("Incorrect hourly axes")
        if (
            y.shape != (len(protocol["participants"]), hours, len(protocol["horizons"]))
            or flags.shape != (len(names), *y.shape)
            or len(seeds) != len(names)
            or flags.dtype != bool
            or y.dtype != bool
        ):
            raise ValueError("Incorrect hourly panel or nonbinary fields")
    rows = []
    for method, seed, panel in zip(names, seeds, flags):
        label = 2 * y.astype(np.int8) + panel
        for p, person in enumerate(protocol["participants"]):
            for k, horizon in enumerate(protocol["horizons"]):
                tn, fp, fn, tp = np.bincount(label[p, :, k], minlength=4)
                rows.append(
                    dict(
                        method=method,
                        seed=int(seed),
                        person=person,
                        horizon=horizon,
                        tp=tp,
                        fp=fp,
                        fn=fn,
                        tn=tn,
                    )
                )
    return from_individuals(rows, protocol, hours)


def raw_counts(root, protocol):
    """An optional direct check, without the project's windowing or metric helpers."""
    root = Path(root)
    lock = read(root / "selection.json")
    version = protocol["dataset"]
    base = root / "predictions" / version
    if (
        not (base / "index.json").is_file()
        or not (root / "evaluation" / version / "manifest.json").is_file()
    ):
        raise ValueError("Score the complete prediction archive first")
    truth = []
    for person in protocol["participants"]:
        with np.load(
            root / "corpus" / version / "test" / person / "truth.npz", allow_pickle=False
        ) as data:
            truth.append(data["y"].astype(np.int8))
    y = np.stack(truth)
    rows = []
    for job in lock["jobs"]:
        if "primary" not in job["groups"]:
            continue
        method, seed, variant = job["method"], job["seed"], job["variant"]
        path = base / "test" / "observed" / variant / method / f"s{seed}.npz"
        with np.load(path, allow_pickle=False) as data:
            score = data["prob"]
        if score.shape != y.shape or not np.isfinite(score).all():
            raise ValueError("Invalid hourly prediction")
        fired = score >= np.array(job["threshold"], dtype=np.float32)
        for p, pid in enumerate(protocol["participants"]):
            for k, horizon in enumerate(protocol["horizons"]):
                tn, fp, fn, tp = np.bincount(2 * y[p, :, k] + fired[p, :, k], minlength=4)
                rows.append(
                    dict(method=method, seed=seed, person=pid, horizon=horizon, tp=tp, fp=fp, fn=fn, tn=tn)
                )
    return from_individuals(rows, protocol)


def rates(grid):
    tp, fp, fn, _ = grid.astype(float).transpose(4, 0, 1, 2, 3)
    denominator = 2 * tp + fp + fn
    return np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator > 0)


def resample(values, protocol):
    """Explicit indexing, in contrast to the fast count-weighted implementation."""
    rules = protocol["bootstrap"]
    rng = np.random.default_rng(rules["seed"])
    n = rules["replicates"]
    _, s, p, _ = values.shape
    person = rng.integers(0, p, size=(n, p))
    seed = rng.integers(0, s, size=(n, s))
    scores = values.mean(-1)
    draws = []
    for model in scores:
        # Participant and seed draws form a Cartesian product in each bootstrap sample.
        draws.append(model[seed[:, :, None], person[:, None, :]].mean((1, 2)))
    return scores.mean((1, 2)), np.array(draws)


def contrasts(data):
    result = dict(zip(METHODS, data))
    for m in COMPARISONS:
        result["independent-" + m] = data[2] - result[m]
    result["independent-best"] = data[2] - np.max(data[[0, 1, 3]], axis=0)
    return result


def influence(values, protocol):
    """Leave out one *scored* person or seed. This does not train on fewer people."""
    rows = []
    for axis, what, ids in [
        (2, "person", protocol["participants"]),
        (1, "seed", protocol["locked_seeds"]),
    ]:
        for index, code in enumerate(ids):
            score = np.delete(values, index, axis=axis).mean((1, 2, 3))
            s = contrasts(score)
            rows.append(
                dict(
                    unit=what,
                    omitted=code,
                    **dict(zip(METHODS, score)),
                    best_control=max(COMPARISONS, key=s.get),
                    difference=s["independent-best"],
                )
            )
    return rows


def verify(folder, *, lab=None, save=None):
    protocol = read(HERE / "protocol.json")
    grid = from_individuals(table(folder, "person_counts"), protocol)
    panel = Path(folder) / "hourly-test-observed.npz"
    if panel.exists() or lab:
        np.testing.assert_array_equal(grid, hourly_counts(panel, protocol))
    if lab:
        np.testing.assert_array_equal(grid, raw_counts(lab, protocol))
    values = rates(grid)
    center, distribution = resample(values, protocol)
    estimates = contrasts(center)
    draws = contrasts(distribution)
    rows = [r for r in table(folder, "intervals") if r["scope"] == "macro" and r["unit"] == "person_seed"]
    if len(rows) != len(estimates) or set(r["contrast"] for r in rows) != set(estimates):
        raise ValueError("Incomplete interval report")
    for r in rows:
        label = r["contrast"]
        expected = [float(r[k]) for k in ("estimate", "lo", "hi")]
        observed = [estimates[label], *np.percentile(draws[label], [2.5, 97.5])]
        np.testing.assert_allclose(observed, expected, atol=2e-12, rtol=0)
    verdict = read(Path(folder) / "verdict.json")
    label = "independent-best"
    gap = estimates[label]
    lo, hi = np.percentile(draws[label], [2.5, 97.5])
    bound = protocol["target_absolute"]
    np.testing.assert_allclose(
        [gap, lo, hi], [verdict[k] for k in ("difference", "lo", "hi")], atol=2e-12, rtol=0
    )
    if (
        verdict["absolute_target"] != bound
        or verdict["point_target"] != (gap >= bound)
        or verdict["positive_lower"] != (lo > 0)
        or verdict["target_lower"] != (lo >= bound)
        or verdict["best_control"] != max(COMPARISONS, key=estimates.get)
    ):
        raise ArithmeticError("Verdict mismatch")
    detail = influence(values, protocol)
    if save:
        with Path(save).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, list(detail[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(detail)
    return dict(
        status="passed",
        comparisons=len(rows),
        hours_per_model=int(grid[0, 0, :, 0].sum()),
        raw_checked=bool(lab),
        hourly_checked=panel.exists(),
        difference=float(gap),
        lo=float(lo),
        hi=float(hi),
        **{
            f"omit_{unit}": [
                float(fn(r["difference"] for r in detail if r["unit"] == unit)) for fn in (min, max)
            ]
            for unit in ["person", "seed"]
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evaluation", type=Path)
    p.add_argument("--lab", type=Path)
    p.add_argument("--save-influence", type=Path)
    args = p.parse_args()
    print(json.dumps(verify(args.evaluation, lab=args.lab, save=args.save_influence), indent=2))
