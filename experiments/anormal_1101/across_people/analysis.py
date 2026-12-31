"""Paired comparisons for three fixed cohorts. Runs from the release with NumPy alone."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "plan.json").read_text(encoding="utf-8"))
METRICS = ["macro", *PLAN["horizons"]]
CONTROLS = PLAN["methods_order"]
CONTROL_INDICES = [PLAN["methods"].index(m) for m in CONTROLS]
PROPOSED = PLAN["methods"].index("independent")
PHASES = ["onset", "continued", "after", "other"]
CELLS = ["neither", "control_only", "independent_only", "both"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def roster(design):
    for method in PLAN["methods"]:
        for seed in [0] if method == "weekday" else PLAN["seeds"][design]:
            yield method, seed


def unpack(folder, version, part):
    """Read one complete calendar year with aligned method, seed and person indices."""
    meta = folder / (version + ".json")
    index = json.loads(meta.read_text(encoding="utf-8"))
    data = folder / f"{version}-{part}.npz"
    if (
        index["version"] != version
        or index["plan"] != digest(HERE / "plan.json")
        or digest(data) != index["files"][data.name]
    ):
        raise ValueError("Source plan or decision file has changed")
    rows = index["rows"][part]
    expected = [(d, m, s) for d in PLAN["seeds"] for m, s in roster(d)]
    if [(r["design"], r["method"], r["seed"]) for r in rows] != expected:
        raise ValueError("Incomplete or reordered design")
    with np.load(data, allow_pickle=False) as z:
        people = z["people"].tolist()
        base = int(version.split("-")[0])
        if (
            people != [str(i) for i in range(base, base + 12)]
            or z["truth"].shape != (12, 1095, 3)
            or z["flags"].shape != (len(rows), 12, 1095, 3)
            or z["truth"].dtype != np.uint8
            or z["flags"].dtype != np.uint8
        ):
            raise ValueError("Unexpected people or packed decision grid")
        y = np.unpackbits(z["truth"], axis=1, bitorder="little").astype(bool)
        flags = np.unpackbits(z["flags"], axis=2, bitorder="little").astype(bool)
    lookup = {}
    for row, a in zip(rows, flags, strict=True):
        name = row["key"]
        fields = name.split("-")
        if fields[0] != row["method"] or int(fields[-1]) != row["seed"]:
            raise ValueError("Seed or method mismatch")
        if row["design"] == "r39":
            spec = PLAN["matched"]["weekday" if fields[0] == "weekday" else "net"]
            if fields[1:-1] != (["r39"] if version == "1101-v1" else spec):
                raise ValueError("Mismatched common settings")
        if name in lookup:
            np.testing.assert_array_equal(lookup[name], a)
        lookup[name] = a
        added = (
            version == "1101-v1"
            and part == "replication"
            and row["design"] == "r39"
            and row["method"] != "independent"
        )
        if (row["prior_scores"] is None) != added:
            raise ValueError("A published reference score is missing or spurious")
    return people, rows, y, flags


def f1(total, tp, fp):
    return 2.0 * tp / np.maximum(1, total + tp + fp)


def components(total, t1, b1, t0, b0):
    """Symmetric decomposition, callable for each person and seed separately."""
    high = f1(total, t1, b1)
    low = f1(total, t0, b0)
    cross = f1(total, t1, b0) - f1(total, t0, b1)
    positive = (high - low + cross) * 0.5
    negative = (high - low - cross) * 0.5
    np.testing.assert_allclose(positive + negative, high - low, rtol=0, atol=2e-15)
    return np.stack([positive, negative], axis=-1)


def phases(y, lengths):
    """0/1 for early/later positive, 2/3 for recently ended/other negative."""
    if (
        y.dtype != bool
        or y.ndim != 3
        or len(lengths) != y.shape[-1]
        or min(lengths) < 1
    ):
        raise ValueError(
            "Expected person × hour × scale labels and a positive duration per scale"
        )
    horizon = np.asarray(lengths)[None, None, :]
    time = np.arange(y.shape[1])[None, :, None]
    last_no = np.maximum.accumulate(np.where(y, -1, time), axis=1)
    last_yes = np.maximum.accumulate(np.where(y, time, -1), axis=1)
    return np.where(
        y,
        (time - last_no > horizon).astype(int),
        np.where((last_yes >= 0) & (time - last_yes <= horizon), 2, 3),
    ).astype(np.uint8)


def disagreements(period, independent, control):
    """Counts by person × scale × time stratum × cell. Each hour appears once per scale."""
    if independent.shape != period.shape or control.shape != period.shape:
        raise ValueError("Mismatched decision grid")
    persons, hours, scales = period.shape
    offset = 16 * np.arange(persons * scales).reshape(persons, 1, scales)
    codes = offset + 4 * period + 2 * independent + control
    counts = np.bincount(codes.ravel(), minlength=persons * scales * 16).reshape(
        persons, scales, 4, 4
    )
    if not (counts.sum(axis=(2, 3)) == hours).all():
        raise ValueError("Uncounted or duplicated hours")
    return counts


def collect(version, part, design, panel, output):
    people, rows, y, flags = panel
    base = {"version": version, "part": part, "design": design}
    total = y.sum(axis=1)
    period = phases(y, PLAN["first_hours"])
    values = {}
    for row, a in zip(rows, flags, strict=True):
        if row["design"] != design:
            continue
        tp = (a & y).sum(axis=1)
        fp = a.sum(axis=1) - tp
        score = f1(total, tp, fp)
        full = np.column_stack([score.mean(axis=-1), score])
        source = row["prior_scores"]
        if source is not None:
            np.testing.assert_allclose(full.mean(axis=0), source, rtol=0, atol=1e-12)
        output["scores"].append(
            dict(
                **base,
                model=row["key"],
                reference=int(source is not None),
                **dict(zip(METRICS, full.mean(axis=0), strict=True)),
            )
        )
        values[row["method"], row["seed"]] = a, tp, fp, full
    scores = []
    effects = []
    for seed in PLAN["seeds"][design]:
        fits = [values[m, 0 if m == "weekday" else seed] for m in PLAN["methods"]]
        scores.append(np.stack([fit[-1] for fit in fits]))
        proposed, t1, b1, score1 = fits[PROPOSED]
        for j, k in enumerate(people):
            for m, fit in zip(PLAN["methods"], fits, strict=True):
                if m == "weekday" and seed != PLAN["seeds"][design][0]:
                    continue
                output["people"].append(
                    dict(
                        **base,
                        person=k,
                        method=m,
                        seed=0 if m == "weekday" else seed,
                        **dict(zip(METRICS, fit[-1][j], strict=True)),
                    )
                )
        contributions = []
        for m, index in zip(CONTROLS, CONTROL_INDICES, strict=True):
            control, t0, b0, score0 = fits[index]
            counts = disagreements(period, proposed, control)
            freq = counts.reshape(len(people), 3, 2, 2, 2, 2).sum(axis=3)
            np.testing.assert_array_equal(freq[:, :, 0, 1, :].sum(-1), t1)
            np.testing.assert_array_equal(freq[:, :, 0, :, 1].sum(-1), t0)
            np.testing.assert_array_equal(freq[:, :, 1, 1, :].sum(-1), b1)
            np.testing.assert_array_equal(freq[:, :, 1, :, 1].sum(-1), b0)
            delta = components(total, t1, b1, t0, b0)
            full = np.concatenate([delta.mean(axis=1, keepdims=True), delta], axis=1)
            np.testing.assert_allclose(
                full.sum(axis=-1), score1 - score0, rtol=0, atol=2e-15
            )
            contributions.append(full)
            for j, person in enumerate(people):
                for k, scale in enumerate(PLAN["horizons"]):
                    key = dict(**base, seed=seed, person=person, control=m, scale=scale)
                    output["pairs"].append(
                        dict(
                            **key,
                            P=total[j, k],
                            tp1=t1[j, k],
                            tp0=t0[j, k],
                            fp1=b1[j, k],
                            fp0=b0[j, k],
                            truth_component=delta[j, k, 0],
                            false_component=delta[j, k, 1],
                            difference=score1[j, k + 1] - score0[j, k + 1],
                        )
                    )
                    for phase, cell in zip(PHASES, counts[j, k], strict=True):
                        output["cells"].append(
                            dict(
                                **key,
                                phase=phase,
                                **dict(zip(CELLS, cell, strict=True)),
                            )
                        )
        effects.append(np.stack(contributions))
    # The nominal single weekday estimate is repeated only within paired differences.
    return np.stack(scores, axis=1), np.stack(effects, axis=1)


def draws(rng, n, replications):
    """Multinomial weights via explicit resampling, preserving the sample order."""
    ix = rng.integers(n, size=(replications, n))
    offset = n * np.arange(replications)[:, None]
    return (
        np.bincount((ix + offset).ravel(), minlength=replications * n).reshape(
            replications, n
        )
        / n
    )


def paired(panel, person, seed):
    """Matched bootstrap. Input has shape [arm, seed, person, ...]."""
    if panel.shape[1:3] != (seed.shape[1], person.shape[1]) or len(seed) != len(person):
        raise ValueError("Mismatched bootstrap dimensions")
    dim = panel.shape
    weight = (seed[:, :, None] * person[:, None, :]).reshape(len(person), -1)
    stats = np.moveaxis(panel, (1, 2), (0, 1)).reshape(weight.shape[1], -1)
    # Include the unresampled point estimates as row zero.
    return np.concatenate(
        [
            panel.mean(axis=(1, 2))[None],
            (weight @ stats).reshape(len(person), dim[0], *dim[3:]),
        ]
    )


def margins(panel):
    """Use the control order in the plan. Select anew for each scale and resample."""
    controls = panel[:, CONTROL_INDICES]
    winner = controls.argmax(axis=1)
    return panel[:, PROPOSED] - controls.max(axis=1), winner


def interval(values):
    lo, hi = np.quantile(values[1:], [0.025, 0.975])
    return {"mean": values[0], "lower": lo, "upper": hi}


def summarize(panels, components_, part, design, output):
    # First each group, then the aggregate, then the three leave-one-group-out pairs.
    n = len(panels)
    subsets = (
        [(k,) for k in range(n)]
        + [tuple(range(n))]
        + [tuple(j for j in range(n) if j != k) for k in range(n)]
    )
    local = np.stack([margins(score)[0] for score in panels])
    for subset in subsets:
        name = "+".join(PLAN["cohorts"][k] for k in subset)
        score = np.stack([panels[k] for k in subset]).mean(axis=0)
        effect = np.stack([components_[k] for k in subset]).mean(axis=0)
        global_gap, winner = margins(score)
        local_gap = local[list(subset)].mean(axis=0)
        if (local_gap > global_gap + 1e-12).any():
            raise ValueError("Reselection within groups cannot make a weaker control")
        for k, metric in enumerate(METRICS):
            key = {"part": part, "design": design, "groups": name, "metric": metric}
            for i, method in enumerate(PLAN["methods"]):
                output["estimates"].append(
                    dict(**key, method=method, **interval(score[:, i, k]))
                )
            output["margins"].append(
                dict(
                    **key,
                    winner=CONTROLS[winner[0, k]],
                    **interval(local_gap[:, k]),
                    **{
                        "combined_" + f: e
                        for f, e in interval(global_gap[:, k]).items()
                    },
                    **{
                        "wins_" + m: int((winner[1:, k] == i).sum())
                        for i, m in enumerate(CONTROLS)
                    },
                )
            )
            for i, (control, index) in enumerate(
                zip(CONTROLS, CONTROL_INDICES, strict=True)
            ):
                delta = score[:, PROPOSED, k] - score[:, index, k]
                tp, fp = effect[:, i, k].T
                np.testing.assert_allclose(delta, tp + fp, rtol=0, atol=2e-14)
                output["decomposition"].append(
                    dict(
                        **key,
                        control=control,
                        **interval(delta),
                        **{"tp_" + f: e for f, e in interval(tp).items()},
                        **{"fp_" + f: e for f, e in interval(fp).items()},
                    )
                )


def hours(rows):
    """Report counts per seed, not multiple copies of the same person-hour."""
    columns = ["version", "part", "design", "control", "scale", "phase"]
    total = {}
    for r in rows:
        key = tuple(r[c] for c in columns)
        if key not in total:
            total[key] = np.zeros(4, dtype=int)
        total[key] += [r[c] for c in CELLS]
    result = []
    for k, counts in total.items():
        n = len(PLAN["seeds"][k[2]])
        if counts.sum() % n:
            raise ValueError("Different supports across seeds")
        result.append(
            dict(
                **dict(zip(columns, k, strict=True)),
                person_hours=counts.sum() // n,
                **dict(zip(CELLS, counts / n, strict=True)),
            )
        )
    return result


def write_table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compute(folder, out):
    if folder == out or folder in out.parents or out in folder.parents:
        raise ValueError("Use separate input and output directories")
    rng = np.random.default_rng(PLAN["bootstrap_seed"])
    n = PLAN["bootstrap"]
    people = {v: draws(rng, 12, n) for v in PLAN["cohorts"]}
    seeds = {d: draws(rng, len(s), n) for d, s in PLAN["seeds"].items()}
    output = {
        k: []
        for k in [
            "scores",
            "people",
            "pairs",
            "cells",
            "estimates",
            "margins",
            "decomposition",
        ]
    }
    sources = {}
    for part in PLAN["parts"]:
        by_arm = {d: ([], []) for d in seeds}
        for v in PLAN["cohorts"]:
            src = unpack(folder, v, part)
            for name in (v + ".json", f"{v}-{part}.npz"):
                sources[name] = digest(folder / name)
            for design, weight in seeds.items():
                result = collect(v, part, design, src, output)
                for container, values in zip(by_arm[design], result, strict=True):
                    container.append(paired(values, people[v], weight))
        for design, (a, b) in by_arm.items():
            summarize(a, b, part, design, output)
    output["hours"] = hours(output["cells"])
    sizes = {k: len(v) for k, v in output.items()}
    checked = sum(int(r["reference"]) for r in output["scores"])
    if (
        sizes
        != {
            "scores": 192,
            "people": 2304,
            "pairs": 6480,
            "cells": 25920,
            "estimates": 448,
            "margins": 112,
            "decomposition": 336,
            "hours": 432,
        }
        or checked != 185
    ):
        raise ValueError(f"Missing comparisons: {sizes}, referenced {checked}")
    out.mkdir(parents=True, exist_ok=False)
    files = {}
    for k, lines in output.items():
        target = out / (k + ".csv")
        write_table(target, lines)
        files[target.name] = digest(target)
    proof = {
        "plan": digest(HERE / "plan.json"),
        "sources": sources,
        "files": files,
        "rows": sizes,
        "matched_published_results": checked,
        "added": len(output["scores"]) - checked,
        "unique_people": 36,
        "years_per_route": 36,
        "hours_per_route": 36 * 8760,
        "bootstrap": n,
        "first_hours": PLAN["first_hours"],
        "numpy": np.__version__,
    }
    (out / "proof.json").write_text(
        json.dumps(proof, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return proof


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    report = compute(a.inputs.resolve(), a.destination.resolve())
    print(json.dumps(report["rows"], sort_keys=True))
