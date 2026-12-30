"""NumPy-only independent audit of the 1201-n1 release. Run next to REVIEW.md."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

METHODS = ("single", "shared", "independent", "weekday")
CONTROLS = ("single", "shared", "weekday")
CLOCK = ("short", "medium", "long")
STAT = ("default", "weak", "strong")
PATHS = (
    ("test", "observed"),
    ("test", "drop_context"),
    ("test", "block"),
    ("replication", "observed"),
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(folder, entries):
    for name, check in entries.items():
        path = folder / name
        if not path.resolve().is_relative_to(folder.resolve()) or sha(path) != check:
            raise ValueError(f"Changed file {name}")


def csv_rows(path):
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def keyed(rows, keys):
    index = {tuple(row[k] for k in keys): row for row in rows}
    if len(index) != len(rows):
        raise ValueError("Repeated scores")
    return index


def close(a, b):
    np.testing.assert_allclose(
        np.asarray(a, float), np.asarray(b, float), rtol=0, atol=3e-12
    )


def roster(plan):
    for method in METHODS:
        for v in plan["inputs"]:
            for o in STAT if method == "weekday" else plan["neural"]:
                for s in [0] if method == "weekday" else plan["seeds"]:
                    yield method, v, o, str(s)


def truth(root, part, plan, lock):
    """Verify each interval against the simulator ledger and the separate binary labels."""
    base = root / "corpus" / plan["version"] / part
    years = read(base.parent / ("prefix.json" if part == "2033" else "final.json"))
    labels, ledgers = [], []
    for p in plan["participants"]:
        target = base / p
        if (
            sha(target / "manifest.json")
            != years[(target / "manifest.json").relative_to(root).as_posix()]
        ):
            raise ValueError("Different person or year")
        m = read(target / "manifest.json")
        if (
            m["branch"] != part
            or m["participant"] != p
            or m["seed"] != plan["simulation_seeds"][part]
            or m["source"] != lock["generator"]
        ):
            raise ValueError("Wrong simulator or trajectory")
        verify(target, {k: m["files"][k] for k in ("episodes.json", "truth.npz")})
        with np.load(target / "truth.npz", allow_pickle=False) as z:
            y = z["y"]
        if y.shape != (8760, 3) or not np.isin(y, (0, 1)).all():
            raise ValueError("Missing or non-binary labels")
        recorded = np.zeros_like(y, bool)
        long = []
        for event in read(target / "episodes.json"):
            i, j, k = event["start"], event["stop"], event["scale"]
            if not 0 <= i < j <= len(y) or not 0 <= k < 3:
                raise ValueError("Invalid event")
            recorded[i:j, k] = True
            if k == 2:
                long.append((i, j))
        np.testing.assert_array_equal(recorded, y)
        if len(long) != 4:
            raise ValueError("Incomplete long-event set")
        labels.append(recorded)
        ledgers.append(long)
    return np.stack(labels), ledgers


def decisions(path, keys, y, people, *, dev=False):
    with np.load(path, allow_pickle=False) as data:
        if data["names"].tolist() != ["-".join(key) for key in keys]:
            raise ValueError("Mismatched hourly predictions")
        if not dev:
            if data["people"].tolist() != people or int(data["hours"]) != y.shape[1]:
                raise ValueError("Different calendar")
            raw = np.unpackbits(data["truth"], axis=2, bitorder="little")
            np.testing.assert_array_equal(raw, y[None])
        packed = data["flags"]
        if packed.shape != (len(keys), len(people), y.shape[1] // 8, 3):
            raise ValueError("Partial hour archive")
        return np.unpackbits(packed, axis=2, bitorder="little").astype(bool)


def scores(y, hit):
    if hit.shape[1:] != y.shape or hit.dtype != bool or y.dtype != bool:
        raise ValueError("Incomplete binary matrix")
    # Positive F1 = 2 × intersection / (positive labels + positive decisions).
    denominator = y.sum(1)[None] + hit.sum(2)
    f1 = 2 * (hit & y[None]).sum(2) / np.maximum(1, denominator)
    normal = ~y.any(-1)
    fpr = (hit.any(-1) & normal[None]).sum(2) / np.maximum(1, normal.sum(1)[None])
    return f1, fpr


def delays(ledgers, hit):
    checks = []
    for i, episodes in enumerate(ledgers):
        for start, end in episodes:
            block = hit[:, i, start:end, 2]
            found = block.any(1)
            first = np.where(found, np.argmax(block, axis=1) + 1, end - start)
            prior = hit[:, i, start - 1, 2] if start else np.zeros(len(hit), bool)
            edges = np.diff(
                np.column_stack((prior, block[:, :24])).astype(np.int8), axis=1
            )
            checks.append(
                np.stack(
                    (first, found, block[:, :24].any(1), prior, (edges == 1).any(1)),
                    axis=-1,
                )
            )
    return np.mean(checks, axis=0)


def selection(root, plan, lock, keys):
    y, _ = truth(root, "2033", plan, lock)
    y = y[:, 181 * 24 :]
    folder = root / "development"
    hit = decisions(folder / "flags.npz", keys, y, plan["participants"], dev=True)
    f1, fpr = scores(y, hit)
    table = keyed(
        csv_rows(folder / "seeds.csv"), ("method", "view", "objective", "seed")
    )
    cells = {}
    for k, v, r in zip(keys, f1, fpr, strict=True):
        close(
            [v.mean(), *v.mean(0), r.mean()],
            [table[k][q] for q in ("macro", *CLOCK, "any_fpr")],
        )
        cells.setdefault(k[:3], []).append(float(v.mean()))
    if len(table) != 132 or len(cells) != 24:
        raise ValueError("Unequal search budget")
    chosen = {}
    for method in METHODS:
        options = {k: math.fsum(x) / len(x) for k, x in cells.items() if k[0] == method}
        chosen[method] = list(max(options, key=options.get)[1:])
    if chosen != lock["winners"] or chosen != read(folder / "winners.json"):
        raise ValueError("Different development winners")
    return chosen


def pairs(plan):
    rng = np.random.default_rng(plan["bootstrap_seed"])
    n = len(plan["participants"])
    s = len(plan["seeds"])
    return rng.integers(n, size=(plan["bootstrap"], n)), rng.integers(
        s, size=(plan["bootstrap"], s)
    )


def distribution(per_person, draws):
    p, s = draws
    x = np.asarray(per_person)
    if x.shape[0] == 1:
        x = np.repeat(x, s.shape[1], axis=0)
    if x.shape != (s.shape[1], p.shape[1]):
        raise ValueError("Participant and seed dimensions differ")
    # Explicit indexing, independent of the experiment's weighted matrix product.
    return float(x.mean()), x[s[:, :, None], p[:, None, :]].mean(axis=(1, 2))


def verify_ci(observed, resampled, row):
    close(
        [observed, *np.percentile(resampled, [2.5, 97.5])],
        [row[k] for k in ("estimate", "lo", "hi")],
    )


def contrasts(samples, winners, plan):
    sets = {"chosen": {m: (m, *winners[m]) for m in METHODS}}
    if len(samples) == 24:
        for v in plan["inputs"]:
            for o in plan["neural"]:
                sets[v + "-" + o] = {
                    m: (m, v, o if m != "weekday" else "default") for m in METHODS
                }
    for name, mapping in sets.items():
        center = {m: samples[k][0] for m, k in mapping.items()}
        values = {m: samples[k][1] for m, k in mapping.items()}
        best = max(CONTROLS, key=center.get)
        for m in CONTROLS:
            yield (
                name,
                "independent-" + m,
                center["independent"] - center[m],
                values["independent"] - values[m],
            )
        yield (
            name,
            "independent-best",
            center["independent"] - center[best],
            values["independent"] - np.maximum.reduce([values[m] for m in CONTROLS]),
        )


def run(root):
    root = Path(root).resolve()
    plan = read(root / "plan.json")
    lock = read(root / "selection.json")
    evaluation = root / "evaluation"
    proof = read(evaluation / "complete.json")
    if (
        plan["version"] != "1201-n1"
        or plan != lock["plan"]
        or not lock["complete"]
        or proof["selection"] != sha(root / "selection.json")
    ):
        raise ValueError("Not the registered N1 assessment")
    verify(evaluation, proof["files"])
    verify(
        root,
        {
            f: lock["frozen_files"][f]
            for f in (
                "development/seeds.csv",
                "development/scores.csv",
                "development/winners.json",
                "corpus/1201-n1/prefix.json",
                "registered.json",
            )
        },
    )
    keys = list(roster(plan))
    expected = [(*row["key"][:3], str(row["key"][3])) for row in lock["models"]]
    if keys != expected or len(set(keys)) != 132:
        raise ValueError("Wrong trial roster")
    winners = selection(root, plan, lock, keys)
    draws = pairs(plan)
    selected = [k for k in keys if list(k[1:3]) == winners[k[0]]]
    fields = ("part", "condition")
    trials = keyed(
        csv_rows(evaluation / "seeds.csv"),
        (*fields, "method", "view", "objective", "seed"),
    )
    estimates = keyed(
        csv_rows(evaluation / "intervals.csv"),
        (*fields, "method", "view", "objective", "metric"),
    )
    diffs = keyed(
        csv_rows(evaluation / "comparisons.csv"),
        (*fields, "comparison", "contrast", "metric"),
    )
    verdict = read(evaluation / "verdict.json")
    if len(selected) != 22 or len(trials) != 308 or verdict["winners"] != winners:
        raise ValueError("Wrong number of evaluation arms")
    answers = []
    for part, condition in PATHS:
        y, events = truth(root, part, plan, lock)
        tested = keys if condition == "observed" else selected
        hit = decisions(
            evaluation / f"hourly-{part}-{condition}.npz",
            tested,
            y,
            plan["participants"],
        )
        f1, fpr = scores(y, hit)
        timing = delays(events, hit)
        cells = {}
        for i, k in enumerate(tested):
            row = trials[part, condition, *k]
            close(
                [f1[i].mean(), *f1[i].mean(0), fpr[i].mean(), *timing[i]],
                [
                    row[v]
                    for v in (
                        "macro",
                        *CLOCK,
                        "any_fpr",
                        "capped_h",
                        "found",
                        "within24",
                        "already_on",
                        "new_within24",
                    )
                ],
            )
            cells.setdefault(k[:3], []).append(f1[i].mean(-1))
        samples = {k: distribution(v, draws) for k, v in cells.items()}
        for k, (point, resampled) in samples.items():
            row = estimates[part, condition, *k, "macro"]
            verify_ci(point, resampled, row)
            if len(cells[k]) > 1:
                close(np.std(np.mean(cells[k], 1), ddof=1), row["seed_sd"])
        for name, label, point, resampled in contrasts(samples, winners, plan):
            verify_ci(point, resampled, diffs[part, condition, name, label, "macro"])
            if name == "chosen" and label == "independent-best":
                (anchor,) = [
                    r
                    for r in verdict["comparisons"]
                    if r["part"] == part and r["condition"] == condition
                ]
                close(
                    [point, *np.percentile(resampled, [2.5, 97.5])],
                    [anchor[k] for k in ("difference", "lo", "hi")],
                )
                if anchor["primary"] != ((part, condition) == PATHS[0]) or anchor[
                    "five_points"
                ] != (point >= plan["goal_gap"]):
                    raise ValueError("Changed decision rule")
                for m in METHODS:
                    close(samples[m, *winners[m]][0], anchor["macro"][m]["estimate"])
                answers.append(
                    {
                        "part": part,
                        "condition": condition,
                        "point": point,
                        "lo": float(np.quantile(resampled, 0.025)),
                        "hi": float(np.quantile(resampled, 0.975)),
                    }
                )
    return {
        "checked_development": len(keys),
        "checked_final": len(trials),
        "winners": winners,
        "gaps": answers,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "review", nargs="?", type=Path, default=Path(__file__).resolve().parent
    )
    print(json.dumps(run(p.parse_args().review), indent=2))
