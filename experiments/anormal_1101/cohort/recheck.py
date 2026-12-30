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
TIMES = ("capped_h", "found", "within24", "already_on", "new_within24")
METRICS = ("macro", *CLOCK, "any_fpr", "long_fpr", *TIMES)
LOWER = {"any_fpr", "long_fpr", "capped_h", "already_on"}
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


def delays(ledgers, hit, *, by_person=False):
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
    if by_person:
        if len(checks) != 4 * hit.shape[1] or any(len(x) != 4 for x in ledgers):
            raise ValueError("Missing per-person long episodes")
        return (
            np.asarray(checks)
            .reshape(hit.shape[1], 4, len(hit), 5)
            .mean(1)
            .transpose(1, 0, 2)
        )
    return np.mean(checks, axis=0)


def measurements(y, events, hit):
    f1, any_fpr = scores(y, hit)
    normal = ~y[:, :, 2]
    long_fpr = (hit[..., 2] & normal[None]).sum(2) / np.maximum(1, normal.sum(1))[None]
    event = delays(events, hit, by_person=True)
    return np.concatenate(
        (
            f1.mean(-1, keepdims=True),
            f1,
            any_fpr[..., None],
            long_fpr[..., None],
            event,
        ),
        axis=2,
    )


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
    report = keyed(csv_rows(folder / "scores.csv"), ("method", "view", "objective"))
    if report.keys() != cells.keys():
        raise ValueError("Different candidate set")
    for method in METHODS:
        options = {k: math.fsum(x) / len(x) for k, x in cells.items() if k[0] == method}
        winner = max(options, key=options.get)
        chosen[method] = list(winner[1:])
        for k, score in options.items():
            row = report[k]
            close(
                [score, len(cells[k]), int(k == winner)],
                [row["macro"], row["seeds"], row["selected"]],
            )
            if len(cells[k]) > 1:
                close(np.std(cells[k], ddof=1), row["seed_sd"])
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


def contrasts(samples, winners, plan, metric="macro"):
    choose, extreme = (min, np.minimum) if metric in LOWER else (max, np.maximum)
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
        best = choose(CONTROLS, key=center.get)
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
            values["independent"] - extreme.reduce([values[m] for m in CONTROLS]),
        )


def match_effects(table, stored, winners):
    """Construct signed contrasts from their operands, independent of the scoring code."""
    if len(table) != 86 * len(METRICS):
        raise ValueError("Unexpected effect count")
    deviations = []
    for (part, factor, fixed, contrast, method, metric), row in table.items():
        selected = stored[part, "observed", metric]
        different = method == "independent-shared"
        left, right = contrast.split("-")

        def points(
            side,
            m,
            source=selected,
            category=factor,
            held=fixed,
            branch=part,
            score=metric,
        ):
            if category == "objective":
                return source[m, held, side]
            if category == "input":
                return source[m, side, held]
            if category == "missing" and held == "chosen":
                return stored[branch, side, score][m, *winners[m]]
            raise ValueError("Unrecognized effect")

        def delta(m, get=points, a=left, b=right):
            u, v = get(a, m), get(b, m)
            return u[0] - v[0], u[1] - v[1]

        if different:
            base = delta("shared")
            other = delta("independent")
            center, values = other[0] - base[0], other[1] - base[1]
        else:
            center, values = delta(method)
        verify_ci(center, values, row)
        if metric == "macro":
            deviations.append(values - center)
        elif any(row[k] not in ("", None) for k in ("joint_lo", "joint_hi", "joint_n")):
            raise ValueError("The joint family pertains to Macro-F1 only")
    radius = np.percentile(np.abs(deviations).max(axis=0), 95)
    if len(deviations) != 86:
        raise ValueError("Missing effects")
    for row in table.values():
        if row["metric"] == "macro":
            a = float(row["estimate"])
            close(
                [a - radius, a + radius, len(deviations)],
                [row["joint_lo"], row["joint_hi"], row["joint_n"]],
            )
    return float(radius)


def check_verdict(samples, winners, plan, point, resampled, part, condition, verdict):
    (anchor,) = [
        r
        for r in verdict["comparisons"]
        if r["part"] == part and r["condition"] == condition
    ]
    lo, hi = np.percentile(resampled, [2.5, 97.5])
    close([point, lo, hi], [anchor[k] for k in ("difference", "lo", "hi")])
    if (
        anchor["primary"] != ((part, condition) == PATHS[0])
        or anchor["five_points"] != (point >= plan["goal_gap"])
        or anchor["interval_above_zero"] != (lo > 0)
    ):
        raise ValueError("Changed decision rule")
    result = {m: samples[m, *winners[m]][0] for m in METHODS}
    if max(CONTROLS, key=result.get) != anchor["best"]:
        raise ValueError("Different best control")
    for m in METHODS:
        close(result[m], anchor["macro"][m]["estimate"])
    return {
        "part": part,
        "condition": condition,
        "point": point,
        "lo": float(lo),
        "hi": float(hi),
    }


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
    people = keyed(
        csv_rows(evaluation / "people.csv"),
        (*fields, "method", "view", "objective", "seed", "person"),
    )
    if (
        len(people) != 308 * 12
        or len(estimates) != 56 * len(METRICS)
        or len(diffs) != 64 * len(METRICS)
    ):
        raise ValueError("Wrong number of person-level results or contrasts")
    answers = []
    stored = {}
    for part, condition in PATHS:
        y, events = truth(root, part, plan, lock)
        tested = keys if condition == "observed" else selected
        hit = decisions(
            evaluation / f"hourly-{part}-{condition}.npz",
            tested,
            y,
            plan["participants"],
        )
        data = measurements(y, events, hit)
        cells = {}
        for i, k in enumerate(tested):
            row = trials[part, condition, *k]
            close(data[i].mean(0), [row[v] for v in METRICS])
            participants = [
                people[part, condition, *k, p] for p in plan["participants"]
            ]
            close(data[i], [[r[q] for q in METRICS] for r in participants])
            if any(int(a["selected"]) != (k in selected) for a in [row, *participants]):
                raise ValueError("Selection flag mismatch")
            cells.setdefault(k[:3], []).append(data[i])
        for j, metric in enumerate(METRICS):
            samples = {}
            for k, values in cells.items():
                x = np.asarray(values)[:, :, j]
                point, resampled = distribution(x, draws)
                samples[k] = point, resampled
                row = estimates[part, condition, *k, metric]
                verify_ci(point, resampled, row)
                if int(row["seeds"]) != len(x) or int(row["selected"]) != (
                    list(k[1:]) == winners[k[0]]
                ):
                    raise ValueError("Changed number of seeds or selected condition")
                if len(x) > 1:
                    close(np.std(x.mean(1), ddof=1), row["seed_sd"])
            for name, label, point, resampled in contrasts(
                samples, winners, plan, metric
            ):
                verify_ci(point, resampled, diffs[part, condition, name, label, metric])
                if (
                    metric == "macro"
                    and name == "chosen"
                    and label == "independent-best"
                ):
                    answers.append(
                        check_verdict(
                            samples,
                            winners,
                            plan,
                            point,
                            resampled,
                            part,
                            condition,
                            verdict,
                        )
                    )
            stored[part, condition, metric] = samples
    effects = keyed(
        csv_rows(evaluation / "effects.csv"),
        ("part", "factor", "fixed", "contrast", "method", "metric"),
    )
    radius = match_effects(effects, stored, winners)
    return {
        "checked_people": len(people),
        "checked_intervals": len(estimates),
        "checked_contrasts": len(diffs),
        "checked_effects": len(effects),
        "joint_macro_radius": radius,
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
