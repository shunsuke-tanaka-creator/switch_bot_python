"""Check the 1101-k1 estimates from hourly decisions and separate truth, using only NumPy.

Usage from the extracted review directory: python recheck.py .
This file deliberately imports none of the generator, model or scoring code.
"""

from __future__ import annotations

import argparse
import csv
import json
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

STUDY = "1101-k1"
PEOPLE = tuple(str(n) for n in range(1101, 1113))
HOURS = 365 * 24
SEEDS = (37, 73, 127, 211, 317, 419, 521)
METHODS = ("single", "shared", "independent", "weekday")
ARMS = ("timely", "dense", "varied")
PATHS = ("test", "replication")
REGIMES = ("changing", "all", "active", "loss")
RULES = ("raw", "point", "duration", "history", "multi")
ANCHOR = ("timely", "test", "changing", "multi")
FIELDS = ("arm", "part", "regime", "rule", "method")
METRICS = (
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
PAIRS = {
    "arm": (("timely", "dense"), ("varied", "dense"), ("timely", "varied")),
    "rule": (
        ("multi", "raw"),
        ("multi", "history"),
        ("duration", "point"),
        ("history", "point"),
    ),
}


def require(ok, label):
    if not ok:
        raise ValueError(f"1101-k1 check failed: {label}")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()


def checked(path, sha):
    require(digest(path) == sha, path.name)
    return read(path)


def seed_list(method):
    return (0,) if method == "weekday" else SEEDS


def expected_source(root):
    registry = read(root / "registered.json")
    plan, protocol = registry["plan"], registry["protocol"]
    require(
        registry["version"] == plan["version"] == protocol["dataset"] == STUDY,
        "version",
    )
    require(tuple(protocol["participants"]) == PEOPLE, "people")
    require(tuple(protocol["horizons"]) == METRICS[1:4], "horizons")
    for key, expected in (
        ("training", ARMS),
        ("regimes", REGIMES),
        ("readouts", RULES),
        ("methods", METHODS),
        ("seeds", SEEDS),
    ):
        require(tuple(plan[key]) == expected, key)
    require(
        plan["anchor"] == dict(zip(("training", "part", "regime", "readout"), ANCHOR)),
        "anchor",
    )
    require(plan["bootstrap_seed"] == 475870278, "bootstrap seed")
    require(protocol["bootstrap"]["replicates"] == 5000, "number of draws")
    seal = root / "selection.json"
    selection = read(seal)
    require(selection["plan"] == plan and selection["complete"] is True, "selection")
    require(
        selection["frozen_files"]["registered.json"]
        == digest(root / "registered.json"),
        "registry",
    )
    return digest(seal)


def load_truth(root, part):
    top = root / "corpus" / STUDY
    marker = root / "checks" / "final" / "complete.json"
    index = checked(top / "final.json", read(marker)[f"corpus/{STUDY}/final.json"])
    people, intervals, changes, names = [], [], [], []
    for pid in PEOPLE:
        folder = top / part / pid
        leaf = folder / "manifest.json"
        meta = checked(leaf, index[leaf.relative_to(root).as_posix()])
        require(
            meta["participant"] == pid
            and meta["branch"] == part
            and meta["hours"] == HOURS,
            pid,
        )
        require(
            digest(folder / "truth.npz") == meta["files"]["truth.npz"], "ground truth"
        )
        with np.load(folder / "truth.npz", allow_pickle=False) as archive:
            truth = archive["y"]
            changes.append(int(archive["change"]))
        require(truth.shape == (HOURS, 3) and truth.dtype == bool, "label axes")
        events = checked(folder / "episodes.json", meta["files"]["episodes.json"])
        spells = {(e["start"], e["stop"]): e["name"] for e in events if e["scale"] == 2}
        names.append(spells)
        require(
            sum(e["scale"] == 2 for e in events) == len(spells), "duplicate episode"
        )
        spans = sorted(spells)
        require(len(spans) == 4, "long events per person")
        union = np.zeros(HOURS, dtype=np.int8)
        for start, end in spans:
            require(0 <= start < end <= HOURS, "long event boundary")
            union[start:end] += 1
        np.testing.assert_array_equal(union, truth[:, 2])
        people.append(truth)
        intervals.append(spans)
    return np.stack(people), intervals, changes, names


def measure(truth, flags, spans):
    """Inputs are people × hours × scales and rules × people × hours × scales."""
    require(
        flags.shape[1:] == truth.shape and flags.dtype == truth.dtype == bool,
        "forecast axes",
    )
    # F1 = 2*intersection / (number predicted + number labelled).
    total = flags.sum(2) + truth.sum(1)
    correct = np.count_nonzero(flags & truth, axis=2)
    f1 = np.divide(
        2 * correct, total, out=np.zeros_like(total, float), where=total != 0
    )
    quiet = ~truth.any(-1)
    off = ~truth[:, :, 2]
    require(quiet.any(1).all() and off.any(1).all(), "negative-hour support")
    fpr = np.count_nonzero(flags.any(-1) & quiet, axis=2) / quiet.sum(1)
    long = flags[:, :, :, 2]
    long_fpr = np.count_nonzero(long & off, axis=2) / off.sum(1)

    # Use a rising edge in the full stream, including the hour before onset.
    edge = long.copy()
    edge[:, :, 1:] &= ~long[:, :, :-1]
    rates = np.zeros((*flags.shape[:2], 5))
    require(len(spans) == len(truth), "event participants")
    for j, events in enumerate(spans):
        require(len(events) > 0, "event support")
        for i, k in events:
            require(0 <= i < k <= truth.shape[1], "event range")
            hits = long[:, j, i:k]
            found = hits.any(1)
            first = np.where(found, hits.argmax(axis=1) + 1, k - i)
            fresh = edge[:, j, i : min(i + 24, k)].any(1)
            before = long[:, j, i - 1] if i else np.zeros_like(found)
            rates[:, j] += np.column_stack(
                (found, hits[:, :24].any(1), first, fresh, before)
            )
        rates[:, j] /= len(events)
    return np.concatenate(
        (f1.mean(2, keepdims=True), f1, fpr[..., None], long_fpr[..., None], rates),
        axis=2,
    )


def read_flags(folder, manifest, name):
    evidence = checked(folder / (name + ".json"), manifest["files"][name + ".json"])
    require(evidence["trial"] == name, "trial")
    require(
        evidence["source"] == dict(manifest["origin"], arrays=manifest["inputs"]),
        "model inputs",
    )
    path = folder / (name + ".npz")
    require(
        digest(path) == manifest["files"][path.name] == evidence["files"][path.name],
        "decisions",
    )
    with np.load(path, allow_pickle=False) as f:
        require(f.files == ["flags"], "decision file")
        data = f["flags"]
    require(
        data.dtype == np.uint8
        and data.shape == (len(RULES), len(PEOPLE), HOURS // 8, 3),
        "packed flags",
    )
    # Reconstruct hours arithmetically to cross-check bit order.
    hours = np.arange(HOURS)
    return (
        (data[:, :, hours // 8] >> (hours % 8).astype(np.uint8)[:, None]) & 1
    ).astype(bool)


def long_detail(row, start, end, family, flags):
    """Verify the exact onset clock as well as hit and pre-existing alarm counts."""
    column = flags[start:end]
    seen = np.flatnonzero(column)
    before = start > 0 and bool(flags[start - 1])
    risen = np.flatnonzero(column & ~np.r_[before, column[:-1]])
    first = int(seen[0]) + 1 if len(seen) else 0
    onset = int(risen[0]) + 1 if len(risen) else 0
    expect = {
        "family": family,
        "horizon": "long",
        "start_h": start,
        "duration_h": end - start,
        "detected": int(bool(first)),
        "first_h": first or "",
        "capped_h": first or end - start,
        "already_on": int(before),
        "onset_h": onset or "",
        "hits": len(seen),
        "within24": int(0 < first <= 24),
        "new_within24": int(0 < onset <= 24),
    }
    for name, value in expect.items():
        require(str(value) == row[name], ("event", start, name))


def recovery_detail(row, day, clean, alarm):
    """Verify adaptation using daily prefix sums instead of slicing moving windows."""
    require(56 <= day <= len(clean) // 24 - 28, "settled day")
    totals = np.stack([clean, alarm & clean], axis=1).reshape(-1, 24, 2).sum(1)
    sums = np.vstack((np.zeros((1, 2), int), totals.cumsum(axis=0)))
    n, hits = sums[day - 28] - sums[day - 56]
    base = hits / n if n else None
    stop = day + np.arange(7, 29)
    mask, hits = (sums[stop] - sums[stop - 7]).T
    rates = np.divide(hits, mask, out=np.full(len(mask), np.nan), where=mask > 0)
    windows = int(np.count_nonzero(mask))
    valid = base is not None and windows > 0
    meets = np.flatnonzero(rates <= base + 0.02) if valid else []
    first = int(meets[0]) + 7 if len(meets) else None
    expected = {
        "completed_day": day + 1,
        "base_n": n,
        "base_fpr": base,
        "windows": windows,
        "week_one_fpr": rates[0] if mask[0] else None,
        "week_four_fpr": rates[-1] if mask[-1] else None,
        "assessable": int(valid),
        "recovery_d": first,
        "capped_d": (first or 28) if valid else None,
        "censored": int(first is None) if valid else None,
    }
    for name, value in expected.items():
        if value is None:
            require(row[name] == "", ("missing recovery value", name))
        else:
            close(float(row[name]), value, ("recovery", name))


def audit_trace(tables, case, method, seed, truth, flags, changes, families):
    arm, part, regime = case
    copies = (
        ("changing", "active", "all")
        if (arm, regime) == ("timely", "changing")
        else (regime,)
    )
    quiet = ~truth.any(-1)
    alert = flags.any(-1)
    for j, rule in enumerate(RULES):
        for i, pid in enumerate(PEOPLE):
            for copied in copies:
                key = (arm, part, copied, rule, method, str(seed), pid)
                row = tables["adaptation"].pop(key)
                recovery_detail(row, changes[i], quiet[i], alert[j, i])
                for (start, end), family in families[i].items():
                    event = tables["events"].pop((*key, str(start)))
                    long_detail(event, start, end, family, flags[j, i, :, 2])


def samples(root, seal, detailed):
    paths = root / "predictions"
    meta = read(root / "evaluation" / "manifest.json")
    source = meta["source"]
    require(source["seal"] == seal and source["version"] == STUDY, "scored version")
    require(
        source["branches"] == digest(root / "checks" / "final" / "complete.json"),
        "scored cohort",
    )
    index = checked(paths / "index.json", source["forecasts"])
    actual = {}
    support = {}
    for part in PATHS:
        truth, spans, changes, families = load_truth(root, part)
        support[part] = truth.sum((0, 1)).tolist()
        manifests = {}
        for arm, regime in product(ARMS, REGIMES):
            case = (arm, part, regime)
            dest = paths.joinpath(*case)
            marker = dest / "manifest.json"
            manifest = checked(marker, index[marker.relative_to(root).as_posix()])
            origin = {"case": list(case), "seal": seal, "final": source["branches"]}
            require(manifest["origin"] == origin, case)
            reuse = arm == "timely" and regime in ("active", "all")
            ref = (arm, part, "changing") if reuse else case
            require(
                tuple(manifest["from"]) == ref and manifest["inputs"], "view origin"
            )
            manifests[case] = manifest
            for method in METHODS:
                if reuse:
                    require(
                        manifest["inputs"] == manifests[ref]["inputs"],
                        "unequal reused inputs",
                    )
                    actual[case, method] = actual[ref, method]
                    continue
                seeds = []
                for seed in seed_list(method):
                    bits = read_flags(dest, manifest, f"{method}-s{seed}")
                    audit_trace(
                        detailed, case, method, seed, truth, bits, changes, families
                    )
                    seeds.append(measure(truth, bits, spans))
                actual[case, method] = np.stack(seeds)
    require(len(index) == len(ARMS) * len(PATHS) * len(REGIMES), "condition count")
    return actual, support


def table(root, name, fields):
    path = root / "evaluation" / name
    meta = read(path.parent / "manifest.json")
    require(digest(path) == meta["files"][name], name)
    with path.open(encoding="utf-8", newline="") as f:
        rows = {}
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in fields)
            require(key not in rows, key)
            rows[key] = row
    require(len(rows) == meta["rows"][path.stem], name)
    return rows


def close(a, b, where):
    require(np.isfinite(a) and abs(float(a) - float(b)) < 2e-10, where)


def verify_raw(actual, seeds, people):
    """Check every person and every learning seed, including the reused conditions."""
    for (case, method), sample in actual.items():
        for i, seed in enumerate(seed_list(method)):
            for r, rule in enumerate(RULES):
                key = (*case, rule, method, str(seed))
                values = sample[i, r]
                row = seeds.pop(key)
                np.testing.assert_allclose(
                    [float(row[f]) for f in METRICS],
                    values.mean(0),
                    atol=2e-10,
                    rtol=0,
                    err_msg=str(key),
                )
                for pid, metrics in zip(PEOPLE, values, strict=True):
                    rec = people.pop((*key, pid))
                    for field, value in zip(METRICS, metrics, strict=True):
                        close(value, rec[field], (key, pid, field))
    require(not people and not seeds, "unexpected person or seed")


def paired_weights(repeats=5000):
    rng = np.random.default_rng(475870278)
    # Draw complete histories. Use a matrix of indicator functions for each
    # sampled index instead of the scorer's bincount implementation.
    weights = []
    for n in (len(PEOPLE), len(SEEDS)):
        indices = rng.integers(0, n, (repeats, n))
        weights.append(np.eye(n)[indices].mean(1))
    return (weights[0][:, :, None] * weights[1][:, None, :]).reshape(repeats, -1)


def resample(data, weights):
    """Per method: first row is the point estimate; next rows are paired draws."""
    if data.shape[0] == 1:
        data = np.repeat(data, len(SEEDS), axis=0)
    flat = data.swapaxes(0, 1).reshape(-1, len(METRICS))
    return np.vstack((flat.mean(0), weights @ flat))


def verify_distribution(rows, key, draws, sd=None):
    low, high = np.percentile(draws[1:], [2.5, 97.5], axis=0)
    for j, metric in enumerate(METRICS):
        label = (*key, metric)
        row = rows.pop(label)
        for name, v in (("estimate", draws[0, j]), ("lo", low[j]), ("hi", high[j])):
            close(v, row[name], (label, name))
        if sd is None:
            require(not row["seed_sd"], "unexpected seed SD")
        else:
            close(sd[j], row["seed_sd"], (label, "seed_sd"))


def verify_intervals(actual, intervals, effects, repeats=5000):
    by_condition = {}
    w = paired_weights(repeats)
    smaller = [k in {"long_fpr", "any_fpr", "already_on", "capped_h"} for k in METRICS]
    anchor = {}
    for case in product(ARMS, PATHS, REGIMES):
        for i, rule in enumerate(RULES):
            key = (*case, rule)
            scores = {}
            for method in METHODS:
                values = actual[case, method][:, i]
                sd = values.mean(1).std(0, ddof=1) if method != "weekday" else None
                scores[method] = resample(values, w)
                verify_distribution(intervals, (*key, method), scores[method], sd)
                by_condition[*key, method] = scores[method]
            rivals = np.stack([scores[k] for k in ("single", "shared", "weekday")])
            best = np.where(smaller, rivals.min(0), rivals.max(0))
            gap = scores["independent"] - best
            verify_distribution(intervals, (*key, "independent-best"), gap)
            if key == ANCHOR:
                anchor = {
                    "best_control": max(
                        ("single", "shared", "weekday"), key=lambda m: scores[m][0, 0]
                    ),
                    "scores": {m: float(scores[m][0, 0]) for m in METHODS},
                    "gap_pp": float(100 * gap[0, 0]),
                    "interval_pp": (
                        100 * np.percentile(gap[1:, 0], [2.5, 97.5])
                    ).tolist(),
                    "five_point_gain": bool(gap[0, 0] >= 0.05),
                }
    for key, draws in by_condition.items():
        for axis, pairs in PAIRS.items():
            j = FIELDS.index(axis)
            for current, other in pairs:
                if key[j] == current:
                    ref = (*key[:j], other, *key[j + 1 :])
                    verify_distribution(
                        effects, (*key, axis, other), draws - by_condition[ref]
                    )
    require(not intervals and not effects, "unexpected contrast rows")
    return anchor


def check(root):
    root = Path(root)
    seal = expected_source(root)
    details = {
        name: table(root, name + ".csv", fields)
        for name, fields in (
            ("events", (*FIELDS, "seed", "person", "start_h")),
            ("adaptation", (*FIELDS, "seed", "person")),
        )
    }
    detail_rows = {k: len(v) for k, v in details.items()}
    actual, support = samples(root, seal, details)
    require(not any(details.values()), "unexpected episodes or adaptation rows")
    seeds = table(root, "seeds.csv", (*FIELDS, "seed"))
    people = table(root, "people.csv", (*FIELDS, "seed", "pid"))
    intervals = table(root, "intervals.csv", (*FIELDS, "metric"))
    effects = table(root, "effects.csv", (*FIELDS, "axis", "reference", "metric"))
    rows = {
        **detail_rows,
        "seeds": len(seeds),
        "people": len(people),
        "intervals": len(intervals),
        "effects": len(effects),
    }
    verify_raw(actual, seeds, people)
    estimate = verify_intervals(actual, intervals, effects)
    report = root / "evaluation" / "anchor.json"
    anchor = checked(
        report, read(report.parent / "manifest.json")["files"]["anchor.json"]
    )
    require(
        anchor["anchor"] == read(root / "registered.json")["plan"]["anchor"],
        "anchor identity",
    )
    require(anchor["replaces_main_study"] is False, "study separation")
    for k in ("best_control", "five_point_gain"):
        require(estimate[k] == anchor[k], k)
    for m in METHODS:
        close(estimate["scores"][m], anchor["macro"][m]["estimate"], m)
    close(estimate["gap_pp"], anchor["point_gap_pp"], "point gap")
    np.testing.assert_allclose(
        estimate["interval_pp"], anchor["interval_pp"], atol=2e-10, rtol=0
    )
    return dict(
        status="passed",
        version=STUDY,
        selection=seal,
        hours_per_case=len(PEOPLE) * HOURS,
        positive_hours=support,
        bootstrap_replicates=5000,
        verified_rows=rows,
        **estimate,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(
        json.dumps(
            check(p.parse_args().root), indent=2, sort_keys=True, allow_nan=False
        )
    )
