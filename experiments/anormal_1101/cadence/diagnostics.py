"""Additional K1 checks after the prediction freeze. No model selection or refitting."""

from __future__ import annotations

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from .. import wording
from ..common import HERE, digest, read_json, verify_files, write_json
from ..quality import dump_csv
from . import PLAN
from . import recheck as rc

CONTROLS = ("single", "shared", "weekday")
CLOCKS = ("short", "medium", "long")
SCORES = ("macro", *CLOCKS, "any_fpr")
CONDITION = rc.FIELDS[:-1]


def half_width(delta, weights):
    """Same draw for every contrast; all arrays end in participant × seed."""
    d = np.asarray(delta, dtype=np.float64)
    if d.ndim != 4 or d.shape[1] != 3 or d.shape[2] * d.shape[3] != weights.shape[1]:
        raise ValueError("Expected three contrasts per condition")
    centered = d - d.mean((2, 3), keepdims=True)
    if not np.isfinite(centered).all():
        raise ValueError("Invalid contrast")
    simulated = weights @ centered.reshape(-1, weights.shape[1]).T
    return float(np.quantile(np.abs(simulated).max(axis=1), 0.95))


def bands(root):
    people = rc.table(root, "people.csv", (*rc.FIELDS, "seed", "pid"))
    scores = rc.table(root, "intervals.csv", (*rc.FIELDS, "metric"))
    cases = list(product(rc.ARMS, rc.PATHS, rc.REGIMES, rc.RULES))
    contrasts = []
    for case in cases:
        means = {}
        for m in rc.METHODS:
            values = np.asarray(
                [
                    [
                        float(
                            people[*case, m, str(0 if m == "weekday" else s), p][
                                "macro"
                            ]
                        )
                        for s in rc.SEEDS
                    ]
                    for p in rc.PEOPLE
                ]
            )
            rc.close(values.mean(), scores[*case, m, "macro"]["estimate"], (*case, m))
            means[m] = values
        contrasts.append([means["independent"] - means[m] for m in CONTROLS])
    radius = half_width(contrasts, rc.paired_weights())
    output = []
    for case, d in zip(cases, contrasts, strict=True):
        difference = np.mean(d, axis=(1, 2))
        for j, name in enumerate((*CONTROLS, "best")):
            k = int(np.argmin(difference)) if name == "best" else j
            ref = CONTROLS[k]
            point = float(difference[k])
            row = {
                **dict(zip(CONDITION, case, strict=True)),
                "contrast": "independent-" + name,
                "control": ref,
                "estimate": point,
                "joint_lo": point - radius,
                "joint_hi": point + radius,
            }
            if name == "best":
                registered = scores[*case, "independent-best", "macro"]
                rc.close(point, registered["estimate"], case)
            output.append(row)
    return radius, output


def text_groups(data, part):
    """Apply the original overlap rules to the separate K1 archive only."""
    corpus = data / "corpus" / rc.STUDY
    old, now, observed = {}, {}, set()
    for label, years in (("prefix", ("2031", "2032")), ("final", (part,))):
        proof = read_json(data / "checks" / label / "complete.json")
        catalog = corpus / (label + ".json")
        files = rc.checked(catalog, proof[catalog.relative_to(data).as_posix()])
        for pid, year in product(rc.PEOPLE, years):
            leaf = corpus / year / pid / "manifest.json"
            shard = rc.checked(leaf, files[leaf.relative_to(data).as_posix()])
            stream = leaf.with_name("stream.npz")
            rc.require(digest(stream) == shard["files"]["stream.npz"], str(stream))
            with np.load(stream, allow_pickle=False) as raw:
                times, words = wording.messages(raw)
            if year == part:
                now[pid] = times, words
                observed.update(words)
            else:
                old.setdefault(pid, set()).update(words)
    train = set.union(*old.values())
    maximum = wording.maximum_overlap(train, observed - train)
    index = np.zeros((len(rc.PEOPLE), rc.HOURS), np.int8)
    for i, pid in enumerate(rc.PEOPLE):
        for hour, text in zip(*now[pid], strict=True):
            if text in old[pid]:
                code = 1
            elif text in train:
                code = 2
            else:
                code = 3 if maximum[text] >= wording.MIN_SIMILARITY - 1e-6 else 4
            index[i, hour] = code
    table = data / "checks" / "final" / f"overlap-{part}.csv"
    rc.require(digest(table) == proof[table.relative_to(data).as_posix()], part)
    with table.open(encoding="utf-8", newline="") as f:
        counts = {r["person"]: r for r in csv.DictReader(f)}
    for pid, row in zip(rc.PEOPLE, index, strict=True):
        np.testing.assert_array_equal(
            np.bincount(row, minlength=5), [int(counts[pid][k]) for k in wording.NAMES]
        )
    return index


def exposures():
    """The same intervals partition both trajectories, independent of their labels."""
    hour = np.arange(rc.HOURS)
    shape = (len(rc.PEOPLE), rc.HOURS)
    block, age = divmod(hour // 24, PLAN["days_test"])
    rates = np.asarray(PLAN["rates_test"])
    current = rates[(block[None] + np.arange(shape[0])[:, None]) % len(rates)]
    since = np.where(block == 0, 0, np.where(age < 2, 1, np.where(age < 7, 2, 3)))
    for i, name in enumerate(("first_block", "days_1_2", "days_3_7", "days_8_28")):
        yield "elapsed", name, np.broadcast_to(since == i, shape)
    for probability in sorted(rates):
        yield "retention", f"{probability:.1f}", current == probability


def strata(data, part, messages):
    keys = ("month", "weekday", "planned", "outage", "uncarried", "unobserved")
    features = {k: [] for k in keys}
    for pid in rc.PEOPLE:
        folder = data / "corpus" / rc.STUDY / part / pid
        verify_files(
            folder,
            {"truth.npz": read_json(folder / "manifest.json")["files"]["truth.npz"]},
        )
        with np.load(folder / "truth.npz", allow_pickle=False) as file:
            for k in keys:
                x = file[k]
                features[k].append(x if len(x) == rc.HOURS else np.repeat(x, 24))
    meta = {k: np.stack(v) for k, v in features.items()}
    shape = (len(rc.PEOPLE), rc.HOURS)
    with (HERE / "assets/people.csv").open(encoding="utf-8", newline="") as f:
        pattern = {r["pid"]: r["pattern"] for r in csv.DictReader(f)}
    activity = np.asarray([pattern[pid] for pid in rc.PEOPLE])
    yield "overall", "all", np.ones(shape, bool)
    for style in sorted(set(activity)):
        yield "pattern", style, np.broadcast_to(activity[:, None] == style, shape)
    for month in range(1, 13):
        yield "month", str(month), meta["month"] == month
    for d in range(7):
        yield "weekday", str(d), meta["weekday"] == d
    hour = np.arange(rc.HOURS) % 24
    for lo, hi in ((0, 6), (6, 11), (11, 15), (15, 20), (20, 24)):
        yield (
            "hour",
            f"{lo:02d}-{hi - 1:02d}",
            np.broadcast_to((hour >= lo) & (hour < hi), shape),
        )
    for k in keys[2:]:
        for flag in (True, False):
            yield k, ("yes" if flag else "no"), (meta[k] > 0) == flag
    for i, name in enumerate(wording.NAMES):
        yield "wording", name, messages == i


def unpack(root, arm, part, regime):
    case = arm, part, regime
    folder = root.joinpath("predictions", *case)
    manifest = read_json(folder / "manifest.json")
    ref = tuple(manifest["from"])
    if ref != case:
        rc.require(
            ref == ("timely", part, "changing") and arm == "timely", "reused case"
        )
        folder = root.joinpath("predictions", *ref)
        other = read_json(folder / "manifest.json")
        rc.require(other["inputs"] == manifest["inputs"], "common input")
        manifest = other
    for method in rc.METHODS:
        flags = np.stack(
            [
                rc.read_flags(folder, manifest, f"{method}-s{s}")[[0, -1]]
                for s in rc.seed_list(method)
            ]
        )
        yield method, flags


def summarize(truth, mask, prediction):
    """Compute person-specific F1 before averaging. Keep zero-event people."""
    if (
        mask.shape != truth.shape[:2]
        or prediction.shape[1:] != truth.shape
        or mask.dtype != bool
        or not mask.any()
    ):
        raise ValueError("Invalid stratum")
    active = np.where(mask.any(axis=1))[0]
    s = len(prediction)
    f1 = np.zeros((s, len(active), 3))
    false = []
    for i, p in enumerate(active):
        y, b = truth[p, mask[p]], prediction[:, p][:, mask[p]]
        tp = (b & y).sum(1)
        denom = y.sum(0) + b.sum(1)
        np.divide(2 * tp, denom, where=denom > 0, out=f1[:, i])
        normal = ~y.any(1)
        if normal.any():
            false.append(b[:, normal].any(2).mean(1))
    pos = (truth & mask[:, :, None]).sum(1)
    support = {
        "hours": int(mask.sum()),
        "people": len(active),
        "with_normal": len(false),
        **{k + "_hours": int(x) for k, x in zip(CLOCKS, pos.sum(0), strict=True)},
        **{
            k + "_people": int(x) for k, x in zip(CLOCKS, (pos > 0).sum(0), strict=True)
        },
    }
    stats = {
        "macro": float(f1.mean()),
        **dict(zip(CLOCKS, f1.mean((0, 1)).tolist(), strict=True)),
        "any_fpr": float(np.mean(false)) if false else None,
    }
    return support, stats


def validate_partition(groups):
    categories = {}
    for name, _, mask in groups:
        categories.setdefault(name, np.zeros(mask.shape, int))
        categories[name] += mask
    for k, totals in categories.items():
        rc.require(np.all(totals == 1), k)


def conditioned(root, data, part):
    truth = rc.load_truth(root, part)[0]
    metadata = list(strata(data, part, text_groups(data, part)))
    periods = list(exposures())
    validate_partition(metadata)
    validate_partition(periods)
    details, changes = [], []
    for arm in rc.ARMS:
        shifting = unpack(root, arm, part, "changing")
        stable = unpack(root, arm, part, "all")
        for (method, a), (m, b) in zip(shifting, stable, strict=True):
            rc.require(method == m, "ordered models")
            if arm == "timely":
                np.testing.assert_array_equal(a, b)
                for group, level, mask in metadata:
                    counts, values = summarize(truth, mask, a[:, 1])
                    details.append(
                        {
                            "part": part,
                            "group": group,
                            "level": level,
                            "method": m,
                            **counts,
                            **values,
                        }
                    )
            for j, rule in enumerate(("raw", "multi")):
                for group, level, mask in periods:
                    counts, x = summarize(truth, mask, a[:, j])
                    _, y = summarize(truth, mask, b[:, j])
                    if not counts["with_normal"]:
                        raise ValueError("No normal hours")
                    changes.append(
                        {
                            "part": part,
                            "arm": arm,
                            "rule": rule,
                            "group": group,
                            "level": level,
                            "method": m,
                            **counts,
                            **{"changing_" + k: x[k] for k in SCORES},
                            **{"all_" + k: y[k] for k in SCORES},
                            **{"difference_" + k: x[k] - y[k] for k in SCORES},
                        }
                    )
    return details, changes


def run(root, data, dest):
    if dest.is_relative_to(root) or dest.is_relative_to(data):
        raise ValueError("Keep additional reports separate")
    report = rc.check(root)
    rc.require(
        digest(data / "selection.json") == report["selection"], "different study"
    )
    rc.require(
        digest(data / "checks/final/complete.json")
        == digest(root / "checks/final/complete.json"),
        "different corpus",
    )
    radius, intervals = bands(root)
    tables = rc.table(root, "intervals.csv", (*rc.FIELDS, "metric"))
    details, changes = [], []
    for part in rc.PATHS:
        rows, effects = conditioned(root, data, part)
        for row in rows:
            if row["group"] == "overall":
                for k in SCORES:
                    rc.close(
                        row[k],
                        tables["timely", part, "changing", "multi", row["method"], k][
                            "estimate"
                        ],
                        k,
                    )
        details.extend(rows)
        changes.extend(effects)
    files = {}
    for name, output in (
        ("simultaneous", intervals),
        ("strata", details),
        ("switches", changes),
    ):
        file = dest / (name + ".csv")
        dump_csv(file, output)
        files[file.name] = digest(file)
    recap = {
        "selection": report["selection"],
        "simultaneous_radius": radius,
        "conditions": len(intervals) // 4,
        "paired_controls": 3,
        "strata_rows": len(details),
        "switch_rows": len(changes),
        "additional": True,
        "files": files,
    }
    write_json(dest / "checks.json", recap)
    return recap


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("review", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    print(run(args.review.resolve(), args.data.resolve(), args.output.resolve()))
