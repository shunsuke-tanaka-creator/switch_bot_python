"""Recompute v1 post-hoc development metrics with Python and NumPy only.

Use the two unpacked distribution folders, no experiment modules, estimators,
saved development features, or training labels. Print JSON on success.
"""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

SEEDS = (37, 73, 127, 211, 317, 419, 521)
METHODS = ("single", "shared", "independent", "weekday")
PEOPLE = tuple(str(i) for i in range(1101, 1113))
RULES = ("raw", "history", "repeat", "innovation", "age", "blend")
SCALES = ("short", "medium", "long", "macro", "any_fpr", "long_fpr")
RATES = ("display_rate", "correct_rate", "wrong_rate")


def read(path, size):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != size:
        raise ValueError(f"{path.name} row count")
    return rows


def trials(method):
    return (0,) if method == "weekday" else SEEDS


def weights():
    rng = np.random.default_rng(83771)
    who = rng.integers(12, size=(5000, 12))
    which = rng.integers(7, size=(5000, 7))
    n = (who[:, :, None] == np.arange(12)).sum(1)
    m = (which[:, :, None] == np.arange(7)).sum(1)
    draw = n[:, None, :] * m[:, :, None]
    # Index zero is the observed sample, followed by 5,000 paired draws.
    return np.vstack((np.ones(84), draw.reshape(len(draw), 84))) / 84


def verify(row, draws):
    lo, hi = np.quantile(draws[1:], [0.025, 0.975])
    actual = [draws[0], lo, hi]
    if row:
        expected = [float(row[k]) for k in ("estimate", "lo", "hi")]
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    return actual


def confirmations(root, w):
    key = ("axis", "method", "policy")
    raw = {}
    for row in read(root / "counts.csv", 2640):
        n, shown, right, val, ok = (
            int(row[k]) for k in ("n", "shown", "shown_right", "cal_n", "cal_correct")
        )
        if not 0 <= right <= shown <= n or int(row["eligible_profile"]) != int(
            val >= 2 and ok * 2 >= val
        ):
            raise ArithmeticError("Count or eligibility mismatch")
        name = tuple(row[k] for k in key) + (int(row["seed"]), row["person"])
        if name in raw:
            raise ValueError("Duplicate participant")
        raw[name] = (n, shown, right, shown - right)
    draws, diversity = {}, {}
    for row in read(root / "summary.csv", 40):
        a, m, policy = name = tuple(row[k] for k in key)
        obs = np.array(
            [
                raw[(*name, 0 if m == "weekday" else s, p)]
                for s, p in product(SEEDS, PEOPLE)
            ]
        )
        samples = w @ obs
        values = samples[:, 1:] / samples[:, :1]
        np.testing.assert_allclose(
            values[0], [float(row[k]) for k in RATES], atol=1e-12, rtol=0
        )
        if samples[0, 1]:
            np.testing.assert_allclose(
                float(row["precision"]), samples[0, 2] / samples[0, 1]
            )
        elif row["precision"]:
            raise ValueError("Precision should be undefined without a display")
        draws[name] = values
        if m == "independent":
            diversity[a + "/" + policy] = int(
                (obs[:, 1].reshape(7, 12).sum(0) > 0).sum()
            )
    intervals = read(root / "intervals.csv", 264)
    for r in intervals:
        k = tuple(r[t] for t in key)
        d = draws[k]
        if r["reference"]:
            d = d - draws[(*k[:2], r["reference"])]
        verify(r, d[:, RATES.index(r["metric"])])
    return {
        "independent_people_with_display": diversity,
        "id_intervals": len(intervals),
    }


def truth_and_events(data):
    y, events = [], []
    start = 181 * 24
    for i, person in enumerate(PEOPLE):
        d = data / "corpus" / "1101-v1" / "2033" / person
        with np.load(d / "truth.npz", allow_pickle=False) as f:
            y.append(f["y"][start:].astype(bool))
        for e in json.loads((d / "episodes.json").read_text(encoding="utf-8")):
            if e["scale"] == 2 and e["start"] >= start:
                events.append((i, e["start"] - start, e["stop"] - start))
    return np.stack(y), events


def measure(y, pred, events):
    tp = (pred & y).sum(1)
    denom = pred.sum(1) + y.sum(1)
    f = np.divide(2 * tp, denom, out=np.zeros_like(tp, float), where=denom != 0)
    clear = ~y.any(2)
    any_fp = (pred.any(2) & clear).sum(1) / clear.sum(1)
    long_fp = (pred[:, :, 2] & ~y[:, :, 2]).sum(1) / (~y[:, :, 2]).sum(1)
    delay, early, fresh, prior = [], [], [], []
    for i, start, stop in events:
        window = pred[i, start:stop, 2]
        hits = np.where(window)[0]
        delay.append(int(hits[0] + 1) if hits.size else stop - start)
        early.append(window[:24].any())
        before = bool(start and pred[i, start - 1, 2])
        first_day = window[:24]
        fresh.append((first_day & ~np.r_[before, first_day[:-1]]).any())
        prior.append(before)
    return np.column_stack((f, f.mean(1), any_fp, long_fp)), np.mean(
        [delay, early, fresh, prior], axis=1
    )


def duration(root, data, w):
    source = read(root / "seeds.csv", 132)
    records = {(r["rule"], r["method"], int(r["seed"])): r for r in source}
    y, events = truth_and_events(data)
    blocks, timing = {}, {}
    for m in METHODS:
        for s in trials(m):
            with np.load(root / "decisions" / f"{m}-{s}.npz", allow_pickle=False) as f:
                hit = np.unpackbits(f["flags"], axis=2, bitorder="little").astype(bool)
            if hit.shape != (len(RULES), *y.shape):
                raise ValueError("Wrong decision clock")
            for rule, pred in zip(RULES, hit, strict=True):
                scores, times = measure(y, pred, events)
                row = records[rule, m, s]
                np.testing.assert_allclose(
                    np.r_[scores.mean(0), times[:2], len(events)],
                    [
                        float(row[k])
                        for k in (*SCALES, "capped_h", "within24", "long_events")
                    ],
                    rtol=0,
                    atol=1e-12,
                )
                blocks[rule, m, s] = scores
                timing.setdefault((rule, m), []).append(times)
    draws = {}
    for r, m in product(RULES, METHODS):
        b = np.vstack([blocks[r, m, s if m != "weekday" else 0] for s in SEEDS])
        draws[r, m] = w @ b
    rows = read(root / "intervals.csv", 256)
    for row in rows:
        r, low, c = (row[k] for k in ("rule", "reference", "contrast"))
        m, _, other = c.partition("-")
        delta = draws[r, m]
        if other == "best":
            delta = delta - np.maximum.reduce(
                [draws[r, t] for t in ("single", "shared", "weekday")]
            )
        elif other:
            delta = delta - draws[r, other]
        elif low:
            delta = delta - draws[low, m]
        verify(row, delta[:, SCALES.index(row["scope"])])
    change = draws["blend", "independent"] - draws["raw", "independent"]
    return {
        "h1_intervals": len(rows),
        "h1_seed_rows": len(source),
        "long_incidents": len(events),
        "independent_long_timing": {
            r: dict(
                zip(
                    ("capped_h", "within24", "new_alarm_within24", "already_on"),
                    np.mean(timing[r, "independent"], axis=0),
                    strict=True,
                )
            )
            for r in RULES
        },
        "post_hoc_blend_minus_raw_estimate_lo_hi": {
            k: verify(None, change[:, i]) for i, k in enumerate(SCALES)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extras", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    draw = weights()
    report = {
        **confirmations(args.extras / "confirmation", draw),
        **duration(args.extras / "h1", args.data, draw),
    }
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
