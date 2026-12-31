"""Check the P1 tables against raw development arrays, using only NumPy."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .. import extras_audit as audit

POLICIES = [("raw", "")] + [
    (k, c)
    for c in ("5", "10", "15", "20")
    for k in ("pooled", "each", "personal", "shrink")
]


def check(saved, values):
    np.testing.assert_allclose(
        [float(saved[k]) for k in values], list(values.values()), rtol=0, atol=1e-12
    )


def verify(root, cache, result):
    source = audit.read(result / "seeds.csv", 17 * 22)
    detail = audit.read(result / "people.csv", 17 * 22 * 12)
    seeds = {(r["rule"], r["cap"], r["method"], int(r["seed"])): r for r in source}
    by_id = {
        (r["rule"], r["cap"], r["method"], int(r["seed"]), r["person"]): r
        for r in detail
    }
    y, events = audit.truth_and_events(root)
    cal = []
    for person in audit.PEOPLE:
        path = root / "corpus" / "1101-v1" / "2033" / person / "truth.npz"
        with np.load(path, allow_pickle=False) as data:
            cal.append(data["y"][:4344].astype(bool))
    cal = np.stack(cal)
    panel = {}
    for method in audit.METHODS:
        for seed in audit.trials(method):
            with np.load(cache / f"{method}-{seed}.npz", allow_pickle=False) as data:
                scores, prior = data["dev"], data["cal"]
            for policy, cap in POLICIES:
                key = (policy, cap, method, seed)
                records = [by_id[*key, pid] for pid in audit.PEOPLE]
                cuts = np.array(
                    [[r["cut_" + k] for k in audit.SCALES[:3]] for r in records],
                    np.float32,
                )
                pred = scores >= cuts[:, None, :]
                measured, timing = audit.measure(y, pred, events)
                calibration_hit = prior >= cuts[:, None, :]
                normal = cal.sum(2) == 0
                quiet_fpr = (normal & calibration_hit.any(2)).sum(1) / normal.sum(1)
                ratios = (
                    2
                    * (cal & calibration_hit).sum(1)
                    / np.maximum(1, cal.sum(1) + calibration_hit.sum(1))
                )
                original = np.column_stack((ratios, ratios.mean(1), quiet_fpr))
                if cap:
                    ceiling = (
                        original[:, 4].mean()
                        if policy == "pooled"
                        else original[:, 4].max()
                    )
                    if ceiling * 100 > int(cap) + 1e-10:
                        raise ValueError("Calibration constraint was violated")
                starts = np.diff(pred.any(2).astype(int), axis=1) == 1
                keep = y[:, 1:].sum(2) == 0
                per_k = 1000 * (starts & keep).sum(1) / keep.sum(1)
                for i, row in enumerate(records):
                    check(
                        row,
                        {
                            "fpr": measured[i, 4],
                            "new_per_1000": per_k[i],
                            "cal_macro": original[i, 3],
                            "cal_fpr": original[i, 4],
                        },
                    )
                    encoded = y[i].astype(int) * 2 + pred[i].astype(int)
                    for j, k in enumerate(audit.SCALES[:3]):
                        freq = np.bincount(encoded[:, j], minlength=4)
                        if list(freq) != [
                            int(row[k + "_" + label])
                            for label in ("tn", "fp", "fn", "tp")
                        ]:
                            raise ValueError(f"Counts changed at {key}/{i}/{j}")
                v = dict(zip(audit.SCALES[:4], measured.mean(0)[:4], strict=True))
                v.update(
                    fpr=measured[:, 4].mean(),
                    worst_fpr=measured[:, 4].max(),
                    new_per_1000=per_k.mean(),
                    events=len(events),
                    capped_h=timing[0],
                    within24=timing[1],
                    cal_macro=original[:, 3].mean(),
                    cal_fpr=original[:, 4].mean(),
                )
                if cap:
                    v["above"] = (measured[:, 4] * 100 > int(cap) + 1e-10).sum()
                check(seeds[key], v)
                panel[key] = measured[:, :4]
    weights = audit.weights()
    samples = {}
    for rule, cap in POLICIES:
        for method in audit.METHODS:
            rows = [
                panel[rule, cap, method, 0 if method == "weekday" else s]
                for s in audit.SEEDS
            ]
            samples[rule, cap, method] = weights @ np.vstack(rows)
    with (result / "intervals.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    comparisons = [
        (k, method)
        for k in POLICIES
        for method in (
            *audit.METHODS,
            "independent-single",
            "independent-shared",
            "independent-weekday",
            "independent-best",
        )
    ]
    comparisons += [
        ((r, c), m)
        for c in ("5", "10", "15", "20")
        for m in audit.METHODS
        for r in (
            "shrink-each",
            "personal-each",
            "shrink-personal",
            "each-pooled",
            "pooled-raw",
            "shrink-raw",
        )
    ]
    required = {
        (rule, cap, m, k) for (rule, cap), m in comparisons for k in audit.SCALES[:4]
    }
    if len(rows) != len(required):
        raise ValueError("Unexpected number of contrasts")
    for row in rows:
        rule, cap, m, k = (row[s] for s in ("rule", "cap", "contrast", "scope"))
        required.remove((rule, cap, m, k))
        if "-" in rule:
            a, b = rule.split("-")
            draws = samples[a, cap, m] - samples[b, cap if b != "raw" else "", m]
        elif m.startswith("independent-"):
            other = m.split("-")[1]
            reference = (
                np.maximum.reduce(
                    [samples[rule, cap, j] for j in ("single", "shared", "weekday")]
                )
                if other == "best"
                else samples[rule, cap, other]
            )
            draws = samples[rule, cap, "independent"] - reference
        else:
            draws = samples[rule, cap, m]
        audit.verify(row, draws[:, audit.SCALES.index(k)])
    return {
        "people": len(detail),
        "scores": len(source),
        "intervals": len(rows),
        "events_per_run": len(events),
        "dev_hours": int(y.shape[0] * y.shape[1]),
        "passed": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("prefix", "source", "reports"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    print(
        json.dumps(
            verify(args.prefix, args.source, args.reports), indent=2, sort_keys=True
        )
    )
