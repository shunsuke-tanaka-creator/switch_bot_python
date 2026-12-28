"""Post-scoring diagnostic of false alerts when older matching hours included an event.

This is a retrospective stratification, never an input to the detectors. See docs/history.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .common import PEOPLE, PROTOCOL, VERSION, corpus, digest, read_json, verify_files
from .inference import _verify_archive, prediction_base
from .network import MODES
from .reference import SPAN, WEEK
from .scoring import save_rows
from .supplement import resampling

LAGS = {"r39": 1, "r40": 5, "r41": 49}
WIDTH = 28 * 24


def periods(long, count, first):
    """Two exclusive, retrospective masks. All 672 recent hours are long-negative."""
    x = np.asarray(long)
    offset = x.shape[-1] - count
    if (
        x.ndim != 2
        or x.dtype != bool
        or first not in LAGS.values()
        or count <= 0
        or offset < max((first + SPAN - 1) * WEEK, WIDTH - 1)
    ):
        raise ValueError("Missing or invalid preceding history")
    index = np.arange(offset, x.shape[1])
    total = np.pad(x.cumsum(1), ((0, 0), (1, 0)))
    clean = total[:, index + 1] == total[:, index + 1 - WIDTH]
    past = np.zeros_like(clean)
    for w in range(first, first + SPAN):
        past |= x[:, index - w * WEEK]
    return clean & past, clean & ~past


def compare(masks, flags, base, *, replicates=None):
    """Mean of within-person contrasts. Every cell uses the same set of supported people."""
    hit, clear = masks
    if (
        flags.ndim != 3
        or flags.shape != base.shape
        or flags.shape[1:] != hit.shape
        or clear.shape != hit.shape
        or (clear & hit).any()
        or any(x.dtype != bool for x in (hit, clear, flags, base))
    ):
        raise ValueError("Expected non-overlapping masks and binary decisions per seed")
    yes, no = hit.sum(1), clear.sum(1)
    supported = (yes > 0) & (no > 0)
    n = int(supported.sum())
    record = {
        "people": n,
        "seeds": len(flags),
        "past_hours": int(yes[supported].sum()),
        "clear_hours": int(no[supported].sum()),
        "rate_past": None,
        "reference_past": None,
        "rate_clear": None,
        "reference_clear": None,
        "effect": None,
        "lo": None,
        "hi": None,
    }
    if n:
        matrix = {}
        for choice, alarms in (("rate", flags), ("reference", base)):
            for name, mask in (("past", hit), ("clear", clear)):
                num = (alarms & mask).sum(2)[:, supported]
                key = f"{choice}_{name}"
                matrix[key] = num / mask.sum(1)[supported]
                record[key] = float(matrix[key].mean())
        delta = (
            matrix["rate_past"]
            - matrix["reference_past"]
            - (matrix["rate_clear"] - matrix["reference_clear"])
        )
        person, seed = resampling(
            n, len(flags), replicates or PROTOCOL["bootstrap"]["replicates"]
        )
        samples = np.einsum("bp,bs,sp->b", person, seed, delta, optimize=True)
        lo, hi = np.percentile(samples, [2.5, 97.5])
        record.update(effect=float(delta.mean()), lo=float(lo), hi=float(hi))
    detail = [
        {
            "person": PEOPLE[i],
            "paired": bool(supported[i]),
            "past_hours": int(yes[i]),
            "clear_hours": int(no[i]),
            **{
                name + "_" + key: int((alarms[:, i] & mask[i]).sum())
                for name, alarms in (("fired", flags), ("reference", base))
                for key, mask in (("past", hit), ("clear", clear))
            },
        }
        for i in range(len(supported))
    ]
    return record, detail


def values(root, part, name, method, seed, selection):
    folder = root / "runs" / name / method / f"s{seed}"
    info = read_json(folder / "result.json")
    if (info["variant"], info["method"], info["seed"]) != (name, method, seed):
        raise ValueError("Unexpected model")
    if part == "dev":
        file = folder / "dev.npz"
    else:
        job = selection[name, method, seed]
        if job["threshold"] != info["threshold"] or info["sha256"] != job["sha256"]:
            raise ValueError("Weights or calibration thresholds have changed")
        file = prediction_base(root, job, "test", "observed").with_suffix(".npz")
    with np.load(file, allow_pickle=False) as z:
        prob = z["prob"][:, :, 2]
    if not np.isfinite(prob).all():
        raise ValueError("Invalid probability")
    return prob >= np.float32(info["threshold"][2])


def run(root, part):
    selection = {}
    if part == "test":
        folder = root / "evaluation" / VERSION
        manifest = read_json(folder / "manifest.json")
        if manifest["source"]["selection"] != digest(root / "selection.json"):
            raise ValueError("Selection changed")
        verify_files(folder, manifest["files"])
        lock = _verify_archive(root)
        selection = {(j["variant"], j["method"], j["seed"]): j for j in lock["jobs"]}
        years, length = ("2032", "2033", "test"), 365 * 24
    elif part == "dev":
        years, length = ("2032", "2033"), 184 * 24
    else:
        raise ValueError("Unregistered comparison")

    def labels(person, year):
        with np.load(corpus(root, person, year) / "truth.npz", allow_pickle=False) as z:
            return z["y"][:, 2].astype(bool)

    truth = np.stack(
        [np.concatenate([labels(pid, s) for s in years]) for pid in PEOPLE]
    )
    masks = {name: periods(truth, length, lag) for name, lag in LAGS.items()}
    rows, individuals = [], []
    for method in MODES:
        seeds = [0] if method == "weekday" else PROTOCOL["development_seeds"]

        def decisions(name, method=method, seeds=seeds):
            return np.stack(
                [values(root, part, name, method, seed, selection) for seed in seeds]
            )

        base = decisions("r17")
        for name, periods_for_variant in masks.items():
            key = {"part": part, "method": method, "variant": name}
            record, detail = compare(periods_for_variant, decisions(name), base)
            rows.append({**key, **record})
            individuals.extend({**key, "seeds": len(seeds), **row} for row in detail)
    destination = root / "diagnostics"
    destination.mkdir(exist_ok=True, parents=True)
    save_rows(destination / f"history-{part}.csv", rows)
    save_rows(destination / f"history-{part}-people.csv", individuals)
    print(part, len(rows), "comparisons,", len(individuals), "person records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("part", choices=("dev", "test"))
    args = parser.parse_args()
    run(args.root, args.part)
