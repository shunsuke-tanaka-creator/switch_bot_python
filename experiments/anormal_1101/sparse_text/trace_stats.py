"""NumPy-only review of the predeclared U1 readout diagnostics on development data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "plan.json").read_text(encoding="utf-8"))
METRICS = ("macro", "short", "medium", "long")
OPS = ("full", "no_micro", "no_hour", "no_day", "no_adjustment", "no_query")
STREAMS = ("micro", "hour", "day")
STEPS = (12, 24, 28)
BOOTSTRAP = 5000
SEED = 202612302237


def keys():
    return itertools.product(
        PLAN["methods"][:3], PLAN["inputs"], PLAN["neural"][1:], PLAN["seeds"]
    )


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compare(y, flags):
    """Positive class F1 at each scale. All contrasts are full minus modified."""
    if (
        y.dtype != bool
        or flags.dtype != bool
        or flags.shape != (6, *y.shape)
        or y.shape[-1] != 3
    ):
        raise ValueError("Expected a binary decision grid with six versions")
    tp = (flags & y).sum(2)
    fp = flags.sum(2) - tp
    p = y.sum(1)
    f = 2 * tp / np.maximum(1, p + tp + fp)
    return np.concatenate((f.mean(axis=-1, keepdims=True), f), axis=-1), tp, fp


def validate_location(summary):
    if (
        summary.shape != (12, 3, 3)
        or not np.isfinite(summary).all()
        or (summary < -1e-7).any()
        or (summary[..., 0] > np.asarray(STEPS) - 1 + 1e-5).any()
        or (summary[..., 1:] > 1 + 1e-6).any()
    ):
        raise ValueError("Invalid lag or normalized attention summaries")


def decode(root, manifest, key):
    name = "-".join(map(str, key))
    meta = root / "records" / (name + ".json")
    path = meta.with_suffix(".npz")
    record = json.loads(meta.read_text(encoding="utf-8"))
    spec = record["source"]
    if (
        digest(meta) != manifest["files"][meta.name]
        or digest(path) != record["file"]
        or list(key) != spec["key"]
        or any(
            spec[k] != manifest[k]
            for k in ("version", "selection", "plan", "implementation")
        )
    ):
        raise ValueError("Changed development predictions or metadata")
    with np.load(path, allow_pickle=False) as z:
        packed = z["flags"]
        location = z["location"]
        hashes = z["probability_hashes"]
        if (
            packed.shape != (6, 12, 552, 3)
            or packed.dtype != np.uint8
            or hashes.shape != (6,)
            or hashes[0] != spec["baseline"]
            or any(len(x) != 64 for x in hashes)
        ):
            raise ValueError("Incomplete flags or different unperturbed scores")
        validate_location(location)
        return np.unpackbits(packed, axis=2, bitorder="little").astype(bool), location


def weight_matrix():
    rng = np.random.default_rng(SEED)

    def counts(n):
        idx = rng.integers(n, size=(BOOTSTRAP, n))
        group = n * np.arange(BOOTSTRAP)[:, None]
        return np.bincount((idx + group).ravel(), minlength=BOOTSTRAP * n).reshape(
            BOOTSTRAP, n
        )

    persons = counts(12)
    seeds = counts(7)
    return (seeds[:, :, None] * persons[:, None, :]).reshape(BOOTSTRAP, 84) / 84


def joint(panel, weights):
    """Input dimensions comparison, seed, person, measure. Family only includes macro."""
    if panel.shape != (60, 7, 12, 4) or weights.shape[1] != 84:
        raise ValueError("Expected matched 60-comparison family")
    mean = panel.mean(axis=(1, 2))
    draws = (weights @ panel.transpose(1, 2, 0, 3).reshape(84, -1)).reshape(
        len(weights), 60, 4
    )
    spread = np.abs(draws[..., 0] - mean[None, :, 0]).max(axis=1)
    critical = float(np.quantile(spread, 0.95))
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    return mean, lo, hi, critical


def rows(root, manifest, y):
    people = []
    location = []
    summaries = []
    cases = {}
    for key in keys():
        m, v, o, s = key
        group = {"method": m, "view": v, "reader": o}
        flags, stats = decode(root, manifest, key)
        f, tp, fp = compare(y, flags)
        name = "-".join(map(str, key))
        np.testing.assert_allclose(
            f[0].mean(axis=0), manifest["reference"][name], atol=1e-12, rtol=0
        )
        for j, p in enumerate(PLAN["participants"]):
            user = dict(group, seed=s, person=p)
            for i, stream in enumerate(STREAMS):
                location.append(
                    dict(
                        user,
                        stream=stream,
                        length=STEPS[i],
                        lag=stats[j, i, 0],
                        last=stats[j, i, 1],
                        entropy=stats[j, i, 2],
                    )
                )
            for i, action in enumerate(OPS):
                person = dict(user, action=action)
                person.update(zip(METRICS, f[i, j], strict=True))
                for k, h in enumerate(METRICS[1:]):
                    person["tp_" + h] = tp[i, j, k]
                    person["fp_" + h] = fp[i, j, k]
                people.append(person)
        for i, action in enumerate(OPS[1:], 1):
            spec = cases.setdefault((m, v, o, action), [])
            spec.append((f[0], f[i], tp[0] - tp[i], fp[0] - fp[i], stats))
    delta = []
    groups = []
    weights = []
    for (m, v, o, act), samples in cases.items():
        if len(samples) != 7:
            raise ValueError("Do not omit any seeds")
        orig, masked, dt, db, stats = map(np.stack, zip(*samples, strict=True))
        delta.append(orig - masked)
        base = {"method": m, "view": v, "reader": o}
        groups.append((dict(base, action=act), orig, masked, dt, db))
        if act == OPS[1]:
            for i, stream in enumerate(STREAMS):
                lag, last, entropy = stats[:, :, i].mean(axis=(0, 1))
                weights.append(
                    dict(
                        base,
                        stream=stream,
                        length=STEPS[i],
                        lag=lag,
                        last=last,
                        entropy=entropy,
                    )
                )
    mean, lower, upper, critical = joint(np.stack(delta), weight_matrix())
    for i, (label, orig, masked, dt, db) in enumerate(groups):
        for j, h in enumerate(METRICS):
            row = dict(
                label,
                metric=h,
                original=orig[:, :, j].mean(),
                modified=masked[:, :, j].mean(),
                delta=mean[i, j],
                lower=lower[i, j],
                upper=upper[i, j],
                simultaneous_lower="",
                simultaneous_upper="",
                tp_hours="",
                fp_hours="",
            )
            if j == 0:
                row.update(
                    simultaneous_lower=mean[i, j] - critical,
                    simultaneous_upper=mean[i, j] + critical,
                )
            else:
                row.update(
                    tp_hours=dt[:, :, j - 1].sum(axis=1).mean(),
                    fp_hours=db[:, :, j - 1].sum(axis=1).mean(),
                )
            summaries.append(row)
    return {
        "people": people,
        "attention": location,
        "effects": summaries,
        "location": weights,
    }, critical


def compute(root, out):
    if out == root or root in out.parents or out in root.parents:
        raise ValueError("Use a separate new results directory")
    source = root / "capture.json"
    record = json.loads(source.read_text(encoding="utf-8"))
    path = root / "development.npz"
    if (
        record["version"] != PLAN["version"]
        or record["plan"] != digest(HERE / "TRACE.md")
        or record["truth"] != digest(path)
        or len(record["files"]) != 84
        or len(record["reference"]) != 84
    ):
        raise ValueError("Incomplete diagnostic record")
    with np.load(path, allow_pickle=False) as z:
        raw = z["truth"]
        if (
            z["people"].tolist() != PLAN["participants"]
            or raw.shape != (12, 552, 3)
            or raw.dtype != np.uint8
        ):
            raise ValueError("Expected twelve full development periods")
        y = np.unpackbits(raw, axis=1, bitorder="little").astype(bool)
    tables, critical = rows(root, record, y)
    lengths = {k: len(v) for k, v in tables.items()}
    if lengths != {"people": 6048, "attention": 3024, "effects": 240, "location": 36}:
        raise ValueError("Incomplete intervention table")
    out.mkdir(exist_ok=False, parents=True)
    files = {}
    for name, data in tables.items():
        path = out / (name + ".csv")
        with path.open("x", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(data)
        files[path.name] = digest(path)
    proof = {
        "capture": digest(source),
        "version": PLAN["version"],
        "rows": lengths,
        "matched_probabilities": 84 * 3 * 52992,
        "selection": record["selection"],
        "hours_per_trial": 52992,
        "trials": 84,
        "macro_comparisons": 60,
        "critical": critical,
        "replications": BOOTSTRAP,
        "seed": SEED,
        "files": files,
        "numpy": np.__version__,
    }
    (out / "proof.json").write_text(
        json.dumps(proof, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return proof


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    report = compute(a.inputs.resolve(), a.output.resolve())
    print(report["rows"])
