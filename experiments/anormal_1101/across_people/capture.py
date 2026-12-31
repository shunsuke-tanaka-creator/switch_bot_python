"""Export V1 r39 decisions for both routes without changing prior files or reading labels."""

from __future__ import annotations

import argparse
import hashlib
import tempfile
from pathlib import Path

import numpy as np

from ..common import VERSION, digest, read_json, source_digest, verify_files, write_json
from ..runtime import Engine
from ..trial import save_predictions
from ..windows import WindowBank
from . import HERE, PLAN, arms, identifiers


def fingerprint(value):
    contiguous = np.ascontiguousarray(value)
    if (
        contiguous.shape != (12, 8760, 3)
        or contiguous.dtype != np.float32
        or not (np.isfinite(contiguous) & (contiguous >= 0) & (contiguous <= 1)).all()
    ):
        raise ValueError("Probability matrix must be finite and complete")
    return hashlib.sha256(contiguous).hexdigest()


def inputs(root, view, work, selection, registered):
    """Expose observations only. Keep the old input and output trees read-only."""
    for area in ("features", "rhythm"):
        for part in ("prefix", "replication"):
            rel = Path(area) / VERSION / part / "observed"
            src = view / rel
            manifest = src / "manifest.json"
            if digest(manifest) != digest(root / rel / "manifest.json"):
                raise ValueError("Input manifest differs from the first experiment")
            if area == "features":
                expected = (
                    selection["frozen_files"][(rel / "manifest.json").as_posix()]
                    if part == "prefix"
                    else registered
                )
                if digest(manifest) != expected:
                    raise ValueError("Unregistered feature inputs")
            files = read_json(manifest)["files"]
            if part == "prefix":
                files = {
                    key: files[key]
                    for key in ("hour.npy", "day.npy", "catalog.json")
                    if key in files
                }
                if area == "rhythm":
                    for k, w in files.items():
                        if selection["frozen_files"][(rel / k).as_posix()] != w:
                            raise ValueError("Different prior rhythm inputs")
            verify_files(src, files)
            dest = work / rel
            dest.mkdir(parents=True, exist_ok=False)
            for key in [*files, "manifest.json"]:
                if Path(key).name != key or key.endswith(".npz"):
                    raise ValueError("Expected observation-only features")
                (dest / key).symlink_to((src / key).resolve(strict=True))


def trace(root, selection):
    stamp = digest(root / "selection.json")
    if (
        stamp != digest(HERE.parent / "reports/selection.json")
        or not selection["complete"]
        or selection["version"] != VERSION
    ):
        raise ValueError("Use the original frozen V1 selection")
    if source_digest(selection["source"]) != selection["source"]:
        raise ValueError("Changed published prediction implementation")
    jobs = [
        row
        for row in selection["jobs"]
        if row["variant"] == "r39" and "comparisons" in row["groups"]
    ]
    by_arm = {(a["method"], a["seed"]): a for a in jobs}
    if len(jobs) != 10 or set(by_arm) != set(arms("r39")):
        raise ValueError("Incomplete comparison roster")
    index = root / "predictions" / VERSION / "index.json"
    registered = read_json(index)
    if registered["selection"] != stamp:
        raise ValueError("Prediction index belongs to another selection")
    return stamp, by_arm, registered["files"]


def saved(root, files, stamp, part, key, job):
    folder = root / "predictions" / VERSION
    method, seed = key
    stem = Path(part) / "observed" / "r39" / method / f"s{seed}"
    meta = stem.with_suffix(".json")
    path = stem.with_suffix(".npz")
    verify_files(folder, {str(p): files[str(p)] for p in (meta, path)})
    info = read_json(folder / meta)
    source = info["source"]
    if (
        source["branch"] != part
        or source["condition"] != "observed"
        or source["selection"] != stamp
        or source["threshold"] != job["threshold"]
        or source["weights"] != job["sha256"]
        or info["sha256"] != files[str(path)]
    ):
        raise ValueError("Inconsistent original forecast")
    with np.load(folder / path, allow_pickle=False) as z:
        return z["prob"], source["features"]


def predict(work, root, dest, key, job, selection, features):
    method, seed = key
    folder = root / "runs/r39" / method / f"s{seed}"
    for name in (
        "settings.json",
        "result.json",
        "statistics.npz" if method == "weekday" else "best.pt",
    ):
        file = folder / name
        if digest(file) != selection["frozen_files"][file.relative_to(root).as_posix()]:
            raise ValueError("Weight or specification changed")
    engine = Engine(folder)
    if (
        engine.result["sha256"] != job["sha256"]
        or engine.cut.tolist() != job["threshold"]
    ):
        raise ValueError("Do not select new thresholds")
    model = f"{method}-{seed}"
    cache = dest / (model + ".npz")
    proof = dest / (model + ".json")
    source = {
        "weights": job["sha256"],
        "features": features,
        "threshold": job["threshold"],
        "method": method,
        "seed": seed,
    }
    if proof.exists():
        receipt = read_json(proof)
        if receipt["source"] != source or digest(cache) != receipt["archive"]:
            raise ValueError("Scratch prediction is from another run")
        with np.load(cache, allow_pickle=False) as z:
            result = z["prob"]
        if fingerprint(result) != receipt["probabilities"]:
            raise ValueError("Stale probability cache")
        return result
    bank = WindowBank(work, engine.windows, "replication", "observed")
    result, _ = engine.predict(bank, "replication")
    probabilities = result["prob"]
    signature = fingerprint(probabilities)
    save_predictions(cache, {"prob": probabilities})
    write_json(
        proof,
        {"source": source, "probabilities": signature, "archive": digest(cache)},
        exclusive=True,
    )
    print(model, signature[:12], flush=True)
    return probabilities


def capture(root, view, dest):
    if root == dest or root in dest.parents or view == dest or view in dest.parents:
        raise ValueError("Use an output folder outside the earlier studies")
    selection = read_json(root / "selection.json")
    stamp, jobs, files = trace(root, selection)
    cache = dest / "replay-r39"
    cache.mkdir(parents=True, exist_ok=True)
    receipt = {
        "selection": stamp,
        "plan": digest(HERE / "plan.json"),
        "index": digest(root / "predictions" / VERSION / "index.json"),
        "files": {},
        "probabilities": {},
    }
    for part in PLAN["parts"]:
        names = []
        flags = []
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            work = Path(tmp)
            comparison = {}
            references = set()
            for key in arms("r39"):
                if part == "test" or key[0] == "independent":
                    comparison[key], origin = saved(
                        root, files, stamp, part, key, jobs[key]
                    )
                    references.add(origin)
            (features,) = references
            if part == "replication":
                inputs(root, view, work, selection, features)
            for key in arms("r39"):
                job = jobs[key]
                name = "-".join(map(str, key))
                if part == "test":
                    raw = comparison[key]
                else:
                    raw = predict(work, root, cache, key, job, selection, features)
                    if key in comparison:
                        np.testing.assert_array_equal(raw, comparison[key])
                receipt["probabilities"][part + "-" + name] = {
                    "sha256": fingerprint(raw),
                    "previous": key in comparison,
                    "recomputed": part == "replication",
                }
                flags.append(raw >= np.asarray(job["threshold"], np.float32))
                names.append(name)
        file = dest / f"r39-{part}.npz"
        fields = {
            "names": np.asarray(names),
            "people": np.asarray(identifiers(VERSION)),
            "flags": np.packbits(np.stack(flags), axis=2, bitorder="little"),
        }
        if not file.exists():
            save_predictions(file, fields)
        with np.load(file, allow_pickle=False) as data:
            for key, v in fields.items():
                np.testing.assert_array_equal(data[key], v)
        receipt["files"][file.name] = digest(file)
    record = dest / "capture.json"
    if not record.exists():
        write_json(record, receipt, exclusive=True)
    elif read_json(record) != receipt:
        raise ValueError("A different comparison was already captured")
    print("captured", digest(record), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--inputs", type=Path)
    a = p.parse_args()
    capture(
        a.original.resolve(),
        (a.inputs or a.original).resolve(),
        a.destination.resolve(),
    )
