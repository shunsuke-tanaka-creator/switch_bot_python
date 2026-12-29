"""Forecast every scheduled condition before opening evaluation outcomes.

Final-year labels are absent from the prediction views. The keys of every
view, including the ones eligible for reuse, are fixed by the sealed plan.
"""

from __future__ import annotations

import hashlib
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .. import prepare, rhythm
from ..common import (
    FINALS,
    HOURS,
    PEOPLE,
    VERSION,
    digest,
    read_json,
    utc,
    verify_files,
    write_json,
)
from ..quality import dump_csv
from ..runtime import Engine
from ..trial import save_predictions
from ..windows import WindowBank
from . import PLAN, calibration, readout, training, views


def cases():
    for arm in PLAN["training"]:
        for part in FINALS:
            for regime in PLAN["regimes"]:
                yield arm, part, regime


def location(root, key):
    if key not in set(cases()):
        raise ValueError("Unregistered evaluation condition")
    return root.joinpath("predictions", *key)


def reference(key):
    arm, part, regime = key
    if arm == "timely" and regime in ("all", "active"):
        return (arm, part, "changing")
    return key


@contextmanager
def test_view(root, prefix, key):
    """Attach a verified prefix in a fresh ephemeral directory for just one path."""
    arm, part, regime = key
    with tempfile.TemporaryDirectory(prefix="inference-", dir=root) as name:
        work = Path(name)
        # Original follow-up seal, including every model and calibrator.
        for filename in ("selection.json", "models", "registered.json"):
            (work / filename).symlink_to(root / filename)
        for folder in ("features", "rhythm", "corpus", "vectors"):
            existing = prefix / folder / VERSION
            dest = work / folder / VERSION
            dest.mkdir(parents=True)
            for child in existing.iterdir():
                (dest / child.name).symlink_to(
                    child, target_is_directory=child.is_dir()
                )
        availability = views.build_inputs(root, work, arm, part, regime)
        prepare.build(work, part)
        rhythm.build(work, part)
        checks = views.arrays(work, part)
        if not checks or any((work / "corpus" / VERSION / part).rglob("truth.npz")):
            raise ValueError("Incomplete or contaminated test input")
        yield work, availability, checks


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def pack(flags):
    """Bit order along the hour dimension. All participants and all three outcomes retained."""
    if flags.dtype != bool or flags.ndim != 4 or flags.shape[-1] != 3:
        raise ValueError("Invalid decision shape")
    return np.packbits(flags, axis=2, bitorder="little")


def unpack(packed, hours):
    if (
        packed.ndim != 4
        or packed.dtype != np.uint8
        or packed.shape[-1] != 3
        or hours <= 0
        or packed.shape[2] != (hours + 7) // 8
    ):
        raise ValueError("Invalid packed decisions")
    return np.unpackbits(packed, axis=2, bitorder="little", count=hours).astype(bool)


def _predict(args):
    root, work, key, task, source = args
    arm, part, _ = key
    path = location(root, key)
    name = training.name(task)
    record = path / (name + ".json")
    if record.exists():
        saved = read_json(record)
        if saved["source"] != source or saved["trial"] != name:
            raise ValueError("Changed prediction metadata")
        verify_files(path, saved["files"])
        return
    model = Engine(training.job_path(root, arm, task))
    bank = WindowBank(work, model.windows, part)
    p, original, timing = readout.predict(model, bank, part)
    rules = read_json(calibration.policy(root, arm, task))["policy"]
    flags = readout.decisions(p, rules)
    if flags.shape != (len(readout.READOUTS), len(PEOPLE), HOURS[part], 3):
        raise ValueError("Incomplete forecasts")
    np.testing.assert_array_equal(flags[0], original["prob"] >= model.cut)
    packed = pack(flags)
    np.testing.assert_array_equal(unpack(packed, HOURS[part]), flags)
    files = [path / (name + suffix) for suffix in (".npz", ".aux.npz")]
    save_predictions(files[0], {"flags": packed})
    save_predictions(files[1], {k: original[k] for k in ("ids", "ema")})
    result = {
        "trial": name,
        "source": source,
        "files": {p.name: digest(p) for p in files},
        "prob_sha256": sha(p),
        "raw_cut": model.cut.tolist(),
        "seconds": timing,
    }
    write_json(record, result, exclusive=True)
    print(utc(), *key, name, "complete", flush=True)


def source_for(root, key, seal):
    return {
        "case": list(key),
        "seal": seal,
        "final": digest(root / "checks/final/complete.json"),
    }


def verify_roster(dest, key, meta):
    expected = {"coverage.csv": digest(dest / "coverage.csv")}
    if reference(key) == key:
        for task in training.tasks():
            name = training.name(task)
            path = dest / (name + ".json")
            row = read_json(path)
            if (
                row["trial"] != name
                or row["source"] != dict(meta["origin"], arrays=meta["inputs"])
                or set(row["files"]) != {name + ".npz", name + ".aux.npz"}
                or len(row["prob_sha256"]) != 64
                or set(row["seconds"]) != {str(d) for d in readout.DAYS}
            ):
                raise ValueError("Incomplete or inconsistent trial metadata")
            expected[path.name] = digest(path)
            expected.update(row["files"])
    if expected != meta["files"]:
        raise ValueError("Unexpected prediction inventory")
    verify_files(dest, expected)


def verify_case(root, key, seal):
    dest = location(root, key)
    meta = read_json(dest / "manifest.json")
    if (
        meta["origin"] != source_for(root, key, seal)
        or meta["from"] != list(reference(key))
        or not meta["inputs"]
    ):
        raise ValueError("Evaluation case changed")
    verify_roster(dest, key, meta)
    if reference(key) != key:
        baseline = read_json(location(root, reference(key)) / "manifest.json")
        if meta["inputs"] != baseline["inputs"]:
            raise ValueError("Unsafe reuse of an alternative input")
    return meta


def forecast_case(root, prefix, key, seal, jobs):
    dest = location(root, key)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "manifest.json"
    if path.exists():
        verify_case(root, key, seal)
        return
    with test_view(root, prefix, key) as (work, available, checks):
        dump_csv(dest / "coverage.csv", available)
        source = source_for(root, key, seal)
        files = {"coverage.csv": digest(dest / "coverage.csv")}
        if reference(key) == key:
            identities = dict(source, arrays=checks)
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                requests = (
                    (root, work, key, task, identities) for task in training.tasks()
                )
                for _ in pool.map(_predict, requests):
                    pass
            for task in training.tasks():
                record = dest / (training.name(task) + ".json")
                prediction = read_json(record)
                files[record.name] = digest(record)
                files.update(prediction["files"])
        else:
            previous = verify_case(root, reference(key), seal)
            if previous["inputs"] != checks:
                raise ValueError(
                    "Predeclared invariance failed. Do not pool or report these predictions"
                )
            print(utc(), *key, "all input arrays verified equal", flush=True)
        verify_files(dest, files)
        write_json(
            path,
            {
                "origin": source,
                "from": list(reference(key)),
                "inputs": checks,
                "files": files,
            },
            exclusive=True,
        )


def verify_index(root, seal):
    paths = [location(root, case) / "manifest.json" for case in cases()]
    index = {str(p.relative_to(root)): digest(p) for p in paths}
    if read_json(root / "predictions" / "index.json") != index:
        raise ValueError("Forecast inventory does not match this study")
    for key in cases():
        verify_case(root, key, seal)


def run(root, jobs):
    from . import analysis

    seal = calibration.verify_seal(root)
    index = root / "predictions" / "index.json"
    if not index.exists():
        for arm in PLAN["training"]:
            with views.prefix(root, arm) as prefix:
                for key in cases():
                    if arm == key[0]:
                        forecast_case(root, prefix, key, seal, jobs)
        paths = [location(root, case) / "manifest.json" for case in cases()]
        write_json(
            index, {str(p.relative_to(root)): digest(p) for p in paths}, exclusive=True
        )
    verify_index(root, seal)
    print(utc(), "all follow-up forecasts verified", flush=True)
    analysis.score(root, seal)
