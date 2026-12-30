"""Commit every N1 forecast before scoring. Keep only one large input view on disk."""

from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .. import prepare, rhythm
from ..common import FINALS, VERSION, digest, read_json, utc, verify_files
from . import PLAN, data, development, prediction, selection, study
from . import training as tr

AUX = ("visibility.npy", "stress.npy", "fresh.npy")
ROOT_FILES = ("selection.json", "registered.json", "training.json", "trained.json")
ROOT_DIRS = ("checks", "corpus", "vectors", "runs", "development")


def branches():
    for part in FINALS:
        for condition in PLAN["conditions"][part]:
            yield part, condition


def cases(lock, part, condition):
    if (part, condition) not in branches():
        raise ValueError("Not a registered final-year branch")
    selected = set(development.finalists(lock["winners"]))
    return [
        (k, k in selected)
        for k in tr.roster()
        if condition == "observed" or k in selected
    ]


def dest(root, part, condition):
    if (part, condition) not in branches():
        raise ValueError("Unknown forecast condition")
    return root / "predictions" / part / condition


def view_files(root, part, condition):
    features = prepare.features_dir(root, part, condition)
    return [
        features / "manifest.json",
        rhythm.directory(root, part, condition) / "manifest.json",
        *(features / n for n in AUX),
    ]


def cache_views(work, target, part, condition, *, check):
    """Persist coverage masks for scoring, and both full-array manifests for replay."""
    files = {}
    for src in view_files(work, part, condition):
        name = src.relative_to(work)
        out = target / name
        value = digest(src)
        if check or out.exists():
            if not out.is_file() or digest(out) != value:
                raise ValueError("Different N1 final inputs")
        else:
            out.parent.mkdir(exist_ok=True, parents=True)
            os.link(src, out)
        files[str(name)] = value
    return files


@contextmanager
def only_inputs(base, folder):
    """The prediction bank sees immutable feature views. It needs no event ledger."""
    with tempfile.TemporaryDirectory(dir=folder) as name:
        view = Path(name)
        for area in ("features", "rhythm"):
            (view / area).symlink_to(
                (base / area).resolve(strict=True), target_is_directory=True
            )
        yield view


@contextmanager
def build_view(root, part, condition, *, replay=False):
    if (part, condition) not in branches():
        raise ValueError("Unknown branch")
    with tempfile.TemporaryDirectory(prefix="n1-inputs-", dir=root) as name:
        work = Path(name)
        for k in (*ROOT_FILES, *ROOT_DIRS):
            (work / k).symlink_to(root / k, target_is_directory=k in ROOT_DIRS)
        for area in ("features", "rhythm"):
            prefix = Path(area) / VERSION / "prefix"
            (work / prefix).parent.mkdir(parents=True)
            (work / prefix).symlink_to(root / prefix, target_is_directory=True)
        prepare.build(work, part, condition)
        folder = prepare.features_dir(work, part, condition)
        verify_files(folder, read_json(folder / "manifest.json")["files"])
        rhythm.build(work, part, condition)
        rhythm.verify(work, part, condition)
        cache_views(work, root / "coverage", part, condition, check=replay)
        with only_inputs(work, work) as view:
            yield view


def source(root, part, condition):
    base = root / "coverage"
    return {
        "part": part,
        "condition": condition,
        "selection": digest(root / "selection.json"),
        "corpus": digest(root / "checks/final/complete.json"),
        "policy": digest(root / "checks/final/policy.json"),
        "views": study.file_hashes(base, view_files(base, part, condition)),
    }


def verify_branch(root, lock, part, condition, *, arrays):
    target = dest(root, part, condition)
    roster = cases(lock, part, condition)
    src = source(root, part, condition)
    expected = {tuple(row["key"]): row for row in lock["models"]}
    files = []
    count = 0
    for key, screen in roster:
        obj = prediction.verify(target, key, src, screen, arrays=arrays)
        registered = expected[key]
        if (
            obj["weights"] != registered["weights"]
            or obj["cut"] != registered["cut"]
            or screen != registered["selected"]
        ):
            raise ValueError("A forecast did not use its frozen model")
        files.append(prediction.paths(target, key)[0])
        count += len(obj["values"])
    expected_names = {tr.task_name(k) for k, _ in roster}
    if {p.stem for p in target.glob("*.json")} != expected_names:
        raise ValueError("Unexpected N1 forecast record")
    if (
        arrays
        and {
            p.stem for p in target.glob("*.npz") if not p.name.endswith(".partial.npz")
        }
        != expected_names
    ):
        raise ValueError("Unexpected N1 forecast array")
    return {
        "input": src,
        "files": study.file_hashes(root, files),
        "predictions": len(files),
        "fields": count,
    }


def index(root, lock, *, arrays):
    overview = [verify_branch(root, lock, p, c, arrays=arrays) for p, c in branches()]
    count = sum(r["predictions"] for r in overview)
    fields = sum(r["fields"] for r in overview)
    if count != 308 or fields != 308 * 5 + 22 * 4 * 4:
        raise ValueError("Incomplete N1 forecast index")
    return {
        "version": VERSION,
        "predictions": count,
        "fields": fields,
        "branches": overview,
    }


def proof(root, *, arrays=True):
    lock = selection.verify(root, arrays=False)
    data.verify(root, final=True)
    expected = read_json(root / "predictions/index.json")
    if expected != index(root, lock, arrays=arrays):
        raise ValueError("Forecast index mismatch")
    return lock


def run(root, jobs):
    root = root.resolve()
    with study.named_lock(root / "locks/forecast.lock"):
        listing = root / "predictions/index.json"
        if listing.exists():
            proof(root)
            return
        lock = selection.verify(root, arrays=True)
        data.verify(root, final=True)
        for part, condition in branches():
            target = dest(root, part, condition)
            queue = cases(lock, part, condition)
            if all(prediction.paths(target, k)[0].is_file() for k, _ in queue):
                verify_branch(root, lock, part, condition, arrays=True)
                continue
            with build_view(root, part, condition) as work:
                src = source(root, part, condition)
                prediction.run(root, work, target, src, queue, jobs)
        data.save(listing, index(root, lock, arrays=True))
        print(utc(), "forecast index", digest(listing), flush=True)


def replay(root, jobs):
    """No development re-selection. Compare raw outputs, including those kept as hashes."""
    root = root.resolve()
    listing = root / "predictions/index.json"
    with study.named_lock(root / "locks/replay.lock"):
        lock = proof(root, arrays=False)
        study.validate(root, arrays=True)
        expected = read_json(listing)
        dev_keys = [(key, False) for key in tr.roster()]
        with only_inputs(root, root) as view:
            n = prediction.run(
                root,
                view,
                root / "development/values",
                development.source(digest(root / "trained.json")),
                dev_keys,
                jobs,
                replay=True,
            )
        total = 0
        for part, condition in branches():
            with build_view(root, part, condition, replay=True) as work:
                total += prediction.run(
                    root,
                    work,
                    dest(root, part, condition),
                    source(root, part, condition),
                    cases(lock, part, condition),
                    jobs,
                    replay=True,
                )
        if n != 132 or total != expected["predictions"]:
            raise ValueError("Incomplete replay")
        report = {
            "selection": digest(root / "selection.json"),
            "forecast_index": digest(listing),
            "development": n,
            "final": total,
            "fields": n * 5 + expected["fields"],
        }
        data.save(root / "replay.json", report)
        print(utc(), "replayed", report, flush=True)
