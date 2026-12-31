"""Build derived observation-only views of the independent cohort.

The original synthetic corpus is never opened for writing. All derived
observations and targets are under a new work directory. Only the prefix
can include training labels. Final-year truth is never copied to the views.
"""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .. import prepare, rhythm
from ..client_train import reduced
from ..common import (
    FINALS,
    PEOPLE,
    PREFIX,
    VERSION,
    corpus,
    digest,
    load_npz,
    read_json,
    source_digest,
    verify_files,
    write_json,
)
from ..quality import dump_csv
from . import PLAN
from .reports import observe


def base_dir(root, arm):
    if arm not in PLAN["training"] or VERSION != PLAN["version"]:
        raise ValueError("Use the registered follow-up workspace")
    return Path(root) / "models" / arm


def directory(root, arm):
    return base_dir(root, arm) / "derived"


def inputs(root, arm):
    return dict(
        arm=arm,
        registry=digest(root / "registered.json"),
        quality=digest(root / "checks/prefix/complete.json"),
        code=source_digest(
            (
                *prepare.FEATURE_SOURCE,
                "rhythm.py",
                "client_policy.py",
                "client_train.py",
                "cadence/views.py",
                "cadence/reports.py",
            )
        ),
    )


def filtered_questions(root, pid, periods):
    original = [(p, load_npz(corpus(root, pid, p) / "answers.npz")) for p in periods]
    for (p, q), (_, before) in zip(reduced(original), original, strict=True):
        yield (
            p,
            q,
            dict(
                opportunities=len(before["kind"]),
                displayed=len(q["kind"]),
                answered=int((before["response_s"] >= 0).sum()),
                visible_answers=int((q["response_s"] >= 0).sum()),
            ),
        )


def build_inputs(root, target, arm, part="prefix", regime=None):
    """One filtered prefix or one test path, with a shared question clock across New Year."""
    prefix = part == "prefix"
    if not prefix and part not in FINALS:
        raise ValueError("Unknown branch")
    periods = PREFIX if prefix else (*PREFIX, part)
    label = "prefix" if prefix else "final"
    source = root / "vectors" / VERSION
    text = read_json(source / (label + ".json"))
    if text["data"] != digest(root / "corpus" / VERSION / (label + ".json")):
        raise ValueError("Incorrect cohort for the vector cache")
    if text["sha256"] != digest(source / (label + ".npz")):
        raise ValueError("Changed vector cache")
    index = {}
    availability = []
    for pid in PEOPLE:
        for p, q, count in filtered_questions(root, pid, periods):
            dst = corpus(target, pid, p)
            if not prefix and p in PREFIX:
                # Future questionnaires cannot change the past display budget.
                previous = load_npz(dst / "answers.npz")
                for name in q:
                    np.testing.assert_array_equal(previous[name], q[name])
                continue
            src = corpus(root, pid, p)
            stream, counts = observe(load_npz(src / "stream.npz"), pid, p, arm, regime)
            dst.mkdir(parents=True)
            np.savez_compressed(dst / "stream.npz", **stream)
            np.savez_compressed(dst / "answers.npz", **q)
            if prefix:
                shutil.copyfile(src / "truth.npz", dst / "truth.npz")
                if (
                    digest(dst / "truth.npz")
                    != read_json(src / "manifest.json")["files"]["truth.npz"]
                ):
                    raise ValueError("Altered target")
            files = {f.name: digest(f) for f in dst.glob("*.npz")}
            manifest = dst / "manifest.json"
            write_json(
                manifest, dict(parent=digest(src / "manifest.json"), files=files)
            )
            index[str(manifest.relative_to(target))] = digest(manifest)
            availability.append(
                dict(
                    arm=arm,
                    regime=regime or "prefix",
                    part=p,
                    pid=pid,
                    **count,
                    **counts,
                )
            )
    listing = target / "corpus" / VERSION / (label + ".json")
    write_json(listing, index, exclusive=True)
    folder = target / "vectors" / VERSION
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / (label + ".npz"), folder / (label + ".npz"))
    write_json(
        folder / (label + ".json"), dict(text, data=digest(listing)), exclusive=True
    )
    return availability


def arrays(work, part="prefix"):
    """Checksums of the model inputs. Preserve date/period and clock in the manifest."""
    store = {}
    for directory in (prepare.features_dir, rhythm.directory):
        folder = directory(work, part)
        manifest = read_json(folder / "manifest.json")
        verify_files(folder, manifest["files"])
        for name, sha256 in manifest["files"].items():
            store[str((folder / name).relative_to(work))] = sha256
    return store


def _cache(work, base, relative):
    """Local optional cache. Regenerable, never a source of labels for a test."""
    with tempfile.TemporaryDirectory(dir=base) as temp:
        target = Path(temp) / "features.zip"
        with zipfile.ZipFile(
            target, "x", zipfile.ZIP_DEFLATED, compresslevel=1
        ) as packed:
            for key in relative:
                packed.write(work / key, key)
        target.replace(base / "features.zip")


def _restore(work, base, files):
    with zipfile.ZipFile(base / "features.zip") as packed:
        if sorted(packed.namelist()) != sorted(files):
            raise ValueError("Different cache inventory")
        for key in files:
            path = (work / key).resolve()
            if not path.is_relative_to(work) or path.exists():
                raise ValueError("Unexpected cache path")
            path.parent.mkdir(parents=True, exist_ok=True)
            with packed.open(key) as src, path.open("xb") as dest:
                shutil.copyfileobj(src, dest)
    verify_files(work, files)


@contextmanager
def prefix(root, arm, *, fitting=False):
    """Cache only compressed derived arrays; keep model and resume files across restarts."""
    base = base_dir(root, arm)
    derived = directory(root, arm)
    meta = derived / "manifest.json"
    origin = inputs(root, arm)
    if not meta.exists() and not fitting:
        raise ValueError("Fit and register the input transformation for this arm first")
    if fitting and (root / "selection.json").exists():
        raise ValueError("Only read access is allowed after the follow-up seal")
    derived.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="view-", dir=root) as name:
        work = Path(name).resolve()
        if fitting:
            for name in ("attempts", "runs"):
                dest = base / name
                if dest.is_symlink():
                    raise ValueError("Unexpected training location")
                dest.mkdir(exist_ok=True)
                (work / name).symlink_to(dest.resolve(), target_is_directory=True)
        if meta.exists():
            recorded = read_json(meta)
            if recorded["inputs"] != origin:
                raise ValueError("Changed observation recipe")
            verify_files(derived, recorded["evidence"])
            if (derived / "features.zip").is_file():
                _restore(work, derived, recorded["files"])
                yield work
                return
        summary = build_inputs(root, work, arm)
        prepare.build(work)
        rhythm.build(work)
        arrays(work)
        files = {
            str(f.relative_to(work)): digest(f)
            for folder in ("features", "rhythm", "vectors", "corpus")
            for f in sorted((work / folder).rglob("*"))
            if f.is_file() and f.suffix in {".json", ".npy", ".npz"}
        }
        if meta.exists():
            if files != recorded["files"]:
                raise ValueError("Transformed prefix is not reproducible")
        else:
            dump_csv(derived / "coverage.csv", summary)
            evidence = {"coverage.csv": digest(derived / "coverage.csv")}
            write_json(
                meta,
                dict(inputs=origin, files=files, evidence=evidence),
                exclusive=True,
            )
        if fitting:
            _cache(work, derived, files)
        yield work
