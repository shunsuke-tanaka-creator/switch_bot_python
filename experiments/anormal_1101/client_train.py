"""Learn all four r39 models using sparse reports from day one.

Only the original prefix is accessible. Materialize a separate filtered
training view so trial.run, including its supervision and resume logic, is
unchanged. Never insert these models in the primary selection grid.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np

from . import prepare, rhythm
from .client_inputs import restrict_pulses
from .client_policy import visible_questions
from .common import (
    PEOPLE,
    PREFIX,
    PROTOCOL,
    VERSION,
    corpus,
    digest,
    load_npz,
    read_json,
    source_digest,
    verify_files,
    write_json,
)
from .network import MODES
from .reproduce import check_corpus, check_protocol
from .scoring import save_rows
from .sweep import grid, launch_jobs, recipe_file
from .trial import experiment_folder

DIR = "keyboard-aligned"
POLICY = "keyboard-aligned.json"
SEEDS = PROTOCOL["development_seeds"]
TRAIN_SOURCE = (
    "client_train.py",
    "client_policy.py",
    "client_inputs.py",
    "docs/client-aligned.md",
    "recipes/r39.json",
    "protocol.json",
    "prepare.py",
    "aggregate.py",
    "features.py",
    "answers.py",
    "reference.py",
    "windows.py",
    "rhythm.py",
    "network.py",
    "trial.py",
    "weekday.py",
)


def reduced(records):
    """Apply one ordered display schedule across years, independent of future replies."""
    q = prepare.join_questions(records)
    visible = visible_questions(q)
    first = 0
    for year, rows in records:
        last = first + len(rows["hour"])
        keep = visible[first:last]
        yield year, {k: v[keep] for k, v in rows.items()}
        first = last


def source(root):
    return {
        "recipe": source_digest(TRAIN_SOURCE),
        "prefix": digest(root / "corpus" / VERSION / "prefix.json"),
        "text": digest(root / "vectors" / VERSION / "prefix.json"),
    }


def materialize(root, temp, origin):
    """Create a derivative input view. Copy the exact registered detection targets."""
    index, counts = {}, []
    for pid in PEOPLE:
        records = [(s, load_npz(corpus(root, pid, s) / "answers.npz")) for s in PREFIX]
        for (year, q), (_, full) in zip(reduced(records), records, strict=True):
            initial = corpus(root, pid, year)
            dest = corpus(temp, pid, year)
            dest.mkdir(exist_ok=False, parents=True)
            s = load_npz(initial / "stream.npz")
            thin = restrict_pulses(s, 0)
            np.savez_compressed(dest / "answers.npz", **q)
            np.savez_compressed(dest / "stream.npz", **thin)
            shutil.copyfile(initial / "truth.npz", dest / "truth.npz")
            files = {p.name: digest(p) for p in dest.iterdir()}
            if (
                files["truth.npz"]
                != read_json(initial / "manifest.json")["files"]["truth.npz"]
            ):
                raise ValueError("Modified target")
            record = {
                "person": pid,
                "year": year,
                "opportunities": len(full["kind"]),
                "displayed": len(q["kind"]),
                "answered": int((full["response_s"] >= 0).sum()),
                "retained": int((q["response_s"] >= 0).sum()),
                "reports": int((s["heartbeat"] >= 0).sum()),
                "remaining": int((thin["heartbeat"] >= 0).sum()),
            }
            counts.append(record)
            manifest = dest / "manifest.json"
            write_json(
                manifest,
                {
                    "parent": digest(initial / "manifest.json"),
                    "view": DIR,
                    "files": files,
                    "summary": record,
                    "origin": origin,
                },
            )
            index[str(manifest.relative_to(temp))] = digest(manifest)
    target = temp / "corpus" / VERSION / "prefix.json"
    write_json(target, index)
    save_rows(temp / "availability.csv", counts)
    # Committed strings are unchanged, including those with no survey replies.
    original = root / "vectors" / VERSION
    meta = read_json(original / "prefix.json")
    if meta["data"] != origin["prefix"] or meta["sha256"] != digest(
        original / "prefix.npz"
    ):
        raise ValueError("Text cache mismatch")
    dest = temp / "vectors" / VERSION
    dest.mkdir(parents=True)
    shutil.copyfile(original / "prefix.npz", dest / "prefix.npz")
    write_json(
        dest / "prefix.json", {**meta, "data": digest(target), "parent": origin["text"]}
    )
    files = [
        "corpus/" + VERSION + "/prefix.json",
        "vectors/" + VERSION + "/prefix.json",
        "availability.csv",
    ]
    write_json(
        temp / "origin.json",
        {"source": origin, "files": {p: digest(temp / p) for p in files}},
    )


def training_view(root):
    check_protocol()
    check_corpus(root, "prefix")
    path = root / DIR
    origin = source(root)
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / "inputs"
            materialize(root, stage, origin)
            stage.rename(path)
    record = read_json(path / "origin.json")
    if record["source"] != origin:
        raise ValueError("Use an unmodified keyboard training view")
    verify_files(path, record["files"])
    check_corpus(path, "prefix")
    prepare.build(path)
    rhythm.build(path)
    rhythm.verify(path)
    return path


def run(root, jobs):
    if (
        (root / POLICY).exists()
        or (root / "selection.json").exists()
        or (root / "corpus" / VERSION / "final.json").exists()
    ):
        raise ValueError("Cannot make additional fits after the pre-test lock")
    path = training_view(root)
    tasks = list(grid([recipe_file("r39")], MODES, SEEDS))
    missing = []
    for item in tasks:
        _, variant, method, seed = item
        dest = experiment_folder(path, variant, method, seed)
        if not (dest / "result.json").is_file():
            missing.append(item)
        else:
            file = "statistics.npz" if method == "weekday" else "best.pt"
            if read_json(dest / "result.json")["sha256"] != digest(dest / file):
                raise ValueError("Invalid keyboard training checkpoint")
    print("registered", len(tasks), "remaining", len(missing), flush=True)
    launch_jobs(path, missing, jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    run(args.root, args.jobs)
