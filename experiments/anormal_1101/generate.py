"""Generate new shards exactly once. A development run cannot create a test shard."""

from __future__ import annotations

import argparse
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .answers import responses
from .common import (
    BRANCH_YEAR,
    FINALS,
    PEOPLE,
    PREFIX,
    PROFILES,
    PROTOCOL,
    VERSION,
    corpus,
    digest,
    read_json,
    source_digest,
    verify_files,
    write_json,
)
from .messages import FILES
from .scenario import simulate
from .sensors import generate_stream

GENERATOR = (
    "protocol.json",
    "assets/people.csv",
    *FILES,
    "common.py",
    "generate.py",
    "scenario.py",
    "sensors.py",
    "messages.py",
    "answers.py",
    "events.py",
)


def simulate_shard(pid, split, charge=0.92):
    person = PROFILES[pid]
    truth, cal, episodes = simulate(person, split)
    realised = {k: truth[k] for k in ("task", "place", "factors")}
    stream, audit = generate_stream(
        person, split, calendar=cal, month=truth["month"], initial_charge=charge, **realised
    )
    keyboard = responses(person, split, stream, **realised)
    truth.update(audit)
    return stream, keyboard, truth, episodes


def require_lock(root):
    """A procedural guard, not an access-control boundary."""
    lock = read_json(Path(root) / "selection.json")
    if lock["version"] != VERSION or not lock["complete"]:
        raise ValueError("Freeze model selection on the development years first")
    if lock["generator"] != source_digest(GENERATOR):
        raise ValueError("The generator changed after selection")
    verify_files(root, lock["frozen_files"])
    return lock


def _one_person(cfg):
    root, pid, finals = cfg
    sources = source_digest(GENERATOR)
    charge = 0.92
    prefix = []
    for split in PREFIX + (FINALS if finals else ()):
        folder = corpus(root, pid, split)
        metadata = dict(
            version=VERSION,
            year=BRANCH_YEAR[split],
            branch=split,
            participant=pid,
            seed=PROTOCOL["simulation_seeds"][split],
            source=sources,
            predecessor=prefix[-1] if prefix else None,
        )
        if folder.exists():
            manifest = read_json(folder / "manifest.json")
            if any(manifest.get(k) != v for k, v in metadata.items()):
                raise RuntimeError(f"Cannot overwrite or mix versions of {folder}")
            verify_files(folder, manifest["files"])
        else:
            if finals and split in PREFIX:
                raise ValueError("The final branch needs an existing development prefix")
            folder.parent.mkdir(parents=True, exist_ok=True)
            stream, keyboard, truth, events = simulate_shard(pid, split, charge)
            with tempfile.TemporaryDirectory(dir=folder.parent, prefix=f".{pid}-") as tmp:
                sub = Path(tmp) / "shard"
                sub.mkdir()
                for name, group in [("stream", stream), ("answers", keyboard), ("truth", truth)]:
                    np.savez_compressed(sub / (name + ".npz"), **group)
                write_json(sub / "episodes.json", events)
                files = {path.name: digest(path) for path in sub.iterdir()}
                manifest = dict(
                    metadata,
                    files=files,
                    hours=len(truth["y"]),
                    sessions=len(stream["text"]),
                    prompts=len(keyboard["hour"]),
                    end_charge=float(truth["last_charge"]),
                )
                write_json(sub / "manifest.json", manifest)
                os.rename(sub, folder)
        if split in PREFIX:
            prefix.append(digest(folder / "manifest.json"))
            charge = manifest["end_charge"]
    return pid


def build(root, *, finals=False, jobs=1):
    root = Path(root)
    if finals:
        require_lock(root)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for pid in pool.map(_one_person, ((root, p, finals) for p in PEOPLE)):
            print("verified", pid, flush=True)
    splits = FINALS if finals else PREFIX
    files = {
        str(path.relative_to(root)): digest(path)
        for pid in PEOPLE
        for s in splits
        for path in [corpus(root, pid, s) / "manifest.json"]
    }
    label = "final" if finals else "prefix"
    index = root / "corpus" / VERSION / (label + ".json")
    if index.exists():
        if read_json(index) != files:
            raise ValueError("Shard set changed under a frozen index")
    else:
        write_json(index, files, exclusive=True)
    return digest(index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    print(build(args.root, finals=args.final, jobs=args.jobs))


if __name__ == "__main__":
    main()
