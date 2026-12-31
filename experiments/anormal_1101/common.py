"""Versioned study constants, provenance, atomic writes and fail-closed checks."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
VERSION = PROTOCOL["dataset"]
PEOPLE = tuple(PROTOCOL["participants"])
PREFIX = ("2031", "2032", "2033")
FINALS = ("test", "replication")
SPLITS = PREFIX + FINALS
CLOCK = tuple(PROTOCOL["horizons"])
BRANCH_YEAR = {s: 2034 if s in FINALS else int(s) for s in SPLITS}
HOURS = {s: 24 * (366 if s == "2032" else 365) for s in SPLITS}
FIT_END = HOURS["2031"] + HOURS["2032"]
CAL_END = FIT_END + 181 * 24
DEV_END = FIT_END + HOURS["2033"]
WARMUP = PROTOCOL["lookback_warmup_days"] * 24


@dataclass(frozen=True)
class Person:
    pid: str
    pattern: str
    role: str
    work: str
    hobby: str
    wake: int
    start: int
    finish: int
    days: str
    remote: float
    ms: float
    error: float
    pace: float
    stride: float
    use: float
    voice: str
    biography: str


def read_people():
    with (HERE / "assets/people.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("wake", "start", "finish"):
            row[key] = int(row[key])
        for key in ("remote", "ms", "error", "pace", "stride", "use"):
            row[key] = float(row[key])
    if tuple(row["pid"] for row in rows) != PEOPLE:
        raise ValueError("Unknown synthetic participant or different ordering")
    return {row["pid"]: Person(**row) for row in rows}


PROFILES = read_people()


def rng_for(pid, split, channel):
    # Separate generators keep nuisance processes independent of label draws.
    return np.random.default_rng([PROTOCOL["simulation_seeds"][split], PEOPLE.index(pid), channel])


def corpus(root, pid, split):
    if pid not in PEOPLE or split not in SPLITS:
        raise ValueError("Only the registered synthetic identifiers and periods are allowed")
    return Path(root) / "corpus" / VERSION / split / pid


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def source_digest(names):
    return {str(n): digest(HERE / n) for n in names}


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        f.write(payload + "\n")
    try:
        if exclusive:
            os.link(f.name, path)
        else:
            os.replace(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def verify_files(root, manifest):
    for file, expected in manifest.items():
        if digest(Path(root) / file) != expected:
            raise ValueError(f"Checksum mismatch: {file}")


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}
