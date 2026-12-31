"""Build reusable text-only views. Never allocate a new multi-gigabyte sensor bank."""

from __future__ import annotations

import argparse
import fcntl
import tempfile
from pathlib import Path

import numpy as np

from research.data import TEXT_DIM

from .. import prepare
from ..common import (
    CAL_END,
    DEV_END,
    FIT_END,
    PEOPLE,
    digest,
    read_json,
    source_digest,
    utc,
    verify_files,
    write_json,
)
from ..encode import text_map
from ..gate_sharing.study import prefix
from ..quality import dump_csv
from ..windows import WindowBank
from . import text

SOURCES = (
    "message_content/PLAN.md",
    "message_content/text.py",
    "message_content/inputs.py",
    "message_content/__init__.py",
    *prepare.FEATURE_SOURCE,
)
SHAPE = (len(PEOPLE), DEV_END)
CHANNELS = ("micro", "hour", "day")


def create(root, path):
    files = prepare.features_dir(root)
    originals = {
        k: np.load(files / (k + ".npy"), mmap_mode="r", allow_pickle=False)
        for k in CHANNELS
    }
    metadata = read_json(files / "manifest.json")
    words = text_map(root)
    if metadata["source"]["text"] != digest(
        root / "vectors" / "1101-v1" / "prefix.npz"
    ):
        raise ValueError("Unmatched J1 text vectors")
    records = [text.commits(root, pid) for pid in PEOPLE]
    own = [text.training_set(k) for k in records]
    pool = set.union(*own)
    identities = {
        w: text.random_id(w) for w in sorted(set().union(*(set(v) for _, v in records)))
    }
    events = sum(len(bins) for bins, _ in records)

    def array(name, shape, dtype=np.float32):
        return np.lib.format.open_memmap(
            path / (name + ".npy"), mode="w+", dtype=dtype, shape=shape
        )

    indices = array("index", (*SHAPE, 12), np.int32)
    indices.fill(0)
    outputs = {}
    for rule in text.TYPES:
        if rule in ("sentence", "blank"):
            continue
        outputs[rule] = {
            k: array(
                rule + "_" + k,
                (events + 1, TEXT_DIM) if k == "micro" else (*SHAPE, TEXT_DIM),
            )
            for k in CHANNELS
        }
        outputs[rule]["micro"][0] = 0
    cursor = 1
    stats = []
    groups = np.zeros((len(PEOPLE), DEV_END - CAL_END), np.uint8)
    for person, ((bins, strings), pid) in enumerate(zip(records, PEOPLE, strict=True)):
        end = cursor + len(bins)
        indices[person].reshape(-1)[bins] = np.arange(cursor, end, dtype=np.int32)
        for rule, vectors in text.variants(bins, strings, words, identities):
            parts = text.views(bins, vectors, DEV_END)
            for k, x in zip(CHANNELS, parts, strict=True):
                if rule == "sentence":
                    original = originals[k][person, ..., -TEXT_DIM:]
                    if x.dtype != original.dtype or not np.array_equal(x, original):
                        raise ArithmeticError(
                            f"Different source representation for {pid} {k}"
                        )
                elif k == "micro":
                    outputs[rule][k][cursor:end] = x.reshape(-1, TEXT_DIM)[bins]
                else:
                    outputs[rule][k][person] = x
        cursor = end
        for part, lo, hi in (
            ("train", 0, FIT_END),
            ("cal", FIT_END, CAL_END),
            ("dev", CAL_END, DEV_END),
        ):
            keep = (bins >= lo * 12) & (bins < hi * 12)
            times, values = bins[keep] - lo * 12, strings[keep]
            label, seen = text.groups(times, values, own[person], pool, hi - lo)
            if part == "dev":
                groups[person] = label
            stats.append(
                {
                    "pid": pid,
                    "part": part,
                    "messages": len(values),
                    "unique": len(set(values)),
                    "hours": len(label),
                    "with_text": np.count_nonzero(label),
                    **{
                        "hours_" + k: np.sum(label == i)
                        for i, k in enumerate(text.GROUPS)
                    },
                    **{"messages_" + k: seen[k] for k in ("own", "other", "new")},
                }
            )
        print(utc(), "text features checked", pid, flush=True)
    if cursor != events + 1 or np.count_nonzero(indices) != events:
        raise ValueError("Overlapping session bins")
    indices.flush()
    for views in outputs.values():
        for data in views.values():
            data.flush()
    np.save(path / "dev_groups.npy", groups, allow_pickle=False)
    dump_csv(path / "recurrence.csv", stats)
    return {
        "events": events,
        "distinct": len(identities),
        "training_distinct": len(pool),
        "calibration_distinct": len(
            set().union(
                *(set(w[(t >= FIT_END * 12) & (t < CAL_END * 12)]) for t, w in records)
            )
        ),
        "development_distinct": len(
            set().union(*(set(w[t >= CAL_END * 12]) for t, w in records))
        ),
        "matched_channels": len(PEOPLE) * len(CHANNELS),
    }


def ready(root, dest):
    if root.is_relative_to(dest) or dest.is_relative_to(root):
        raise ValueError("Separate input and output paths required")
    spec = {"source": source_digest(SOURCES), "prefix": prefix(root)}
    dest.mkdir(exist_ok=True, parents=True)
    cache = dest / "inputs"
    with (dest / "prepare.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if not cache.exists():
            if any(p.name != "prepare.lock" for p in dest.iterdir()):
                raise ValueError("Prepare J1 in a new output directory")
            with tempfile.TemporaryDirectory(dir=dest) as temp:
                stage = Path(temp) / "prepared"
                stage.mkdir()
                audit = create(root, stage)
                files = {p.name: digest(p) for p in stage.iterdir()}
                write_json(
                    stage / "manifest.json",
                    {"spec": spec, "files": files, "audit": audit},
                )
                stage.rename(cache)
        data = read_json(cache / "manifest.json")
        if data["spec"] != spec:
            raise ValueError("Wrong J1 inputs or code")
        verify_files(cache, data["files"])
        return data


class Substitute:
    """Replace the text channels after slicing, before the worker sees a sample."""

    def __init__(self, source, values=None, index=None):
        self.source = source
        self.shape = source.shape
        self.index = index
        self.values = values
        if index is not None and (values is None or index.shape != self.shape[:-1]):
            raise ValueError("Incorrect event index")
        if values is not None and (
            values.shape[-1] != TEXT_DIM
            or (index is None and values.shape[:-1] != self.shape[:-1])
        ):
            raise ValueError("Incorrect alternate text shape")

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) != 2:
            raise IndexError("J1 requires person and time indices")
        out = self.source[key]
        if not out.flags.writeable or np.shares_memory(out, self.source):
            out = out.copy()
        out[..., -TEXT_DIM:] = (
            0
            if self.values is None
            else self.values[self.index[key] if self.index is not None else key]
        )
        return out


def apply(bank, rule, case):
    if (
        rule not in text.TYPES
        or bank.base
        or not bank.windows.text
        or bank.windows.residual
        or bank.windows.micro_hours != 1
    ):
        raise ValueError("Use a prefix-only r39 bank")
    if rule == "sentence":
        return bank

    def load(key):
        return np.load(case / (key + ".npy"), mmap_mode="r", allow_pickle=False)

    def patch(k, original):
        if rule == "blank":
            return Substitute(original)
        return Substitute(
            original, load(rule + "_" + k), load("index") if k == "micro" else None
        )

    bank.micro = patch("micro", bank.micro)
    bank.source = {k: patch(k, v) for k, v in bank.source.items()}
    return bank


def make_bank(root, windows, dest, rule):
    return apply(WindowBank(root, windows), rule, dest / "inputs")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    data = ready(a.root.resolve(), a.dest.resolve())
    print(utc(), data["audit"], flush=True)


if __name__ == "__main__":
    main()
