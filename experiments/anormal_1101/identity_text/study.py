"""Validate the old anchors, learn the per-person ID posterior and replay the I1 checks."""

from __future__ import annotations

import argparse
import copy
import hashlib
from collections import deque
from pathlib import Path

import numpy as np

from research.discovery_map import DiscoveryMap

from .. import trial
from ..common import (
    CAL_END,
    DEV_END,
    FIT_END,
    HERE,
    PEOPLE,
    WARMUP,
    digest,
    load_npz,
    read_json,
    source_digest,
    utc,
    verify_files,
    write_json,
)
from ..confirmation.replay import REASONS, reason
from ..features import COL, D
from ..prepare import features_dir
from ..runtime import WIRE, timestamp
from . import readout

FILES = (
    "identity_text/__init__.py",
    "identity_text/PLAN.md",
    "identity_text/readout.py",
    "identity_text/study.py",
    "confirmation/replay.py",
    "runtime.py",
    "features.py",
    "aggregate.py",
    "common.py",
)
OLD = HERE / "reports" / "confirmation"


def split(data, axis):
    t = data["hour"]
    labels = data["label"]
    when = data["receipt"]
    right = np.where(t < FIT_END, FIT_END, np.where(t < CAL_END, CAL_END, DEV_END))
    if (
        axis not in WIRE
        or not np.all((t >= WARMUP) & (t < DEV_END))
        or np.any(np.diff(t) <= 0)
        or np.any(when <= (t + 1) * 3600)
        or np.any(when >= right * 3600)
        or any(not label.startswith(WIRE[axis] + "_") for label in labels)
    ):
        raise ValueError("Unexpected participant history or response times")
    return (
        np.flatnonzero(t < FIT_END),
        np.flatnonzero((t >= FIT_END) & (t < CAL_END)),
        np.flatnonzero(t >= CAL_END),
    )


def train(data, axis, x, fit, cal):
    t = data["hour"]
    y = data["label"]
    bank, missing_day = readout.PersonalIDs.learn(x[fit], y[fit], t[fit] // 24)
    mapping = DiscoveryMap(axis)
    for point, j in zip(missing_day, fit, strict=True):
        mapping.observe(point, timestamp(t[j]).isoformat(), str(y[j]))
    correct = missing = 0
    for j in cal:
        point, _ = bank.predict(x[j])
        candidate = mapping.predict(point)["candidate_id"]
        correct += int(candidate == y[j])
        missing += int(candidate is None)
    return bank, mapping, correct, missing


def inspect(data, x, fitted, dev, ncal, ntrain, live):
    bank, mapping, correct, missing = fitted
    validation = {"n": ncal, "accuracy": correct / ncal if ncal else None}
    times, receipt = data["hour"], data["receipt"]
    queue = deque()
    added = 0
    traces = []
    for j in dev:
        cutoff = (times[j] + 1) * 3600
        # Apply original timestamps in order, just as in the previous confirmation replay.
        while queue and receipt[queue[0][0]] < cutoff:
            i, old = queue.popleft()
            answer = str(data["label"][i])
            mapping.observe(old, timestamp(times[i]).isoformat(), answer)
            bank.observe(x[i], answer)
            added += 1
        point, direct = bank.predict(x[j])
        result = mapping.predict(point)
        gate = reason(mapping, result, validation)
        ready = bool(data["ready"][j])
        show = gate == "passed" and ready
        # Never consult the current answer until after deciding.
        guess = result["candidate_id"]
        label = data["label"][j]
        traces.append(
            (
                int(times[j]),
                guess,
                gate,
                show,
                str(direct),
                int(guess == label),
                int(direct == label),
                bool(data["has"][j]),
                ready,
            )
        )
        if live:
            queue.append((j, point))
    counts = {
        "train": ntrain,
        "cal_n": ncal,
        "cal_correct": correct,
        "cal_missing": missing,
        "eligible_profile": int(ncal >= 2 and correct * 2 >= ncal),
        "added": added,
        "n": len(dev),
        "ready": sum(r[-1] for r in traces),
        **{k: sum(r[2] == k for r in traces) for k in REASONS},
        "passed_right": sum(r[5] for r in traces if r[2] == "passed"),
        "shown": sum(r[3] for r in traces),
        "shown_right": sum(r[5] for r in traces if r[3]),
    }
    groups = []
    for has in (True, False):
        rows = [r for r in traces if r[7] == has]
        groups.append(
            {
                "has_text": int(has),
                "n": len(rows),
                "shown": sum(r[3] for r in rows),
                "shown_right": sum(r[5] for r in rows if r[3]),
                "direct_right": sum(r[6] for r in rows),
            }
        )
    return counts, groups, traces


def per_axis(data, axis):
    fit, cal, dev = split(data, axis)
    for rule in readout.RULES[:-1]:
        x = readout.design(
            data["hour"],
            data["x"].astype(float),
            data["has"],
            data["text"].astype(float),
            rule,
        )
        fitted = train(data, axis, x, fit, cal)
        if rule == "message":
            yield (
                "fixed",
                inspect(data, x, copy.deepcopy(fitted), dev, len(cal), len(fit), False),
            )
        yield rule, inspect(data, x, fitted, dev, len(cal), len(fit), True)


def read(data, key):
    return {k[len(key) :]: v for k, v in data.items() if k.startswith(key)}


def anchors(row):
    h = hashlib.sha256()
    for k in ("hour", "ready", "receipt", "label"):
        h.update(row[k].tobytes())
    return np.frombuffer(h.digest(), dtype=np.uint8)


def extract(root, old):
    source = read_json(old / "source.json")
    folder = features_dir(root)
    if source["data"] != digest(folder / "manifest.json"):
        raise ValueError("Unexpected feature bank")
    verify_files(folder, read_json(folder / "manifest.json")["files"])
    hour = np.load(folder / "hour.npy", mmap_mode="r", allow_pickle=False)
    reference = load_npz(old / "independent-37.npz")
    table = {}
    for i, pid in enumerate(PEOPLE):
        for axis in WIRE:
            prefix = f"{pid}_{axis}_"
            row = read(reference, prefix)
            split(row, axis)
            values = hour[i, row["hour"]]
            table[prefix + "text"] = values[:, -readout.DIM :]
            table[prefix + "has"] = values[:, COL["text_chars"] + D] > 0
            table[prefix + "alignment"] = anchors(row)
    return table


def verify(old):
    for f in ("source.json", "manifest.json"):
        if digest(old / f) != digest(OLD / f):
            raise ValueError("Use the archived v1 confirmation materials")
    files = read_json(old / "manifest.json")
    if len(files) != 22:
        raise ValueError("Need all 22 original models")
    verify_files(old, files)
    return sorted(files)


def plan(old, dest):
    return {
        "manifest": digest(old / "manifest.json"),
        "text": digest(dest / "text.npz"),
        "source": source_digest(FILES),
        "baseline": digest(OLD / "counts.csv"),
        "map": digest(HERE.parents[1] / "research/discovery_map.py"),
    }


def evaluate(old, dest, filename):
    records = []
    method, number = Path(filename).stem.split("-")
    vectors = load_npz(old / filename)
    messages = load_npz(dest / "text.npz")
    for pid in PEOPLE:
        for axis in WIRE:
            prefix = f"{pid}_{axis}_"
            data = {**read(vectors, prefix), **read(messages, prefix)}
            np.testing.assert_array_equal(data["alignment"], anchors(data))
            for policy, (counts, groups, trace) in per_axis(data, axis):
                records.append(
                    {
                        "trial": {
                            "person": pid,
                            "axis": axis,
                            "policy": policy,
                            "method": method,
                            "seed": int(number),
                        },
                        "counts": counts,
                        "by_text": groups,
                        "trace": hashlib.sha256(repr(trace).encode()).hexdigest(),
                    }
                )
    return {"plan": digest(dest / "plan.json"), "records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchors", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    old, dest = args.anchors.resolve(), args.dest.resolve()
    files = verify(old)
    if old.is_relative_to(dest) or dest.is_relative_to(old):
        parser.error("Need a separate I1 destination")
    text = dest / "text.npz"
    controls = dest / "plan.json"
    if not text.is_file() and (
        args.prefix is None or args.replay or dest.exists() and any(dest.iterdir())
    ):
        parser.error("Use --prefix and an empty directory to extract I1 text")
    if not text.exists():
        dest.mkdir(parents=True, exist_ok=True)
        trial.save_predictions(text, extract(args.prefix, old))
    elif args.prefix is not None:
        expected = extract(args.prefix, old)
        cache = load_npz(text)
        if set(cache) != set(expected):
            raise ValueError("Different text inventory")
        for k in cache:
            np.testing.assert_array_equal(cache[k], expected[k])
    if not controls.exists() and not args.replay:
        write_json(controls, plan(old, dest), exclusive=True)
    if plan(old, dest) != read_json(controls):
        raise ValueError("Different I1 inputs or code")
    outputs = {}
    for f in files:
        path = dest / "trials" / (Path(f).stem + ".json")
        if args.replay:
            if read_json(path) != evaluate(old, dest, f):
                raise ArithmeticError("Different decisions or counts for " + f)
        elif not path.exists():
            write_json(path, evaluate(old, dest, f), exclusive=True)
        if read_json(path)["plan"] != digest(controls):
            raise ValueError("Mixed I1 trials")
        outputs[str(path.relative_to(dest))] = digest(path)
        print(utc(), f, "replayed" if args.replay else "complete", flush=True)
    index = dest / "inventory.json"
    if not index.exists() and not args.replay:
        write_json(index, outputs, exclusive=True)
    if outputs != read_json(index):
        raise ValueError("Different I1 result files")
    print(utc(), digest(index), flush=True)


if __name__ == "__main__":
    main()
