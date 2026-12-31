"""Replay each response at its receipt time. No access to alarms or evaluation years."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from research.discovery_map import DiscoveryMap

from ..common import (
    CAL_END,
    DEV_END,
    FIT_END,
    PEOPLE,
    PROTOCOL,
    WARMUP,
    digest,
    load_npz,
    read_json,
    source_digest,
    verify_files,
    write_json,
)
from ..quality import dump_csv
from ..runtime import WIRE, accepted, timestamp

POLICIES = ("original", "original_live", "time", "context", "context_live")
REASONS = ("no_candidate", "low_validation", "few_days", "small_margin", "passed")
DIM = 32


def kernel(query, unit, hours, vectors, *, clock_only):
    """Weights use local time and this person's same-axis observation vectors."""
    angle = 2 * np.pi * (query - hours) / 24
    same = (hours // 24) % 7 == (query // 24) % 7
    power = 6.5 * (np.cos(angle) - 1)
    if not clock_only:
        power += 10 * (np.clip(vectors @ unit, -1, 1) - 1)
    return np.exp(power) * (1 + 2 * same)


class History:
    """Dictionary entries are allocated only when a confirmed ID enters memory."""

    def __init__(self, size):
        self.keys = {}
        self.when = np.empty(size, np.int64)
        self.vectors = np.empty((size, DIM))
        self.labels = np.empty(size, np.int64)
        self.n = 0

    def add(self, hour, vector, label):
        if self.n and hour <= self.when[self.n - 1]:
            raise ValueError("Anchors must be chronological")
        if label not in self.keys and len(self.keys) == DIM:
            raise ValueError("Outside the small synthetic ID vocabulary")
        self.labels[self.n] = self.keys.setdefault(label, len(self.keys))
        self.when[self.n] = hour
        self.vectors[self.n] = vector
        self.n += 1

    def encode(self, hour, vector, policy):
        if policy == "original":
            return vector
        times = self.when[: self.n]
        weight = kernel(
            hour, vector, times, self.vectors[: self.n], clock_only=policy == "time"
        )
        if hour < FIT_END:
            weight[times // 24 == hour // 24] = 0
        elif np.any(times >= hour):
            raise ValueError("Future anchor in personal memory")
        votes = np.bincount(self.labels[: self.n], weights=weight, minlength=DIM)
        if votes.sum() <= 0:
            raise ValueError("No independent training day")
        return np.sqrt(votes / votes.sum())


def reason(mapping, result, validation):
    candidate = result["candidate_id"]
    if candidate is None:
        return "no_candidate"
    node = mapping.nodes[candidate]
    if accepted(node, result["margin"], validation):
        return "passed"
    if validation["n"] < 2 or (validation["accuracy"] or 0) < 0.5:
        return "low_validation"
    if not node["confirmed"] or len(node["confirmed_days"]) < 2:
        return "few_days"
    return "small_margin"


def replay(data, axis, rule):
    if axis not in WIRE or rule not in POLICIES:
        raise ValueError("Unregistered axis or intervention")
    policy = rule.removesuffix("_live")
    online = rule != policy
    times = data["hour"]
    values = data["x"].astype(float)
    labels = data["label"]
    arrived = data["receipt"]
    cutoff = np.where(
        times < FIT_END, FIT_END, np.where(times < CAL_END, CAL_END, DEV_END)
    )
    if (
        not np.all((WARMUP <= times) & (times < DEV_END))
        or not np.all(np.diff(times) > 0)
        or np.any(arrived <= (times + 1) * 3600)
        or np.any(arrived >= cutoff * 3600)
        or np.any(np.isin(labels, ["", "moving", "unknown"]))
        or values.shape != (len(times), DIM)
        or not np.isfinite(values).all()
        or any(not label.startswith(WIRE[axis] + "_") for label in labels)
    ):
        raise ValueError("Invalid anchor or receipt time")
    if policy != "original":
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        if np.any(norms < 1e-8):
            raise ValueError("A zero vector cannot identify an activity")
        values /= norms
    train = np.flatnonzero(times < FIT_END)
    cal = np.flatnonzero((times >= FIT_END) & (times < CAL_END))
    dev = np.flatnonzero(times >= CAL_END)
    history = History(len(values))
    mapping = DiscoveryMap(axis)
    for j in train:
        history.add(times[j], values[j], labels[j])
    for j in train:
        z = history.encode(times[j], values[j], policy)
        mapping.observe(z, timestamp(times[j]).isoformat(), str(labels[j]))
    correct = missing = 0
    for j in cal:
        z = history.encode(times[j], values[j], policy)
        candidate = mapping.predict(z)["candidate_id"]
        correct += int(candidate == labels[j])
        missing += int(candidate is None)
    if policy == "original":
        np.testing.assert_array_equal([len(cal), correct, missing], data["cal"])
    validation = {"n": len(cal), "accuracy": correct / len(cal) if len(cal) else None}
    counts = {
        "train": len(train),
        "cal_n": len(cal),
        "cal_correct": correct,
        "cal_missing": missing,
        "eligible_profile": int(len(cal) >= 2 and correct * 2 >= len(cal)),
        "n": len(dev),
        **dict.fromkeys(REASONS, 0),
        "passed_right": 0,
        "ready": 0,
        "shown": 0,
        "shown_right": 0,
        "added": 0,
    }
    trace = []
    queue = []
    for j in dev:
        # Rebuild the same chronological prefix even if later answers arrive first.
        while queue and arrived[queue[0][0]] < (times[j] + 1) * 3600:
            k, old = queue.pop(0)
            history.add(times[k], values[k], labels[k])
            mapping.observe(old, timestamp(times[k]).isoformat(), str(labels[k]))
            counts["added"] += 1
        z = history.encode(times[j], values[j], policy)
        result = mapping.predict(z)
        gate = reason(mapping, result, validation)
        ready = bool(data["ready"][j])
        show = ready and gate == "passed"
        trace.append((int(times[j]), result["candidate_id"], gate, show))
        # Only after making the decision do we consult the current reply.
        right = result["candidate_id"] == labels[j]
        counts[gate] += 1
        counts["passed_right"] += int(gate == "passed" and right)
        counts["ready"] += int(ready)
        counts["shown"] += int(show)
        counts["shown_right"] += int(show and right)
        if online:
            queue.append((j, z))
    if sum(counts[r] for r in REASONS) != len(dev):
        raise ArithmeticError("Incomplete gate accounting")
    return counts, trace


def score(dest):
    files = read_json(dest / "manifest.json")
    spec = read_json(dest / "source.json")
    if spec["plan"] != source_digest(spec["plan"]):
        raise ValueError("Different observation extraction")
    verify_files(dest, files)
    wanted = {
        f"{m}-{s}.npz"
        for m in ("single", "shared", "independent", "weekday")
        for s in ([0] if m == "weekday" else PROTOCOL["locked_seeds"])
    }
    if set(files) != wanted:
        raise ValueError("Incomplete v1 comparison")
    table = []
    for name in sorted(files):
        model, seed = name.removesuffix(".npz").split("-")
        arrays = load_npz(dest / name)
        seal = source_digest(("confirmation/replay.py", "runtime.py"))
        path = dest / "results" / (name + ".json")
        source = {"code": seal, "data": files[name]}
        if path.exists():
            record = read_json(path)
            if record["source"] != source:
                raise ValueError("Use the same playback code")
            trial = record["counts"]
        else:
            trial = []
            for pid in PEOPLE:
                for axis in WIRE:
                    key = pid + "_" + axis + "_"
                    data = {
                        k.removeprefix(key): v
                        for k, v in arrays.items()
                        if k.startswith(key)
                    }
                    for policy in POLICIES:
                        counts, _ = replay(data, axis, policy)
                        trial.append(
                            {
                                "method": model,
                                "seed": int(seed),
                                "person": pid,
                                "axis": axis,
                                "policy": policy,
                                **counts,
                            }
                        )
            write_json(path, {"source": source, "counts": trial}, exclusive=True)
        print(name, "complete", flush=True)
        table.extend(trial)
    # Stable columns on fresh and resumed jobs.
    order = ("method", "seed", "person", "axis", "policy")
    columns = (*order, *sorted(set(table[0]) - set(order)))
    output = dest / "counts.csv"
    dump_csv(output, [{k: row[k] for k in columns} for row in table])
    print(len(table), digest(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    score(parser.parse_args().directory)
