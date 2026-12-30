"""Describe realized Japanese exchanges and on-time text, without reading any target."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

from .. import wording
from ..common import FINALS, PREFIX, digest, read_json, verify_files, write_json
from ..quality import dump_csv
from . import PLAN, dialogues


def nearest_other(lines):
    """All other distinct positions in this list are candidates. Exclude only self."""
    if len(lines) < 2:
        raise ValueError("At least two messages are required")
    counts = CountVectorizer(analyzer=wording._tokens, binary=True, dtype=np.float64)
    vectors = normalize(counts.fit_transform(lines))
    out = np.zeros(len(lines))
    for i in range(0, len(lines), 128):
        scores = (vectors[i : i + 128] @ vectors.T).toarray()
        j = np.arange(len(scores))
        scores[j, i + j] = -1
        out[i : i + len(scores)] = scores.max(axis=1).clip(0, 1)
    return out


def distribution(values):
    labels = ["min", "p05", "median", "p95", "p99", "max"]
    return dict(
        zip(
            labels,
            np.quantile(values, [0, 0.05, 0.5, 0.95, 0.99, 1]).tolist(),
            strict=True,
        )
    )


def inventory(root, label):
    reg = read_json(root / "registered.json")
    if reg["plan"] != PLAN or reg["version"] != PLAN["version"]:
        raise ValueError("Different synthetic cohort")
    if label == "prefix":
        parts = PREFIX
    elif label == "final":
        lock = read_json(root / "selection.json")
        if lock["version"] != PLAN["version"] or not lock["complete"]:
            raise ValueError("Unsealed U1 study")
        parts = FINALS
    else:
        raise ValueError("Choose prefix or final")
    folder = root / "checks" / label
    manifest = read_json(folder / "policy.json")
    verify_files(folder, manifest["files"])
    with (folder / "conversations.csv").open(encoding="utf-8", newline="") as f:
        items = list(csv.DictReader(f))
    groups = defaultdict(list)
    for r in items:
        if r["person"] not in PLAN["participants"] or r["period"] not in parts:
            raise ValueError("Unexpected participant or period")
        groups[r["person"], r["period"]].append(r)
    eligible = manifest["counts"]
    if len(items) != eligible["realized"] or len(groups) != len(parts) * len(
        PLAN["participants"]
    ):
        raise ValueError("Incomplete set of observed releases")
    return groups


def gather(root, label):
    groups = inventory(root, label)
    ontime = []
    delays = []
    rows = []
    gaps = []
    released = []
    for (pid, part), entries in sorted(groups.items()):
        stream = root / "corpus" / PLAN["version"] / part / pid / "stream.npz"
        if (
            digest(stream)
            != read_json(stream.with_name("manifest.json"))["files"]["stream.npz"]
        ):
            raise ValueError("Unverified text source")
        with np.load(stream, allow_pickle=False) as z:
            text = z["text"]
            bins = z["session_bin"].astype(np.int64)
            lag = z["receipt_lag"]
            until = (bins // 12 + 1) * 3600 - ((bins + 1) * 300 - z["end_offset"])
        idx = np.array([int(e["session"]) for e in entries])
        np.testing.assert_array_equal(idx, np.flatnonzero(text != ""))
        np.testing.assert_array_equal(text[idx], [r["text"] for r in entries])
        np.testing.assert_array_equal(
            bins[idx] // 12,
            [(int(r["day"]) - 1) * 24 + int(r["hour"]) for r in entries],
        )
        arrived = lag[idx] <= until[idx]
        by_month = Counter(int(e["month"]) for e in entries)
        for month in range(1, 13):
            turns = [r for r in entries if int(r["month"]) == month]
            if [int(r["turn"]) for r in turns] != list(range(1, len(turns) + 1)):
                raise ValueError("Missing or out-of-order continuation")
            matched = [int(r["session"]) for r in turns]
            gaps.extend(np.diff(bins[matched] // 12).tolist())
        lines = text[idx].tolist()
        ontime.extend(text[idx[arrived]].tolist())
        delays.extend(lag[idx].tolist())
        released.extend(lines)
        topics = Counter(e["context"] for e in entries)
        rows.append(
            {
                "person": pid,
                "period": part,
                "released": len(entries),
                "on_time": int(arrived.sum()),
                "complete": sum(v == 4 for v in by_month.values()),
                "length_median": float(np.median([len(s) for s in lines])),
                **{k: topics[k] for k in dialogues.KINDS},
            }
        )
    return released, ontime, gaps, delays, rows


def material(lines):
    scores = nearest_other(lines)
    return {
        "messages": len(lines),
        "unique": len(set(lines)),
        "normalized_unique": len({dialogues.normalized(s) for s in lines}),
        "length": distribution([len(s) for s in lines]),
        "nearest_other": distribution(scores),
        "overlap_at_least_080": int((scores >= wording.MIN_SIMILARITY - 1e-6).sum()),
    }


def report(root, dest, label):
    if dest == root or root in dest.parents:
        raise ValueError("Keep supplementary diagnostics outside the study")
    released, ontime, gaps, delays, rows = gather(root, label)
    by_group = defaultdict(Counter)
    for row in rows:
        by_group[row["period"]].update(
            {
                k: row[k]
                for k in ("released", "on_time", "complete", "work", "hobby", "life")
            }
        )
    result = {
        "version": PLAN["version"],
        "partition": label,
        "registration": digest(root / "registered.json"),
        "release_table": digest(root / "checks" / label / "conversations.csv"),
        "offered": len(rows) * 48,
        "released": material(released),
        "on_time": material(ontime),
        "within_month_gap_hours": distribution(gaps),
        "lag_seconds": distribution(delays),
        "periods": dict(by_group),
    }
    if label == "prefix":
        # The authored corpus is registered before the first observation.
        result["authored"] = material(
            [t for item in dialogues.correspondence().values() for t in item]
        )
    else:
        other, timely, *_ = gather(root, "prefix")
        if set(released) & set(other) or set(timely) & set(ontime):
            raise ValueError("Unexpected repeated text across observations")
        result["all_released"] = material(other + released)
    # Reference for each query includes only messages delivered during the
    # training years. No samples are dropped for punctuation or short length.
    sets = {}
    for part in (*PREFIX[:2], *(FINALS if label == "final" else PREFIX[2:])):
        words = []
        for pid in PLAN["participants"]:
            stream = root / "corpus" / PLAN["version"] / part / pid / "stream.npz"
            with np.load(stream, allow_pickle=False) as z:
                words.extend(wording.messages(z)[1])
        sets[part] = words
    training = sets[PREFIX[0]] + sets[PREFIX[1]]
    for part in FINALS if label == "final" else PREFIX[2:]:
        values = wording.maximum_overlap(training, sets[part])
        if len(values) != by_group[part]["on_time"]:
            raise ValueError("Mismatched on-time counts")
        result["periods"][part]["max_vs_train"] = distribution(list(values.values()))
    dest.mkdir(exist_ok=True, parents=True)
    dump_csv(dest / "language-by-year.csv", rows)
    write_json(dest / "language.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("label", choices=("prefix", "final"))
    args = p.parse_args()
    stats = report(args.root.resolve(), args.output.resolve(), args.label)
    print(
        stats["version"],
        stats["partition"],
        stats["offered"],
        stats["released"]["messages"],
        stats["on_time"]["messages"],
    )
