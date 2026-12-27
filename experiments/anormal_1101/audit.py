"""Summarize balance, sensor availability, episode support and text re-use without predictions."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .common import (
    CLOCK,
    FINALS,
    PEOPLE,
    PREFIX,
    PROFILES,
    VERSION,
    corpus,
    load_npz,
    write_json,
)
from .generate import require_lock
from .quality import dump_csv


def _unique_ratio(counter):
    return len(counter) / sum(counter.values())


def bucket_statistics(records):
    output = []
    for key in ("period", "pattern", "person", "month"):
        for level in sorted(set(item[key] for item in records)):
            rows = [item for item in records if item[key] == level]
            counts = {
                f: sum(row[f] for row in rows)
                for f in (
                    "hours",
                    "planned",
                    "no_phone",
                    "sessions",
                    "texts",
                    *CLOCK,
                    "normal",
                    "overlap",
                    "intentional_normal",
                )
            }
            fractions = {
                f + "_fraction": counts[f] / counts["hours"]
                for f in ("planned", "no_phone", *CLOCK, "normal", "overlap")
            }
            output.append(dict(group=key, level=level, **counts, **fractions))
    return output


def observations(folder, pattern, participant, split):
    t = load_npz(folder / "truth.npz")
    s = load_npz(folder / "stream.npz")
    y = t["y"]
    planned = t["planned"].repeat(24)
    month = t["month"].repeat(24)
    session = s["session_bin"] // 12
    committed = s["text"] != ""
    normal = ~y.any(1)
    rows = []
    for m in range(1, 13):
        active = month == m
        seen = active[session]
        rows.append(
            dict(
                person=participant,
                pattern=pattern,
                period=split,
                month=m,
                hours=int(active.sum()),
                planned=int(planned[active].sum()),
                no_phone=int(t["unobserved"][active].sum()),
                sessions=int(seen.sum()),
                texts=int((seen & committed).sum()),
                normal=int(normal[active].sum()),
                overlap=int((y[active].sum(1) > 1).sum()),
                intentional_normal=int((planned[active] & normal[active]).sum()),
                **dict(zip(CLOCK, map(int, y[active].sum(0)))),
            )
        )
    messages = Counter(s["text"][committed].tolist())
    breakdown = []
    hours = np.arange(len(y))
    fresh = np.isin(
        hours,
        session[
            ((s["session_bin"] + 1) * 300 - s["end_offset"] + s["receipt_lag"]) <= (session + 1) * 3600
        ],
    )
    for k, horizon in enumerate(CLOCK):
        for kind in range(4):
            mask = t["family"][:, k] == kind
            length = int(mask.sum())
            n = int((mask & ~np.r_[False, mask[:-1]]).sum())
            breakdown.append(
                dict(
                    person=participant,
                    pattern=pattern,
                    period=split,
                    horizon=horizon,
                    kind=kind,
                    hours=length,
                    episodes=n,
                    overlap=int((y[mask].sum(1) > 1).sum()),
                    absent_session=int((~fresh[mask]).sum()),
                    no_phone=int(t["unobserved"][mask].sum()),
                    planned=int(planned[mask].sum()),
                )
            )
    return rows, breakdown, messages


def sample_for_review(path, dest, seed):
    rng = np.random.default_rng(seed)
    with path.open(encoding="utf-8") as f:
        values = list(csv.DictReader(f))
    groups = defaultdict(list)
    for row in values:
        groups[(row["pid"], row["period"])].append(row)
    result = []
    for label, cluster in groups.items():
        first = cluster[int(rng.integers(len(cluster)))]
        other = [entry for entry in cluster if entry["task"] != first["task"]]
        result.extend([first, other[int(rng.integers(len(other)))]])
    dump_csv(dest, result)


def audit(root, finals=False):
    root = Path(root)
    if finals:
        require_lock(root)
    splits = FINALS if finals else PREFIX
    prior = set()
    if finals:
        for pid in PEOPLE:
            for year in PREFIX[:2]:
                with np.load(corpus(root, pid, year) / "stream.npz", allow_pickle=False) as z:
                    prior.update(z["text"].tolist())
    output = root / "checks" / ("final" if finals else "prefix")
    records = []
    events = []
    messages = {}
    for split in splits:
        for pid in PEOPLE:
            rows, details, words = observations(
                corpus(root, pid, split), PROFILES[pid].pattern, pid, split
            )
            records.extend(rows)
            events.extend(details)
            messages[(pid, split)] = words
            if split in PREFIX[:2]:
                prior.update(words)
    prior.discard("")
    split_size = Counter()
    long_strings = Counter()
    for key, counts in messages.items():
        split_size.update(counts.keys())
        long_strings.update({k: v for k, v in counts.items() if len(k) >= 28})
    wording = []
    for (pid, split), counts in messages.items():
        total = counts.total()
        repeat = sum(n for k, n in counts.items() if split_size[k] > 1)
        fresh = sum(n for k, n in counts.items() if k not in prior)
        chars = np.array(list(map(len, counts)))
        n = np.array(list(counts.values()))
        extra = [(len(k), v) for k, v in counts.items() if len(k) >= 28]
        wording.append(
            dict(
                person=pid,
                period=split,
                n=total,
                unique=len(counts),
                unique_fraction=_unique_ratio(counts),
                repeated_across_shards=repeat / total,
                median_length=int(np.median(np.repeat(chars, n))),
                p95_length=float(np.quantile(np.repeat(chars, n), 0.95)),
                unseen_in_train=fresh / total if split not in PREFIX[:2] else None,
                unique_over_27=len(extra) / sum(v for _, v in extra),
            )
        )
    table = bucket_statistics(records)
    dump_csv(output / "balance.csv", table)
    dump_csv(output / "coverage_by_family.csv", events)
    dump_csv(output / "text_stats.csv", wording)
    sample_for_review(output / "text-review.csv", output / "blind-sample.csv", 94029 if finals else 40786)
    moments = {}
    for group in ("person", "pattern", "month"):
        values = [r for r in table if r["group"] == group]
        moments[group] = {}
        for clock in CLOCK:
            fractions = [row[clock + "_fraction"] for row in values]
            moments[group][clock] = dict(
                min=min(fractions), max=max(fractions), sd=float(np.std(fractions, ddof=1))
            )
    metrics = dict(
        version=VERSION,
        periods=splits,
        min_events_in_person_year_family=min(e["episodes"] for e in events),
        events=sum(e["episodes"] for e in events),
        long_message_distinct=_unique_ratio(long_strings),
        ranges=moments,
    )
    write_json(output / "balance.json", metrics)
    print(metrics["min_events_in_person_year_family"], metrics["events"], moments["pattern"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    audit(args.root, args.final)
