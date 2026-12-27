"""Consistency and leakage audits. Never estimates a model or changes the sample."""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

import numpy as np

from research.weather_mood import CLASSES

from .answers import AXES, KINDS, axis_catalog
from .common import (
    FINALS,
    HOURS,
    PEOPLE,
    PREFIX,
    PROFILES,
    VERSION,
    corpus,
    digest,
    load_npz,
    read_json,
    verify_files,
    write_json,
)
from .generate import GENERATOR, require_lock, source_digest
from .messages import read_threads
from .scenario import (
    BEHAVIORS,
    FAMILIES,
    HOME,
    MOVING,
    PLACES,
    SLEEP,
    TRAVEL,
    identity,
)

FORBIDDEN = re.compile(
    r"anormal|abnormal|異常検[出知]|シナリオ番号|合成データ|[{}／｜<>◯]|https?://|[\r\n]|[、,]$", re.I
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def inspect_shard(root, pid, split, random):
    path = corpus(root, pid, split)
    manifest = read_json(path / "manifest.json")
    require(manifest["source"] == source_digest(GENERATOR), "Generator changed")
    verify_files(path, manifest["files"])
    s, a, t = (load_npz(path / f"{name}.npz") for name in ("stream", "answers", "truth"))
    episodes = read_json(path / "episodes.json")
    hours = HOURS[split]
    days = hours // 24
    b, ptr = s["session_bin"], s["key_ptr"]
    expect = {
        "session_bin",
        "interval_ms",
        "key_ptr",
        "deletions",
        "text",
        "schedule_known",
        "calendar",
        "door",
        "room",
        "heartbeat",
        "periodic_lag",
        "end_offset",
        "receipt_lag",
        "metrics",
        "charging",
        "walk_bin",
    }
    require(set(s) == expect, "Unapproved channel or missing field")
    require(
        set(a) == {"hour", "shift", "kind", "scores", "choice", "received_s", "response_s"},
        "Invalid keyboard record",
    )
    require((np.diff(b) > 0).all() and 0 <= b[0] < b[-1] < hours * 12, "Unordered bin")
    require(len(ptr) == len(b) + 1 and ptr[0] == 0 and ptr[-1] == len(s["interval_ms"]), "Offsets")
    require((np.diff(ptr) > s["deletions"]).all() and (s["deletions"] >= 0).all(), "Deletes")
    gaps = s["interval_ms"]
    require((gaps[ptr[:-1]] == 0).all() and (gaps == 0).sum() == len(b) and gaps.min() >= 0, "Timing")
    require(
        (np.add.reduceat(gaps, ptr[:-1]) + (s["end_offset"].astype(np.int64) + 2) * 1000 < 300_000).all(),
        "Overlapping sessions",
    )
    require(s["receipt_lag"].min() >= 0 and s["periodic_lag"].min() >= 0, "Negative latency")
    require(s["periodic_lag"].shape == (hours * 12, 3), "Coverage span")
    for key in ("heartbeat", "room", "door"):
        require(len(s[key]) == hours * 12 and np.isin(s[key], [-1, 0, 1]).all(), key)
    require(
        not np.any((s["heartbeat"][b] == 0) | t["uncarried"][b // 12] | (t["task"][b // 12] == SLEEP)),
        "A key event was created while unavailable or asleep",
    )
    require(((t["task"] == TRAVEL) == (t["place"] == MOVING)).all(), "Movement/identity mismatch")
    require(
        np.isin(t["place"], range(len(PLACES))).all() and np.isin(t["task"], range(len(BEHAVIORS))).all(),
        "Unknown internal label",
    )
    cal = s["calendar"]
    require(
        cal.shape == (days, 4, 2)
        and np.all(
            ((cal[:, :, 0] < cal[:, :, 1]) & (cal[:, :, 0] >= 0) & (cal[:, :, 1] <= 24))
            | (cal == -1).all(2)
        ),
        "Calendar interval",
    )
    m = s["metrics"]
    require(m.shape == (len(b), 8) and np.nanmin(m) >= 0 and np.nanmax(m[:, 7]) <= 1, "Physical range")
    require(np.array_equal(np.isnan(m[:, 7]), s["charging"] < 0), "Charging without a measurement")
    require(np.isin(s["charging"], [-1, 0, 1]).all(), "Charging state")
    for j in range(4):
        keep = np.isfinite(m[:, j])
        require(not np.any((np.diff(m[keep, j]) < 0) & (np.diff(b[keep] // 288) == 0)), "Reset within day")
    ratio = m[:, 1] / np.maximum(1, m[:, 0])
    require(
        np.all(((ratio >= 0.42) & (ratio <= 1.03)) | (m[:, 0] == 0) | ~np.isfinite(ratio)),
        "Implausible cumulative stride",
    )
    require(not ((m[:, 0] == 0) & (m[:, 1] > 0)).any(), "Distance with no steps")
    require((s["walk_bin"][np.isfinite(m[:, 4])] <= b[np.isfinite(m[:, 4])]).all(), "Future walking data")
    earlier = (b + 1) * 300 - s["end_offset"] + s["receipt_lag"] <= (b // 12 + 1) * 3600
    # Door observations at a boundary are available only if the sensor was reporting.
    crossings = np.flatnonzero(np.diff((t["place"] == HOME).astype(int)) != 0) + 1
    around = s["door"][crossings[:, None] * 12 + np.arange(2)]
    require(np.all(np.any(around != 0, axis=1)), "Home transition without an open or a missing reading")
    received = a["received_s"]
    answered = a["response_s"] > 0
    require(
        np.all(received[answered] >= a["response_s"][answered]) and (received[~answered] == -1).all(),
        "Invalid response clock",
    )
    require((a["hour"] >= 0).all() and (a["hour"] < hours).all(), "Question clock")
    require(np.bincount(a["hour"] // 24).max() <= 7, "Question budget")
    require(np.bincount(a["hour"][np.isin(a["kind"], [2, 3])] // 24).max() <= 1, "Identity budget")
    require(
        not a["scores"][~answered].any() and (a["scores"] <= 5).all() and (a["scores"] >= 0).all(),
        "Questionnaire range",
    )
    require(np.isin(a["kind"], np.arange(len(KINDS))).all(), "Unknown question")
    ask = (a["hour"] + 1) * 3600 + a["shift"]
    require((np.diff(ask) > 0).all(), "Unordered question")
    last = (b + 1) * 300 - s["end_offset"] + s["receipt_lag"]
    for shift in (-600, 0):
        mask = a["shift"] == shift
        eligible = last <= (b // 12 + 1) * 3600 + shift
        require(np.isin(a["hour"][mask], b[eligible] // 12).all(), "No available keyboard session")
    require(not a["scores"][a["kind"] >= 2].any(), "Separate self-report channels")
    require(set(a["choice"][a["kind"] == 5]) <= set(CLASSES) | {""}, "Weather category")
    require(not np.any((a["choice"] != "") & ~answered), "Answer without a reply")
    for k, axis in enumerate(AXES):
        allowed = set(axis_catalog(pid, axis)) | {"", "unknown"}
        if axis == "place":
            allowed.add("moving")
        require(set(a["choice"][a["kind"] == k + 2]) <= allowed, "Cross-axis ID")
        selected = (a["kind"] == k + 2) & answered & (a["choice"] != "unknown")
        ids = [identity(pid, axis, j) for j in t[axis][a["hour"][selected]]]
        require(np.array_equal(a["choice"][selected], ids), "Confirmed ID is inconsistent with the moment")
    expected = np.zeros((hours, 3), bool)
    families = np.full((hours, 3), -1)
    bounds = ((1, 3), (4, 12), (360, 624))
    for e in episodes:
        lo, hi, k, f = e["start"], e["stop"], e["scale"], e["kind"]
        require(0 <= lo < hi <= hours and bounds[k][0] <= hi - lo <= bounds[k][1], "Episode duration")
        require(not expected[lo:hi, k].any(), "Overlapping within scale")
        require(e["name"] == FAMILIES.get(split, FAMILIES["prefix"])[k][f][0], "Scenario variant")
        expected[lo:hi, k] = True
        families[lo:hi, k] = f
    require(
        np.array_equal(t["y"], expected) and np.array_equal(t["family"], families),
        "Truth does not match the intervention ledger",
    )
    require(not np.any(expected[:, 0] & (t["task"] == SLEEP)), "Asleep at short shock")
    require(
        np.allclose(t["usual"][~expected.any(1)], t["factors"][~expected.any(1)]), "Unmarked intervention"
    )
    require(np.all(t["unobserved"][t["uncarried"]]), "Uncarried phone treated as observed")
    require(
        np.all(np.abs(t["factors"][expected.any(1)] - t["usual"][expected.any(1)]).max(1) > 1e-5),
        "No latent perturbation",
    )
    use = s["text"] != ""
    words = s["text"][use].tolist()
    require(not any(FORBIDDEN.search(text) for text in words), "Broken text or cause in a message")
    require(all(re.search("[ぁ-ゖァ-ヶ一-龥々]", text) for text in words), "No Japanese")
    require(len(np.unique(b[use] // 12)) == len(words), "Multiple unrelated commitments in an hour")
    pairs = t["reply_pairs"]
    require(
        pairs.ndim == 2 and pairs.shape[1] == 2 and (pairs >= 0).all() and (pairs < len(words)).all(),
        "Pair IDs",
    )
    require(len(np.unique(pairs)) == pairs.size, "Duplicated reply index")
    pair_hours = (b[use] // 12)[pairs]
    require(
        np.all((pair_hours[:, 0] // 24) == (pair_hours[:, 1] // 24))
        and np.all((np.diff(pair_hours, axis=1) > 0) & (np.diff(pair_hours, axis=1) <= 6)),
        "Broken reply chronology",
    )
    nouns = {token for scenarios in read_threads().values() for line in scenarios for token in line[0]}
    for left, right in pairs:
        require(any(noun in words[left] and noun in words[right] for noun in nouns), "Disjoint thread")
    for j, h in enumerate(b[use] // 12):
        if "おはよ" in words[j] or "今朝は" in words[j]:
            require(4 <= h % 24 <= 11, "Morning greeting out of hours")
        if "おやすみ" in words[j]:
            require(h % 24 >= 19, "Bedtime greeting before evening")
    subset = []
    # Stratify a review sample by activity in every subject-year.
    for task in range(1, len(BEHAVIORS)):
        candidates = np.flatnonzero(use & (t["task"][b // 12] == task))
        if not candidates.size:
            continue
        for i in random.choice(candidates, size=min(len(candidates), 3), replace=False):
            h = int(b[i] // 12)
            subset.append(
                dict(
                    pid=pid,
                    period=split,
                    day=h // 24 + 1,
                    hour=h % 24,
                    place=PLACES[t["place"][h]],
                    task=BEHAVIORS[task],
                    text=str(s["text"][i]),
                )
            )
    stat = dict(
        pid=pid,
        period=split,
        pattern=PROFILES[pid].pattern,
        days=days,
        bins=len(s["door"]),
        sessions=len(b),
        messages=len(words),
        reply_pairs=len(pairs),
        unique=len(set(words)),
        keys=len(gaps),
        deletions=int(s["deletions"].sum()),
        prompts=len(answered),
        answered=int(answered.sum()),
        short=int(t["y"][:, 0].sum()),
        medium=int(t["y"][:, 1].sum()),
        long=int(t["y"][:, 2].sum()),
        events=len(episodes),
        overlaps=int((t["y"].sum(1) > 1).sum()),
        planned_days=int(t["planned"].sum()),
        uncarried_hours=int(t["uncarried"].sum()),
        unobserved_hours=int(t["unobserved"].sum()),
        crossings=len(crossings),
        observed_crossings=int((around == 1).any(1).sum()),
        late_sessions=int((~earlier).sum()),
        daily_steps=float(t["actual_steps"].sum() / days),
        keyboard_missing=float((s["heartbeat"] < 0).mean()),
        door_missing=float((s["door"] < 0).mean()),
        room_missing=float((s["room"] < 0).mean()),
        steps_missing=float(np.isnan(m[:, 0]).mean()),
        battery_missing=float(np.isnan(m[:, 7]).mean()),
        calendar_missing=float(1 - s["schedule_known"].mean()),
    )
    counts = []
    for month in range(1, 13):
        rows = t["month"].repeat(24) == month
        counts.append(
            dict(
                pid=pid,
                period=split,
                month=month,
                hours=int(rows.sum()),
                short=int(t["y"][rows, 0].sum()),
                medium=int(t["y"][rows, 1].sum()),
                long=int(t["y"][rows, 2].sum()),
            )
        )
    return stat, counts, subset, Counter(words)


def dump_csv(path, records):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def run(root, finals=False):
    if finals:
        require_lock(root)
    branches = FINALS if finals else PREFIX
    dest = Path(root) / "checks" / ("final" if finals else "prefix")
    rng = np.random.default_rng(92478)
    stories = [{f[0] for scale in FAMILIES[group] for f in scale} for group in FAMILIES]
    require(sum(map(len, stories)) == len(set.union(*stories)), "Repeated plot")
    records, months, preview = [], [], []
    all_words = {s: Counter() for s in branches}
    personal = {pid: Counter() for pid in PEOPLE}
    for pid in PEOPLE:
        for split in branches:
            rec, calendar, subset, words = inspect_shard(root, pid, split, rng)
            records.append(rec)
            months.extend(calendar)
            preview.extend(subset)
            all_words[split].update(words)
            personal[pid].update(words)
    dump_csv(dest / "people.csv", records)
    dump_csv(dest / "months.csv", months)
    dump_csv(dest / "text-review.csv", preview)
    total = sum(all_words.values(), Counter())
    distinct = len(total)
    num = sum(total.values())
    ngram = Counter()
    for line, n in total.items():
        ngram.update({line[j : j + 8]: n for j in range(len(line) - 7)})
    info = dict(
        dataset=VERSION,
        splits=branches,
        status="passed",
        people=len(PEOPLE),
        **{
            name: sum(row[name] for row in records)
            for name in (
                "days",
                "bins",
                "sessions",
                "messages",
                "reply_pairs",
                "keys",
                "deletions",
                "prompts",
                "answered",
                "short",
                "medium",
                "long",
                "events",
                "overlaps",
                "planned_days",
                "unobserved_hours",
                "uncarried_hours",
                "crossings",
                "observed_crossings",
            )
        },
        unique=distinct,
        duplicate_fraction=1 - distinct / num,
        singleton_fraction=sum(n == 1 for n in total.values()) / num,
        top10_fraction=sum(n for _, n in total.most_common(10)) / num,
        most_frequent=total.most_common(10),
        common_phrases=ngram.most_common(10),
        distinct_8gram_fraction=len(ngram) / sum(ngram.values()),
        by_person={p: len(c) / sum(c.values()) for p, c in personal.items()},
        within_year_unique=float(np.mean([row["unique"] / row["messages"] for row in records])),
        year_overlap={
            b: sum(n for text, n in all_words[b].items() if text in all_words[branches[0]])
            / sum(all_words[b].values())
            for b in branches[1:]
        },
        sample_n=len(preview),
        sample_digest=digest(dest / "text-review.csv"),
    )
    write_json(dest / "summary.json", info)
    print(
        {
            k: info[k]
            for k in (
                "people",
                "days",
                "sessions",
                "messages",
                "reply_pairs",
                "unique",
                "duplicate_fraction",
                "within_year_unique",
                "top10_fraction",
                "distinct_8gram_fraction",
            )
        }
    )
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--final", action="store_true")
    params = parser.parse_args()
    run(params.root, params.final)
