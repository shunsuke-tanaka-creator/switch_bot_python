"""Prepare feature caches independently of targets. Only incoming observations and past answers enter X."""

from __future__ import annotations

import argparse
import os
import tempfile
from datetime import date
from pathlib import Path

import numpy as np

from research.data import F

from .aggregate import moments, reduce_observations, transform, year_phase
from .answers import AXES, causal_histories
from .common import (
    BRANCH_YEAR,
    DEV_END,
    FINALS,
    FIT_END,
    HOURS,
    PEOPLE,
    PREFIX,
    PROTOCOL,
    VERSION,
    corpus,
    digest,
    load_npz,
    read_json,
    source_digest,
    utc,
    verify_files,
    write_json,
)
from .encode import text_map
from .features import COL, D, hours_to_features, join_streams
from .generate import require_lock

FEATURE_SOURCE = ("aggregate.py", "prepare.py", "features.py", "answers.py", "encode.py")
CONDITIONS = ("observed", "drop_context", "block")
PAD_HOURS = 72


def features_dir(root, part="prefix", condition="observed"):
    if part not in ("prefix", *FINALS) or condition not in CONDITIONS:
        raise ValueError("Unregistered condition")
    return Path(root) / "features" / VERSION / part / condition


def join_questions(records):
    blocks = []
    offset = 0
    for s, rows in records:
        blocks.append(dict(rows, hour=rows["hour"] + offset))
        offset += HOURS[s]
    return {k: np.concatenate([part[k] for part in blocks]) for k in blocks[0]}


def _select_sessions(stream, retain):
    data = {}
    counts = np.diff(stream["key_ptr"])
    for key, values in stream.items():
        if key in ("heartbeat", "room", "door", "periodic_lag", "calendar"):
            data[key] = values
        elif key == "key_ptr":
            data[key] = np.r_[0, counts[retain].cumsum()].astype(np.int32)
        elif key == "interval_ms":
            data[key] = values[np.repeat(retain, counts)]
        else:
            data[key] = values[retain]
    return data


def tail_stream(stream):
    """Retain two days of warm-up plus one day for all capped age variables."""
    start = len(stream["heartbeat"]) - PAD_HOURS * 12
    data = _select_sessions(stream, stream["session_bin"] >= start)
    for key in ("heartbeat", "room", "door", "periodic_lag"):
        data[key] = data[key][start:]
    data["calendar"] = data["calendar"][start // 288 :]
    for key in ("session_bin", "walk_bin"):
        data[key] = data[key] - start
    return data


def apply_stress(stream, pid, split, condition):
    """Intervene on sensor availability only. No changes to answers or labels."""
    seed = PROTOCOL["stress"]["seed"]
    rng = np.random.default_rng([seed, int(pid), PROTOCOL["simulation_seeds"][split]])
    hours = HOURS[split]
    flag = np.zeros(hours, bool)
    if condition == "observed":
        return stream, flag
    if condition == "drop_context":
        dropped = rng.random(len(stream["session_bin"])) < PROTOCOL["stress"]["drop_context"]
        flag[stream["session_bin"][dropped] // 12] = True
        for k, sentinel in (("metrics", np.nan), ("charging", -1), ("schedule_known", False)):
            stream[k][dropped] = sentinel
    elif condition == "block":
        # One contiguous six-hour outage per week. Start time independent of the true events.
        width = PROTOCOL["stress"]["block_hours"]
        for i in range(0, hours, 168):
            start = i + int(rng.integers(max(1, min(168, hours - i) - width + 1)))
            flag[start : start + width] = True
        for k in ("heartbeat", "room", "door"):
            stream[k][flag.repeat(12)] = -1
        stream = _select_sessions(stream, ~flag[stream["session_bin"] // 12])
    else:
        raise ValueError(condition)
    return stream, flag


def training_catalog(root, pid):
    """Opaque ID dictionary created only from training-period keyboard confirmations."""
    records = [(s, load_npz(corpus(root, pid, s) / "answers.npz")) for s in PREFIX[:2]]
    q = join_questions(records)
    at = (q["hour"] + 1) * 3600 + q["shift"]
    catalog = {}
    for k, axis in enumerate(AXES, 2):
        valid = (q["kind"] == k) & (q["received_s"] >= 0) & (at + q["received_s"] < FIT_END * 3600)
        keys = sorted(set(q["choice"][valid]) - {"unknown", "moving", ""})
        catalog[axis] = {
            str(key): len(np.unique(q["hour"][valid & (q["choice"] == key)] // 24)) for key in keys
        }
    return catalog


def questionnaire_targets(q, n, catalog, cutoff=None):
    """Synthetic answers for scoring or training. Unanswered EMA=0. No ID=-1, unseen ID=-2."""
    scores = np.zeros((n, 2, 5), np.float32)
    labels = np.full((n, 2), -1, np.int16)
    finished = q["received_s"] >= 0
    if cutoff is not None:
        delivered = (q["hour"] + 1) * 3600 + q["shift"] + q["received_s"]
        finished &= delivered < cutoff * 3600
    for k in range(2):
        hit = (q["kind"] == k) & finished
        scores[q["hour"][hit], k] = q["scores"][hit]
        codes = {key: i for i, key in enumerate(catalog[AXES[k]])}
        hit = (q["kind"] == 2 + k) & finished
        for t, key in zip(q["hour"][hit], q["choice"][hit]):
            if key not in ("", "unknown", "moving"):
                labels[t, k] = codes.get(key, -2)
    return scores, labels


def _compute(root, pid, part, condition, embedding):
    if part == "prefix":
        periods = PREFIX
        tail = []
        start = date(2031, 1, 1)
        skip = 0
        n = DEV_END
    else:
        periods = (part,)
        tail = [tail_stream(load_npz(corpus(root, pid, PREFIX[-1]) / "stream.npz"))]
        start = date(2033, 12, 29)
        skip = PAD_HOURS
        n = HOURS[part]
    records = [
        (s, load_npz(corpus(root, pid, s) / "answers.npz"))
        for s in (PREFIX if part == "prefix" else PREFIX + (part,))
    ]
    questions = join_questions(records)
    context = causal_histories(questions, sum(HOURS[k] for k, _ in records))[-n:]
    sensor = []
    flags = []
    for s in periods:
        events, flag = apply_stress(load_npz(corpus(root, pid, s) / "stream.npz"), pid, s, condition)
        sensor.append(events)
        flags.append(flag)
    raw = hours_to_features(join_streams(tail + sensor), start, embedding)
    hourly = reduce_observations(raw)
    daily = reduce_observations(hourly, 24)
    channels = [raw[skip:], hourly[skip:], daily[skip:]]
    if part == "prefix" and condition == "observed":
        stats = np.stack([moments(x[:FIT_END]) for x in channels])
    else:
        stats = np.load(features_dir(root) / "stats.npy", mmap_mode="r")[PEOPLE.index(pid)]
    views = {k: transform(x, st) for k, x, st in zip(("micro", "hour", "day"), channels, stats)}
    visibility = np.stack(
        [
            raw[skip:, :, COL[key] + D].mean(1)
            for key in ("key_count", "steps", "door_open", "room_open", "battery", "calendar_busy")
        ],
        axis=1,
    )
    fresh = (raw[skip:, :, COL["observed_session"]] > 0).any(1)
    return dict(
        views,
        history=context,
        visibility=visibility,
        fresh=fresh,
        stress=np.concatenate(flags),
        stats=stats,
    )


def build(root, part="prefix", condition="observed"):
    root = Path(root)
    if part != "prefix":
        require_lock(root)
    folder = features_dir(root, part, condition)
    subset = "prefix" if part == "prefix" else "final"
    source = dict(
        part=part,
        condition=condition,
        code=source_digest(FEATURE_SOURCE),
        data=digest(root / "corpus" / VERSION / (subset + ".json")),
        text=read_json(root / "vectors" / VERSION / (subset + ".json"))["sha256"],
    )
    if folder.exists():
        meta = read_json(folder / "manifest.json")
        if meta["source"] != source:
            raise RuntimeError("Cache belongs to a different feature recipe")
        verify_files(folder, meta["files"])
        return
    folder.parent.mkdir(exist_ok=True, parents=True)
    vectors = text_map(root, finals=(part != "prefix"))
    n = DEV_END if part == "prefix" else HOURS[part]
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        work = Path(tmp) / "ready"
        work.mkdir()
        maps = {}
        catalogs = {}
        for i, pid in enumerate(PEOPLE):
            views = _compute(root, pid, part, condition, vectors)
            if i == 0:
                for key, value in views.items():
                    maps[key] = np.lib.format.open_memmap(
                        work / (key + ".npy"),
                        mode="w+",
                        dtype=value.dtype,
                        shape=(len(PEOPLE), *value.shape),
                    )
            for key, value in views.items():
                maps[key][i] = value
            catalogs[pid] = training_catalog(root, pid)
            print(utc(), part, condition, pid, flush=True)
            del views
        for mm in maps.values():
            mm.flush()
        maps.clear()
        np.save(
            work / "phase.npy", year_phase(date(2031 if part == "prefix" else BRANCH_YEAR[part], 1, 1), n)
        )
        write_json(work / "catalog.json", catalogs)
        files = {path.name: digest(path) for path in work.iterdir()}
        write_json(
            work / "manifest.json", dict(files=files, source=source, features=F, people=PEOPLE, hours=n)
        )
        os.rename(work, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--part", choices=("prefix", *FINALS), default="prefix")
    parser.add_argument("--condition", choices=CONDITIONS, default="observed")
    params = parser.parse_args()
    build(params.root, params.part, params.condition)
