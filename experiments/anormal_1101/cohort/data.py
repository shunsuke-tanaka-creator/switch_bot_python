"""Detached N1 generation, checks, and audit of original conversations and display policy."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from .. import generate
from ..answers import pending
from ..cadence.pipeline import corpus as build_corpus
from ..client_policy import LIMIT, visible_questions
from ..common import (
    FINALS,
    PEOPLE,
    PREFIX,
    PROFILES,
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
from ..quality import dump_csv
from ..scenario import HOBBY, WORK
from . import PLAN
from .dialogues import CONTEXTS, correspondence, first_month

CHECK_SOURCE = (
    "cohort/data.py",
    "cohort/__main__.py",
    "cohort/PLAN.md",
    "quality.py",
    "audit.py",
    "wording.py",
    "encode.py",
    "cadence/pipeline.py",
)


def save(path, data):
    if path.is_file():
        if read_json(path) != data:
            raise ValueError(f"Different N1 source or file record: {path.name}")
    else:
        write_json(path, data, exclusive=True)


def register(root):
    if (
        VERSION != "1201-n1"
        or VERSION != PLAN["version"]
        or tuple(PLAN["participants"]) != PEOPLE
    ):
        raise ValueError("Use the staged N1 launcher, never the primary data directory")
    path = root / "registered.json"
    if not path.exists() and root.is_dir() and any(root.iterdir()):
        raise ValueError("The new participants require their own workspace")
    save(
        path,
        {
            "version": VERSION,
            "plan": PLAN,
            "protocol": PROTOCOL,
            "generator": source_digest(generate.GENERATOR),
            "checks": source_digest(CHECK_SOURCE),
        },
    )


def display_audit(person, period, stream, shown):
    rows = sorted(
        pending(
            person,
            period,
            stream["session_bin"],
            stream["end_offset"],
            stream["receipt_lag"],
        ),
        key=lambda r: (r[0], r[2]),
    )
    raw = dict(
        zip(("hour", "kind", "shift"), np.array(rows, dtype=np.int64).T, strict=True)
    )
    keep = visible_questions(raw)
    for key in raw:
        np.testing.assert_array_equal(shown[key], raw[key][keep])
    t = (shown["hour"].astype(np.int64) + 1) * 3600 + shown["shift"]
    day = t // 86400
    if (
        not visible_questions(shown).all()
        or np.bincount(day).max() > LIMIT
        or np.any(np.diff(t[shown["kind"] == 0]) < 10800)
        or np.any((np.diff(day) == 0) & (np.diff(t) < 3600))
        or t.min() < 10800
        or np.any(t % 86400 == 0)
    ):
        raise ValueError("Unexpected display schedule")
    return {
        "candidates": len(rows),
        "displayed": int(keep.sum()),
        "hidden": int((~keep).sum()),
        "answered": int(np.sum(shown["response_s"] > 0)),
        "daily_max": int(np.bincount(day).max()),
    }


def turn_audit(pid, period, stream, truth):
    """Reconstruct eligibility independently of the generator. Count unfinished stories."""
    hours = stream["session_bin"] // 12
    text = stream["text"]
    bank = {t for messages in correspondence().values() for t in messages}
    tagged = np.array([str(s) in bank for s in text])
    used = np.zeros(len(text), bool)
    summary = {}
    sequence = []
    for kind, task in zip(CONTEXTS, (WORK, HOBBY), strict=True):
        first = first_month(pid, period, kind)
        month = truth["month"][hours // 24]
        hits = np.flatnonzero(
            (month >= first)
            & (month < first + 2)
            & (truth["task"][hours] == task)
            & (text != "")
        )
        _, unique = np.unique(hours[hits] // 24, return_index=True)
        positions = hits[unique[: PLAN["turns"]]]
        expected = correspondence()[pid, period, kind]
        if text[positions].tolist() != list(expected[: len(positions)]):
            raise ValueError(
                "A turn was repeated, reordered or placed outside the first available activity"
            )
        used[positions] = True
        summary[kind + "_turns"] = len(positions)
        for j, i in enumerate(positions):
            sequence.append(
                {
                    "person": pid,
                    "period": period,
                    "context": kind,
                    "turn": j + 1,
                    "day": int(hours[i] // 24 + 1),
                    "month": int(month[i]),
                    "hour": int(hours[i] % 24),
                    "text": str(text[i]),
                }
            )
    np.testing.assert_array_equal(used, tagged)
    return sequence, summary


def verify_schedules(root, final):
    participants, stories = [], []
    for split in FINALS if final else PREFIX:
        for pid in PEOPLE:
            base = corpus(root, pid, split)
            stream = load_npz(base / "stream.npz")
            turns, count = turn_audit(pid, split, stream, load_npz(base / "truth.npz"))
            stats = display_audit(
                PROFILES[pid], split, stream, load_npz(base / "answers.npz")
            )
            stories.extend(turns)
            participants.append(dict(person=pid, period=split, **count, **stats))
    tag = "final" if final else "prefix"
    dest = root / "checks" / tag
    checks = {}
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        for name, rows in (("conversations", stories), ("prompts", participants)):
            file = Path(tmp) / (name + ".csv")
            dump_csv(file, rows)
            path = dest / file.name
            if path.exists():
                if digest(path) != digest(file):
                    raise ValueError("Schedule verification failed")
            else:
                file.replace(path)
            checks[file.name] = digest(path)
    counts = dict(
        offered=len(participants) * PLAN["turns"] * PLAN["arcs_per_person_period"],
        realized=len(stories),
        complete=sum(row[k + "_turns"] == 4 for row in participants for k in CONTEXTS),
        **{
            k: sum(r[k] for r in participants)
            for k in ("candidates", "displayed", "hidden", "answered")
        },
    )
    save(dest / "policy.json", {"counts": counts, "files": checks})
    print(utc(), tag, counts, flush=True)


def verify(root, *, final=False):
    from ..reproduce import check_corpus

    register(root)
    if final:
        generate.require_lock(root)
    label = "final" if final else "prefix"
    check_corpus(root, label)
    folder = root / "checks" / label
    verify_files(root, read_json(folder / "complete.json"))
    verify_files(folder, read_json(folder / "policy.json")["files"])


def build(root, encoder=None, jobs=1, *, final=False):
    register(root)
    if final:
        generate.require_lock(root)
    build_corpus(root, jobs, encoder, final=final)
    verify_schedules(root, final)
    verify(root, final=final)
