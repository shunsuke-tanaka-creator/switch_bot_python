"""Optional, offline cross-language check using the pinned Swift source files.

Requires a local Swift toolchain and the pinned communication-keyboard source.
No application target, device, server URL, App Group or network is needed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from .client_audit import SOURCES, overview
from .client_view import frames
from .common import (
    FINALS,
    HERE,
    HOURS,
    PEOPLE,
    PREFIX,
    VERSION,
    corpus,
    digest,
    load_npz,
    read_json,
    verify_files,
    write_json,
)
from .events import expand

HARNESS = HERE / "interop" / "ClientContract.swift"
FILES = (
    "SessionLogger.swift",
    "Narrative/NarrativeModels.swift",
    "Narrative/TypingMetrics.swift",
    "Narrative/QuestionCatalog.swift",
    "Research/ResearchModels.swift",
    "Research/ResearchWorkflow.swift",
)


def fixtures(root, final, dest):
    """All sessions, replies and annotations on the same audited days as client_audit."""
    counts = Counter()
    days = 0
    with dest.open("x", encoding="utf-8") as f:
        for split in FINALS if final else PREFIX:
            for person in PEOPLE:
                base = corpus(root, person, split)
                stream, q = [
                    load_npz(base / name) for name in ("stream.npz", "answers.npz")
                ]
                _, selected = overview(stream, q, HOURS[split] // 24)
                days += len(selected)
                for d in selected:
                    rows = expand(person, split, stream, q, first_hour=d * 24, hours=24)
                    for frame in frames(r for r in rows if r["kind"] != "heartbeat"):
                        counts[frame["kind"]] += 1
                        f.write(
                            json.dumps(frame, ensure_ascii=False, allow_nan=False)
                            + "\n"
                        )
    return days, dict(counts)


def run(root, keyboard, *, final=False, swiftc="swiftc"):
    if final and not (root / "evaluation" / VERSION / "verdict.json").exists():
        raise ValueError("Complete primary scoring first")
    spec = read_json(SOURCES)
    verify_files(keyboard, spec["sha256"])
    part = "final" if final else "prefix"
    path = root / "diagnostics" / "keyboard" / part
    audit = read_json(path / "audit.json")
    if audit["keyboard_commit"] != spec["commit"] or audit["status"] != "passed":
        raise ValueError("Verify the corresponding server-side audit first")
    shared = keyboard / "MozcFlickKeyboard" / "Shared"
    files = [shared / name for name in FILES]
    if any(str(f.relative_to(keyboard)) not in spec["sha256"] for f in files):
        raise ValueError("Unverified Swift source")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        env = dict(os.environ, TZ="Asia/Tokyo", HOME=str(work))
        binary = work / "client-contract"
        version = subprocess.check_output([swiftc, "--version"], env=env, text=True)
        subprocess.run(
            [swiftc, "-swift-version", "5", "-j", "1", *files, HARNESS, "-o", binary],
            check=True,
            env=env,
        )
        print(version.strip(), flush=True)
        return _check(root, final, part, path, audit, spec, work, binary, env, version)


def _check(root, final, part, path, audit, spec, work, binary, env, version):
    """Compare a freshly compiled or previously verified executable to the receiver."""
    sample = work / "input.jsonl"
    days, counts = fixtures(root, final, sample)
    if days != audit["audited_days"] or set(counts) != {
        "session",
        "research_event",
        "narrative",
    }:
        raise ValueError("Incorrect sample")
    if any(count != audit["validated_" + k] for k, count in counts.items()):
        raise ValueError("Mismatch with receiver audit")
    print(days, counts, flush=True)
    with sample.open("rb") as f:
        verified = json.loads(subprocess.check_output([binary], stdin=f, env=env))
    if (
        counts != verified["validated"]
        or not 0 <= verified["typing_scaled_max_error"] <= 1e-5
    ):
        raise ValueError("Not all Swift fixtures passed")
    result = {
        "status": "passed",
        "split": part,
        "swiftc": version.strip(),
        "swift_mode": 5,
        "days": days,
        "keyboard_commit": spec["commit"],
        "harness": digest(HARNESS),
        "sample": digest(sample),
        **verified,
    }
    target = path / "swift.json"
    if target.exists():
        if read_json(target) != result:
            raise ValueError("Keep separate records of different Swift environments")
    else:
        write_json(target, result, exclusive=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--keyboard", type=Path, required=True)
    p.add_argument("--swiftc", default="swiftc")
    p.add_argument("--final", action="store_true")
    args = p.parse_args()
    print(run(args.root, args.keyboard, final=args.final, swiftc=args.swiftc))
