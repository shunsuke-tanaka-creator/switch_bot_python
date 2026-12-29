"""Run inside the 1101-k1 namespace created by the public launcher only."""

from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path

from .. import audit, encode, generate, quality, wording
from ..common import (
    FINALS,
    PEOPLE,
    PREFIX,
    PROTOCOL,
    VERSION,
    digest,
    read_json,
    source_digest,
    utc,
    verify_files,
    write_json,
)
from ..reproduce import check_corpus
from . import PLAN


def register(root):
    if (
        VERSION != PLAN["version"]
        or PROTOCOL["simulation_seeds"] != PLAN["simulation_seeds"]
        or VERSION != "1101-k1"
    ):
        raise ValueError(
            "Run python -m experiments.anormal_1101.cadence in a new workspace"
        )
    plan = root / "registered.json"
    record = {
        "version": VERSION,
        "plan": PLAN,
        "protocol": PROTOCOL,
        "generator": source_digest(generate.GENERATOR),
        "observation_rules": source_digest(
            (
                "cadence/plan.json",
                "cadence/PLAN.md",
                "cadence/reports.py",
                "recipes/r39.json",
            )
        ),
    }
    if plan.exists():
        if record != read_json(plan):
            raise ValueError("Restore the exact registered protocol")
    else:
        if root.exists() and any(root.iterdir()):
            raise ValueError("The new cohort needs an empty output directory")
        write_json(plan, record, exclusive=True)


def corpus(root, jobs, encoder, *, final=False):
    label = "final" if final else "prefix"
    if final:
        generate.require_lock(root)
    check = root / "checks" / label / "complete.json"
    if check.exists():
        check_corpus(root, label)
        verify_files(root, read_json(check))
        return
    if not final and (root / "selection.json").exists():
        raise RuntimeError("No changes to training data after the follow-up lock")
    if (
        encoder is None
        and not (root / "vectors" / VERSION / (label + ".json")).exists()
    ):
        raise ValueError("Supply a local --encoder for new sentences")
    index = generate.build(root, finals=final, jobs=jobs)
    print(utc(), label, "corpus", index, flush=True)
    quality.run(root, final)
    audit.audit(root, final)
    for part in FINALS if final else (PREFIX[-1],):
        wording.report(root, part, PEOPLE)
    result = encode.build(root, encoder, finals=final)
    if result["data"] != index:
        raise ValueError("Different text source")
    files = [
        root / "corpus" / VERSION / (label + ".json"),
        root / "vectors" / VERSION / (label + ".npz"),
        root / "vectors" / VERSION / (label + ".json"),
        *check.parent.glob("*.json"),
        *check.parent.glob("*.csv"),
    ]
    write_json(
        check, {str(p.relative_to(root)): digest(p) for p in files}, exclusive=True
    )
    print(utc(), label, result["n"], "new text vectors", flush=True)


def run(args):
    root = args.root.resolve()
    register(root)
    if args.jobs < 1:
        raise ValueError("Positive worker count required")
    with (root / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        corpus(root, args.jobs, args.encoder)
        if args.stage == "prefix":
            return
        from . import training

        if args.stage in ("fit", "all"):
            for name in PLAN["training"]:
                if args.arm is None or name == args.arm:
                    training.fit(root, name, args.jobs)
            if args.stage == "fit":
                return
        if args.stage in ("calibrate", "seal", "all"):
            from . import calibration

            if args.stage == "calibrate":
                for arm in PLAN["training"]:
                    if args.arm is None or args.arm == arm:
                        calibration.calibrate(root, arm, args.jobs)
                return
            calibration.seal(root, args.jobs)
            if args.stage == "seal":
                return
        from . import calibration, evaluation

        calibration.verify_seal(root)
        corpus(root, args.jobs, args.encoder, final=True)
        evaluation.run(root, args.jobs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "stage", choices=("prefix", "fit", "calibrate", "seal", "evaluate", "all")
    )
    p.add_argument("--arm", choices=PLAN["training"])
    p.add_argument("--encoder", type=Path)
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    if args.arm and args.stage not in ("fit", "calibrate"):
        p.error("Use --arm for fitting or calibration")
    if args.encoder:
        args.encoder = args.encoder.resolve()
    os.umask(0o077)
    run(args)


if __name__ == "__main__":
    main()
