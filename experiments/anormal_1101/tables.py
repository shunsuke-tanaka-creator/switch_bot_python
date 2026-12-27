"""Export aggregate comparison tables and audit material for review outside the experiment root.

This step never fits, selects or scores a candidate. It reproduces the compact
reports directory from the signed-off measurements in a full study workspace.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from .common import VERSION, digest, read_json, verify_files, write_json
from .recheck import verify
from .release import review_files

CHECKS = (
    "people.csv",
    "months.csv",
    "summary.json",
    "balance.csv",
    "balance.json",
    "text_stats.csv",
    "coverage_by_family.csv",
)
LEDGER = ("conditions.csv", "development_intervals.csv", "fits.csv", "attempts.csv", "activity.json")


def sources(root):
    for label in ("prefix", "final"):
        path = root / "checks" / label
        extra = (
            ("overlap-2033.csv", "contract.json")
            if label == "prefix"
            else ("overlap-test.csv", "overlap-replication.csv", "blind-sample.csv")
        )
        for key in (*CHECKS, *extra):
            yield path / key, Path(label) / key
    for key in LEDGER:
        yield root / "ledger" / key, Path("development") / key
    for path in review_files(root):
        if path.suffix != ".npz":
            yield path, Path("evaluation") / path.name
    for key in ("all_runs", "state_runs_mean", "state_latency_mean", "state_switches_mean"):
        file = key + ".csv"
        yield root / "evaluation" / VERSION / file, Path("evaluation") / file
    for key in ("examples.csv", "model_replay.csv"):
        yield root / "diagnostics" / key, Path("evaluation") / key


def export(root, dest):
    root, dest = map(Path, (root, dest))
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError("Choose an empty directory for the table export")
    folder = root / "evaluation" / VERSION
    meta = read_json(folder / "manifest.json")
    lock = root / "selection.json"
    if digest(lock) != meta["source"]["selection"]:
        raise ValueError("Different selection")
    verify_files(folder, meta["files"])
    files = list(sources(root))
    if len({target for _, target in files}) != len(files):
        raise ValueError("Output name conflict")
    for src, _ in files:
        if not src.is_file() or src.is_symlink():
            raise ValueError(f"Missing study output: {src.name}")
    for src, relative in files:
        out = dest / relative
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out)
    summary = verify(folder, lab=root, save=dest / "evaluation" / "influence.csv")
    verify(dest / "evaluation")
    write_json(
        dest / "evaluation" / "verification.json",
        dict(
            **summary,
            selection=digest(lock),
            evaluation=digest(folder / "manifest.json"),
            hourly=meta["files"]["hourly-test-observed.npz"],
        ),
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(export(args.root, args.destination))
