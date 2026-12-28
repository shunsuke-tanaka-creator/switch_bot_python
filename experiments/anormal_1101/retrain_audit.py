"""Retrain one fixed seed per winner in isolation, with a process restart for r39.

This is a numerical reproducibility check. The four copies never enter the
selection ledger, official scores, personal ID maps or trial ranking.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import trial
from .common import (
    HERE,
    PREFIX,
    PROTOCOL,
    VERSION,
    digest,
    load_npz,
    read_json,
    verify_files,
    write_json,
)
from .network import MODES
from .sweep import recipe_file


def cells():
    winners = read_json(HERE / "plan.json")["expected_winners"]
    return [
        (winners[m], m, 0 if m == "weekday" else PROTOCOL["development_seeds"][0]) for m in MODES
    ]


def inputs(root, work):
    """Reuse the unchanged development inputs, keeping all writable paths local."""
    if work.is_relative_to(root) or root.is_relative_to(work):
        raise ValueError("Use an independent directory outside the study")
    corpus = Path("corpus") / VERSION
    index = read_json(root / corpus / "prefix.json")
    verify_files(root, index)
    sources = [corpus / year for year in PREFIX]
    for name in ("features", "rhythm"):
        folder = Path(name) / VERSION / "prefix" / "observed"
        files = read_json(root / folder / "manifest.json")["files"]
        verify_files(root / folder, files)
        sources.extend(folder / file for file in (*files, "manifest.json"))
    marker = work / "retrain-source.json"
    spec = {"prefix": digest(root / corpus / "prefix.json"), "plan": digest(HERE / "plan.json")}
    if marker.is_file():
        if read_json(marker) != spec:
            raise ValueError("Another study occupies this audit directory")
    else:
        work.mkdir(parents=True, exist_ok=False)
        write_json(marker, spec, exclusive=True)
    for name in sources:
        to = work / name
        source = (root / name).resolve(strict=True)
        if not to.is_symlink():
            to.parent.mkdir(exist_ok=True, parents=True)
            to.symlink_to(source, target_is_directory=source.is_dir())
        if to.resolve() != source:
            raise ValueError("Input link mismatch")


class EndFirstProcess(Exception):
    """Normal return to the parent after exactly six completed epochs."""


def pause(work):
    v, m, s = next(row for row in cells() if row[1] == "independent")
    dest = trial.experiment_folder(work, v, m, s)
    original = trial.train_epoch

    def first_half(*args):
        if args[-1] == 7:
            raise EndFirstProcess
        return original(*args)

    with patch.object(trial, "train_epoch", first_half):
        try:
            trial.run(work, read_json(recipe_file(v)), m, s)
        except EndFirstProcess:
            logs = read_json(dest / "epochs.json")
            if len(logs) != 6 or (dest / "result.json").exists():
                raise ValueError("Pause was not at the intended boundary") from None
            write_json(
                work / "paused.json",
                {"completed": 6, "state": digest(dest / "resume.pt")},
                exclusive=True,
            )
            return
    raise RuntimeError("The simulated interruption was not exercised")


def train(work):
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        MKL_DYNAMIC="FALSE",
    )
    module = __package__ + "."
    for v, m, s in cells():
        print("Reproduction", v, m, s, flush=True)
        if m == "independent" and not (work / "paused.json").exists():
            subprocess.run(
                [sys.executable, "-m", module + "retrain_audit", str(work), "--pause"],
                env=env,
                check=True,
            )
            print("Launching a fresh process after epoch 6", flush=True)
        subprocess.run(
            [sys.executable, "-m", module + "trial", str(work), str(recipe_file(v)), m, str(s)],
            env=env,
            check=True,
        )


def compare_arrays(a, b):
    if set(a) != set(b):
        raise ValueError("Parameter or prediction keys changed")
    delta = 0.0
    exact = True
    for k, first in a.items():
        x, y = np.asarray(first), np.asarray(b[k])
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(f"Shape or type mismatch in {k}")
        exact &= np.array_equal(x, y)
        if x.dtype.kind in "biuf":
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError(f"Nonfinite value in {k}")
            delta = max(delta, float(np.abs(x.astype(float) - y).max(initial=0)))
    return {"equal": bool(exact), "max_abs": delta}


def parameters(file):
    if file.suffix == ".npz":
        return load_npz(file)
    return torch.load(file, map_location="cpu", weights_only=True)["weights"]


def compare(root, work, cell):
    v, m, s = cell
    a, b = (trial.experiment_folder(p, v, m, s) for p in (root, work))
    ra, rb = (read_json(p / "result.json") for p in (a, b))
    sa, sb = (read_json(p / "settings.json") for p in (a, b))
    filename = "statistics.npz" if m == "weekday" else "best.pt"
    if trial.compatible(sa["spec"]) != trial.compatible(sb["spec"]):
        raise ValueError("Training options changed")
    for path, record in ((a, ra), (b, rb)):
        if digest(path / filename) != record["sha256"]:
            raise ValueError("Invalid model digest")
    checks = {"parameters": compare_arrays(parameters(a / filename), parameters(b / filename))}
    for part in ("cal", "dev"):
        if (a / f"{part}.npz").exists():
            checks[part] = compare_arrays(load_npz(a / f"{part}.npz"), load_npz(b / f"{part}.npz"))
    equal = all(check["equal"] for check in checks.values())
    decisions = all(ra[k] == rb[k] for k in ("epoch", "threshold", "cal", "dev"))
    return {
        "variant": v,
        "method": m,
        "seed": s,
        "epoch": rb["epoch"],
        "initial_commit": sa["environment"]["commit"],
        "new_commit": sb["environment"]["commit"],
        "original_sha256": ra["sha256"],
        "retrained_sha256": rb["sha256"],
        "same_serialization": ra["sha256"] == rb["sha256"],
        "comparisons": checks,
        "scores_and_selection_equal": decisions,
        "numerically_identical": equal and decisions,
    }


def run(root, work):
    inputs(root, work)
    train(work)
    trials = [compare(root, work, cell) for cell in cells()]
    result = {
        "environment": read_json(trial.experiment_folder(work, *cells()[0]) / "settings.json")[
            "environment"
        ],
        "pause": read_json(work / "paused.json"),
        "copies": trials,
    }
    dest = work / "comparison.json"
    if not dest.exists():
        write_json(dest, result, exclusive=True)
    elif read_json(dest) != result:
        raise ValueError("A previous audit already exists here")
    print(dest, flush=True)
    if not all(t["numerically_identical"] for t in trials):
        raise RuntimeError("Reproduction differs; see comparison.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--from-study", type=Path)
    g.add_argument("--pause", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.pause:
        if not (args.work / "retrain-source.json").is_file():
            raise ValueError("Only the audit workspace supports the pause check")
        pause(args.work)
    else:
        run(args.from_study.resolve(), args.work.resolve())
