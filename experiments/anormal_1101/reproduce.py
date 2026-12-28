"""Repeat the historical study, or re-run inference from released synthetic data and models.

Run from the repository root. All generated files belong in a separate experimental directory.
The replay route verifies the original pre-test lock. It does not fit or select any model.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from .common import (
    HERE,
    PROTOCOL,
    VERSION,
    digest,
    read_json,
    source_digest,
    utc,
    verify_files,
)


def check_protocol():
    record = read_json(HERE / "docs" / "generator-lock.json")
    for label in ("code", "inputs"):
        if record["version"] != VERSION or record[label] != source_digest(record[label]):
            raise ValueError("Unexpected dataset or input code, restore the matching study release")


def run_step(root, task, *params, threads=1):
    env = dict(
        os.environ,
        OMP_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        MKL_DYNAMIC="FALSE",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TRANSFORMERS_OFFLINE="1",
    )
    invocation = [sys.executable, "-m", __package__ + "." + task, str(root), *map(str, params)]
    print(utc(), task, *params, flush=True)
    subprocess.run(invocation, check=True, env=env)


def check_corpus(root, label):
    index = root / "corpus" / VERSION / (label + ".json")
    entries = read_json(index)
    verify_files(root, entries)
    for name in entries:
        file = root / name
        verify_files(file.parent, read_json(file)["files"])


def encode(root, label, model, jobs):
    if model is None and not (root / "vectors" / VERSION / (label + ".json")).is_file():
        raise ValueError("Provide the frozen local --encoder to build missing text vectors")
    params = ["--final"] if label == "final" else []
    # encode validates source and file digests before reusing a cache; a local
    # model is never opened if the matching cache is already present.
    run_step(root, "encode", model or root / "unused-encoder", *params, threads=jobs)


def prefix(root, jobs, model, replay=False):
    if replay:
        check_corpus(root, "prefix")
    else:
        if (root / "selection.json").is_file():
            raise ValueError("Use replay for a selected workspace")
        run_step(root, "generate", "--jobs", jobs)
        for action in ("quality", "audit", "wording"):
            run_step(root, action)
    encode(root, "prefix", model, jobs)
    for action in ("prepare", "rhythm"):
        run_step(root, action)
    if not replay:
        run_step(root, "contract")
        run_step(root, "client_audit")
        example = root / "diagnostics" / "keyboard" / "prefix" / "inputs.csv"
        if not example.exists():
            run_step(root, "inspect_input", example)


def development_jobs(plan):
    from .network import MODES
    from .sweep import grid, recipe_file

    choices = plan["eligible"]
    if set(choices) != set(MODES) or not choices["single"]:
        raise ValueError("Four non-empty development sets required")
    names = choices["single"]
    if any(set(name_list) != set(names) or len(name_list) != len(names) for name_list in choices.values()):
        raise ValueError("Use the same variant set and budget for every method")
    return list(grid([recipe_file(n) for n in names], MODES, PROTOCOL["development_seeds"]))


def extra_jobs(plan, winners, primary):
    from .freeze import official_jobs
    from .sweep import recipe_file

    if plan["expected_winners"] != winners:
        raise ValueError(
            "Different development winners. Retain the ranking and check reproducibility before scoring"
        )
    seen = {job[1:] for job in primary}
    work = []
    for item in official_jobs(winners, plan["ablations"]):
        key = (item["variant"], item["method"], item["seed"])
        if key not in seen:
            work.append((recipe_file(key[0]), *key))
            seen.add(key)
    return work


def fit(root, plan, jobs):
    from .freeze import choices
    from .sweep import launch_jobs

    primary = development_jobs(plan)
    launch_jobs(root, primary, jobs)
    winners, _, _ = choices(root, plan["eligible"])
    print("development winners", winners, flush=True)
    launch_jobs(root, extra_jobs(plan, winners, primary), jobs)
    run_step(root, "preflight")
    run_step(root, "ledger")


def evaluate(root, jobs, model, replay=False):
    from .freeze import guard_external
    from .generate import require_lock
    from .inference import CASES

    guard_external(root, require_lock(root))
    if replay:
        check_corpus(root, "final")
    else:
        run_step(root, "generate", "--jobs", jobs, "--final")
        for action in ("quality", "audit"):
            run_step(root, action, "--final")
    encode(root, "final", model, jobs)
    for part, condition in CASES:
        run_step(root, "prepare", "--part", part, "--condition", condition)
    run_step(root, "inference", "--jobs", min(3, jobs))
    run_step(root, "wording", "--final")
    run_step(root, "scoring")
    run_step(root / "evaluation" / VERSION, "recheck", "--lab", root)
    run_step(root, "examples")
    if not (root / "benchmarks" / "run.json").is_file():
        run_step(root, "benchmark")
    if (root / "decision-policy.json").is_file():
        run_step(root, "decision", "score")
        run_step(root, "history", "test")
    if (root / "score-history.json").is_file():
        run_step(root, "score_history", "score")
    if (root / "reference-filter.json").is_file():
        run_step(root, "reference_filter", "test")
        run_step(root, "personal_reference", "test")
        run_step(root, "reference_components", "test")
    run_step(root, "client_audit", "--final")
    run_step(root, "client_sensitivity", "test")
    if (root / "keyboard-aligned.json").is_file():
        run_step(root, "client_match", "test")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("prefix", "fit", "seal", "evaluate", "replay", "all"))
    p.add_argument("--encoder", type=Path)
    p.add_argument("--plan", type=Path, default=HERE / "plan.json")
    p.add_argument("--jobs", type=int, default=3)
    cfg = p.parse_args()
    if cfg.jobs < 1:
        p.error("Provide a positive number of workers")
    check_protocol()
    root = cfg.root.resolve()
    lock = root / "selection.json"
    if cfg.stage == "replay":
        if not lock.is_file():
            raise ValueError("Extract the original data and models into the same replay directory first")
        prefix(root, cfg.jobs, None, replay=True)
        evaluate(root, cfg.jobs, None, replay=True)
        return
    if cfg.stage in ("prefix", "all") and not (cfg.stage == "all" and lock.exists()):
        prefix(root, cfg.jobs, cfg.encoder)
    if cfg.stage in ("fit", "all") and not (cfg.stage == "all" and lock.exists()):
        fit(root, read_json(cfg.plan), cfg.jobs)
    if cfg.stage in ("seal", "all"):
        # Check the r39 pilot and its past first-pass flags before any final year exists.
        run_step(root, "reference_filter", "dev")
        run_step(root, "client_sensitivity", "dev")
        if not (root / "keyboard-aligned.json").exists():
            run_step(root, "client_train", "--jobs", cfg.jobs)
        run_step(root, "client_match", "dev")
        run_step(root, "score_history", "pilot")
        run_step(root, "personal_reference", "dev")
        run_step(root, "reference_components", "dev")
        print("reference filter sha256", digest(root / "reference-filter.json"), flush=True)
        run_step(root, "freeze", cfg.plan, "--seal")
        print("selection sha256", digest(lock), flush=True)
        # The auxiliary procedure reads calibration outputs only, after primary selection.
        run_step(root, "decision", "lock")
        run_step(root, "score_history", "lock")
        run_step(root, "ledger")
    if cfg.stage in ("evaluate", "all"):
        evaluate(root, cfg.jobs, cfg.encoder)


if __name__ == "__main__":
    main()
