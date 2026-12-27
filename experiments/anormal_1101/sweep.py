"""Run a reproducible, bounded grid of local trials. Preserve interruptions and all scores."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

from .common import HERE, PROTOCOL, digest, read_json, utc, write_json
from .network import MODES
from .trial import experiment_folder


def recipe_file(name):
    path = Path(name)
    return path if path.is_file() else HERE / "recipes" / (str(name) + ".json")


def grid(recipes, methods, seeds):
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate random seed")
    seen = set()
    for file in recipes:
        config = read_json(file)
        if config["name"] in seen:
            raise ValueError("Duplicate recipe name")
        seen.add(config["name"])
        for seed in seeds:
            for method in methods:
                if method == "weekday" and seed != seeds[0]:
                    continue
                yield file, config["name"], method, seed if method != "weekday" else 0


def _launch(root, log, job):
    recipe, name, method, seed = job
    out = experiment_folder(root, name, method, seed)
    start = perf_counter()
    label = f"{name}-{method}-s{seed}"
    spec = dict(recipe=read_json(recipe), digest=digest(recipe), method=method, seed=seed, start=utc())
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        MKL_DYNAMIC="FALSE",
    )
    cmd = [sys.executable, "-m", __package__ + ".trial", str(root), str(recipe), method, str(seed)]
    print(utc(), "starting", label, flush=True)
    write_json(log / f"{label}-request.json", spec, exclusive=True)
    with (log / f"{label}.log").open("x", encoding="utf-8") as stream:
        code = subprocess.call(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT)
    summary = dict(returncode=code, elapsed=perf_counter() - start, completed=utc())
    if code == 0:
        final = read_json(out / "result.json")
        summary.update(dev=final["dev"]["macro"], cal=final["cal"]["macro"], sha256=final["sha256"])
    write_json(log / f"{label}.json", summary, exclusive=True)
    print(utc(), label, summary.get("dev", f"ERROR {code}"), flush=True)
    return code


def collect(root):
    """Stable one-row-per-attempt index. Incomplete runs stay visible."""
    rows = []
    for path in sorted((Path(root) / "runs").glob("*/*/s*/settings.json")):
        record = read_json(path)
        result = path.parent / "result.json"
        recipe, method, seed = path.parts[-4:-1]
        row = dict(
            name=recipe,
            method=method,
            seed=int(seed[1:]),
            status="incomplete",
            start=record["start"],
            commit=record["environment"]["commit"],
            dirty=record["environment"]["dirty"],
        )
        if result.exists():
            run = read_json(result)
            row.update(
                status="done",
                completed=run["completed"],
                params=run["parameters"],
                epoch=run["epoch"],
                cal=run["cal"]["macro"],
                dev=run["dev"]["macro"],
                **dict(zip(PROTOCOL["horizons"], run["dev"]["horizon"])),
                any_fpr=run["dev"]["any_fpr"],
                place=run["dev"]["place"],
                behavior=run["dev"]["behavior"],
                mae=run["dev"]["mae"],
                thresholds=json.dumps(run["threshold"]),
                train_s=run["train_s"],
                calibration_s=run["calibration_s"],
                infer_s=run["infer_s"],
                sha256=run["sha256"],
            )
        rows.append(row)
    return rows


def index(root, target=None):
    target = Path(target) if target else Path(root) / "development.csv"
    rows = collect(root)
    if rows:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=target.parent, delete=False, mode="w", newline="", encoding="utf-8"
        ) as f:
            fields = list(dict.fromkeys(k for r in rows for k in r))
            writer = csv.DictWriter(f, fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(f.name, target)
    return rows


def show(rows, seeds):
    keys = sorted(set((r["name"], r["method"]) for r in rows))
    for name, method in keys:
        subset = [
            r
            for r in rows
            if r["name"] == name
            and r["method"] == method
            and r["status"] == "done"
            and r["seed"] in ([0] if method == "weekday" else seeds)
        ]
        if not subset:
            continue
        values = np.array(
            [
                [r[v] for v in ("dev", "short", "medium", "long", "mae", "place", "behavior")]
                for r in subset
            ]
        )
        print(f"{name:22} {method:11} n={len(subset)}", " ".join(f"{v:.4f}" for v in values.mean(0)))


def launch(root, recipes, methods, seeds, jobs):
    launch_jobs(root, grid(recipes, methods, seeds), jobs)


def launch_jobs(root, tasks, jobs):
    """Run a grid or an exact registered list, preserving every attempt."""
    root = Path(root)
    if (root / "selection.json").exists():
        raise ValueError("Model selection in this workspace is already frozen")
    work = list(tasks)
    if not work:
        return
    if jobs < 1 or len({item[1:] for item in work}) != len(work):
        raise ValueError("Positive worker count and distinct trials required")
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    log = root / "attempts" / tag
    log.mkdir(parents=True, exist_ok=False)
    write_json(log / "grid.json", dict(jobs=jobs, trials=[job[1:] for job in work], start=utc()))
    print("log", log, flush=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        codes = list(pool.map(lambda job: _launch(root, log, job), work))
    index(root)
    if any(codes):
        raise RuntimeError(
            f"{sum(bool(v) for v in codes)} failed. Inspect {log} and rerun the same command"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("recipes", nargs="*", type=recipe_file)
    parser.add_argument("--methods", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--seeds", nargs="+", type=int, default=PROTOCOL["development_seeds"])
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.recipes:
        launch(args.root, args.recipes, args.methods, args.seeds, args.jobs)
    else:
        show(index(args.root), args.seeds)


if __name__ == "__main__":
    main()
