"""Choose finalists by development scores and freeze weights before generating any final year."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .common import (
    FINALS,
    HERE,
    PROTOCOL,
    VERSION,
    digest,
    read_json,
    source_digest,
    utc,
    verify_files,
    write_json,
)
from .generate import GENERATOR, require_lock
from .network import MODES, NEURAL
from .prepare import FEATURE_SOURCE, features_dir
from .runtime import Engine
from .sweep import recipe_file
from .trial import (
    TRAINER_FILES,
    compatible,
    environment,
    experiment_folder,
    materialize_config,
)
from .windows import WindowBank

FIXED = (
    *GENERATOR,
    *FEATURE_SOURCE,
    *TRAINER_FILES,
    "runtime.py",
    "carry.py",
    "carry_scores.py",
    "id_switch.py",
    "weekday.py",
    "freeze.py",
    "inference.py",
    "metrics.py",
    "scoring.py",
    "recheck.py",
    "supplement.py",
    "timing.py",
    "ledger.py",
    "wording.py",
    "outcomes.py",
    "transitions.py",
    "uncertainty.py",
)


def runs_for(method, *, final=False):
    if method == "weekday":
        return [0]
    return PROTOCOL["locked_seeds" if final else "development_seeds"]


def rank(root, method, candidates):
    if not candidates or len(candidates) != len(set(candidates)):
        raise ValueError("List all distinct contenders")
    scores = []
    for name in candidates:
        data = []
        for seed in runs_for(method):
            folder = experiment_folder(root, name, method, seed)
            result = read_json(folder / "result.json")
            if (result["method"], result["variant"], result["seed"]) != (method, name, seed):
                raise ValueError("Run identity mismatch")
            data.append(result)
        scores.append(
            dict(
                variant=name,
                seeds=runs_for(method),
                parameters=data[0]["parameters"],
                mean_dev=float(np.mean([v["dev"]["macro"] for v in data])),
                mean_train_s=float(np.mean([v["train_s"] for v in data])),
            )
        )
    return sorted(scores, key=lambda r: (-r["mean_dev"], r["parameters"], r["mean_train_s"], r["variant"]))


def choices(root, grid):
    if set(grid) != set(MODES):
        raise ValueError("All four methods must be compared")
    if len({len(grid[m]) for m in NEURAL}) != 1:
        raise ValueError("Unequal development tuning budgets")
    ranking = {method: rank(root, method, grid[method]) for method in MODES}
    winners = {method: rows[0]["variant"] for method, rows in ranking.items()}
    count = [ranking[m][0]["parameters"] for m in NEURAL]
    return winners, ranking, max(count) / min(count)


def official_jobs(winners, extras):
    jobs = {}

    def add(group, method, variant, seeds):
        if method not in MODES or not seeds:
            raise ValueError("Missing method or seeds")
        for seed in seeds:
            if seed not in runs_for(method, final=True):
                raise ValueError("Unregistered random seed")
            key = (variant, method, seed)
            if key not in jobs:
                jobs[key] = dict(variant=variant, method=method, seed=seed, groups=[])
            if group in jobs[key]["groups"]:
                raise ValueError("Duplicate model in comparison")
            jobs[key]["groups"].append(group)

    for method, variant in winners.items():
        add("primary", method, variant, runs_for(method, final=True))
    for group, conditions in extras.items():
        if group == "primary" or not conditions:
            raise ValueError("Invalid ablation group")
        for condition in conditions:
            m = condition["method"]
            add(group, m, condition["variant"], condition.get("seeds", runs_for(m)))
    return list(jobs.values())


def check_cells(plan, work):
    """Fail before generating the held-out inputs if any comparison lacks a fitted cell."""
    roster = {(r["method"], r["variant"], r["seed"]) for r in work}
    used = set()
    for section in ("contrasts", "interactions", "factorials"):
        for row in plan.get(section, []):
            if not row["name"] or row["name"] in used:
                raise ValueError("Comparison names must be unique")
            used.add(row["name"])
            deterministic = section == "factorials" and row.get("method") == "weekday"
            allowed = [0] if deterministic else PROTOCOL["locked_seeds"]
            seeds = row.get("seeds", [0] if deterministic else PROTOCOL["development_seeds"])
            if not seeds or len(seeds) != len(set(seeds)) or not set(seeds) <= set(allowed):
                raise ValueError("Unregistered or duplicate comparison seeds")
            if section == "contrasts":
                cells = [tuple(row[k]) for k in ("full", "reduced")]
            elif section == "factorials":
                cells = [(row["method"], row[k]) for k in ("both", "first_only", "second_only", "neither")]
            else:
                if row["control"] not in PROTOCOL["controls"]:
                    raise ValueError("Choose a control for the interaction")
                cells = [
                    (m, row[k]) for m in ("independent", row["control"]) for k in ("base", "augmented")
                ]
            if len(set(cells)) != len(cells):
                raise ValueError("Repeated cell in a comparison")
            for m, v in cells:
                for seed in [0] if m == "weekday" else seeds:
                    if (m, v, seed) not in roster:
                        raise ValueError(f"Missing locked comparison cell {m} {v} {seed}")
    known = {r["name"] for r in plan.get("contrasts", [])}
    if any(item[0] not in known for chart in plan.get("contrast_charts", []) for item in chart["rows"]):
        raise ValueError("Comparison figure has an unknown reference")


def check_recipe(engine, recipe, method):
    """Recipes must recreate what was actually trained, including earlier default values."""
    arch, windows, fit = materialize_config(recipe, method)
    spec = compatible(engine.spec)
    if recipe["name"] != spec["variant"] or vars(windows) != spec["windows"] or windows != engine.windows:
        raise ValueError("Inconsistent recipe or window settings")
    if method == "weekday":
        from .weekday import options

        if (
            spec["settings"] != options(recipe)
            or fit.pos_power != spec["pos_power"]
            or spec.get("edge_strength", 0.0) != fit.edge_strength
        ):
            raise ValueError("Inconsistent statistical settings")
    elif spec["fit"] != vars(fit) or spec["arch"] != vars(arch) or engine.state.cfg != arch:
        raise ValueError("Inconsistent neural settings")


def guard_external(root, lock):
    """Detect edits after pre-test commitment. The saved hashes also cover the analysis code."""
    verify_files(HERE, lock["source"])
    verify_files(root, lock["frozen_files"])


def seal(root, plan):
    root = Path(root)
    dest = root / "selection.json"
    if dest.exists():
        lock = require_lock(root)
        if lock["plan"] != plan:
            raise ValueError("Selection is immutable")
        guard_external(root, lock)
        return lock
    if any((root / base / VERSION / name).exists() for name in FINALS for base in ("features", "corpus")):
        raise RuntimeError("A final branch already exists before selecting the models")
    winners, ranking, ratio = choices(root, plan["eligible"])
    from .ledger import audit_selection
    from .sweep import collect

    audit_selection(collect(root), plan, winners)
    if ratio > 1.05 and not plan.get("parameter_exception"):
        raise ValueError("The parameter match is outside the registered tolerance")
    work = official_jobs(winners, plan["ablations"])
    check_cells(plan, work)
    if len(plan.get("improvement_rounds", [])) < 3:
        raise ValueError("Document three or more cycles of hypotheses and results")
    dev_index = root / "corpus" / VERSION / "prefix.json"
    prefix = features_dir(root) / "manifest.json"
    manifest = read_json(prefix)
    expected = source_digest(FEATURE_SOURCE)
    if manifest["source"]["code"] != expected or manifest["source"]["data"] != digest(dev_index):
        raise ValueError("Different input code or data than the frozen prefix")
    verify_files(prefix.parent, manifest["files"])
    verify_files(root, read_json(dev_index))
    files = [
        dev_index,
        prefix,
        root / "vectors" / VERSION / "prefix.json",
        root / "checks" / "prefix" / "summary.json",
    ]
    if read_json(files[-1])["status"] != "passed":
        raise ValueError("Quality checks failed")
    recipes = {}
    last_bank = None
    signals_manifest = None
    for item in sorted(work, key=lambda r: (r["variant"], r["method"], r["seed"])):
        name, method, seed = item["variant"], item["method"], item["seed"]
        folder = experiment_folder(root, name, method, seed)
        engine = Engine(folder)
        if engine.method != method or engine.result["variant"] != name or engine.spec["seed"] != seed:
            raise ValueError("Run settings do not match the plan")
        if engine.spec["data"] != digest(prefix):
            raise ValueError("Input sets differ")
        recipes[name] = read_json(recipe_file(name))
        check_recipe(engine, recipes[name], method)
        if "state_probe" in item["groups"]:
            from .carry import check_supported

            if engine.statistical:
                raise ValueError("State probe needs a recurrent model")
            check_supported(engine.state.cfg, engine.windows)
        if engine.windows.rhythm:
            from .rhythm import directory, verify

            if signals_manifest is None:
                verify(root)
                parent = directory(root)
                signals_manifest = parent / "manifest.json"
                files.append(signals_manifest)
                files.extend(parent / n for n in read_json(signals_manifest)["files"])
            if engine.spec["rhythm_source"] != digest(signals_manifest):
                raise ValueError("Auxiliary observation summaries differ from training")
        model = folder / ("statistics.npz" if method == "weekday" else "best.pt")
        files.extend([model, folder / "settings.json", folder / "result.json"])
        item.update(threshold=engine.result["threshold"], sha256=digest(model))
        if "primary" in item["groups"]:
            if last_bank is None or last_bank.windows != engine.windows:
                last_bank = WindowBank(root, engine.windows)
            engine.fit_support(root, last_bank)
            files.append(folder / "support.json")
        print("verified", name, method, seed, flush=True)
    frozen_files = {str(file.relative_to(root)): digest(file) for file in files}
    fixed = list(dict.fromkeys(FIXED))
    current = environment()
    lock = dict(
        complete=True,
        version=VERSION,
        issued_at=utc(),
        plan=plan,
        ranking=ranking,
        winners=winners,
        parameter_ratio=ratio,
        jobs=work,
        recipes=recipes,
        generator=source_digest(GENERATOR),
        source=source_digest(fixed),
        environment=current,
        frozen_files=frozen_files,
    )
    write_json(dest, lock, exclusive=True)
    guard_external(root, require_lock(root))
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    plan = read_json(args.plan)
    winners, ranking, ratio = choices(args.root, plan["eligible"])
    print(json.dumps(dict(winners=winners, ranking=ranking, parameter_ratio=ratio), indent=2))
    if args.seal:
        seal(args.root, plan)
        print("selection sha256", digest(args.root / "selection.json"))


if __name__ == "__main__":
    main()
