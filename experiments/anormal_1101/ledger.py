"""Export every development attempt, including failed or interrupted runs.

The summary used for design selection is restricted to the pre-specified seeds.
Additional seeds for the locked models are never included in those means.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from .common import PROTOCOL, digest, read_json, write_json
from .network import MODES
from .scoring import save_rows
from .sweep import collect, recipe_file
from .trial import experiment_folder

MEASURES = (
    "dev",
    "short",
    "medium",
    "long",
    "cal",
    "any_fpr",
    "place",
    "behavior",
    "mae",
    "epoch",
    "train_s",
    "calibration_s",
    "infer_s",
)


def attempts(root):
    """A request and its completion record are kept as a pair even when retried."""
    for launch in sorted((Path(root) / "attempts").glob("*/grid.json")):
        folder = launch.parent
        plan = read_json(launch)
        for name, method, seed in plan["trials"]:
            prefix = f"{name}-{method}-s{seed}"
            req = folder / (prefix + "-request.json")
            result = folder / (prefix + ".json")
            request = read_json(req) if req.exists() else {}
            info = read_json(result) if result.exists() else {}
            run = experiment_folder(root, name, method, seed)
            started = request.get("start")
            end = read_json(run / "result.json") if (run / "result.json").exists() else {}
            outcome = info.get("returncode")
            if outcome is None:
                status = "incomplete" if started else "not_started"
            elif outcome:
                status = "failed"
            elif end["completed"] < started:
                status = "cached"
            else:
                status = "done"
            if outcome == 0 and info["sha256"] != end["sha256"]:
                raise ValueError(f"Stored attempt differs from final checkpoint: {prefix}")
            if request and digest(recipe_file(name)) != request["digest"]:
                raise ValueError(f"Archived recipe differs from submitted one: {name}")
            yield dict(
                attempt=folder.name,
                variant=name,
                method=method,
                seed=seed,
                workers=plan["jobs"],
                start=started,
                end=info.get("completed"),
                status=status,
                returncode=outcome,
                elapsed_s=info.get("elapsed"),
                config_sha256=request.get("digest"),
                model_sha256=info.get("sha256"),
            )


def activity(records):
    """Elapsed time covered by completed, noncached fits, counting concurrent jobs once.

    This measures wall time of the training subprocesses, including their data
    loading, calibration, saving and development scoring. It is not CPU time.
    """
    windows = []
    for row in records:
        if row["status"] != "done":
            continue
        start, end = (datetime.fromisoformat(row[k]) for k in ("start", "end"))
        if start.tzinfo is None or end.tzinfo is None or end < start:
            raise ValueError("Invalid attempt clock")
        windows.append((start, end))
    merged = []
    for a, b in sorted(windows):
        if not merged or a > merged[-1][1]:
            merged.append([a, b])
        else:
            merged[-1][1] = max(merged[-1][1], b)
    seconds = sum((b - a).total_seconds() for a, b in merged)
    return dict(
        done=len(windows),
        seconds=seconds,
        hours=seconds / 3600,
        intervals=[dict(start=a.isoformat(), end=b.isoformat()) for a, b in merged],
    )


def summarize_development(rows, eligible=None):
    groups = defaultdict(list)
    for row in rows:
        method = row["method"]
        allowed = [0] if method == "weekday" else PROTOCOL["development_seeds"]
        if row["seed"] in allowed and row["status"] == "done":
            groups[row["name"], method].append(row)
    for (name, method), runs in sorted(groups.items()):
        seeds = sorted(run["seed"] for run in runs)
        required = [0] if method == "weekday" else PROTOCOL["development_seeds"]
        if len(set(seeds)) != len(seeds):
            raise ValueError("Duplicate seed in a single comparison")
        is_eligible = name in eligible[method] if eligible is not None else None
        if is_eligible and seeds != required:
            raise ValueError("Incomplete development trial in the selection plan")
        scores = np.array([run["dev"] for run in runs])
        yield dict(
            variant=name,
            method=method,
            n=len(seeds),
            seeds=" ".join(map(str, seeds)),
            complete=seeds == required,
            selection_candidate=is_eligible,
            params=runs[0]["params"],
            dev_sd=float(scores.std(ddof=1)) if len(runs) > 1 else None,
            **{k: np.mean([run[k] for run in runs]) for k in MEASURES},
        )


def epoch_rows(root, rows):
    for row in rows:
        folder = experiment_folder(root, row["name"], row["method"], row["seed"])
        src = folder / "epochs.json"
        if not src.exists():
            continue
        for record in read_json(src):
            total, alert, ema, identity, extra = record["loss"]
            cut = record["threshold"]
            yield dict(
                variant=row["name"],
                method=row["method"],
                seed=row["seed"],
                epoch=record["epoch"],
                selected=record["epoch"] == row.get("epoch"),
                utc=record["at"],
                lr=record["lr"],
                loss=total,
                alert_loss=alert,
                ema_loss=ema,
                id_loss=identity,
                ssl_loss=extra,
                cut_short=cut[0],
                cut_medium=cut[1],
                cut_long=cut[2],
                cal=record["calibration"],
                train_s=record["train_s"],
                cal_s=record["cal_s"],
            )


def audit_selection(rows, plan, selected):
    """Reject cherry-picking or failure to fit any declared design."""
    grid = plan["eligible"]
    if set(grid) != set(MODES):
        raise ValueError("Only an explicit four-way comparison can be published")
    fitted = {(row["name"], row["method"], row["seed"]) for row in rows if row["status"] == "done"}
    exclusions = {(a["variant"], a["method"]) for group in plan["ablations"].values() for a in group}
    for method in MODES:
        eligible = set(grid[method])
        seeds = [0] if method == "weekday" else PROTOCOL["development_seeds"]
        need = {(name, method, seed) for name in eligible for seed in seeds}
        if need - fitted:
            raise ValueError("Missing candidate results")
        full = {
            name for name, m, seed in fitted if m == method and all((name, m, s) in fitted for s in seeds)
        }
        leftover = [name for name in full - eligible if (name, method) not in exclusions]
        if leftover:
            raise ValueError(f"Fully fitted candidates omitted for {method}: {leftover}")
        if selected:
            others = {
                (name, seed)
                for name, m, seed in fitted
                if method == m
                and seed not in seeds
                and name != selected[method]
                and (name, m) not in exclusions
            }
            if others:
                raise ValueError("Extra primary seeds fitted for a losing candidate")


def by_condition(root, rows):
    """Paired intervals from saved per-person counts for complete development comparisons."""
    from .uncertainty import comparisons

    keys = {(r["variant"], r["method"]) for r in rows if r["complete"]}
    for name in sorted({x[0] for x in keys}):
        if any((name, m) not in keys for m in MODES):
            continue
        counts = []
        for method in MODES:
            sets = []
            for seed in PROTOCOL["development_seeds"]:
                path = experiment_folder(root, name, method, 0 if method == "weekday" else seed)
                sets.append(read_json(path / "result.json")["dev"]["counts"])
            counts.append(sets)
        for row in comparisons(np.asarray(counts)[:, :, :, None]):
            yield dict(variant=name, **row)


def export(root, dest):
    dest.mkdir(exist_ok=True, parents=True)
    rows = collect(root)
    if not rows:
        raise ValueError("No trials")
    lock = read_json(root / "selection.json") if (root / "selection.json").exists() else None
    grid = lock["plan"]["eligible"] if lock else None
    if lock:
        audit_selection(rows, lock["plan"], lock["winners"])
    summaries = list(summarize_development(rows, grid))
    records = list(attempts(root))
    write_json(dest / "activity.json", activity(records))
    tables = {
        "fits": rows,
        "attempts": records,
        "epochs": list(epoch_rows(root, rows)),
        "conditions": summaries,
        "development_intervals": list(by_condition(root, summaries)),
    }
    for key, values in tables.items():
        if values:
            # Incomplete rows do not have a result yet.
            fields = list(dict.fromkeys(k for value in values for k in value))
            save_rows(dest / (key + ".csv"), [{k: v.get(k) for k in fields} for v in values])
    print(len(rows), "unique fits,", len(records), "attempts,", len(summaries), "development groups")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--dest", type=Path)
    args = p.parse_args()
    export(args.root, args.dest or args.root / "ledger")
