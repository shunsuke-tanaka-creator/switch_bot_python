"""Development-only evidence for the next design, including negative and missing examples."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .common import (
    CAL_END,
    CLOCK,
    FIT_END,
    PEOPLE,
    PROFILES,
    corpus,
    load_npz,
    read_json,
)
from .metrics import confusions, statistics
from .network import MODES
from .outcomes import ranking_metrics, stratified
from .prepare import features_dir
from .scoring import save_rows
from .transitions import intervals, profile
from .trial import experiment_folder
from .windows import targets


def masks(root):
    fields = [
        "unobserved",
        "uncarried",
        "outage",
        "task",
        "planned",
        "workday",
        "month",
        "remote",
        "family",
    ]
    sample = {k: [] for k in fields}
    for pid in PEOPLE:
        t = load_npz(corpus(root, pid, "2033") / "truth.npz")
        for k in fields:
            values = t[k]
            if len(values) == 365:
                values = values.repeat(24)
            sample[k].append(values[CAL_END - FIT_END :])
    meta = {k: np.stack(v) for k, v in sample.items()}
    bank = features_dir(root)
    fresh = np.load(bank / "fresh.npy", mmap_mode="r")[:, CAL_END:]
    visible = np.load(bank / "visibility.npy", mmap_mode="r")[:, CAL_END:]
    yield "all", "all", np.ones_like(fresh)
    yield "condition", "fresh", fresh
    yield "condition", "no_session", ~fresh
    yield "condition", "steps_unavailable", visible[:, :, 1] == 0
    yield "condition", "planned", meta["planned"]
    yield "condition", "no_coverage", meta["unobserved"]
    yield "condition", "left_phone", meta["uncarried"]
    yield "condition", "outage", meta["outage"] > 0
    yield "condition", "working_day", meta["workday"]
    yield "condition", "day_off", ~meta["workday"]
    yield "condition", "remote", meta["remote"]
    for index, label in enumerate(CLOCK):
        for k in range(4):
            mark = meta["family"][:, :, index]
            yield "family_" + label, str(k), (mark == -1) | (mark == k)
    for k, pid in enumerate(PEOPLE):
        yield "person", pid, np.arange(len(PEOPLE))[:, None] == k
    for pattern in sorted({p.pattern for p in PROFILES.values()}):
        yield "pattern", pattern, np.array([PROFILES[pid].pattern == pattern for pid in PEOPLE])[:, None]
    hour = np.arange(fresh.shape[1])[None, :] % 24
    for start, stop in [(0, 6), (6, 11), (11, 15), (15, 20), (20, 24)]:
        yield "hour", f"{start:02d}-{stop - 1:02d}", (hour >= start) & (hour < stop)
    for m in range(7, 13):
        yield "month", str(m), meta["month"] == m


def inspect(root, recipes, seeds):
    truth = targets(root, "dev", read_json(features_dir(root) / "catalog.json"))["y"]
    selected = list(masks(root))
    timeline = list(intervals(truth))
    for variant in recipes:
        entries, strata, history = [], [], []
        for method in MODES:
            for seed in [0] if method == "weekday" else seeds:
                folder = experiment_folder(root, variant, method, seed)
                if not (folder / "result.json").exists():
                    continue
                result = read_json(folder / "result.json")
                score = load_npz(folder / "dev.npz")["prob"]
                cut = np.array(result["threshold"], np.float32)
                flags = score >= cut
                assert (
                    abs(statistics(confusions(truth, flags))["f1"].mean() - result["dev"]["macro"]) < 1e-8
                )
                ranking = ranking_metrics(truth, score)
                label = dict(method=method, seed=seed)
                for i, horizon in enumerate(CLOCK):
                    entries.append(
                        dict(
                            label,
                            horizon=horizon,
                            threshold=float(cut[i]),
                            calibration=result["cal"]["horizon"][i],
                            dev=result["dev"]["horizon"][i],
                            prevalence=float(truth[:, :, i].mean()),
                            alert_fraction=float(flags[:, :, i].mean()),
                            ap=ranking["ap_" + horizon],
                            fpr=result["dev"]["fpr"][i],
                            recall=result["dev"]["recall"][i],
                        )
                    )
                history.extend(dict(label, **row) for row in profile(timeline, flags))
                for row in stratified(truth, flags, selected):
                    strata.append(dict(label, **row))
                print(
                    variant,
                    method,
                    seed,
                    "F1/AP",
                    round(result["dev"]["macro"], 4),
                    round(ranking["ap"], 4),
                    "fresh/none",
                    *(
                        round(row["f1"], 3)
                        for row in strata
                        if row["method"] == method
                        and row["seed"] == seed
                        and row["level"] in ["fresh", "no_session"]
                        and row["horizon"] in CLOCK
                    ),
                )
        path = Path(root) / "diagnostics" / variant
        path.mkdir(exist_ok=True, parents=True)
        save_rows(path / "scores.csv", entries)
        save_rows(path / "groups.csv", strata)
        save_rows(path / "transitions.csv", history)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("root", type=Path)
    args.add_argument("recipes", nargs="+")
    args.add_argument("--seeds", nargs="+", type=int, default=[37, 73, 127])
    params = args.parse_args()
    inspect(params.root, params.recipes, params.seeds)
