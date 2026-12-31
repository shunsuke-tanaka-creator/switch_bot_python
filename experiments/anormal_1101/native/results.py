"""Verify and score S1 using only the registered development clocks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .. import outcomes, release, uncertainty
from ..common import (
    CAL_END,
    CLOCK,
    DEV_END,
    FIT_END,
    HERE,
    PEOPLE,
    WARMUP,
    corpus,
    digest,
    load_npz,
    read_json,
    source_digest,
    write_json,
)
from ..metrics import summarize
from ..network import MODES, NEURAL
from ..prepare import features_dir
from ..quality import dump_csv
from ..windows import targets
from . import fit

ARMS = ("base", "switch", "cut", "window", "stream")
EFFECTS = (
    ("stream", "window"),
    ("stream", "cut"),
    ("cut", "switch"),
    ("switch", "base"),
)


def scoring_episodes(root):
    lo, hi = CAL_END - FIT_END, DEV_END - FIT_END
    episodes, underway = [], 0
    for person in PEOPLE:
        full = read_json(corpus(root, person, "2033") / "episodes.json")
        ongoing = [r for r in full if r["start"] < lo < r["stop"]]
        underway += len(ongoing)
        episodes.append(
            [
                {**r, "start": r["start"] - lo, "stop": r["stop"] - lo}
                for r in full
                if lo <= r["start"] < r["stop"] <= hi
            ]
        )
    return episodes, underway


def read(root, dest, method, seed):
    base = fit.parent(root, method, seed)
    r = read_json(base / "result.json")
    model = "statistics.npz" if method == "weekday" else "best.pt"
    if digest(base / model) != r["sha256"]:
        raise ValueError("The r25 baseline changed")
    pred = load_npz(base / "dev.npz")
    yield "base", r, pred, r["threshold"], r["dev"]
    if method == "weekday":
        return
    for rule in fit.RULES:
        folder = dest / f"{rule}-{method}-{seed}"
        x = fit.verify(folder)
        if (
            x["parent"] != r["sha256"]
            or x["plan"] != digest(dest / "plan.json")
            or (rule, method, seed) != (x["rule"], x["method"], x["seed"])
            or x["parameters"] != r["parameters"]
        ):
            raise ValueError("Unmatched trial")
        logs = read_json(folder / "epochs.json")
        if len(logs) != fit.EPOCHS + 1 or any(
            a["hours"] != (FIT_END - WARMUP) * len(PEOPLE) or a["steps"] != 26
            for a in logs[1:]
        ):
            raise ValueError("Incomplete or unequal training budget")
        best = max(logs, key=lambda a: a["calibration"])
        if x["cut"] != best["cut"] or x["epoch"] != best["epoch"]:
            raise ValueError("Calibration policy changed")
        if rule == "stream":
            warm = load_npz(folder / "switch.npz")
            unchanged = {
                **x["switch_time"],
                "epoch": 0,
                "train_s": 0,
                "parameters": r["parameters"],
            }
            yield "switch", unchanged, warm, r["threshold"], x["switch"]
            yield "cut", unchanged, warm, logs[0]["cut"], x["cut_only"]
        yield rule, x, load_npz(folder / "dev.npz"), x["cut"], x["dev"]


def audit(data, info, pred, cut, expected, events):
    metrics = summarize(data, pred, cut)
    if metrics != expected:
        raise ArithmeticError(
            "Mismatch between saved predictions and scored development rows"
        )
    flags = pred["prob"] >= np.asarray(cut, np.float32)
    daily = outcomes.daily_counts(data["y"], flags)
    if not np.array_equal(daily.sum(1), metrics["counts"]):
        raise ArithmeticError("Different confusion totals")
    incidents = [
        e for e in outcomes.event_outcomes(events, flags) if e["horizon"] == CLOCK[2]
    ]
    if not incidents:
        raise ValueError("No long episodes")
    row = {
        "macro": metrics["macro"],
        **dict(zip(CLOCK, metrics["horizon"], strict=True)),
        "any_fpr": metrics["any_fpr"],
        "long_fpr": metrics["fpr"][2],
        "incident_long": len(incidents),
        "found_24h": np.mean(
            [e["first_h"] is not None and e["first_h"] <= 24 for e in incidents]
        ),
        "capped_h": np.mean([e["capped_h"] for e in incidents]),
        **{k: metrics[k] for k in ("place", "behavior", "mae")},
        **{k: info[k] for k in ("parameters", "epoch", "train_s", "infer_s")},
        "warm_s": info.get("warm_s", 0),
        **dict(zip(("short_cut", "middle_cut", "long_cut"), cut, strict=True)),
    }
    return row, daily


def estimate(counts):
    for arm in ARMS:
        yield from ({"setting": arm, **r} for r in uncertainty.comparisons(counts[arm]))
    for high, low in EFFECTS:
        for i, method in enumerate(NEURAL):
            pair = np.stack((counts[high][i], counts[low][i]))
            points, noise = uncertainty.bootstrap(pair)
            effect = points[0] - points[1]
            boot = noise[:, 0] - noise[:, 1]
            values = uncertainty.f1_values(pair.sum(3)).mean(2)
            by_seed = values[0] - values[1]
            for j, clock in enumerate((*CLOCK, "macro")):

                def scalar(a, k=j):
                    return a[..., k] if k < len(CLOCK) else a.mean(-1)

                yield {
                    "setting": f"{high}-{low}",
                    "scope": clock,
                    "contrast": method,
                    "estimate": float(scalar(effect)),
                    "seeds": len(fit.SEEDS),
                    "seed_sd": float(scalar(by_seed).std(ddof=1)),
                    **uncertainty.percentile(scalar(boot)),
                }


def build(root, dest):
    plan = read_json(dest / "plan.json")
    if plan["code"] != source_digest(fit.FILES):
        raise ValueError("Requires the S1 trainer that created the work directory")
    catalog = read_json(features_dir(root) / "catalog.json")
    truth = targets(root, "dev", catalog)
    incidents, underway = scoring_episodes(root)
    rows, counts = [], {}
    for method in MODES:
        for seed in (0,) if method == "weekday" else fit.SEEDS:
            for arm, info, values, cut, expected in read(root, dest, method, seed):
                row, totals = audit(truth, info, values, cut, expected, incidents)
                rows.append({"setting": arm, "method": method, "seed": seed, **row})
                counts[arm, method, seed] = totals
    arrays = {
        arm: np.stack(
            [
                np.stack(
                    [
                        counts[arm, m, s] if m != "weekday" else counts["base", m, 0]
                        for s in fit.SEEDS
                    ]
                )
                for m in MODES
            ]
        )
        for arm in ARMS
    }
    intervals = list(estimate(arrays))
    out = dest / "tables"
    dump_csv(out / "seeds.csv", rows)
    dump_csv(out / "intervals.csv", intervals)
    summary = {
        "protocol": digest(dest / "plan.json"),
        "reused_statistic": True,
        "start_excluded_from_delays_only": underway,
        "n_hours": int(np.prod(truth["y"].shape[:2])),
        "registered_effect": next(
            row
            for row in intervals
            if row["setting"] == "stream-window"
            and row["contrast"] == "independent"
            and row["scope"] == "macro"
        ),
        "files": {k: digest(out / k) for k in ("intervals.csv", "seeds.csv")},
    }
    write_json(out / "checks.json", summary)
    return summary


def bundle(root, dest, path):
    files = [dest / "plan.json"]
    parents = []
    for rule, method, seed in fit.tasks():
        folder = dest / f"{rule}-{method}-{seed}"
        files += [
            folder / "result.json",
            *(folder / name for name in fit.verify(folder)["files"]),
        ]
    for method in MODES:
        for seed in (0,) if method == "weekday" else fit.SEEDS:
            folder = fit.parent(root, method, seed)
            model = "statistics.npz" if method == "weekday" else "best.pt"
            parents.extend(
                folder / name
                for name in ("settings.json", "result.json", "dev.npz", model)
            )
    files.extend(
        dest / "tables" / name for name in ("checks.json", "intervals.csv", "seeds.csv")
    )
    members = {
        "S1.md": HERE / "native" / "README.md",
        "PLAN.md": HERE / "native" / "PLAN.md",
    }
    release.attach(members, root, parents, "prefix")
    release.attach(members, dest, files, "s1")
    release.write_zip(path, members)
    return {
        "file": path.name,
        "files": len(members),
        "sha256": digest(path),
        "size": path.stat().st_size,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--zip", type=Path)
    args = p.parse_args()
    root, dest = args.prefix.resolve(), args.study.resolve()
    if not (dest / "plan.json").exists():
        raise FileNotFoundError("Run the S1 training jobs first")
    fit.register(root, dest)
    print(build(root, dest))
    if args.zip:
        print(bundle(root, dest, args.zip))


if __name__ == "__main__":
    main()
