"""Compare C1 development estimates to matched W1 repeat updates and original r39 weights."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from .. import metrics, outcomes, release
from ..common import HERE, digest, load_npz, read_json, write_json
from ..development_pairs import paired_effects
from ..native.results import audit, scoring_episodes
from ..network import MODES, NEURAL
from ..prepare import features_dir
from ..quality import dump_csv
from ..weekly_pairs import fit as weekly
from ..weekly_pairs.results import locate
from ..windows import targets
from . import shape, study

CENTER = ("clock", "relative")
PAIRS = (
    CENTER,
    ("clock", "magnitude"),
    ("relative", "magnitude"),
    ("magnitude", "repeat"),
    ("clock", "repeat"),
    ("relative", "repeat"),
    ("repeat", "base"),
)
TABLES = ("seeds.csv", "intervals.csv", "events.csv", "schedule.csv")


def schedule(root, control, dest):
    for method in NEURAL:
        for seed in weekly.SEEDS:
            _, base, history = locate(root, control, ("repeat", method, seed))
            for rule in shape.EXTRA:
                key = (rule, method, seed)
                folder = study.directory(dest, key)
                record = read_json(folder / "fit.json")
                expected = base["parameters"] + 40 * shape.EXTRA[rule]
                if record["parameters"] != expected:
                    raise ValueError("Different capacity increment")
                for row, reference in zip(
                    read_json(folder / "epochs.json")[1:], history, strict=True
                ):
                    fields = (
                        "epoch",
                        "lr",
                        "schedule",
                        "steps",
                        "hours",
                        "pairs",
                        "discordant",
                    )
                    if not all(row[k] == reference[k] for k in fields):
                        raise ValueError("C1 updates differ from W1 repeat")
                    yield {
                        "method": method,
                        "seed": seed,
                        "setting": rule,
                        **{k: row[k] for k in fields[:-1]},
                    }


def read_output(root, control, dest, key):
    rule = key[0]
    if rule in shape.EXTRA:
        folder = study.directory(dest, key)
        info = read_json(folder / "fit.json")
        info["infer_s"] = read_json(folder / "forecast.json")["infer_s"]
    else:
        folder, info, _ = locate(root, control, key)
    return info, load_npz(folder / "dev.npz")


def long_events(episodes, flags):
    items = outcomes.event_outcomes(episodes, flags)
    for r in items:
        for field in ("first", "onset"):
            h = r[field + "_h"]
            r[field + "_24h"] = int(h is not None and h <= 24)
    return items


def comparisons(cache):
    blocks = {
        rule: np.stack(
            [
                np.stack(
                    [cache[rule, m, 0 if m == "weekday" else s] for s in weekly.SEEDS]
                )
                for m in MODES
            ]
        )
        for rule in shape.RULES
    }
    return list(paired_effects(blocks, PAIRS, CENTER))


def tables(root, control, dest):
    if (
        study.plan(root, dest) != read_json(dest / "plan.json")
        or study.lock(dest) != read_json(dest / "lock.json")
        or study.inventory(dest) != read_json(dest / "estimates.json")
    ):
        raise ValueError("Unverified C1 experiment")
    schedules = list(schedule(root, control, dest))
    data = targets(root, "dev", read_json(features_dir(root) / "catalog.json"))
    episodes, underway = scoring_episodes(root)
    long = [[r for r in person if r["scale"] == 2] for person in episodes]
    counts, rows, cases = {}, [], []
    for rule in shape.RULES:
        for method in MODES:
            for seed in (0,) if method == "weekday" else weekly.SEEDS:
                key = (rule, method, seed)
                info, pred = read_output(root, control, dest, key)
                cut = info["threshold"]
                expected = (
                    info["dev"] if "dev" in info else metrics.summarize(data, pred, cut)
                )
                values, counts[key] = audit(data, info, pred, cut, expected, long)
                events = long_events(long, pred["prob"] >= np.asarray(cut, np.float32))
                label = {"setting": rule, "method": method, "seed": seed}
                cases.extend({**label, **r} for r in events)
                rows.append(
                    {
                        **label,
                        "source_setting": "base"
                        if rule == "repeat" and method == "weekday"
                        else rule,
                        "calibration_s": info["calibration_s"],
                        "encoder_mac": info.get("encoder_mac"),
                        "prepare_s": info.get("prepare_s"),
                        "onset_24h": np.mean([r["onset_24h"] for r in events]),
                        "already_on": np.mean([r["already_on"] for r in events]),
                        **values,
                    }
                )
    estimates = comparisons(counts)
    center = [
        r
        for r in estimates
        if r["setting"] == "-".join(CENTER)
        and r["scope"] == "macro"
        and r["contrast"] in ("independent", "independent-shared")
    ]
    if (len(rows), len(cases), len(estimates), len(schedules), len(center)) != (
        50,
        1050,
        276,
        108,
        2,
    ):
        raise ValueError("Incomplete C1 comparisons")
    checks = {
        "center": center,
        "lock": digest(dest / "lock.json"),
        "estimates": digest(dest / "estimates.json"),
        "w1": digest(control / "plan.json"),
        "hours": int(np.prod(data["y"].shape[:2])),
        "long_events": sum(map(len, long)),
        "underway": underway,
        "schedules_matching": len(schedules),
        "rows": len(rows),
        "intervals": len(estimates),
        "distinct_models": len(list(study.tasks())) + 19,
    }
    out = dest / "tables"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        directory = Path(temp)
        for file, content in zip(
            TABLES, (rows, estimates, cases, schedules), strict=True
        ):
            dump_csv(directory / file, content)
        checks["files"] = {k: digest(directory / k) for k in TABLES}
        write_json(directory / "checks.json", checks)
        for f in directory.iterdir():
            if (out / f.name).exists() and digest(f) != digest(out / f.name):
                raise ArithmeticError("Different C1 comparison table")
        for f in directory.iterdir():
            if not (out / f.name).exists():
                f.replace(out / f.name)
    return checks


def bundle(root, control, dest, output):
    members = {
        "C1.md": HERE / "clock_shape/README.md",
        "PLAN.md": HERE / "clock_shape/PLAN.md",
    }
    release.attach(members, root, weekly.parents(root), "prefix")
    references = [control / "plan.json"]
    for m in NEURAL:
        for s in weekly.SEEDS:
            folder = weekly.folder(control, ("repeat", m, s))
            references.extend(
                folder / k for k in sorted(weekly.OUTPUTS | {"manifest.json"})
            )
    release.attach(members, control, references, "w1")
    files = [dest / f for f in ("plan.json", "lock.json", "estimates.json")]
    for f in files[1:3]:
        files.extend(dest / k for k in read_json(f)["files"])
    files.extend(dest / "tables" / name for name in (*TABLES, "checks.json"))
    release.attach(members, dest, files, "c1")
    release.write_zip(output, members)
    return {"archive": output.name, "files": len(members), "sha256": digest(output)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("w1", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--zip", type=Path)
    args = p.parse_args()
    print(tables(args.root, args.w1, args.dest), flush=True)
    if args.zip:
        print(bundle(args.root, args.w1, args.dest, args.zip))


if __name__ == "__main__":
    main()
