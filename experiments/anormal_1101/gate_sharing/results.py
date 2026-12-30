"""Produce the full G1 development comparison, tied-row contrasts and release archive."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from .. import metrics, release, uncertainty
from ..clock_shape.results import long_events
from ..common import CLOCK, HERE, PEOPLE, digest, load_npz, read_json, write_json
from ..native.results import audit, scoring_episodes
from ..prepare import features_dir
from ..quality import dump_csv
from ..windows import targets
from . import effects, forecast
from . import training as tr

TABLES = ("seeds.csv", "people.csv", "long_events.csv", "intervals.csv")


def read(dest, key):
    name, _ = key
    folder = tr.folder(dest, key)
    if name in tr.BASE:
        entry = read_json(folder / "result.json")
        info = {
            **entry,
            "free_parameters": entry["parameters"],
            "calibration": entry["cal"]["macro"],
        }
    else:
        info = {
            **read_json(folder / "fit.json"),
            "infer_s": read_json(folder / "forecast.json")["infer_s"],
        }
    return info, load_npz(folder / "dev.npz")


def participants(label, daily):
    total = daily.sum(axis=1)
    values = uncertainty.f1_values(total)
    for pid, counts, scores in zip(PEOPLE, total, values, strict=True):
        data = {**label, "person": pid, "macro": float(scores.mean())}
        for scope, v, value in zip(CLOCK, counts, scores, strict=True):
            data[scope] = float(value)
            for k, count in zip(("tp", "fp", "fn", "tn"), v, strict=True):
                data[f"{scope}_{k}"] = int(count)
        yield data


def collect(root, dest):
    data = targets(root, "dev", read_json(features_dir(root) / "catalog.json"))
    events, underway = scoring_episodes(root)
    long = [[r for r in per_person if r["scale"] == 2] for per_person in events]
    rows, people, episodes = [], [], []
    cache = {}
    for key in tr.roster():
        name, seed = key
        info, pred = read(dest, key)
        cut = info["threshold"]
        expected = info["dev"] if "dev" in info else metrics.summarize(data, pred, cut)
        value, daily = audit(data, info, pred, cut, expected, long)
        cache[key] = daily
        label = {"model": name, "seed": seed}
        people.extend(participants(label, daily))
        incidents = long_events(long, pred["prob"] >= np.asarray(cut, np.float32))
        episodes.extend({**label, **r} for r in incidents)
        rows.append(
            {
                **label,
                "reused": int(name in tr.BASE),
                "free_parameters": info["free_parameters"],
                "encoder_mac": info.get("encoder_mac"),
                "calibration": info["calibration"],
                "calibration_s": info["calibration_s"],
                "onset_24h": np.mean([r["onset_24h"] for r in incidents]),
                "already_on": np.mean([r["already_on"] for r in incidents]),
                **value,
            }
        )
    counts = {
        k: np.stack([cache[k, 0 if k == "weekday" else seed] for seed in tr.SEEDS])
        for k in effects.CANDIDATES
    }
    intervals, half = effects.tables(counts)
    checks = {
        "hours": int(np.prod(data["y"].shape[:2])),
        "long_events": sum(map(len, long)),
        "underway": underway,
        "rows": len(rows),
        "people": len(people),
        "intervals": len(intervals),
        "cases": len(episodes),
        "same_size_pairs": len(effects.SAME_SIZE),
        "joint_half_width": half,
    }
    if (len(rows), len(people), len(episodes), len(intervals)) != (52, 624, 1092, 236):
        raise ValueError("Unexpected G1 results")
    for k, label in (("center", "-".join(effects.CENTRAL)), ("gap", "ifgo-best")):
        matches = [
            r for r in intervals if r["scope"] == "macro" and r["label"] == label
        ]
        if len(matches) != 1:
            raise ValueError("Missing G1 contrast")
        checks[k] = matches[0]
    return checks, (rows, people, episodes, intervals)


def build(root, dest):
    seal = forecast.verify(root, dest, estimates=True)
    checks, outputs = collect(root, dest)
    checks["lock"] = seal
    checks["estimates"] = digest(dest / "estimates.json")
    out = dest / "tables"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        d = Path(temp)
        for file, rows in zip(TABLES, outputs, strict=True):
            dump_csv(d / file, rows)
        checks["files"] = {f: digest(d / f) for f in TABLES}
        write_json(d / "checks.json", checks)
        for p in d.iterdir():
            if (out / p.name).exists() and digest(out / p.name) != digest(p):
                raise ValueError("Different archived table: " + p.name)
        for p in d.iterdir():
            if not (out / p.name).exists():
                p.replace(out / p.name)
    return checks


def bundle(dest, output):
    members = {
        "G1.md": HERE / "gate_sharing/README.md",
        "PLAN.md": HERE / "gate_sharing/PLAN.md",
    }
    files = [dest / f for f in ("plan.json", "lock.json", "estimates.json")]
    for f in files[1:3]:
        files.extend(dest / k for k in read_json(f)["files"])
    files.extend(dest / "tables" / f for f in (*TABLES, "checks.json"))
    release.attach(members, dest, files, "g1")
    release.write_zip(output, members)
    return {"archive": output.name, "files": len(members), "sha256": digest(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--zip", type=Path)
    args = parser.parse_args()
    print(build(args.root.resolve(), args.dest.resolve()), flush=True)
    if args.zip:
        print(bundle(args.dest, args.zip))


if __name__ == "__main__":
    main()
