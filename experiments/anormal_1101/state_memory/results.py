"""M1 paired contrasts from the development decisions. No access to the final year."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from .. import release, reproduce
from ..common import (
    HERE,
    PEOPLE,
    VERSION,
    digest,
    load_npz,
    read_json,
    source_digest,
    write_json,
)
from ..development_pairs import paired_effects
from ..native.results import scoring_episodes
from ..network import MODES
from ..quality import dump_csv
from ..response_updates.results import metrics_by_clock, validate_previous
from . import readout, study, views

CENTER = ("weekly", "state")
PAIRS = tuple(("weekly", k) for k in views.RULES if k != "weekly") + (
    ("state", "history"),
    ("scores", "history"),
)
TABLES = ("seeds.csv", "intervals.csv")


def validate_archive(root, dest):
    plan = read_json(dest / "plan.json")
    if (
        plan["format"] != "1101-v1-development-M1"
        or plan["source"] != source_digest(study.FILES)
        or plan["registry"] != digest(study.REGISTRY)
        or plan["prefix"] != digest(root / "corpus" / VERSION / "prefix.json")
        or plan["prefix"]
        != read_json(study.REGISTRY)["frozen_files"][f"corpus/{VERSION}/prefix.json"]
    ):
        raise ValueError("Wrong M1 code, model registry or prefix")
    reproduce.check_corpus(root, "prefix")
    if study.lock(dest) != read_json(dest / "lock.json") or study.inventory(
        dest
    ) != read_json(dest / "estimates.json"):
        raise ValueError("M1 inputs changed since fitting or inference")


def unpack(rows):
    if set(rows) != set(views.RULES):
        raise ValueError("Different M1 treatments")
    for rule in views.RULES:
        flags = rows[rule]
        if flags.dtype != np.uint8 or flags.shape != (len(PEOPLE), readout.DEV // 8, 3):
            raise ValueError("Wrong decision format")
        yield rule, np.unpackbits(flags, axis=1, bitorder="little").astype(bool)


def forecasts(dest, key):
    name = study.name(key)
    settings = read_json(dest / "policies" / (name + ".json"))["policy"]
    expected = read_json(study.EXPECTED)[name]
    if (
        settings["raw"] != expected["raw"]
        or settings["rules"]["history"]["cut"] != expected["history"]
    ):
        raise ValueError("M1 source thresholds changed")
    return unpack(load_npz(dest / "decisions" / (name + ".npz")))


def intervals(cache):
    blocks = {
        rule: np.stack(
            [
                np.stack(
                    [
                        cache[(method, 0 if method == "weekday" else seed), rule]
                        for seed in study.SEEDS
                    ]
                )
                for method in MODES
            ]
        )
        for rule in views.RULES
    }
    return list(paired_effects(blocks, PAIRS, CENTER))


def score(root, dest):
    validate_archive(root, dest)
    truth = study.load_truth(root, "dev")
    raw, underway = scoring_episodes(root)
    events = [[r for r in person if r["scale"] == 2] for person in raw]
    rows, cache = [], {}
    for key in study.roster():
        for rule, flags in forecasts(dest, key):
            cache[key, rule], values = metrics_by_clock(truth, flags, events)
            rows.append({"method": key[0], "seed": key[1], "rule": rule, **values})
    previous = validate_previous(
        [
            {
                **r,
                "common": True,
                "rule": "personal" if r["rule"] == "history" else "raw",
            }
            for r in rows
            if r["rule"] in ("history", "raw")
        ]
    )
    estimates = intervals(cache)
    primary = [
        r
        for r in estimates
        if r["setting"] == "-".join(CENTER)
        and r["scope"] == "macro"
        and r["contrast"] in ("independent", "independent-shared")
    ]
    if (len(rows), len(estimates), len(primary)) != (110, 548, 2):
        raise ValueError("Incomplete M1 results")
    checks = {
        "center": primary,
        "lock": digest(dest / "lock.json"),
        "predictions": digest(dest / "estimates.json"),
        "previous_r39": previous,
        "hours": int(truth.shape[0] * truth.shape[1]),
        "underway": underway,
        "long_events": sum(map(len, events)),
        "rows": len(rows),
        "intervals": len(estimates),
    }
    out = dest / "tables"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        path = Path(tmp)
        for k, records in zip(TABLES, (rows, estimates), strict=True):
            dump_csv(path / k, records)
        checks["files"] = {k: digest(path / k) for k in TABLES}
        write_json(path / "checks.json", checks)
        for f in path.iterdir():
            if (out / f.name).exists() and digest(f) != digest(out / f.name):
                raise ArithmeticError("Inconsistent M1 tables")
        for f in path.iterdir():
            if not (out / f.name).exists():
                f.replace(out / f.name)
    return checks


def bundle(dest, output):
    files = [dest / n for n in ("plan.json", "lock.json", "estimates.json")]
    for f in files[1:3]:
        files.extend(dest / k for k in read_json(f)["files"])
    files.extend(dest / "tables" / k for k in (*TABLES, "checks.json"))
    members = {
        "M1.md": HERE / "state_memory/README.md",
        "PLAN.md": HERE / "state_memory/PLAN.md",
    }
    release.attach(members, dest, files, "m1")
    release.write_zip(output, members)
    return {"archive": output.name, "files": len(members), "sha256": digest(output)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--zip", type=Path)
    args = p.parse_args()
    print(score(args.prefix, args.study), flush=True)
    if args.zip:
        print(bundle(args.study, args.zip))


if __name__ == "__main__":
    main()
