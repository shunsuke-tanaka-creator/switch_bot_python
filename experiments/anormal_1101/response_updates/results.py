"""Recalculate R1 development counts, delays, paired interactions and timing strata."""

from __future__ import annotations

import argparse
import csv
import tempfile
from pathlib import Path

import numpy as np

from .. import metrics, outcomes, release, reproduce
from ..common import (
    CLOCK,
    HERE,
    PEOPLE,
    VERSION,
    digest,
    load_npz,
    read_json,
    source_digest,
    verify_files,
    write_json,
)
from ..development_pairs import paired_effects
from ..native.results import scoring_episodes
from ..network import MODES
from ..quality import dump_csv
from . import readout, receipts, study

CENTER = ("both", "answer")
PAIRS = (
    CENTER,
    ("both", "receipt"),
    ("both", "residual"),
    ("both", "week"),
    ("both", "personal"),
    ("both", "raw"),
    ("residual", "receipt"),
    ("answer", "receipt"),
    ("receipt", "forecast"),
    ("forecast", "personal"),
)
TABLES = ("seeds.csv", "intervals.csv", "by_receipt.csv")
HOURS = receipts.END - receipts.HALF


def check(root, dest):
    plan = read_json(dest / "plan.json")
    if (
        plan["format"] != study.FORMAT
        or plan["selection"] != digest(study.SELECTION)
        or plan["code"] != source_digest(study.FILES)
        or plan["prefix"] != digest(root / "corpus" / VERSION / "prefix.json")
    ):
        raise ValueError("Mismatched R1 code or corpus")
    reproduce.check_corpus(root, "prefix")
    lock = study.validate_lock(dest)
    inventory = read_json(dest / "estimates.json")
    files = {
        f"predictions/{study.name(k)}.{ext}"
        for k in study.roster()
        for ext in ("json", "npz")
    }
    if inventory["lock"] != lock or set(inventory["files"]) != files:
        raise ValueError("Incomplete R1 forecasts")
    verify_files(dest, inventory["files"])
    memory, counts = receipts.read(root, "dev")
    if counts != inventory["memory"]:
        raise ValueError("Different delivery times")
    return memory


def load_flags(dest, key):
    label = study.name(key)
    policy = read_json(dest / "policies" / (label + ".json"))
    study.agree(key, policy["policy"])
    f = dest / "predictions" / (label + ".npz")
    meta = read_json(f.with_suffix(".json"))
    if not (
        meta["key"] == list(key) == policy["key"]
        and meta["flags"] == digest(f)
        and meta["lock"] == digest(dest / "lock.json")
    ):
        raise ValueError("Inconsistent R1 model or forecast")
    rows = load_npz(f)
    if set(rows) != set(readout.RULES):
        raise ValueError("Missing R1 treatment")
    for rule in readout.RULES:
        row = rows[rule]
        if row.dtype != np.uint8 or row.shape != (len(PEOPLE), HOURS // 8, 3):
            raise ValueError("Invalid packed R1 outputs")
        yield rule, np.unpackbits(row, axis=1, bitorder="little").astype(bool)


def metrics_by_clock(truth, flags, events):
    daily = outcomes.daily_counts(truth, flags)
    f1 = metrics.statistics(daily.sum(1))["f1"].mean(0)
    rate = metrics.statistics(metrics.confusions(truth.any(-1), flags.any(-1)))[
        "fpr"
    ].mean()
    items = outcomes.event_outcomes(events, flags)

    def hit(field):
        return float(np.mean([r[field] is not None and r[field] <= 24 for r in items]))

    return daily, {
        "macro": float(f1.mean()),
        **dict(zip(CLOCK, f1.tolist(), strict=True)),
        "any_fpr": float(rate),
        "events": len(items),
        "found_24h": hit("first_h"),
        "onset_24h": hit("onset_h"),
        "capped_h": float(np.mean([r["capped_h"] for r in items])),
    }


def subset_scores(truth, flags, groups):
    masks = [("receipt", k, v) for k, v in groups.items()]
    rows = outcomes.stratified(truth, flags, masks)
    by_key = {(r["level"], r["horizon"]): r for r in rows}
    for group in groups:
        rates = by_key[group, "any"]
        values = [by_key[group, k]["f1"] for k in CLOCK]
        yield {
            "level": group,
            "people": rates["people"],
            "hours": rates["n"],
            "macro": float(np.mean(values)),
            **dict(zip(CLOCK, values, strict=True)),
            "any_fpr": rates["fpr"],
            **{
                k + "_positive": by_key[group, k]["tp"] + by_key[group, k]["fn"]
                for k in CLOCK
            },
        }


def intervals(cache):
    roster = study.roster()
    for panel, seeds in study.PANELS.items():
        references = {
            (m, s): key for key, g in roster.items() if panel in g for _, m, s in (key,)
        }
        blocks = {
            rule: np.stack(
                [
                    np.stack(
                        [
                            cache[references[m, 0 if m == "weekday" else seed], rule]
                            for seed in seeds
                        ]
                    )
                    for m in MODES
                ]
            )
            for rule in readout.RULES
        }
        for r in paired_effects(blocks, PAIRS, CENTER):
            yield {"panel": panel, **r}


def validate_previous(rows):
    file = HERE / "reports/development/score-r39/performance.csv"
    with file.open(encoding="utf-8") as f:
        reference = {
            (r["method"], int(r["seed"]), r["rule"], r["horizon"]): float(r["f1"])
            for r in csv.DictReader(f)
            if r["pool"] == "individual"
        }
    n = 0
    for r in rows:
        if r["common"] and r["rule"] in ("personal", "raw"):
            for k in CLOCK:
                expected = reference[r["method"], r["seed"], r["rule"], k]
                np.testing.assert_allclose(expected, r[k], atol=1e-12, rtol=0)
                n += 1
    if n != 60:
        raise ValueError("Expected 2 x 10 x 3 previous F1 values")
    return n


def build(root, dest):
    memory = check(root, dest)
    truth = study.load_truth(root, "dev")
    raw, ongoing = scoring_episodes(root)
    events = [[r for r in person if r["scale"] == 2] for person in raw]
    groups = memory.strata()
    if not np.all(sum(mask.astype(int) for mask in groups.values()) == 1):
        raise ValueError("R1 strata must partition the development period")
    seeds, strata, cache = [], [], {}
    for key, panels in study.roster().items():
        variant, method, seed = key
        for rule, flags in load_flags(dest, key):
            record = {
                "variant": variant,
                "method": method,
                "seed": seed,
                "rule": rule,
                **{k: int(k in panels) for k in study.PANELS},
            }
            cache[key, rule], row = metrics_by_clock(truth, flags, events)
            seeds.append({**record, **row})
            strata.extend({**record, **r} for r in subset_scores(truth, flags, groups))
    matches = validate_previous(seeds)
    comparisons = list(intervals(cache))
    main = [
        r
        for r in comparisons
        if r["setting"] == "both-answer"
        and r["scope"] == "macro"
        and r["contrast"] in ("independent", "independent-shared")
    ]
    if (len(seeds), len(strata), len(comparisons), len(main)) != (232, 696, 840, 4):
        raise ValueError("Missing R1 comparisons")
    summary = {
        "center": main,
        "lock": digest(dest / "lock.json"),
        "predictions": digest(dest / "estimates.json"),
        "previous_r39": matches,
        "n_forecasts": len(study.roster()),
        "hours": int(truth.shape[0] * truth.shape[1]),
        "receipt_hours": {k: int(v.sum()) for k, v in groups.items()},
        "underway": ongoing,
        "long_events": sum(map(len, events)),
        "rows": len(seeds),
        "intervals": len(comparisons),
        "strata": len(strata),
    }
    out = dest / "tables"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        d = Path(temp)
        for k, data in zip(TABLES, (seeds, comparisons, strata), strict=True):
            dump_csv(d / k, data)
        summary["files"] = {k: digest(d / k) for k in TABLES}
        write_json(d / "checks.json", summary)
        for path in d.iterdir():
            if (out / path.name).exists() and digest(path) != digest(out / path.name):
                raise ArithmeticError("R1 summary differs from reference tables")
        for path in d.iterdir():
            if not (out / path.name).exists():
                path.replace(out / path.name)
    return summary


def bundle(dest, output):
    files = [dest / n for n in ("plan.json", "lock.json", "estimates.json")]
    for f in files[1:3]:
        files.extend(dest / k for k in read_json(f)["files"])
    files.extend(dest / "tables" / k for k in (*TABLES, "checks.json"))
    members = {
        "R1.md": HERE / "response_updates/README.md",
        "PLAN.md": HERE / "response_updates/PLAN.md",
    }
    release.attach(members, dest, files, "r1")
    release.write_zip(output, members)
    return {"archive": output.name, "files": len(members), "sha256": digest(output)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--zip", type=Path)
    args = p.parse_args()
    print(build(args.prefix, args.study), flush=True)
    if args.zip:
        print(bundle(args.study, args.zip))


if __name__ == "__main__":
    main()
