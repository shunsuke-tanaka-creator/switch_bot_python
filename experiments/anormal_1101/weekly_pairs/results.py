"""Compare all W1 runs on development. Validate the pairing before scoring."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

from .. import release, trial
from ..common import HERE, digest, load_npz, read_json, write_json
from ..development_pairs import paired_effects
from ..native.results import audit, scoring_episodes
from ..network import MODES, NEURAL
from ..prepare import features_dir
from ..quality import dump_csv
from ..windows import ids_for, targets, unpack
from . import fit, pairs

SETTINGS = ("base", *pairs.RULES)
CENTER = ("matched", "unmatched")
PAIRS = (
    CENTER,
    ("matched", "local"),
    ("matched", "repeat"),
    ("unmatched", "repeat"),
    ("local", "repeat"),
    ("repeat", "base"),
)
TABLES = ("seeds.csv", "intervals.csv", "pairing.csv", "checks.json")


def locate(root, dest, key):
    rule, method, seed = key
    folder = fit.parent(root, method, seed)
    original = read_json(folder / "result.json")
    name = "statistics.npz" if method == "weekday" else "best.pt"
    if (original["method"], original["seed"]) != (method, seed) or original[
        "sha256"
    ] != digest(folder / name):
        raise ValueError("Unexpected r39 initial weights")
    if rule == "base" or method == "weekday":
        return folder, original, []
    directory = fit.folder(dest, key)
    record = fit.check(dest, key)
    logs = read_json(directory / "epochs.json")
    saved = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    spec = read_json(directory / "settings.json")["spec"]
    winner = max(logs, key=lambda x: x["calibration"])
    if (
        [r["epoch"] for r in logs] != list(range(fit.EPOCHS + 1))
        or abs(logs[0]["calibration"] - original["cal"]["macro"]) > 1e-7
        or logs[0]["cut"] != original["threshold"]
        or record["parameters"] != original["parameters"]
        or record["sha256"] != digest(directory / "best.pt")
        or (record["rule"], record["method"], record["seed"]) != key
        or not (record["epoch"] == winner["epoch"] == saved["epoch"])
        or not (record["threshold"] == winner["cut"] == saved["cut"])
        or saved["format"] != trial.FORMAT
        or saved["spec"] != spec
        or spec["variant"] != "w1-" + rule
        or spec["seed"] != seed
        or spec["arch"]["method"] != method
        or spec["parent"] != original["sha256"]
        or spec["plan"] != digest(dest / "plan.json")
        or saved["arch"] != spec["arch"]
        or saved["windows"] != spec["windows"]
    ):
        raise ValueError("Different calibration, training parent, or selected model")
    return directory, record, logs[1:]


def recount(y, seed, epoch):
    """Recompute the matched and rotated pair counts directly on training-hour arrays."""
    codes = ids_for("train")
    if y.shape != (*codes.shape, 3):
        raise ValueError("Training targets only")
    blocks = list(pairs.batches(codes, seed, epoch))
    used = np.concatenate([b.codes for b in blocks])
    np.testing.assert_array_equal(np.sort(used), codes.ravel())
    a, b, c = (
        np.concatenate([block.codes[getattr(block, k)] for block in blocks])
        for k in ("left", "right", "shuffled")
    )
    np.testing.assert_array_equal(np.sort(b), np.sort(c))
    person, hour = unpack(a)
    other, then = unpack(b)
    if np.any(b == c) or not np.all(
        (person == other) & (hour != then) & ((hour - then) % 168 == 0)
    ):
        raise ValueError("Not a within-person, same-slot match or unmoved control")
    users, switched = unpack(c)
    coincident = int(((users == person) & ((switched - hour) % 168 == 0)).sum())

    def labels(ids):
        u, h = unpack(ids)
        return y[u, h - codes[0, 0]]

    left = labels(a)
    return {
        "hours": len(used),
        "pairs": len(a),
        "steps": len(blocks),
        "coincidence": coincident,
        "matched": (left != labels(b)).sum(0).tolist(),
        "unmatched": (left != labels(c)).sum(0).tolist(),
    }


def verify_epoch(records, expected):
    if set(records) != set(pairs.RULES):
        raise ValueError("Need all four conditions")
    common = {r["schedule"] for r in records.values()}
    if len(common) != 1:
        raise ValueError("Sampling, masks, or training RNG differ between conditions")
    for rule, r in records.items():
        if any(
            r[k] != expected[k] for k in ("hours", "steps", "pairs", "coincidence")
        ) or r["discordant"] != expected.get(rule, [0] * 3):
            raise ValueError("Different coverage or discordant-pair count")
    return common.pop()


def pairing(root, catalog, histories):
    y = targets(root, "train", catalog)["y"]
    for seed in fit.SEEDS:
        for epoch in range(1, fit.EPOCHS + 1):
            counts = recount(y, seed, epoch)
            row = {"seed": seed, "epoch": epoch}
            for k in ("hours", "steps", "pairs", "coincidence"):
                row[k] = counts[k]
            for rule in ("matched", "unmatched"):
                for scale, total in zip(
                    ("short", "medium", "long"), counts[rule], strict=True
                ):
                    row[rule + "_" + scale] = total
            for method in NEURAL:
                records = {
                    r: histories[r, method, seed][epoch - 1] for r in pairs.RULES
                }
                row["schedule_" + method] = verify_epoch(records, counts)
            yield row


def build(root, dest):
    fit.register(root, dest)
    catalog = read_json(features_dir(root) / "catalog.json")
    models = {key: locate(root, dest, key) for key in fit.tasks()}
    history = list(
        pairing(root, catalog, {key: item[2] for key, item in models.items()})
    )
    truth = targets(root, "dev", catalog)
    incidents, underway = scoring_episodes(root)
    rows, counts = [], {}
    for rule in SETTINGS:
        for method in MODES:
            for seed in (0,) if method == "weekday" else fit.SEEDS:
                key = (rule, method, seed)
                reference = "base" if method == "weekday" else rule
                source = (reference, method, seed)
                if source not in models:
                    models[source] = locate(root, dest, source)
                directory, record, _ = models[source]
                metrics, counts[key] = audit(
                    truth,
                    record,
                    load_npz(directory / "dev.npz"),
                    record["threshold"],
                    record["dev"],
                    incidents,
                )
                rows.append(
                    {
                        "setting": rule,
                        "method": method,
                        "seed": seed,
                        "source_setting": reference,
                        "encoder_mac": record.get("encoder_mac"),
                        "calibration_s": record["calibration_s"],
                        **metrics,
                    }
                )
    blocks = {
        rule: np.stack(
            [
                np.stack(
                    [counts[rule, m, 0 if m == "weekday" else s] for s in fit.SEEDS]
                )
                for m in MODES
            ]
        )
        for rule in SETTINGS
    }
    comparisons = list(paired_effects(blocks, PAIRS, CENTER))
    center = [
        r
        for r in comparisons
        if r["setting"] == "-".join(CENTER)
        and r["scope"] == "macro"
        and r["contrast"] in ("independent", "independent-shared")
    ]
    if (len(rows), len(models), len(history), len(comparisons), len(center)) != (
        50,
        46,
        12,
        260,
        2,
    ):
        raise ValueError("Incomplete W1 set")
    # Compare with the old tables before moving anything on a replay.
    table = dest / "tables"
    table.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as scratch:
        current = Path(scratch)
        for name, values in zip(TABLES[:-1], (rows, comparisons, history), strict=True):
            dump_csv(current / name, values)
        checks = {
            "protocol": digest(dest / "plan.json"),
            "changes": center,
            "hours": int(np.prod(truth["y"].shape[:2])),
            "underway": underway,
            "rows": len(rows),
            "distinct_fits": len(models),
            "intervals": len(comparisons),
            "schedules_matching": len(history) * len(NEURAL),
            "files": {f: digest(current / f) for f in TABLES[:-1]},
        }
        write_json(current / "checks.json", checks)
        for name in TABLES:
            if (table / name).exists() and digest(table / name) != digest(
                current / name
            ):
                raise ArithmeticError(
                    "Recalculated W1 tables differ from archived results"
                )
        for name in TABLES:
            if not (table / name).exists():
                (current / name).replace(table / name)
    return checks


def bundle(root, dest, output):
    members = {
        "W1.md": HERE / "weekly_pairs/README.md",
        "PLAN.md": HERE / "weekly_pairs/PLAN.md",
    }
    files = [dest / "plan.json", *(dest / "tables" / name for name in TABLES)]
    for key in fit.tasks():
        directory = fit.folder(dest, key)
        fit.check(dest, key)
        files.extend(directory / n for n in sorted(fit.OUTPUTS | {"manifest.json"}))
    release.attach(members, root, fit.parents(root), "prefix")
    release.attach(members, dest, files, "w1")
    release.write_zip(output, members)
    return {"archive": output.name, "files": len(members), "sha256": digest(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("--zip", type=Path)
    args = parser.parse_args()
    root, dest = args.prefix.resolve(), args.study.resolve()
    if not (dest / "plan.json").is_file():
        parser.error("Use complete W1 outputs")
    print(build(root, dest), flush=True)
    if args.zip:
        print(bundle(root, dest, args.zip))


if __name__ == "__main__":
    main()
