"""Does matching the keyboard observation process during training recover accuracy?

A supplemental experiment using all four r39 detectors, never an additional
candidate for the primary ranking. See docs/client-aligned.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .client_inputs import conditions, inputs
from .client_profile import CLOCKS, aligned_bank, check_tail, tail, with_catalog
from .client_sensitivity import COLUMNS, baseline, folder, jobs, name
from .client_train import DIR, POLICY, SEEDS, TRAIN_SOURCE, source, training_view
from .common import (
    VERSION,
    digest,
    load_npz,
    read_json,
    source_digest,
    verify_files,
    write_json,
)
from .inference import _verify_archive
from .metrics import choose_thresholds, summarize
from .network import MODES
from .outcomes import daily_counts
from .prepare import features_dir
from .runtime import Engine
from .scoring import collapse, save_rows, scalar_metrics
from .trial import save_predictions
from .uncertainty import comparisons, paired_effect
from .windows import WindowBank, targets

STAGES = ("original", "switch", "profile", "threshold", "retrain")
PAIRS = (
    ("switch", "original"),
    ("profile", "switch"),
    ("threshold", "profile"),
    ("retrain", "threshold"),
    ("retrain", "switch"),
    ("retrain", "original"),
)
SOURCE = (
    *TRAIN_SOURCE,
    "client_profile.py",
    "client_sensitivity.py",
    "client_match.py",
    "scoring.py",
    "metrics.py",
    "outcomes.py",
    "uncertainty.py",
    "runtime.py",
)
TABLES = ("performance.csv", "means.csv", "effects.csv", "intervals.csv")


def work(root):
    # Use the registered r39 pilot list even when the primary winner is different.
    return jobs(root, "dev")


def model_files(base, job):
    weights = "statistics.npz" if job["method"] == "weekday" else "best.pt"
    return [folder(base, job) / k for k in (weights, "settings.json", "result.json")]


def portable(root):
    aligned = root / DIR
    files = [aligned / k for k in ("tail.npz", "catalog.json", "availability.csv")]
    for job in work(root):
        files.extend(model_files(aligned, job))
        files.extend(model_files(root, job))
    return files


def verify_policy(root):
    policy = read_json(root / POLICY)
    if (
        policy["origin"] != source(root)
        or policy["code"] != source_digest(SOURCE)
        or set(policy["threshold"]) != {name(j) for j in work(root)}
        or set(policy["files"]) != {str(p.relative_to(root)) for p in portable(root)}
    ):
        raise ValueError("Keyboard adaptation policy mismatch")
    verify_files(root, policy["files"])
    return policy


def freeze(root):
    """The dense checkpoints can have new thresholds only on the calibration half-year."""
    if (root / POLICY).exists():
        return verify_policy(root)
    if (root / "selection.json").exists() or (
        root / "corpus" / VERSION / "final.json"
    ).exists():
        raise ValueError("Keyboard calibration requires an unopened test period")
    path = training_view(root)
    catalog = read_json(features_dir(path) / "catalog.json")
    original = read_json(features_dir(root) / "catalog.json")
    y = targets(root, "cal", original)["y"]
    np.testing.assert_array_equal(y, targets(path, "cal", catalog)["y"])
    for job in work(root):
        engine = Engine(folder(path, job))
        if engine.windows != CLOCKS or engine.spec["data"] != digest(
            features_dir(path) / "manifest.json"
        ):
            raise ValueError("A matched model used different features")
        if not (engine.folder / "dev.npz").is_file():
            raise ValueError("Missing development predictions")
    checks = check_tail(root)
    save_predictions(path / "tail.npz", tail(path))
    write_json(path / "catalog.json", catalog)
    bank = with_catalog(WindowBank(path, CLOCKS), original)
    thresholds = {}
    for job in work(root):
        raw = Engine(folder(root, job))
        probabilities = raw.predict(bank, "cal")[0]["prob"]
        thresholds[name(job)] = choose_thresholds(y, probabilities)[0].tolist()
        print("calibrated", name(job), flush=True)
    policy = {
        "code": source_digest(SOURCE),
        "origin": source(root),
        "files": {str(p.relative_to(root)): digest(p) for p in portable(root)},
        "threshold": thresholds,
        "max_errors": checks,
    }
    write_json(root / POLICY, policy, exclusive=True)
    return verify_policy(root)


def metadata(root, part):
    files = {
        "original": {name(j): digest(baseline(root, j, part)) for j in work(root)},
        "policy": digest(root / POLICY),
        "sensitivity": digest(root / "client" / part / "manifest.json"),
    }
    if part == "test":
        files["selection"] = digest(root / "selection.json")
    elif part == "dev":
        files["retrain"] = {
            name(j): digest(folder(root / DIR, j) / "dev.npz") for j in work(root)
        }
    else:
        raise ValueError("Unexpected partition")
    return files


def verify(root, part):
    verify_policy(root)
    path = root / DIR / part
    meta = read_json(path / "manifest.json")
    if metadata(root, part) != meta["inputs"]:
        raise ValueError("Unexpected matched-study inputs")
    files = {name(j) + ext for j in work(root) for ext in (".npz", ".json")} | set(
        TABLES
    )
    if set(meta["files"]) != files:
        raise ValueError("Incomplete matched-study results")
    verify_files(path, meta["files"])
    return meta


def reports(root, part, path, origin, catalog):
    """Reuse the forecasts under the two restrictions if the primary job was also r39."""
    base = WindowBank(root, CLOCKS, "prefix" if part == "dev" else part)
    sparse = None
    if part == "dev":
        profile = with_catalog(WindowBank(root / DIR, CLOCKS), base.catalog)
    else:
        profile = aligned_bank(base, part, load_npz(root / DIR / "tail.npz"))
    matched = with_catalog(profile, catalog)
    sensitivity = root / "client" / part
    available = read_json(sensitivity / "manifest.json")["files"]
    for job in work(root):
        label = name(job)
        dest, meta = path / (label + ".npz"), path / (label + ".json")
        if meta.exists():
            if read_json(meta) != {"inputs": origin, "output": digest(dest)}:
                raise ValueError("Cached matched forecast differs")
            continue
        engine = Engine(folder(root, job))
        observed = load_npz(baseline(root, job, part))
        if dest.name in available:
            cache = sensitivity / dest.name
            if digest(cache) != available[dest.name]:
                raise ValueError("Sensitivity cache mismatch")
            batch = load_npz(cache)
            for k in COLUMNS:
                np.testing.assert_array_equal(batch["observed_" + k], observed[k])
            switched = {k: batch["both_" + k] for k in COLUMNS}
        else:
            if part == "dev":
                raise ValueError("All r39 development trials must be available")
            if sparse is None:
                sparse = conditions(base, part, inputs(root, part)[0])["both"]
            switched = engine.predict(sparse, part)[0]
        aligned = (
            load_npz(folder(root / DIR, job) / "dev.npz")
            if part == "dev"
            else Engine(folder(root / DIR, job)).predict(matched, part)[0]
        )
        out = {
            "switch": switched,
            "profile": engine.predict(profile, part)[0],
            "retrain": aligned,
        }
        save_predictions(
            dest, {f"{s}_{k}": fields[k] for s, fields in out.items() for k in COLUMNS}
        )
        write_json(meta, {"inputs": origin, "output": digest(dest)}, exclusive=True)
        print(part, label, "predicted", flush=True)


def effects(cells):
    results, differences, tables = [], [], {}
    for stage in STAGES:
        table = np.stack(
            [
                np.stack([cells[stage, m, 0 if m == "weekday" else s] for s in SEEDS])
                for m in MODES
            ]
        )
        tables[stage] = table
        results.extend(dict(stage=stage, **row) for row in comparisons(table))
    for after, before in PAIRS:
        for m, a, b in zip(MODES, tables[after], tables[before], strict=True):
            row = paired_effect(a, b)
            row["after_value"] = row.pop("full")
            row["before_value"] = row.pop("reduced")
            differences.append(dict(after=after, before=before, method=m, **row))
    return results, differences


def score(root, part, path, policy, catalog):
    # Match the scoring set, including answers that cannot enter restricted training.
    truth = targets(root, part, read_json(features_dir(root) / "catalog.json"))
    retrained = targets(root, part, catalog)
    for k in ("y", "ema"):
        np.testing.assert_array_equal(truth[k], retrained[k])
    np.testing.assert_array_equal(truth["ids"] != -1, retrained["ids"] != -1)
    cells, scores = {}, []
    for job in work(root):
        info = read_json(folder(root, job) / "result.json")
        new = read_json(folder(root / DIR, job) / "result.json")
        observed = load_npz(baseline(root, job, part))
        changes = load_npz(path / (name(job) + ".npz"))
        for stage in STAGES:
            cutoff = info["threshold"]
            src = stage
            if stage == "threshold":
                src = "profile"
                cutoff = policy["threshold"][name(job)]
            if stage == "retrain":
                cutoff = new["threshold"]
            y = retrained if stage == "retrain" else truth
            pred = (
                observed
                if stage == "original"
                else {k: changes[f"{src}_{k}"] for k in COLUMNS}
            )
            flags = pred["prob"] >= np.asarray(cutoff, np.float32)
            values = summarize(y, pred, cutoff)
            counts = daily_counts(y["y"], flags)
            np.testing.assert_array_equal(counts.sum(axis=1), values["counts"])
            if stage == "retrain" and part == "dev":
                # This cross-check covers detection only, not the now wider target set for IDs/ratings.
                np.testing.assert_array_equal(values["counts"], new["dev"]["counts"])
            cells[stage, job["method"], job["seed"]] = counts
            scores.append(dict(stage=stage, **job, **scalar_metrics(values)))
    estimates, changes = effects(cells)
    save_rows(path / "performance.csv", scores)
    save_rows(
        path / "means.csv",
        collapse(scores, ("stage", "method", "variant"), exclude=("seed",)),
    )
    save_rows(path / "intervals.csv", estimates)
    save_rows(path / "effects.csv", changes)


def run(root, part):
    if part == "test":
        if not (root / "evaluation" / VERSION / "verdict.json").is_file():
            raise ValueError("Complete primary scoring before the matched study")
        _verify_archive(root)
    elif part != "dev":
        raise ValueError("Unknown matched study partition")
    path = root / DIR / part
    if (path / "manifest.json").is_file():
        verify(root, part)
        print(part, "matched study verified", flush=True)
        return
    policy = freeze(root) if part == "dev" else verify_policy(root)
    catalog = read_json(root / DIR / "catalog.json")
    path.mkdir(parents=True, exist_ok=True)
    inputs_meta = metadata(root, part)
    reports(root, part, path, inputs_meta, catalog)
    score(root, part, path, policy, catalog)
    names = [name(j) + ext for j in work(root) for ext in (".npz", ".json")] + list(
        TABLES
    )
    write_json(
        path / "manifest.json",
        {"inputs": inputs_meta, "files": {k: digest(path / k) for k in names}},
        exclusive=True,
    )
    verify(root, part)
    print(part, "matched study complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("part", choices=("dev", "test"))
    args = parser.parse_args()
    run(args.root, args.part)
