"""Supplemental score filtering, independent of the main selection and verdict.

Run the r17 pilot before selection. Run 'lock' after sealing primary models
and before either final branch exists. Run 'score' only on the archived
forecasts after evaluating the registered primary outcome.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from .common import (
    CLOCK, FINALS, PEOPLE, PROTOCOL, VERSION, corpus, digest, read_json,
    source_digest, verify_files, write_json,
)
from .freeze import guard_external
from .generate import require_lock
from .inference import CASES, _verify_archive, prediction_base
from .metrics import choose_thresholds, confusions, statistics
from .network import MODES
from .outcomes import delay_summary, event_outcomes
from .prepare import features_dir
from .scoring import save_rows
from .trial import experiment_folder
from .uncertainty import bootstrap, percentile
from .windows import targets

LEVELS = ("raw", "smooth", "accent")
PROCEDURES = (*LEVELS, "calibrated")
HALF_LIFE = (1, 4, 72)
COEFFICIENT = (0.0, -0.5, 0.5)
SOURCE = ("decision.py", "docs/decision.md", "protocol.json")
POLICY = "decision-policy.json"


def candidates(probability):
    """Scores at t include the observed output at t but no later values."""
    p = np.asarray(probability, dtype=np.float32)
    if p.ndim != 3 or p.shape[2] != 3 or not p.shape[1] or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Need finite probabilities in person, time, scale order")
    delta = np.zeros_like(p)
    for k, half_life in enumerate(HALF_LIFE):
        decay = 2.0 ** (-1.0 / half_life)
        column = p[:, :, k].astype(np.float64)
        past, _ = lfilter([1 - decay], [1, -decay], column, axis=1, zi=column[:, :1] * decay)
        delta[:, 1:, k] = column[:, 1:] - past[:, :-1]
    return (p, *(np.clip(p + c * delta, 0, 1) for c in COEFFICIENT[1:]))


def calibrate(y, probability):
    thresholds, means = [], []
    for p in candidates(probability):
        cut, _ = choose_thresholds(y, p)
        values = statistics(confusions(y, p >= cut))["f1"]
        thresholds.append(cut.tolist())
        means.append(values.mean(0).tolist())
    return dict(cuts=thresholds, means=means, chosen=np.argmax(means, axis=0).tolist())


def decisions(probability, policy):
    flags = []
    for p, cut in zip(candidates(probability), policy["cuts"], strict=True):
        flags.append(p >= np.array(cut, dtype=np.float32))
    combined = np.stack([flags[idx][:, :, k] for k, idx in enumerate(policy["chosen"])], axis=-1)
    return dict(zip(PROCEDURES, [*flags, combined], strict=True))


def labels(root, part):
    catalog = read_json(features_dir(root) / "catalog.json")
    return targets(root, part, catalog)["y"].astype(bool)


def probabilities(path):
    with np.load(path, allow_pickle=False) as stored:
        return stored["prob"]


def rows_for(root, model_list, part, condition="observed"):
    """Yield individual fits followed by their arithmetic mean. Never pool controls together."""
    total = None
    for model in model_list:
        if part in ("cal", "dev"):
            path = experiment_folder(root, model["variant"], model["method"], model["seed"]) / (part + ".npz")
        else:
            path = prediction_base(root, model, part, condition).with_suffix(".npz")
        p = probabilities(path)
        if total is None:
            total = np.zeros_like(p, dtype=np.float64)
        total += p
        yield str(model["seed"]), p
    yield "mean", (total / len(model_list)).astype(np.float32)


def prepare_policy(root, versions, seeds):
    truth = labels(root, "cal")
    config = dict(
        version=VERSION,
        sources=source_digest(SOURCE),
        half_life_h=list(HALF_LIFE),
        coefficients=list(COEFFICIENT),
        models={},
        rules={},
    )
    for method in MODES:
        models = []
        for seed in ([0] if method == "weekday" else seeds):
            variant = versions[method]
            folder = experiment_folder(root, variant, method, seed)
            row = read_json(folder / "result.json")
            if (row["variant"], row["method"], row["seed"]) != (variant, method, seed):
                raise ValueError("Unexpected calibration identity")
            models.append(dict(
                method=method, variant=variant, seed=seed, threshold=row["threshold"],
                weights=row["sha256"], calibration=digest(folder / "cal.npz"),
            ))
        config["models"][method] = models
        rules = {}
        for key, p in rows_for(root, models, "cal"):
            rules[key] = calibrate(truth, p)
        for model in models:
            cut = rules[str(model["seed"])]["cuts"][0]
            np.testing.assert_array_equal(np.asarray(cut, np.float32), np.asarray(model["threshold"], np.float32))
        config["rules"][method] = rules
    return config


def verify_policy(root):
    policy = read_json(root / POLICY)
    if policy["selection"] != digest(root / "selection.json") or policy["version"] != VERSION:
        raise ValueError("Decision settings refer to other models")
    if policy["sources"] != source_digest(SOURCE):
        raise ValueError("Decision definitions changed")
    lock = read_json(root / "selection.json")
    expected = {(j["method"], j["variant"], j["seed"]): j for j in lock["jobs"] if "primary" in j["groups"]}
    for method in MODES:
        models = policy["models"][method]
        seeds = [0] if method == "weekday" else PROTOCOL["locked_seeds"]
        if [r["seed"] for r in models] != seeds or any(r["method"] != method for r in models):
            raise ValueError("Seed roster differs from selected models")
        for r in models:
            row = expected.pop((method, r["variant"], r["seed"]))
            if r["weights"] != row["sha256"] or row["threshold"] != r["threshold"]:
                raise ValueError("Decision inputs differ from the frozen selection")
    if expected:
        raise ValueError("Missing primary models")
    return policy


def lock_policy(root):
    destination = root / POLICY
    if destination.exists():
        verify_policy(root)
        return
    if any((root / "corpus" / VERSION / part).exists() for part in FINALS):
        raise RuntimeError("Set supplemental thresholds before creating any held-out year")
    lock = require_lock(root)
    guard_external(root, lock)
    policy = prepare_policy(root, lock["winners"], PROTOCOL["locked_seeds"])
    policy["selection"] = digest(root / "selection.json")
    write_json(destination, policy, exclusive=True)
    verify_policy(root)


def ledger(root, part, hours):
    source = "2033" if part == "dev" else part
    offset = 181 * 24 if part == "dev" else 0
    entries = []
    for pid in PEOPLE:
        records = read_json(corpus(root, pid, source) / "episodes.json")
        entries.append([
            dict(r, start=r["start"] - offset, stop=r["stop"] - offset)
            for r in records if offset <= r["start"] and r["stop"] <= offset + hours
        ])
    return entries


def per_run(truth, fired, events):
    total = confusions(truth, fired)
    summary = statistics(total)
    fp = statistics(confusions(truth.any(-1), fired.any(-1)))["fpr"]
    timings = delay_summary(event_outcomes(events, fired))
    rows = []
    for i, horizon in enumerate(CLOCK):
        rows.append(dict(
            horizon=horizon,
            f1=float(summary["f1"][:, i].mean()),
            fpr=float(summary["fpr"][:, i].mean()),
            normal_any_fpr=float(fp.mean()),
            **timings[horizon],
        ))
    return total, rows


def describe(counts, mode):
    """Resample people and available seeds. A pooled prediction has exactly one seed slot."""
    repeated = []
    n = len(counts["independent"][mode])
    for method in MODES:
        cells = counts[method][mode]
        if len(cells) != (1 if method == "weekday" else n):
            raise ValueError("Unpaired seeds")
        repeated.append(np.stack(cells * n if method == "weekday" else cells))
    # Pass the entire period as one block, since these are participant/seed intervals.
    point, draws = bootstrap(np.stack(repeated)[:, :, :, None])
    controls = [MODES.index(m) for m in PROTOCOL["controls"]]
    own = MODES.index("independent")
    result = {}
    for i, scope in enumerate(("macro", *CLOCK)):
        observed = point.mean(-1) if i == 0 else point[:, i - 1]
        samples = draws.mean(-1) if i == 0 else draws[:, :, i - 1]
        for j, method in enumerate(MODES):
            result[scope, method] = (observed[j], samples[:, j])
        result[scope, "independent-best"] = (
            observed[own] - observed[controls].max(),
            samples[:, own] - samples[:, controls].max(1),
        )
    return result


def intervals(counts):
    raw = describe(counts, "raw")
    for mode in PROCEDURES:
        data = raw if mode == "raw" else describe(counts, mode)
        for key, (observed, samples) in data.items():
            before, original = raw[key]
            delta = percentile(samples - original)
            yield dict(
                rule=mode, scope=key[0], contrast=key[1], estimate=observed, **percentile(samples),
                change=observed - before, change_lo=delta["lo"], change_hi=delta["hi"],
            )

def assess(root, policy, part, condition):
    truth = labels(root, part)
    events = ledger(root, part, truth.shape[1])
    modes = ("individual", "pooled")
    panels = {g: {m: {r: [] for r in PROCEDURES} for m in MODES} for g in modes}
    header = dict(part=part, condition=condition)
    results = []
    for method in MODES:
        models = policy["models"][method]
        for key, p in rows_for(root, models, part, condition):
            pool = modes[int(key == "mean")]
            config = policy["rules"][method][key]
            for rule, fired in decisions(p, config).items():
                counts, timing = per_run(truth, fired, events)
                panels[pool][method][rule].append(counts)
                results.extend(
                    dict(**header, pool=pool, method=method, seed=key, rule=rule, **info)
                    for info in timing
                )
    summary = [dict(**header, pool=k, **row) for k in modes for row in intervals(panels[k])]
    return summary, results


def compute(root, path, policy, cases):
    rows, runs = [], []
    for part, condition in cases:
        estimates, timing = assess(root, policy, part, condition)
        rows.extend(estimates)
        runs.extend(timing)
    save_rows(path / "intervals.csv", rows)
    save_rows(path / "performance.csv", runs)
    for row in rows:
        if row["part"] == cases[0][0] and row["condition"] == "observed" and row["scope"] == "macro":
            if row["contrast"] in ("independent", "independent-best"):
                print(row["pool"], row["rule"], row["contrast"], f"{row['estimate']:.5f}", flush=True)


def run(root, *, pilot):
    root = root.resolve()
    if pilot:
        output = root / "diagnostics" / "r17" / "decision"
        if output.exists():
            raise FileExistsError(output)
        policy = prepare_policy(root, {m: "r17" for m in MODES}, PROTOCOL["development_seeds"])
        cases = (("dev", "observed"),)
    else:
        policy = verify_policy(root)
        _verify_archive(root)
        primary = root / "evaluation" / VERSION
        verify_files(primary, read_json(primary / "manifest.json")["files"])
        output = root / "decision"
        cases = CASES
        if output.exists():
            verify_supplement(root)
            return
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "results"
        folder.mkdir()
        if pilot:
            write_json(folder / "policy.json", policy, exclusive=True)
        compute(root, folder, policy, cases)
        if not pilot:
            check_raw(folder, primary)
            files = {p.name: digest(p) for p in folder.iterdir()}
            write_json(folder / "manifest.json", dict(policy=digest(root / POLICY), files=files))
        folder.rename(output)


def check_raw(directory, primary):
    """The individual raw predictions must reproduce every primary interval."""
    import csv

    def rows(folder):
        with (folder / "intervals.csv").open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def key(r):
        return tuple(r[k] for k in ("part", "condition", "scope", "contrast"))

    expected = {key(r): r for r in rows(primary) if r["unit"] == "person_seed"}
    found = set()
    for row in rows(directory):
        if row["pool"] != "individual" or row["rule"] != "raw":
            continue
        other = expected[key(row)]
        for field in ("estimate", "lo", "hi"):
            np.testing.assert_allclose(float(row[field]), float(other[field]), atol=1e-10, rtol=0)
        if key(row) in found:
            raise ValueError("Duplicate supplementary interval")
        found.add(key(row))
    if len(found) != len(CASES) * 4 * (len(MODES) + 1):
        raise ValueError("Incomplete supplementary checks")


def verify_supplement(root):
    verify_policy(root)
    folder = root / "decision"
    info = read_json(folder / "manifest.json")
    if info["policy"] != digest(root / POLICY) or set(info["files"]) != {"intervals.csv", "performance.csv"}:
        raise ValueError("Unrecognised supplementary analysis")
    verify_files(folder, info["files"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("pilot", "lock", "score"))
    args = parser.parse_args()
    if args.stage == "lock":
        lock_policy(args.root)
        print(POLICY, digest(args.root / POLICY))
    else:
        run(args.root, pilot=args.stage == "pilot")
