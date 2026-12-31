"""Score only the complete, frozen prediction archive. No optimizer or threshold search here."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from .carry_scores import effects, state_scores
from .common import (
    CLOCK,
    PEOPLE,
    PROTOCOL,
    VERSION,
    digest,
    load_npz,
    read_json,
    utc,
    verify_files,
    write_json,
)
from .id_switch import scores as switches
from .inference import CASES, _verify_archive, cases, prediction_base, prediction_dir
from .metrics import summarize
from .network import MODES
from .outcomes import (
    adaptation,
    adaptation_summary,
    answer_outcomes,
    daily_counts,
    delay_summary,
    event_outcomes,
    groups,
    identity_outcomes,
    ranking_metrics,
    side_information,
    stratified,
)
from .prepare import features_dir
from .supplement import group_intervals, side_components, side_intervals
from .timing import components as timing_components
from .timing import timing_intervals
from .transitions import intervals, profile
from .trial import experiment_folder
from .uncertainty import (
    comparisons,
    f1_values,
    interaction,
    paired_effect,
    simultaneous,
)
from .windows import targets


def save_rows(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collapse(rows, keys, *, exclude=()):
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[k] for k in keys)].append(row)
    output = []
    for k, series in buckets.items():
        record = dict(zip(keys, k), runs=len(series))
        for field in series[0]:
            if field in keys or field in exclude:
                continue
            values = [item[field] for item in series if item[field] is not None]
            if values and isinstance(values[0], str):
                if len(set(values)) != 1:
                    raise ValueError("Missing grouping key " + field)
                record[field] = values[0]
            else:
                record[field] = float(np.mean(values)) if values else None
        output.append(record)
    return output


def scalar_metrics(report):
    numeric = ["macro", "f1_any", "both_f1", "any_fpr", "mae", "mae_now", "mae_daily", "place", "behavior"]
    row = {key: report[key] for key in numeric}
    for source, prefix in (("horizon", ""), ("recall", "recall_"), ("fpr", "fpr_")):
        row.update(dict(zip((prefix + t for t in CLOCK), report[source])))
    return row


def score_one(root, job, part, condition, truth):
    prefix = prediction_base(root, job, part, condition)
    data = load_npz(prefix.with_suffix(".npz"))
    metadata = read_json(prefix.with_suffix(".json"))
    config = read_json(experiment_folder(root, job["variant"], job["method"], job["seed"]) / "result.json")
    cut = np.asarray(job["threshold"], np.float32)
    if config["threshold"] != job["threshold"] or metadata["source"]["weights"] != config["sha256"]:
        raise ValueError("Model or cutoff mismatch")
    flags = data["prob"] >= cut
    counts = daily_counts(truth["y"], flags)
    summary = summarize(truth, data, cut)
    if not np.array_equal(counts.sum(axis=1), summary["counts"]):
        raise ArithmeticError("Day approximation differs from hourly score")
    row = dict(
        **scalar_metrics(summary),
        epoch=config["epoch"],
        parameters=config["parameters"],
        encoder_mac=config.get("encoder_mac"),
        table_cells=config.get("table_cells"),
        train_s=config["train_s"],
        calibration_s=config["calibration_s"],
        infer_s=metadata["forward_s"],
        with_maps_s=metadata["with_maps_s"],
        us_per_hour=metadata["forward_s"] * 1e6 / metadata["positions"],
    )
    return data, flags, counts, row


def save_binary(folder, part, condition, y, decisions):
    """Small lossless hourly panel for auditing counts without loading any trained model."""
    names, flags, checks = zip(*decisions)
    np.savez_compressed(
        folder / f"hourly-{part}-{condition}.npz",
        truth=y.astype(bool),
        fired=np.stack(flags),
        method=[j["method"] for j in names],
        variant=[j["variant"] for j in names],
        seed=[j["seed"] for j in names],
        threshold=np.asarray([j["threshold"] for j in names], np.float32),
        probability_sha256=checks,
        participants=PEOPLE[: len(y)],
        horizons=CLOCK,
    )


def score_condition(root, lock, part, condition, truth, audit, store, folder):
    primary = {}
    decisions = []
    state_counts = defaultdict(dict)
    all_counts, per_group, other, timing = {}, {}, {}, {}
    masks = list(groups(root, part, condition, audit))
    timeline = list(intervals(truth["y"]))
    for job in lock["jobs"]:
        if (part, condition) not in cases(job):
            continue
        method, variant, seed = job["method"], job["variant"], job["seed"]
        key = dict(part=part, condition=condition, method=method, variant=variant, seed=seed)
        data, flags, counts, row = score_one(root, job, part, condition, truth)
        store["all_runs"].append(dict(key, **row))
        all_counts[(method, variant, seed)] = counts
        if "state_probe" in job["groups"] and (part, condition) == CASES[0]:
            state_counts[method, variant][seed] = state_scores(
                key, data, np.asarray(job["threshold"], np.float32), truth, audit, store, scalar_metrics
            )
        if "primary" not in job["groups"]:
            continue
        primary[(method, seed)] = counts
        decisions.append((job, flags, hashlib.sha256(data["prob"].tobytes()).hexdigest()))
        for person, panel in zip(PEOPLE, counts.sum(1)):
            for horizon, matrix in zip(CLOCK, panel):
                fields = dict(zip(("tp", "fp", "fn", "tn"), map(int, matrix)))
                store["person_counts"].append(dict(key, person=person, horizon=horizon, **fields))
        per_group[method, seed] = {}
        strata = stratified(truth["y"], flags, masks, per_person=per_group[method, seed])
        other[method, seed] = side_components(truth, data, flags)
        events = event_outcomes(audit.episodes, flags)
        delays = delay_summary(events)
        recovery = adaptation(truth["y"], flags, audit.change)
        timing[method, seed] = timing_components(truth["y"], flags, events, recovery)
        identities = identity_outcomes(truth["ids"], audit.latent, data)
        answers, weather = answer_outcomes(truth["ema"], data, audit.weather)
        record = dict(
            key,
            **row,
            **weather,
            **adaptation_summary(recovery),
            **ranking_metrics(truth["y"], data["prob"]),
        )
        for horizon, details in delays.items():
            for field, value in details.items():
                record[horizon + "_" + field] = value
        for identity in identities[:2]:
            for field in ("n", "unseen", "display_rate", "display_acc"):
                record[identity["axis"] + "_" + field] = identity[field]
        store["primary_runs"].append(record)
        for name, entries in [
            ("strata", strata),
            ("transitions", profile(timeline, flags)),
            ("events", events),
            ("adaptation", recovery),
            ("identification", identities),
            ("identity_switch", switches(audit.latent, data["ids"])),
            ("answers", answers),
        ]:
            store[name].extend(dict(key, **item) for item in entries)
        for i, horizon in enumerate(CLOCK):
            store["latency"].append(dict(key, horizon=horizon, **delays[horizon]))
        print(utc(), part, condition, method, seed, f"F1={row['macro']:.5f}", flush=True)
    save_binary(folder, part, condition, truth["y"], decisions)
    store["state_effects"].extend(effects(state_counts))
    # Replicated array positions are for shared bootstrap indexing only, never a source of
    # degrees of freedom for the deterministic statistical estimator.
    seeds = PROTOCOL["locked_seeds"]
    reps = PROTOCOL["bootstrap"]["replicates"]
    for label, rows in (
        ("group_intervals", group_intervals(per_group, seeds, reps)),
        ("side_intervals", side_intervals(other, seeds, reps)),
        ("timing_intervals", timing_intervals(timing, seeds, reps)),
    ):
        store[label].extend(dict(part=part, condition=condition, **r) for r in rows)
    full = np.stack([[primary[(m, 0 if m == "weekday" else s)] for s in seeds] for m in MODES])
    return full, all_counts


def add_intervals(store, full, part, condition):
    for block in [False, True] if (part, condition) == CASES[0] else [False]:
        key = dict(part=part, condition=condition, unit="person_seed_week" if block else "person_seed")
        store["intervals"].extend(dict(key, **row) for row in comparisons(full, block=block))


def append_joint_bands(rows, families):
    for entries in families.values():
        width = simultaneous([panel for _, panel in entries])
        for index, panel in entries:
            row = rows[index]
            if abs(row["difference"] - panel.mean()) > 1.0e-10:
                raise ArithmeticError("Paired contrast axes disagree")
            row.update(
                joint_n=len(entries),
                joint_lo=row["difference"] - width,
                joint_hi=row["difference"] + width,
            )
    return rows


def panels(counts):
    return f1_values(counts.sum(axis=2)).mean(-1)


def ablate(plan, counts):
    rows = []
    families = defaultdict(list)
    for contrast in plan["contrasts"]:
        a, b = (tuple(contrast[field]) for field in ("full", "reduced"))
        selected = contrast.get("seeds", PROTOCOL["development_seeds"])

        def retrieve(which):
            if which[0] == "weekday":
                return np.stack([counts[(*which, 0)]] * len(selected))
            return np.stack([counts[(*which, s)] for s in selected])

        full, reduced = retrieve(a), retrieve(b)
        difference = paired_effect(full, reduced)
        families[tuple(selected)].append((len(rows), panels(full) - panels(reduced)))
        rows.append(
            dict(
                name=contrast["name"],
                full_method=a[0],
                full_variant=a[1],
                reduced_method=b[0],
                reduced_variant=b[1],
                seeds=len(selected),
                **difference,
            )
        )
    return append_joint_bands(rows, families)


def input_by_topology(plan, counts):
    """Separate a shared input change from an additional gain due to independent cells."""
    families = defaultdict(list)
    results = []
    for row in plan.get("interactions", []):
        seeds = row.get("seeds", PROTOCOL["development_seeds"])
        other = row["control"]
        full, base = row["augmented"], row["base"]
        arrays = [
            np.stack([counts[method, variant, 0 if method == "weekday" else seed] for seed in seeds])
            for method in ("independent", other)
            for variant in (full, base)
        ]
        a, b, c, d = map(panels, arrays)
        for estimate in interaction(*arrays):
            if estimate["scope"] == "macro":
                families[tuple(seeds)].append((len(results), a - b - c + d))
            results.append(
                dict(
                    name=row["name"],
                    control=other,
                    augmented=full,
                    base=base,
                    seeds=len(seeds),
                    joint_n=None,
                    joint_lo=None,
                    joint_hi=None,
                    **estimate,
                )
            )
    return append_joint_bands(results, families)


def factorial_effects(plan, counts):
    """Pair two interventions within a method. A positive interaction means that
    adding the first has a larger effect in the presence of the second.
    """
    families = defaultdict(list)
    rows = []
    for item in plan.get("factorials", []):
        method = item["method"]
        seeds = [0] if method == "weekday" else item.get("seeds", PROTOCOL["development_seeds"])
        order = ("both", "second_only", "first_only", "neither")
        arrays = [np.stack([counts[method, item[z], seed] for seed in seeds]) for z in order]
        a, b, c, d = map(panels, arrays)
        for effect in interaction(*arrays):
            if effect["scope"] == "macro":
                families[tuple(seeds)].append((len(rows), a - b - c + d))
            rows.append(
                dict(
                    name=item["name"],
                    method=method,
                    first=item["first"],
                    second=item["second"],
                    **{k: item[k] for k in order},
                    seeds=len(seeds),
                    scope=effect["scope"],
                    first_alone=effect["control_gain"],
                    second_alone=effect["gap_base"],
                    first_with_second=effect["proposal_gain"],
                    second_with_first=effect["gap_augmented"],
                    difference=effect["difference"],
                    lo=effect["lo"],
                    hi=effect["hi"],
                    joint_n=None,
                    joint_lo=None,
                    joint_hi=None,
                )
            )
    return append_joint_bands(rows, families)


def verdict(rows):
    scores = [
        r
        for r in rows
        if r["unit"] == "person_seed"
        and r["part"] == "test"
        and r["condition"] == "observed"
        and r["scope"] == "macro"
    ]
    controls = {
        row["contrast"]: row["estimate"] for row in scores if row["contrast"] in PROTOCOL["controls"]
    }
    metric = next(row for row in scores if row["contrast"] == "independent-best")
    target = PROTOCOL["target_absolute"]
    return dict(
        best_control=max(controls, key=controls.get),
        absolute_target=target,
        difference=metric["estimate"],
        lo=metric["lo"],
        hi=metric["hi"],
        point_target=metric["estimate"] >= target,
        positive_lower=metric["lo"] > 0,
        target_lower=metric["lo"] >= target,
    )


def compute(root, folder, lock):
    catalog = read_json(features_dir(root) / "catalog.json")
    store = defaultdict(list)
    baseline = None
    active = None
    for part, condition in CASES:
        if part != active:
            truth = targets(root, part, catalog)
            audit = side_information(root, part, catalog)
            active = part
        full, counts = score_condition(root, lock, part, condition, truth, audit, store, folder)
        add_intervals(store, full, part, condition)
        np.savez_compressed(
            folder / f"daily-{part}-{condition}.npz",
            counts=full,
            methods=MODES,
            seeds=PROTOCOL["locked_seeds"],
        )
        if (part, condition) == CASES[0]:
            baseline = full
            store["contrasts"] = ablate(lock["plan"], counts)
            store["interactions"] = list(input_by_topology(lock["plan"], counts))
            store["factorials"] = factorial_effects(lock["plan"], counts)
        elif part == "test":
            for m, method in enumerate(MODES):
                delta = paired_effect(baseline[m], full[m])
                store["missing_effects"].append(dict(method=method, condition=condition, **delta))
    for result, fields in [
        ("primary_runs", []),
        ("strata", ["group", "level", "horizon"]),
        ("transitions", ["horizon", "phase", "first_hour", "last_hour"]),
        ("identification", ["truth", "axis"]),
        ("identity_switch", ["axis"]),
        ("state_runs", ["state"]),
        ("state_switches", ["state", "axis"]),
        ("state_latency", ["state", "horizon"]),
        ("latency", ["horizon"]),
        ("answers", ["scope", "scale"]),
        ("adaptation", ["person"]),
    ]:
        store[result + "_mean"] = collapse(
            store[result], ["part", "condition", "method", "variant", *fields], exclude=["seed"]
        )
    for name, rows in store.items():
        save_rows(folder / (name + ".csv"), rows)
    write_json(folder / "verdict.json", verdict(store["intervals"]))


def run(root):
    root = Path(root)
    lock = _verify_archive(root)
    dest = root / "evaluation" / VERSION
    source = dict(
        selection=digest(root / "selection.json"), forecasts=digest(prediction_dir(root) / "index.json")
    )
    if dest.exists():
        saved = read_json(dest / "manifest.json")
        if saved["source"] != source:
            raise ValueError("Attempt to rescore changed data")
        verify_files(dest, saved["files"])
        return read_json(dest / "verdict.json")
    index = read_json(root / "corpus" / VERSION / "final.json")
    verify_files(root, index)
    for rel in index:
        confirm = root / rel
        verify_files(confirm.parent, read_json(confirm)["files"])
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp) / "report"
        work.mkdir()
        compute(root, work, lock)
        files = {path.name: digest(path) for path in work.iterdir()}
        write_json(work / "manifest.json", dict(source=source, files=files, completed=utc()))
        os.rename(work, dest)
    return read_json(dest / "verdict.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(run(parser.parse_args().root))
