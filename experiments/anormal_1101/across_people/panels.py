"""Attach the published methods to their original hour-by-hour decisions and scores."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ..common import digest, read_json, verify_files, write_json
from ..trial import save_predictions
from . import HERE, PLAN, arms, identifiers


def check_source(root, version, capture):
    """Require the exact signed selection and its matching prediction index."""
    v1 = version == PLAN["cohorts"][0]
    location = {"1101-v1": "", "1201-n1": "cohort", "1301-u1": "sparse_text"}[version]
    selection = root / "selection.json"
    lock = read_json(selection)
    if (
        lock["version"] != version
        or not lock["complete"]
        or digest(selection)
        != digest(HERE.parent / "reports" / location / "selection.json")
    ):
        raise ValueError("Different method selection")
    table = root / "evaluation" / (version if v1 else "")
    manifest = table / ("manifest.json" if v1 else "complete.json")
    record = read_json(manifest)
    source = record["source"] if v1 else record
    index = root / "predictions" / (version if v1 else "") / "index.json"
    if source["selection"] != digest(selection) or source[
        "forecasts" if v1 else "predictions"
    ] != digest(index):
        raise ValueError("Scoring and forecast versions do not match")
    info = {
        "version": version,
        "evaluation": digest(manifest),
        "selection": digest(selection),
        "predictions": digest(index),
        "plan": digest(HERE / "plan.json"),
    }
    if v1:
        audit = read_json(capture / "capture.json")
        if (
            audit["plan"] != info["plan"]
            or audit["selection"] != info["selection"]
            or audit["index"] != info["predictions"]
        ):
            raise ValueError("Unexpected supplemental comparison")
        verify_files(capture, audit["files"])
        info["capture"] = digest(capture / "capture.json")
    file = "all_runs.csv" if v1 else "seeds.csv"
    files = [file, *[f"hourly-{part}-observed.npz" for part in PLAN["parts"]]]
    verify_files(table, {x: record["files"][x] for x in files})
    with (table / file).open(encoding="utf-8", newline="") as f:
        results = list(csv.DictReader(f))
    return info, table, lock, results


def match(data, **where):
    matches = [r for r in data if all(r[k] == str(v) for k, v in where.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one forecast for {where}")
    return matches[0]


def config(version, design, method, lock):
    first = version == PLAN["cohorts"][0]
    if design == "chosen":
        return lock["winners"][method]
    if design != "r39":
        raise ValueError("Unknown comparison")
    if first:
        return "r39"
    return PLAN["matched"]["weekday" if method == "weekday" else "net"]


def panel_base(path, part, capture):
    with np.load(path, allow_pickle=False) as a:
        if a["horizons"].tolist() != PLAN["horizons"]:
            raise ValueError("Expected the original time scales")
        people = a["participants"].tolist()
        y = a["truth"]
        names = [
            f"{m}-{v}-{s}"
            for m, v, s in zip(a["method"], a["variant"], a["seed"], strict=True)
        ]
        flags = dict(zip(names, a["fired"], strict=True))
        if len(flags) != 22 or len(names) != 22:
            raise ValueError("Expected 22 selected models")
    with np.load(capture / f"r39-{part}.npz", allow_pickle=False) as a:
        if people != a["people"].tolist() or a["names"].tolist() != [
            f"{m}-{s}" for m, s in arms("r39")
        ]:
            raise ValueError("Different matched models or order")
        for key, mask in zip(
            a["names"],
            np.unpackbits(a["flags"], axis=2, bitorder="little"),
            strict=True,
        ):
            method, seed = key.split("-")
            name = f"{method}-r39-{seed}"
            if name in flags:
                np.testing.assert_array_equal(flags[name], mask)
            flags[name] = mask.astype(bool)
    return people, y, flags


def panel_new(path, lock):
    with np.load(path, allow_pickle=False) as a:
        raw = a["truth"]
        if (
            raw.shape != (1, 12, 1095, 3)
            or a["flags"].shape != (132, 12, 1095, 3)
            or int(a["hours"]) != 8760
        ):
            raise ValueError("Expected an entire year and all 132 trials")
        y = np.unpackbits(raw, axis=2, bitorder="little")[0].astype(bool)
        values = np.unpackbits(a["flags"], axis=2, bitorder="little").astype(bool)
        names = a["names"].tolist()
        if len(set(names)) != 132 or names != [
            "-".join(map(str, r["key"])) for r in lock["models"]
        ]:
            raise ValueError("Mismatched trial order")
        return a["people"].tolist(), y, dict(zip(names, values, strict=True))


def extract(version, part, table, lock, results, capture):
    path = table / f"hourly-{part}-observed.npz"
    v1 = version == PLAN["cohorts"][0]
    people, y, flags = panel_base(path, part, capture) if v1 else panel_new(path, lock)
    if people != identifiers(version) or y.shape != (12, 8760, 3) or y.dtype != bool:
        raise ValueError("Mismatched people, labels or time dimensions")
    rows = []
    arrays = []
    for design in PLAN["seeds"]:
        for method, seed in arms(design):
            value = config(version, design, method, lock)
            extra = (
                {"variant": value} if v1 else {"view": value[0], "objective": value[1]}
            )
            key = "-".join(map(str, (method, *extra.values(), seed)))
            applied = flags[key]
            if applied.shape != y.shape or applied.dtype != bool:
                raise ValueError("Different decision panel")
            previous = not (
                v1
                and part == "replication"
                and design == "r39"
                and method != "independent"
            )
            expected = None
            if previous:
                r = match(
                    results,
                    method=method,
                    seed=seed,
                    part=part,
                    condition="observed",
                    **extra,
                )
                if not v1 and design == "chosen" and r["selected"] != "1":
                    raise ValueError("Unselected model in primary comparison")
                expected = [float(r[metric]) for metric in ("macro", *PLAN["horizons"])]
            rows.append(
                {
                    "design": design,
                    "key": key,
                    "method": method,
                    "seed": seed,
                    "prior_scores": expected,
                }
            )
            arrays.append(applied)
    return {
        "people": np.asarray(people),
        "truth": np.packbits(y, axis=1, bitorder="little"),
        "flags": np.packbits(np.stack(arrays), axis=2, bitorder="little"),
    }, rows


def prepare(root, version, output, capture=None):
    if (
        output == root
        or root in output.parents
        or (version == PLAN["cohorts"][0] and capture is None)
    ):
        raise ValueError("Separate output directory and complete comparison required")
    info, table, lock, results = check_source(root, version, capture)
    info.update(files={}, rows={})
    output.mkdir(exist_ok=True, parents=True)
    for part in PLAN["parts"]:
        panel, rows = extract(version, part, table, lock, results, capture)
        path = output / f"{version}-{part}.npz"
        if not path.exists():
            save_predictions(path, panel)
        with np.load(path, allow_pickle=False) as data:
            for key, a in panel.items():
                np.testing.assert_array_equal(data[key], a)
        info["files"][path.name] = digest(path)
        info["rows"][part] = rows
    record = output / f"{version}.json"
    if not record.exists():
        write_json(record, info, exclusive=True)
    elif read_json(record) != info:
        raise ValueError("Different cohort panels in destination")
    print(version, digest(record))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("version", choices=PLAN["cohorts"])
    p.add_argument("study", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--capture", type=Path)
    a = p.parse_args()
    prepare(a.study.resolve(), a.version, a.output.resolve(), a.capture)
