"""Adjudicate the N1 experiment only after the full 308-model-condition archive verifies."""

from __future__ import annotations

import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from .. import outcomes, prepare, trial
from ..cadence.evaluation import pack, unpack
from ..common import HOURS, PEOPLE, VERSION, digest, read_json, utc, verify_files
from ..windows import targets
from . import aggregate, contrasts, data, development, forecast, prediction, study
from . import training as tr

TABLES = (
    "seeds",
    "people",
    "long_events",
    "delays",
    "adaptation",
    "identities",
    "states",
    "weather",
    "stratified",
    "joint",
    "intervals",
    "comparisons",
    "effects",
)


def compact(dest, part, condition, truth, keys, flags):
    """Ship all per-hour decisions for a NumPy-only check, including unsuccessful arms."""
    path = dest / f"hourly-{part}-{condition}.npz"
    with tempfile.TemporaryDirectory(dir=dest) as folder:
        staged = Path(folder) / path.name
        arrays = {
            "names": np.asarray([tr.task_name(k) for k in keys]),
            "people": np.asarray(PEOPLE),
            "hours": np.asarray(HOURS[part]),
            "truth": pack(truth[None]),
            "flags": pack(flags),
        }
        trial.save_predictions(staged, arrays)
        with np.load(staged, allow_pickle=False) as encoded:
            np.testing.assert_array_equal(
                unpack(encoded["truth"], HOURS[part])[0], truth
            )
            np.testing.assert_array_equal(unpack(encoded["flags"], HOURS[part]), flags)
        if path.exists():
            if digest(path) != digest(staged):
                raise ArithmeticError("Changed N1 hourly decision archive")
        else:
            staged.replace(path)
    return path


def collect_branch(root, part, condition, lock, tables, write_to):
    directory = forecast.dest(root, part, condition)
    catalog = read_json(prepare.features_dir(root) / "catalog.json")
    audit = outcomes.side_information(root, part, catalog)
    truth = aggregate.inputs(targets(root, part, catalog), audit, part)
    y = truth["y"]
    masks = list(outcomes.groups(root / "coverage", part, condition, audit))
    roster = forecast.cases(lock, part, condition)
    flags = np.empty((len(roster), *y.shape), bool)
    cache = defaultdict(dict)
    matrices = {}
    label = {"part": part, "condition": condition}
    for i, (key, screen) in enumerate(roster):
        trial_id = aggregate.initial(part, condition, key, screen)
        fit = read_json(tr.dest(root, key) / "result.json")
        checked = read_json(prediction.paths(directory, key)[0])
        values = prediction.read_arrays(directory, key, checked)
        cut = np.asarray(checked["cut"], np.float32)
        flags[i] = values["prob"] >= cut
        summary, matrix, items = aggregate.measure(
            truth, audit, flags[i], values, screen
        )
        aggregate.check_mean(summary, truth, values, cut)
        matrices[key] = matrix
        if screen:
            aggregate.strata(items, cache, key, y, flags[i], masks)
        for name, rows in items.items():
            tables[name].extend({**trial_id, **r} for r in rows)
        tables["seeds"].append(
            {**trial_id, **summary, **aggregate.seed_metadata(fit, checked)}
        )
    tables["joint"].extend({**label, **r} for r in aggregate.simultaneous(cache))
    path = compact(write_to, part, condition, y, [k for k, _ in roster], flags)
    print(utc(), "scored", part, condition, len(roster), digest(path), flush=True)
    return matrices, path


def validate(tables):
    expected = {
        "seeds": 308,
        "people": 308 * 12,
        "adaptation": 308 * 12,
        "long_events": 308 * 12 * 4,
        "delays": 308 * 3,
        "identities": 88 * 4,
        "states": 88 * 10,
        "weather": 88,
    }
    if (
        set(tables) != set(TABLES)
        or not all(tables.values())
        or any(len(tables[k]) != n for k, n in expected.items())
    ):
        raise ValueError("Incomplete N1 published tables")
    for row in tables["seeds"]:
        if (
            row["normal_hours"] < 1
            or not 0 <= row["macro"] <= 1
            or row["within24"] < row["new_within24"]
        ):
            raise ValueError("Unexpected metric or event denominator")
    if sum(row["selected"] for row in tables["seeds"]) != 88:
        raise ValueError("Incomplete selection across conditions")


def index(root):
    target = root / "evaluation"
    files = [target / (k + ".csv") for k in TABLES]
    files += [target / f"hourly-{p}-{c}.npz" for p, c in forecast.branches()]
    files.append(target / "verdict.json")
    return {
        "version": VERSION,
        "selection": digest(root / "selection.json"),
        "predictions": digest(root / "predictions/index.json"),
        "files": study.file_hashes(target, files),
    }


def proof(root):
    path = root / "evaluation/complete.json"
    record = read_json(path)
    if record != index(root):
        raise ValueError("Changed N1 results")
    verify_files(path.parent, record["files"])
    return digest(path)


def score(root):
    with study.named_lock(root / "locks/results.lock"):
        lock = forecast.proof(root)
        dest = root / "evaluation"
        if (dest / "complete.json").exists():
            print(utc(), "checked", proof(root), flush=True)
            return
        dest.mkdir(exist_ok=True, parents=True)
        tables = defaultdict(list)
        scores = {}
        for part, condition in forecast.branches():
            scores[part, condition], _ = collect_branch(
                root, part, condition, lock, tables, dest
            )
        winners = lock["winners"]
        tables["intervals"], tables["comparisons"], tables["effects"] = (
            contrasts.comparisons(scores, winners)
        )
        validate(tables)
        outcome = contrasts.verdict(tables["intervals"], tables["comparisons"], winners)
        for name in TABLES:
            development.csv_once(dest, name + ".csv", tables[name])
        data.save(dest / "verdict.json", outcome)
        data.save(dest / "complete.json", index(root))
        print(utc(), "N1 results", proof(root), flush=True)
