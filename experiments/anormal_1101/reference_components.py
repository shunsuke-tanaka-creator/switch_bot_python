"""Separate the level and weekly pattern of the synthetic training references.

No primary model, tuning decision, or previous sensitivity result is changed.
Only the two middle cells require inference. 'self' and 'peers' are cached.
"""

from __future__ import annotations

import argparse
import copy
import itertools
from pathlib import Path

import numpy as np

from . import decision, rhythm
from . import personal_reference as probe
from .common import (
    DEV_END,
    PEOPLE,
    VERSION,
    digest,
    read_json,
    source_digest,
    verify_files,
    write_json,
)
from .inference import _verify_archive
from .network import MODES
from .reference_filter import PRIOR, hourly_source, job_list
from .runtime import Engine
from .scoring import factorial_effects, save_rows
from .trial import experiment_folder, save_predictions
from .uncertainty import percentile
from .windows import WindowBank, pooled_views

FOLDER = "reference-components"
DEFINITIONS = (
    *probe.SOURCE,
    "docs/reference-components.md",
    "reference_components.py",
    "scoring.py",
)
MIDDLE = ("level", "shape")
CELLS = ("self", *MIDDLE, "peers")
TABLES = ("intervals.csv", "interaction.csv", "performance.csv", "offsets.csv")


def decompose(stats):
    """All centers and scales refer to the pre-study (2031–32) period."""
    peer = probe.substitute(stats, "peers")
    original = stats[:, :, 0].astype(np.float64)
    replacement = peer[:, :, 0].astype(np.float64)
    offset = (replacement - original).mean(1, keepdims=True)
    level = stats.copy()
    shape = stats.copy()
    level[:, :, 0] = original + offset
    shape[:, :, 0] = replacement - offset
    return {"self": stats, "level": level, "shape": shape, "peers": peer}


def offsets(stats):
    """Descriptive absolute shifts, equally weighted over all 168 time positions."""
    centers = stats[:, :, 0].astype(np.float64)
    scale = np.maximum(1e-5, stats[:, :, 1])

    def describe(name, d):
        for j, field in enumerate(("all", *rhythm.MEASURES)):
            v = d if j == 0 else d[..., j - 1]
            yield {
                "rule": name,
                "measure": field,
                "mean": float(v.mean()),
                "median": float(np.median(v)),
                "q90": float(np.quantile(v, 0.9)),
                "above_one": float((v > 1).mean()),
            }

    profiles = {
        **decompose(stats),
        **{r: probe.substitute(stats, r) for r in ("clock", "others")},
    }
    for rule, profile in profiles.items():
        yield from describe(rule, np.abs(profile[:, :, 0] - centers) / scale)
    pairs = []
    for i in range(len(PEOPLE)):
        donor = np.delete(centers, i, axis=0)
        idx = list(itertools.combinations(range(len(donor)), 2))
        if len(idx) != 55:
            raise ValueError("Expected all pairs of the other 11 fictional people")
        mean = donor[np.array(idx)].mean(1)
        pairs.append(np.abs(mean - centers[i]) / scale[i])
    yield from describe("any_two", np.stack(pairs))


def alternate(bank, x, stats, before):
    start = 0 if bank.part == "prefix" else DEV_END - PRIOR
    h = np.empty_like(before)
    for i in range(len(PEOPLE)):
        h[i] = rhythm.standardize(x[i], stats[i], start)
    hour, day = pooled_views(h, bank.windows, bank.rhythm["hour"].shape[1])
    transformed = copy.copy(bank)
    transformed.rhythm = {**bank.rhythm, "hour": hour, "day": day}
    for k in ("hour", "day"):
        j = 2 * len(rhythm.MEASURES)
        np.testing.assert_array_equal(
            transformed.rhythm[k][:, :, j:], bank.rhythm[k][:, :, j:]
        )
    return transformed


def signature(root, part):
    probe.verify(root, part)
    return {
        "source": source_digest(DEFINITIONS),
        "inputs": digest(root / probe.DIR / part / "manifest.json"),
    }


def names():
    return [
        *TABLES,
        *(
            r + "-" + name + extension
            for _, _, name in job_list()
            for r in MIDDLE
            for extension in (".npz", ".json")
        ),
    ]


def verify(root, part):
    path = root / FOLDER / part
    saved = read_json(path / "manifest.json")
    if saved["origin"] != signature(root, part) or set(saved["files"]) != set(names()):
        raise ValueError("Incomplete weekly reference study")
    verify_files(path, saved["files"])


def predict(root, part, path, origin):
    if part == "test":
        _verify_archive(root)
    engines = {
        key: Engine(experiment_folder(root, "r39", m, s)) for m, s, key in job_list()
    }
    bank = WindowBank(
        root,
        next(iter(engines.values())).windows,
        "prefix" if part == "dev" else "test",
    )
    before = hourly_source(bank)
    x, stats = probe.measurements(bank)
    profiles = decompose(stats)
    save_rows(path / "offsets.csv", list(offsets(stats)))
    for rule in MIDDLE:
        view = alternate(bank, x, profiles[rule], before)
        for key, engine in engines.items():
            out = path / (rule + "-" + key + ".npz")
            note = out.with_suffix(".json")
            if note.exists():
                if read_json(note) != {
                    "origin": origin,
                    "file": out.name,
                    "sha": digest(out),
                }:
                    raise ValueError("Changed component inputs")
                continue
            p = engine.predict(view, part)[0]["prob"]
            if not np.all((p >= 0) & (p <= 1)):
                raise ValueError("Non-finite or invalid output")
            save_predictions(out, {"prob": p})
            write_json(
                note,
                {"origin": origin, "file": out.name, "sha": digest(out)},
                exclusive=True,
            )
            print(part, rule, key, flush=True)
        del view


def comparisons(counts):
    raw = decision.describe(counts, "self")
    for rule in CELLS:
        current = raw if rule == "self" else decision.describe(counts, rule)
        for key, (point, draws) in current.items():
            previous, baseline = raw[key]
            effect = percentile(draws - baseline)
            yield {
                "rule": rule,
                "scope": key[0],
                "contrast": key[1],
                "estimate": point,
                **percentile(draws),
                "change": point - previous,
                "change_lo": effect["lo"],
                "change_hi": effect["hi"],
            }


def interaction(cells):
    items = [
        {
            "name": "level_shape_" + m,
            "method": m,
            "first": "level",
            "second": "shape",
            "neither": "self",
            "first_only": "level",
            "second_only": "shape",
            "both": "peers",
        }
        for m in MODES
    ]
    return factorial_effects({"factorials": items}, cells)


def score(root, part, path):
    truth = decision.labels(root, part)
    events = decision.ledger(root, part, truth.shape[1])
    counts = {m: {k: [] for k in CELLS} for m in MODES}
    cells = {}
    measures = []
    for method, seed, key in job_list():
        folder = experiment_folder(root, "r39", method, seed)
        cut = np.asarray(read_json(folder / "result.json")["threshold"], np.float32)
        for rule in CELLS:
            if rule == "self":
                f = probe.baseline(root, part, method, seed)
            else:
                directory = root / probe.DIR / part if rule == "peers" else path
                f = directory / (rule + "-" + key + ".npz")
            flags = decision.probabilities(f) >= cut
            if flags.shape != truth.shape:
                raise ValueError("Unmatched times or IDs")
            total, observed = decision.per_run(truth, flags, events)
            cells[method, rule, seed] = total[:, None]
            counts[method][rule].append(total)
            measures.extend(
                {"rule": rule, "method": method, "seed": seed, **r} for r in observed
            )
    save_rows(path / "performance.csv", measures)
    save_rows(path / "intervals.csv", list(comparisons(counts)))
    save_rows(path / "interaction.csv", interaction(cells))


def run(root, part):
    if part == "test" and not (root / "evaluation" / VERSION / "verdict.json").exists():
        raise ValueError("Score the primary outcome first")
    if part not in ("dev", "test"):
        raise ValueError("Unsupported component probe")
    output = root / FOLDER / part
    if (output / "manifest.json").exists():
        verify(root, part)
        return
    if part == "dev" and (root / "selection.json").exists():
        raise ValueError("No new probes after selection")
    origin = signature(root, part)
    output.mkdir(exist_ok=True, parents=True)
    predict(root, part, output, origin)
    score(root, part, output)
    write_json(
        output / "manifest.json",
        {"origin": origin, "files": {k: digest(output / k) for k in names()}},
        exclusive=True,
    )
    verify(root, part)
    print(part, "reference components verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("part", choices=("dev", "test"))
    args = p.parse_args()
    run(args.root.resolve(), args.part)
