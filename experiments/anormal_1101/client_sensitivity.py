"""A prespecified post-training check of prompt and heartbeat frequency.

The primary comparison is never modified. Modified forecasts are written
before opening scoring targets and can be reused after an interruption.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .client_inputs import FACTORS, conditions, inputs
from .common import (
    PROTOCOL,
    VERSION,
    digest,
    load_npz,
    read_json,
    source_digest,
    verify_files,
    write_json,
)
from .freeze import runs_for
from .inference import _verify_archive, prediction_base
from .metrics import summarize
from .network import MODES
from .outcomes import daily_counts
from .prepare import features_dir
from .runtime import Engine
from .scoring import collapse, save_rows, scalar_metrics
from .trial import experiment_folder, save_predictions
from .uncertainty import comparisons, paired_effect
from .windows import WindowBank, targets

SOURCE = (
    "client_sensitivity.py",
    "client_policy.py",
    "client_inputs.py",
    "docs/client-sensitivity.md",
    "docs/keyboard-source.json",
    "protocol.json",
    "prepare.py",
    "aggregate.py",
    "features.py",
    "answers.py",
    "reference.py",
    "windows.py",
    "rhythm.py",
    "runtime.py",
    "network.py",
    "trial.py",
    "weekday.py",
    "metrics.py",
    "scoring.py",
    "outcomes.py",
    "uncertainty.py",
)
COLUMNS = ("prob", "ids", "ema")
TABLES = (
    "availability.csv",
    "performance.csv",
    "means.csv",
    "intervals.csv",
    "effects.csv",
)


def jobs(root, part):
    if part == "dev":
        choices = {m: "r39" for m in MODES}
    elif part == "test":
        if not (root / "evaluation" / VERSION / "verdict.json").is_file():
            raise ValueError("Finish primary scoring first")
        lock = _verify_archive(root)
        choices = lock["winners"]
    else:
        raise ValueError("Only development and primary test are in scope")
    return [
        {"method": m, "seed": s, "variant": choices[m]}
        for m in MODES
        for s in runs_for(m, final=part == "test")
    ]


def name(job):
    return f"{job['variant']}-{job['method']}-s{job['seed']}"


def folder(root, job):
    return experiment_folder(root, job["variant"], job["method"], job["seed"])


def baseline(root, job, part):
    if part == "dev":
        return folder(root, job) / "dev.npz"
    return prediction_base(root, job, part, "observed").with_suffix(".npz")


def signature(root, part, work):
    # Hash the prediction arrays, not a log containing machine-specific inference times.
    return {
        "version": VERSION,
        "period": part,
        "source": source_digest(SOURCE),
        "selection": digest(root / "selection.json") if part == "test" else None,
        "data": {
            key: digest(root / "corpus" / VERSION / (key + ".json"))
            for key in (("prefix",) if part == "dev" else ("prefix", "final"))
        },
        "jobs": {
            name(j): {
                "observed": digest(baseline(root, j, part)),
                "info": digest(folder(root, j) / "result.json"),
                "settings": digest(folder(root, j) / "settings.json"),
            }
            for j in work
        },
    }


def verify(root, part):
    path = root / "client" / part
    manifest = read_json(path / "manifest.json")
    work = jobs(root, part)
    if manifest["inputs"] != signature(root, part, work):
        raise ValueError("Keyboard sensitivity inputs differ")
    expected = {name(j) + ext for j in work for ext in (".json", ".npz")} | set(TABLES)
    if set(manifest["files"]) != expected:
        raise ValueError("Incomplete sensitivity archive")
    verify_files(path, manifest["files"])
    return manifest


def predict(root, path, part, work, origin):
    arrays, records = inputs(root, part)
    save_rows(path / "availability.csv", records)
    current = views = None
    for job in work:
        tag = name(job)
        dest, meta = path / (tag + ".npz"), path / (tag + ".json")
        if meta.exists():
            if read_json(meta) != {"inputs": origin, "output": digest(dest)}:
                raise ValueError("Cached availability forecast does not match inputs")
            continue
        engine = Engine(folder(root, job))
        if engine.windows != current:
            current = engine.windows
            views = conditions(
                WindowBank(root, current, "prefix" if part == "dev" else part),
                part,
                arrays,
            )
        saved = {}
        for condition, view in views.items():
            data = (
                load_npz(baseline(root, job, part))
                if condition == "observed"
                else engine.predict(view, part)[0]
            )
            for k in COLUMNS:
                value = data[k]
                if (
                    not np.isfinite(value).all()
                    or value.shape[:2] != view.history.shape[:2]
                ):
                    raise ValueError("Missing or misaligned forecast")
                saved[f"{condition}_{k}"] = value
        save_predictions(dest, saved)
        write_json(meta, {"inputs": origin, "output": digest(dest)}, exclusive=True)
        print(part, tag, "predicted", flush=True)


def intervals(cells, seeds):
    """Always resample paired people/seeds. The one weekday fit has no seed noise."""
    result, effects, grouped = [], [], {}
    for c in FACTORS:
        table = np.stack(
            [
                np.stack([cells[c, m, 0 if m == "weekday" else s] for s in seeds])
                for m in MODES
            ]
        )
        result.extend(dict(condition=c, **row) for row in comparisons(table))
        grouped[c] = table
        if c == "observed":
            continue
        for m, changed, base in zip(MODES, table, grouped["observed"], strict=True):
            values = paired_effect(changed, base)
            values["changed"] = values.pop("full")
            values["observed"] = values.pop("reduced")
            effects.append(dict(condition=c, method=m, **values))
    return result, effects


def evaluate(root, part, path, work):
    truth = targets(root, part, read_json(features_dir(root) / "catalog.json"))
    cells, scores = {}, []
    for job in work:
        info = read_json(folder(root, job) / "result.json")
        cut = np.asarray(info["threshold"], dtype=np.float32)
        data = load_npz(path / (name(job) + ".npz"))
        for c in FACTORS:
            pred = {k: data[f"{c}_{k}"] for k in COLUMNS}
            flag = pred["prob"] >= cut
            summary = summarize(truth, pred, cut)
            counts = daily_counts(truth["y"], flag)
            np.testing.assert_array_equal(counts.sum(axis=1), summary["counts"])
            if part == "dev" and c == "observed":
                np.testing.assert_array_equal(summary["counts"], info["dev"]["counts"])
            cells[c, job["method"], job["seed"]] = counts
            scores.append(dict(condition=c, **job, **scalar_metrics(summary)))
    means = collapse(scores, ("condition", "method", "variant"), exclude=("seed",))
    key = "development_seeds" if part == "dev" else "locked_seeds"
    contrasts, changes = intervals(cells, PROTOCOL[key])
    save_rows(path / "performance.csv", scores)
    save_rows(path / "means.csv", means)
    save_rows(path / "intervals.csv", contrasts)
    save_rows(path / "effects.csv", changes)


def run(root, part):
    path = root / "client" / part
    if (path / "manifest.json").exists():
        verify(root, part)
        print(part, "verified")
        return
    work = jobs(root, part)
    origin = signature(root, part, work)
    path.mkdir(exist_ok=True, parents=True)
    predict(root, path, part, work, origin)
    evaluate(root, part, path, work)
    files = [name(j) + ext for j in work for ext in (".json", ".npz")] + list(TABLES)
    write_json(
        path / "manifest.json",
        {"inputs": origin, "files": {k: digest(path / k) for k in files}},
        exclusive=True,
    )
    verify(root, part)
    print(part, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("part", choices=("dev", "test"))
    cfg = parser.parse_args()
    run(cfg.root, cfg.part)
