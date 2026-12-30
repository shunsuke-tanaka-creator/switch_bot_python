"""Rank one configuration per method, only after all N1 calibrations are immutable."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np

from .. import metrics, prepare
from ..common import (
    CAL_END,
    CLOCK,
    DEV_END,
    PEOPLE,
    VERSION,
    digest,
    read_json,
    source_digest,
    utc,
    verify_files,
)
from ..quality import dump_csv
from ..windows import targets
from . import PLAN, data, inputs, prediction, study
from . import training as tr
from .engine import Engine

SOURCE = (
    "cohort/engine.py",
    "cohort/prediction.py",
    "cohort/development.py",
    "runtime.py",
    "quality.py",
)
SUMMARY = ("seeds.csv", "scores.csv", "winners.json")


def enumerate_cells():
    """Tie order is plan order, independent of file names or job completion times."""
    for m in PLAN["methods"]:
        for v in PLAN["inputs"]:
            for o in tr.options(m):
                yield m, v, o


def seeds(method):
    return [0] if method == "weekday" else PLAN["seeds"]


def choose(scores):
    if set(scores) != set(tr.roster()) or not all(
        math.isfinite(x) and 0 <= x <= 1 for x in scores.values()
    ):
        raise ValueError("N1 requires all 132 finite development scores")
    winners = {}
    rows = []
    for m, v, o in enumerate_cells():
        values = [scores[(m, v, o, s)] for s in seeds(m)]
        rows.append(
            {
                "method": m,
                "view": v,
                "objective": o,
                "seeds": len(values),
                "macro": math.fsum(values) / len(values),
                "seed_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            }
        )
    for m in PLAN["methods"]:
        options = [r for r in rows if r["method"] == m]
        if len(options) != 6:
            raise ValueError("Unbalanced development search")
        top = max(options, key=lambda r: r["macro"])
        winners[m] = [top["view"], top["objective"]]
        for r in options:
            r["selected"] = int(r is top)
    return winners, rows


def finalists(winners):
    if set(winners) != set(PLAN["methods"]):
        raise ValueError("All four methods must be selected")
    selected = tuple(key for key in tr.roster() if list(key[1:3]) == winners[key[0]])
    if len(selected) != 22 or {k[0] for k in selected} != set(winners):
        raise ValueError("Not one complete finalist per method")
    return selected


def csv_once(dest, name, rows):
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as folder:
        staged = Path(folder) / name
        dump_csv(staged, rows)
        path = dest / name
        if path.exists():
            if digest(staged) != digest(path):
                raise ValueError(f"Different deterministic report {name}")
        else:
            staged.replace(path)


def source(seal):
    return {
        "part": "dev",
        "condition": "observed",
        "trained": seal,
        "code": source_digest(SOURCE),
    }


def dev_row(k, info, timing, metrics):
    m, v, o, s = k
    return dict(
        method=m,
        view=v,
        objective=o,
        seed=s,
        epoch=info["epoch"],
        calibration=info["calibration"],
        hours=52992,
        macro=metrics["macro"],
        **dict(zip(CLOCK, metrics["horizon"], strict=True)),
        **{n: metrics[n] for n in ("any_fpr", "place", "behavior", "mae")},
        **{
            n: info[n]
            for n in ("parameters", "local_parameters", "train_s", "calibration_s")
        },
        **timing,
    )


def attach_support(root, winners):
    """Only the selected models need keyboard maps. Fit them without development answers."""
    stamp = digest(root / "training.json")
    banks = None
    for key in finalists(winners):
        engine = Engine(root, key, stamp)
        if banks is None:
            banks = inputs.Banks(root, engine.windows, "cal")
        support = engine.fit_support(root, engine.observations(banks))
        if set(support) != set(PEOPLE):
            raise ValueError("Incomplete personal profiles")
        print(utc(), "calibration profiles", tr.task_name(key), flush=True)


def inventory(root, seal, *, arrays):
    dest = root / "development"
    saved = read_json(dest / "winners.json")
    src = source(seal)
    files = [dest / name for name in SUMMARY]
    for key in tr.roster():
        info = prediction.verify(dest / "values", key, src, False, arrays=arrays)
        fit = read_json(tr.dest(root, key) / "result.json")
        if info["cut"] != fit["threshold"] or info["weights"] != fit["sha256"]:
            raise ValueError("Different development weights or thresholds")
        files.append(prediction.paths(dest / "values", key)[0])
    for key in finalists(saved):
        directory = tr.dest(root, key)
        support = read_json(directory / "support.json")
        if support["sha256"] != read_json(directory / "result.json")["sha256"] or set(
            support["people"]
        ) != set(PEOPLE):
            raise ValueError("Wrong support map")
        files.append(directory / "support.json")
    return {
        "version": VERSION,
        "source": src,
        "winners": saved,
        "files": study.file_hashes(root, files),
    }


def proof(root, calibrated, *, arrays=True):
    record = read_json(root / "development" / "complete.json")
    if record != inventory(root, calibrated, arrays=arrays):
        raise ValueError("Different development choices")
    verify_files(root, record["files"])
    return record


def evaluate(root, jobs):
    sealed = study.proof(root)
    dest = root / "development"
    with study.named_lock(root / "locks" / "development.lock"):
        if (dest / "complete.json").exists():
            proof(root, sealed)
            return
        if (root / "selection.json").exists():
            raise ValueError("Cannot rank candidates again after selection")
        candidates = list(tr.roster())
        src = source(sealed)
        prediction.run(
            root, root, dest / "values", src, [(k, False) for k in candidates], jobs
        )
        forecasts = [
            prediction.verify(dest / "values", k, src, False) for k in candidates
        ]
        catalog = read_json(prepare.features_dir(root) / "catalog.json")
        truth = targets(root, "dev", catalog)
        if (
            truth["y"].shape != (len(PEOPLE), DEV_END - CAL_END, 3)
            or truth["y"].size != 3 * 52992
        ):
            raise ValueError("Incomplete development truth")
        scores, details = {}, []
        for k, record in zip(candidates, forecasts, strict=True):
            values = prediction.read_arrays(dest / "values", k, record)
            fit = read_json(tr.dest(root, k) / "result.json")
            result = metrics.summarize(truth, values, fit["threshold"])
            scores[k] = result["macro"]
            details.append(dev_row(k, fit, record["timing"], result))
        winners, rows = choose(scores)
        csv_once(dest, "seeds.csv", details)
        csv_once(dest, "scores.csv", rows)
        data.save(dest / "winners.json", winners)
        attach_support(root, winners)
        data.save(dest / "complete.json", inventory(root, sealed, arrays=False))
        print(
            utc(),
            "development selected",
            winners,
            digest(dest / "complete.json"),
            flush=True,
        )
