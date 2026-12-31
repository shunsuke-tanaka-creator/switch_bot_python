"""Predict one sealed partition at a time. No truth, answer or episode loader here."""

from __future__ import annotations

import hashlib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import perf_counter, process_time

import numpy as np

from .. import trial
from ..common import (
    CAL_END,
    DEV_END,
    HOURS,
    PEOPLE,
    VERSION,
    digest,
    load_npz,
    read_json,
    utc,
    write_json,
)
from ..windows import Windows
from . import PLAN, inputs, study
from . import training as tr
from .engine import Engine

RAW = {"prob": (3,), "ema": (2, 5), "ids": (2,), "confidence": (2,), "margin": (2,)}
SCREEN = {"display": (2,), "candidate": (2,), "fresh": (), "weather": ()}
KEEP = ("prob", "ids", "ema")


def segment(part, condition):
    if part == "dev" and condition == "observed":
        return DEV_END - CAL_END
    if condition not in PLAN["conditions"].get(part, ()):
        raise ValueError("Not a registered N1 segment")
    return HOURS[part]


def fingerprint(array):
    data = np.ascontiguousarray(array)
    return {
        "shape": list(data.shape),
        "dtype": str(data.dtype),
        "sha256": hashlib.sha256(data.view(np.uint8)).hexdigest(),
    }


def signatures(values, hours, screen):
    shapes = RAW | (SCREEN if screen else {})
    if set(values) != set(shapes):
        raise ValueError("Partial prediction")
    for k, tail in shapes.items():
        x = values[k]
        if x.shape != (len(PEOPLE), hours, *tail) or not np.isfinite(x).all():
            raise ValueError(f"Missing hours or invalid forecast for {k}")
    if np.any((values["prob"] < 0) | (values["prob"] > 1)):
        raise ValueError("Not a probability")
    if screen:
        missing = ~values["fresh"]
        if values["fresh"].dtype != bool or any(
            np.any(values[k][missing] != -1) for k in ("display", "weather")
        ):
            raise ValueError("Showing a suggestion without recent input")
    return {k: fingerprint(x) for k, x in values.items()}


def paths(dest, key):
    name = tr.task_name(key)
    return dest / (name + ".json"), dest / (name + ".npz")


def expected(key, source, screen):
    return {"version": VERSION, "key": list(key), "input": source, "screen": screen}


def verify(dest, key, source, screen, *, arrays=True):
    path, file = paths(dest, key)
    info = read_json(path)
    if info["case"] != expected(key, source, screen):
        raise ValueError("Unregistered or outdated prediction")
    hours = segment(source["part"], source["condition"])
    shapes = RAW | (SCREEN if screen else {})
    hashes = info["values"]
    if set(hashes) != set(shapes) or any(
        hashes[k]["shape"] != [len(PEOPLE), hours, *shape]
        or len(hashes[k]["sha256"]) != 64
        for k, shape in shapes.items()
    ):
        raise ValueError("Invalid prediction roster or length")
    if arrays:
        if digest(file) != info["archive"]:
            raise ValueError("Changed output archive")
        read_arrays(dest, key, info)
    return info


def read_arrays(dest, key, info):
    values = load_npz(paths(dest, key)[1])
    fields = set(KEEP) | (set(SCREEN) if info["case"]["screen"] else set())
    if set(values) != fields or any(
        fingerprint(x) != info["values"][k] for k, x in values.items()
    ):
        raise ValueError("Forecast data mismatch")
    return values


def _worker(args):
    root, view, dest, source, cases, replay = args
    part, condition = source["part"], source["condition"]
    stamp = digest(root / "training.json")
    hours = segment(part, condition)
    factory = None
    visited = 0
    for key, screen in cases:
        path, file = paths(dest, key)
        if path.exists() and not replay:
            verify(dest, key, source, screen)
            continue
        prior = verify(dest, key, source, screen, arrays=False) if replay else None
        engine = Engine(root, key, stamp)
        if factory is None:
            factory = inputs.Banks(
                view, Windows(**engine.spec["windows"]), part, condition
            )
        bank = engine.observations(factory)
        t0, c0 = perf_counter(), process_time()
        values, seconds = (engine.estimates if screen else engine.predict)(bank, part)
        elapsed, cpu = perf_counter() - t0, process_time() - c0
        fields = signatures(values, hours, screen)
        if replay:
            if prior["values"] != fields or prior["cut"] != engine.cut.tolist():
                raise ArithmeticError(f"Replay differs for {path.stem}")
        else:
            keep = (*KEEP, *SCREEN) if screen else KEEP
            trial.save_predictions(file, {k: values[k] for k in keep})
            record = {
                "case": expected(key, source, screen),
                "cut": engine.cut.tolist(),
                "weights": engine.result["sha256"],
                "values": fields,
                "archive": digest(file),
                "timing": {"infer_s": seconds, "wall_s": elapsed, "cpu_s": cpu},
            }
            read_arrays(dest, key, record)
            write_json(path, record, exclusive=True)
        del values, engine, bank
        print(
            utc(),
            part,
            condition,
            path.stem,
            "verified" if replay else "predicted",
            round(seconds, 3),
            flush=True,
        )
        visited += 1
    return visited


def run(root, view, dest, source, cases, jobs, *, replay=False):
    """One bank per worker. Serialize overlapping launches and reuse complete records."""
    segment(source["part"], source["condition"])
    if not 1 <= jobs <= 4 or not cases or len({key for key, _ in cases}) != len(cases):
        raise ValueError("Invalid set of N1 cases")
    if source["part"] == "dev" and any(screen for _, screen in cases):
        raise ValueError("No selection-dependent support during development")
    if not replay:
        dest.mkdir(exist_ok=True, parents=True)
    lock = (
        root
        / "locks"
        / ("predictions-" + source["part"] + "-" + source["condition"] + ".lock")
    )
    with study.named_lock(lock):
        parts = [
            (root, view, dest, source, cases[i::jobs], replay)
            for i in range(min(jobs, len(cases)))
        ]
        if jobs == 1:
            return _worker(parts[0])
        with ProcessPoolExecutor(
            max_workers=jobs, mp_context=get_context("spawn")
        ) as pool:
            return sum(pool.map(_worker, parts))
