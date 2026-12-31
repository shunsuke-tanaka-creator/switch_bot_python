"""Warm single-thread latency on the same development hours after model selection."""

from __future__ import annotations

import argparse
import platform
from pathlib import Path
from time import perf_counter_ns, thread_time_ns

import numpy as np
import torch

from .common import PROTOCOL, digest, utc, write_json
from .freeze import guard_external
from .generate import require_lock
from .network import MODES
from .runtime import Engine
from .scoring import save_rows
from .trial import experiment_folder
from .windows import WindowBank


def clocks(bank, seed, batch, n):
    sample = np.random.default_rng(seed)
    values = bank.positions("dev")
    return sample.choice(values.ravel(), size=(n, batch), replace=True)


def latency(engine, bank, codes):
    # Same call and output objects for all estimators, with no disk reads of labels or saving of predictions.
    for values in codes[: min(25, len(codes))]:
        engine.predict(bank, codes=values)
    wall = np.empty(len(codes))
    cpu = np.empty(len(codes))
    for i, values in enumerate(codes):
        t0 = perf_counter_ns()
        c0 = thread_time_ns()
        data, _ = engine.predict(bank, codes=values)
        cpu[i] = (thread_time_ns() - c0) / (1000 * len(values))
        wall[i] = (perf_counter_ns() - t0) / (1000 * len(values))
        if not np.isfinite(data["prob"]).all():
            raise FloatingPointError("Benchmark output failed sanity check")
    return wall, cpu


def run(root, repeat=512):
    root = Path(root)
    lock = require_lock(root)
    guard_external(root, lock)
    output = root / "benchmarks"
    output.mkdir(exist_ok=True)
    records = []
    for method in MODES:
        seed = 0 if method == "weekday" else PROTOCOL["locked_seeds"][0]
        folder = experiment_folder(root, lock["winners"][method], method, seed)
        engine = Engine(folder)
        bank = WindowBank(root, engine.windows)
        for batch in (1, 256):
            n = repeat if batch == 1 else max(32, repeat // 8)
            same = clocks(bank, 43561, batch, n)
            wall, cpu = latency(engine, bank, same)
            records.append(
                dict(
                    method=method,
                    variant=engine.result["variant"],
                    seed=seed,
                    batch=batch,
                    repetitions=n,
                    wall_us_median=float(np.median(wall)),
                    wall_us_mean=float(wall.mean()),
                    wall_us_p95=float(np.quantile(wall, 0.95)),
                    thread_us_median=float(np.median(cpu)),
                    thread_us_mean=float(cpu.mean()),
                    thread_us_p95=float(np.quantile(cpu, 0.95)),
                )
            )
        del bank, engine
    save_rows(output / "warm.csv", records)
    write_json(
        output / "run.json",
        dict(
            wall_utc=utc(),
            details=platform.platform(),
            threads=torch.get_num_threads(),
            selection=digest(root / "selection.json"),
            repeat=repeat,
            clock_seed=43561,
            digest=digest(output / "warm.csv"),
        ),
    )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--repeat", type=int, default=512)
    cfg = parser.parse_args()
    for row in run(cfg.root, cfg.repeat):
        print(row["method"], row["batch"], row["wall_us_median"])
