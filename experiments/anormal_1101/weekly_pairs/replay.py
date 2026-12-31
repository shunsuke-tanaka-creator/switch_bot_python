"""Rebuild the 46 archived W1 development forecasts using the ordinary offline engine."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..common import digest, write_json
from ..native.replay import compare
from ..network import MODES
from ..runtime import Engine
from ..windows import WindowBank
from . import fit, results


def infer(job):
    root, dest, key = job
    folder, record, _ = results.locate(root, dest, key)
    engine = Engine(folder)
    bank = WindowBank(root, engine.windows)
    fields, _ = engine.predict(bank, "dev")
    np.testing.assert_array_equal(engine.cut, record["threshold"])
    sample = folder / "dev.npz"
    size = compare(sample, fields)
    print(*key, "verified", flush=True)
    return {
        "trial": list(key),
        "forecast_sha256": digest(sample),
        "fields": sorted(fields),
        "bytes": size,
        "hours": int(np.prod(fields["prob"].shape[:2])),
    }


def queue():
    for m in MODES:
        for seed in (0,) if m == "weekday" else fit.SEEDS:
            yield "base", m, seed
    yield from fit.tasks()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    root, dest = args.prefix.resolve(), args.study.resolve()
    if not (dest / "plan.json").is_file():
        parser.error("Use complete W1 outputs")
    fit.register(root, dest)
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(infer, [(root, dest, k) for k in queue()]))
    if len(rows) != 46 or any(
        row["hours"] != 52992 or len(row["fields"]) != 5 for row in rows
    ):
        raise ValueError("Not the complete W1 prediction set")
    proof = {
        "plan": digest(dest / "plan.json"),
        "forecasts": len(rows),
        "arrays": sum(len(r["fields"]) for r in rows),
        "bytes": sum(r["bytes"] for r in rows),
        "exact": True,
        "checked": rows,
    }
    write_json(dest / "tables/replay.json", proof)
    print(len(rows), "different forecasts match byte for byte", flush=True)


if __name__ == "__main__":
    main()
