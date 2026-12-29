"""Re-infer every S1 development vector from the packaged r25 and S1 weights."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import trial
from ..common import digest, load_npz, read_json, write_json
from . import fit, steps


def compare(file, forecast):
    expected = load_npz(file)
    if set(forecast) != set(expected):
        raise ValueError(f"Unexpected outputs in {file.name}")
    for k, x in forecast.items():
        y = expected[k]
        if (
            not np.isfinite(x).all()
            or x.dtype != y.dtype
            or x.shape != y.shape
            or x.tobytes() != y.tobytes()
        ):
            raise ArithmeticError(
                f"Different prediction at {file.parent.name}/{file.name}/{k}"
            )
    return sum(x.nbytes for x in forecast.values())


def infer(arg):
    root, dest, rule, method, seed = arg
    trial.seed_all(seed)
    folder = dest / f"{rule}-{method}-{seed}"
    entry = fit.verify(folder)
    net, bank, _, _, parent = fit.prepare(root, dest, method, seed)
    names = ("switch", "dev") if rule == "stream" else ("dev",)
    records = []
    for field in names:
        if field == "dev":
            checkpoint = fit.cpu_load(folder / "selected.pt")
            spec = read_json(folder / "settings.json")["spec"]
            if (
                checkpoint["spec"] != spec
                or checkpoint["cut"] != entry["cut"]
                or spec["parent"] != parent["sha256"]
                or spec["plan"] != digest(dest / "plan.json")
                or (rule, method, seed) != (spec["rule"], spec["method"], spec["seed"])
            ):
                raise ValueError("Selected model did not match its provenance")
            net.load_state_dict(checkpoint["weights"])
        values, _ = steps.forecast(net, bank, "dev", stream=rule == "stream")
        file = folder / (field + ".npz")
        size = compare(file, values)
        records.append(
            {
                "forecast": str(file.relative_to(dest)),
                "sha256": digest(file),
                "bytes": size,
                "fields": sorted(values),
                "participant_hours": int(np.prod(values["prob"].shape[:2])),
            }
        )
    print(folder.name, "verified", flush=True)
    return records


def check(root, dest, jobs):
    if not (dest / "plan.json").is_file() or not 1 <= jobs <= 4:
        raise ValueError("Use a completed S1 study and 1–4 workers")
    fit.register(root, dest)
    tasks = [(root, dest, *t) for t in fit.tasks()]
    with ProcessPoolExecutor(jobs) as pool:
        rows = [row for block in pool.map(infer, tasks) for row in block]
    return {
        "plan": digest(dest / "plan.json"),
        "count": len(rows),
        "exact": True,
        "bytes": sum(r["bytes"] for r in rows),
        "arrays": sum(len(r["fields"]) for r in rows),
        "checked": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    dest = args.study.resolve()
    result = check(args.prefix.resolve(), dest, args.jobs)
    write_json(dest / "tables/replay.json", result)
    print({k: v for k, v in result.items() if k != "checked"})


if __name__ == "__main__":
    main()
