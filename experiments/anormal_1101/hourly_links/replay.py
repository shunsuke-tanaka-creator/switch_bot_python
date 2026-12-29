"""Load the archived T1 weights and re-run every neural, weekday and r48 prediction."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import trial, weekday
from ..common import digest, load_npz, read_json, write_json
from ..native.replay import compare
from ..windows import WindowBank, Windows
from . import results, study


def infer(args):
    root, dest, key = args
    rule, method, seed = key
    trial.seed_all(seed)
    folder, record = results.locate(root, dest, key)
    spec = read_json(folder / "settings.json")["spec"]
    if method == "weekday":
        bank = WindowBank(root, Windows(**spec["windows"]))
        saved = load_npz(folder / "statistics.npz")
        pred, _ = weekday.weekday_predict(saved, bank, "dev", spec["settings"])
        cut = saved["cut"]
    else:
        if rule == "base":
            net, windows, cut = trial.load_model(folder / "best.pt")
            bank = WindowBank(root, windows)
        else:
            net, bank, _, parent = study.prepare(root, dest, key)
            saved = study.load(folder / "selected.pt")
            if (
                saved["format"] != study.FORMAT
                or saved["spec"] != spec
                or spec["parent"] != parent["sha256"]
                or spec["plan"] != digest(dest / "plan.json")
                or spec["key"] != list(key)
                or saved["epoch"] != record["epoch"]
            ):
                raise ValueError("Wrong T1 checkpoint or initialization")
            net.load_state_dict(saved["weights"])
            cut = saved["cut"]
        pred, _ = trial.predict(net, bank, "dev")
    np.testing.assert_array_equal(cut, record["threshold"])
    sample = folder / "dev.npz"
    size = compare(sample, pred)
    print(*key, "verified", flush=True)
    return {
        "trial": list(key),
        "forecast_sha256": digest(sample),
        "fields": sorted(pred),
        "bytes": size,
        "hours": int(np.prod(pred["prob"].shape[:2])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    root, dest = args.prefix.resolve(), args.study.resolve()
    if not (dest / "plan.json").exists():
        raise ValueError("Use complete T1 outputs")
    study.register(root, dest)
    queue = [
        ("base", m, seed)
        for r, m, seed in study.tasks()
        if r == "recent" or m == "weekday"
    ]
    queue.extend(study.tasks())
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(infer, [(root, dest, k) for k in queue]))
    proof = {
        "plan": digest(dest / "plan.json"),
        "forecasts": len(rows),
        "bytes": sum(r["bytes"] for r in rows),
        "arrays": sum(len(r["fields"]) for r in rows),
        "exact": True,
        "checked": rows,
    }
    write_json(dest / "tables/replay.json", proof)
    print(len(rows), "different forecasts match byte for byte", flush=True)


if __name__ == "__main__":
    main()
