"""G1 dev prediction after simultaneous locking. Re-run all outputs from plain checkpoints."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import trial, weekday
from ..common import digest, load_npz, read_json, utc, write_json
from ..native.replay import compare
from ..windows import WindowBank, Windows
from . import study
from . import training as tr


def infer(job):
    root, dest, key, lock, replay = job
    name, seed = key
    trial.seed_all(seed)
    folder = tr.folder(dest, key)
    file = folder / "dev.npz"
    note = folder / "forecast.json"
    if not replay and (name in tr.BASE or note.exists()):
        return None
    if name == "weekday":
        ref = read_json(folder / "settings.json")["spec"]
        bank = WindowBank(root, Windows(**ref["windows"]))
        pred, elapsed = weekday.weekday_predict(
            load_npz(folder / tr.weight(name)), bank, "dev", ref["settings"]
        )
    else:
        net, view, _ = trial.load_model(folder / tr.weight(name))
        bank = WindowBank(root, view)
        pred, elapsed = trial.predict(net, bank, "dev")
    n = int(np.prod(pred["prob"].shape[:2]))
    if n != 52992 or set(pred) != {"prob", "ids", "confidence", "margin", "ema"}:
        raise ValueError("Unrecognized G1 forecast")
    if file.exists():
        compare(file, pred)
    elif replay:
        raise ValueError("Missing G1 reference")
    else:
        trial.save_predictions(file, pred)
    if not replay:
        write_json(
            note,
            {
                "key": list(key),
                "lock": lock,
                "predictions": digest(file),
                "infer_s": elapsed,
                "at": utc(),
            },
            exclusive=True,
        )
    print(
        utc(),
        folder.name,
        "verified" if replay else "estimated",
        round(elapsed, 3),
        flush=True,
    )
    return {
        "key": list(key),
        "sha256": digest(file),
        "fields": len(pred),
        "bytes": sum(v.nbytes for v in pred.values()),
        "hours": n,
    }


def inventory(dest):
    lock = digest(dest / "lock.json")
    entries = {}
    for key in tr.new_trials():
        folder = tr.folder(dest, key)
        note = folder / "forecast.json"
        file = folder / "dev.npz"
        doc = read_json(note)
        if (doc["key"], doc["lock"], doc["predictions"]) != (
            list(key),
            lock,
            digest(file),
        ):
            raise ValueError("Unmatched G1 forecast")
        for f in (note, file):
            entries[str(f.relative_to(dest))] = digest(f)
    return {"lock": lock, "files": entries}


def verify(root, dest, *, estimates):
    if (
        root.is_relative_to(dest)
        or dest.is_relative_to(root)
        or read_json(dest / "plan.json") != study.identify(root, dest)
    ):
        raise ValueError("Different G1 experiment")
    lock = study.seal(dest, verify=True)
    if estimates and read_json(dest / "estimates.json") != inventory(dest):
        raise ValueError("Different G1 estimates")
    return lock


def run(root, dest, jobs, replay):
    lock = verify(root, dest, estimates=replay)
    args = [(root, dest, key, lock, replay) for key in tr.roster()]
    if jobs == 1:
        results = list(map(infer, args))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(infer, args))
    obj = inventory(dest)
    path = dest / "estimates.json"
    if not replay and not path.exists():
        write_json(path, obj, exclusive=True)
    if read_json(path) != obj:
        raise ValueError("Unexpected G1 score inventory")
    print(utc(), "estimates", digest(path), flush=True)
    if replay:
        check = {
            "lock": lock,
            "estimates": digest(path),
            "models": len(results),
            "fields": sum(r["fields"] for r in results),
            "bytes": sum(r["bytes"] for r in results),
            "trials": results,
        }
        if (check["models"], check["fields"]) != (52, 260):
            raise ValueError("Incomplete G1 replay")
        target = dest / "tables/replay.json"
        if not target.exists():
            write_json(target, check, exclusive=True)
        if read_json(target) != check:
            raise ValueError("Different G1 replay")
        print(
            utc(),
            check["models"],
            "models",
            check["fields"],
            "fields",
            check["bytes"],
            "bytes",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Need a positive number of jobs")
    run(args.root.resolve(), args.dest.resolve(), args.jobs, args.replay)


if __name__ == "__main__":
    main()
