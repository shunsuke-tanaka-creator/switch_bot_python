"""E1 forecast and replay. Only inputs from the prefix may enter a model."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from .. import trial, weekday
from ..common import digest, load_npz, read_json, utc, write_json
from ..native.replay import compare
from ..weekly_pairs import fit as reference
from ..windows import WindowBank
from . import intervals as iv
from . import model, statistics, study
from . import training as tr
from .diagnostics import Quality


def location(root, dest, key):
    rule, method, seed = key
    if rule == "base":
        return reference.parent(root, method, seed)
    return tr.folder(dest, key)


def infer(args):
    root, dest, key, frozen, replay = args
    rule, method, seed = key
    folder = location(root, dest, key)
    file = folder / "dev.npz"
    note = folder / "forecast.json"
    if not replay and (rule == "base" or note.exists()):
        return None
    trial.seed_all(seed)
    cfg = read_json(tr.RECIPE)
    _, view, _ = trial.materialize_config(cfg, method)
    bank = WindowBank(root, view)
    error = Quality() if rule in iv.RULES[2:] else None
    path = folder / tr.weight(method)
    if method == "weekday":
        weights = load_npz(path)
        if rule != "base":
            bank = statistics.ProfileBank(
                bank, rule, weights.get("interval_priors"), audit=error
            )
        pred, elapsed = weekday.weekday_predict(
            weights, bank, "dev", weekday.options(cfg)
        )
    else:
        net, windows, _ = trial.load_model(path) if rule == "base" else model.load(path)
        if error is not None:
            net.register_forward_hook(error.tap)
        if windows != view:
            raise ValueError("Different E1 model windows")
        pred, elapsed = trial.predict(net, bank, "dev")
    if pred["prob"].shape != (12, 4416, 3) or set(pred) != {
        "prob",
        "ema",
        "ids",
        "confidence",
        "margin",
    }:
        raise ValueError("Incorrect E1 observations or predictions")
    if replay or file.exists():
        compare(file, pred)
    else:
        trial.save_predictions(file, pred)
    row = {
        "key": list(key),
        "lock": frozen,
        "predictions": digest(file),
        "fields": len(pred),
        "bytes": sum(x.nbytes for x in pred.values()),
    }
    quality = error.report() if error is not None else []
    if not replay:
        write_json(
            note,
            {**row, "infer_s": elapsed, "at": utc(), "quality": quality},
            exclusive=True,
        )
    elif rule != "base" and read_json(note)["quality"] != quality:
        raise ArithmeticError("Different individual forecast errors")
    print(
        utc(),
        "-".join(map(str, key)),
        "verified" if replay else "estimated",
        round(elapsed, 3),
        flush=True,
    )
    return row


def inventory(dest):
    frozen = digest(dest / "lock.json")
    files = {}
    for key in tr.active():
        directory = tr.folder(dest, key)
        pred = directory / "dev.npz"
        record = directory / "forecast.json"
        info = read_json(record)
        if (info["key"], info["lock"], info["predictions"], info["fields"]) != (
            list(key),
            frozen,
            digest(pred),
            5,
        ):
            raise ValueError("Different E1 forecast")
        if len(info["quality"]) != (36 if key[0] in iv.RULES[2:] else 0):
            raise ValueError("Missing diagnostic rows")
        for f in (record, pred):
            files[str(f.relative_to(dest))] = digest(f)
    return {"lock": frozen, "files": files}


def verify(root, dest, *, estimates):
    if read_json(dest / "plan.json") != study.plan(root, dest):
        raise ValueError("E1 training set changed")
    if read_json(dest / "lock.json") != study.inventory(root, dest):
        raise ValueError("E1 calibration not sealed")
    if estimates and read_json(dest / "estimates.json") != inventory(dest):
        raise ValueError("E1 prediction inventory changed")
    return digest(dest / "lock.json")


def record(path, obj, check_only=False):
    if not path.exists() and not check_only:
        write_json(path, obj, exclusive=True)
    if read_json(path) != obj:
        raise ValueError("Different E1 record for " + path.name)


def run(root, dest, jobs, replay):
    if jobs < 1:
        raise ValueError("A worker is required")
    torch.set_num_threads(1)
    seal = verify(root, dest, estimates=replay)
    tasks = [(root, dest, k, seal, replay) for k in tr.roster()]
    if jobs == 1:
        rows = list(map(infer, tasks))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            rows = list(pool.map(infer, tasks))
    path = dest / "estimates.json"
    record(path, inventory(dest), check_only=replay)
    print(utc(), "estimates", digest(path), flush=True)
    if replay:
        proof = {
            "models": len(rows),
            "lock": seal,
            "estimates": digest(path),
            "fields": sum(r["fields"] for r in rows),
            "quality_rows": sum(
                len(read_json(tr.folder(dest, k) / "forecast.json")["quality"])
                for k in tr.active()
            ),
            "bytes": sum(r["bytes"] for r in rows),
            "trials": rows,
        }
        if proof["models"] != 50 or proof["fields"] != 250:
            raise ValueError("Expected all new and reused E1 estimates")
        record(dest / "tables/replay.json", proof)
        print(
            utc(),
            proof["models"],
            "models",
            proof["fields"],
            "fields",
            proof["bytes"],
            "bytes",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    run(args.root.resolve(), args.dest.resolve(), args.jobs, args.replay)


if __name__ == "__main__":
    main()
