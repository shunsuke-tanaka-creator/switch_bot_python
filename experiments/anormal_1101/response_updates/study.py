"""R1. Add causal response memory to frozen models without fitting on the development interval."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from .. import reproduce, rhythm, trial
from ..common import (
    HERE,
    PEOPLE,
    PROTOCOL,
    VERSION,
    corpus,
    digest,
    load_npz,
    read_json,
    source_digest,
    utc,
    verify_files,
    write_json,
)
from ..network import MODES
from ..prepare import features_dir
from ..runtime import Engine
from ..windows import WindowBank
from . import readout, receipts

FILES = (
    *trial.TRAINER_FILES,
    "score_history.py",
    "runtime.py",
    "common.py",
    "prepare.py",
    "answers.py",
    "weekday.py",
    "response_updates/__init__.py",
    "response_updates/PLAN.md",
    "response_updates/receipts.py",
    "response_updates/readout.py",
    "response_updates/study.py",
)
SELECTION = HERE / "reports/selection.json"
FORMAT = "1101-v1-development-R1"
PANELS = {"selected": PROTOCOL["locked_seeds"], "common": PROTOCOL["development_seeds"]}


def name(key):
    return "-".join(map(str, key))


def roster():
    source = read_json(SELECTION)
    choose = source["winners"]
    registry = {
        (row["variant"], row["method"], row["seed"]): row for row in source["jobs"]
    }
    result = {}
    for panel, seeds in PANELS.items():
        for m in MODES:
            for seed in [0] if m == "weekday" else seeds:
                k = choose[m] if panel == "selected" else "r39", m, seed
                result.setdefault(k, []).append(panel)
                if ("primary" in registry[k]["groups"]) != ("selected" in result[k]):
                    raise ValueError("Unrecognized R1 base model")
    if len(result) != 29:
        raise ValueError("29 distinct frozen models required")
    return result


def identify(root):
    if VERSION != "1101-v1":
        raise ValueError("Use 1101-v1 development data")
    selection = read_json(SELECTION)
    locked = selection["frozen_files"]
    prefix = f"corpus/{VERSION}/prefix.json"
    if digest(root / prefix) != locked[prefix]:
        raise ValueError("Incorrect R1 corpus")
    reproduce.check_corpus(root, "prefix")
    parents = {}
    for key, panels in roster().items():
        folder = trial.experiment_folder(root, *key)
        files = (
            "settings.json",
            "result.json",
            "statistics.npz" if key[1] == "weekday" else "best.pt",
        )
        hashes = {f: locked[str((folder / f).relative_to(root))] for f in files}
        verify_files(folder, hashes)
        parents[name(key)] = {"panels": panels, "files": hashes}
    return {
        "format": FORMAT,
        "selection": digest(SELECTION),
        "parents": parents,
        "prefix": locked[prefix],
        "code": source_digest(FILES),
    }


def load_truth(root, part):
    begin, end = receipts.SPLITS[part]
    result = []
    for pid in PEOPLE:
        with np.load(corpus(root, pid, "2033") / "truth.npz", allow_pickle=False) as f:
            result.append(f["y"][begin:end])
    y = np.stack(result)
    if y.shape != (len(PEOPLE), end - begin, 3) or y.dtype != bool:
        raise ValueError("Wrong 2033 labels")
    return y


def fingerprint(pred):
    if set(pred) != {"ids", "ema", "prob", "confidence", "margin"}:
        raise ValueError("Wrong forecast fields")
    result = {}
    for k, v in pred.items():
        if not np.isfinite(v).all():
            raise ArithmeticError("Non-finite forecast")
        result[k] = {
            "sha256": hashlib.sha256(v.tobytes()).hexdigest(),
            "shape": list(v.shape),
            "type": v.dtype.str,
        }
    return result


def source(root, key, part, fresh):
    if part not in ("cal", "dev"):
        raise ValueError("Use 2033 only")
    folder = trial.experiment_folder(root, *key)
    result = read_json(folder / "result.json")
    if fresh:
        net = Engine(folder)
        bank = WindowBank(root, net.windows)
        pred, _ = net.predict(bank, part)
    else:
        pred = load_npz(folder / (part + ".npz"))
    return pred, result


def agree(key, model):
    if "selected" in roster()[key]:
        record = read_json(HERE / "reports/score-history.json")["rules"][name(key[1:])]
        if (
            record["center"] != model["center"]
            or record["scale"] != model["scale"]
            or record["weights"]["personal"] != model["weights"]["personal"]["models"]
            or record["cuts"]["personal"] != model["cuts"]["personal"]
            or record["cuts"]["raw"] != model["cuts"]["raw"]
        ):
            raise ArithmeticError("Mismatch with the original personal rule")


def checked_record(path, value):
    if path.is_file():
        if read_json(path) != value:
            raise ArithmeticError("Recalculated R1 output differs at " + str(path))
    else:
        write_json(path, value, exclusive=True)


def calibrate(root, dest, plan, fresh):
    memories, counts = {}, {}
    for tag in ("first", "second"):
        memories[tag], counts[tag] = receipts.read(root, tag)
    truth = np.concatenate(
        [load_truth(root, part) for part in ("first", "second")], axis=1
    )
    records = {
        "plan": digest(dest / "plan.json"),
        "memory": counts,
        "files": {},
    }
    for key in roster():
        target = dest / "policies" / (name(key) + ".json")
        if not target.exists() or fresh:
            pred, base = source(root, key, "cal", fresh)
            then = perf_counter()
            model = readout.calibrate(pred, memories, truth, base["threshold"])
            elapsed = perf_counter() - then
            agree(key, model)
            checked_record(
                target,
                {
                    "plan": records["plan"],
                    "key": list(key),
                    "source": fingerprint(pred),
                    "policy": model,
                },
            )
            print(utc(), name(key), "calibrated", round(elapsed, 3), flush=True)
        saved = read_json(target)
        if saved["plan"] != records["plan"] or saved["key"] != list(key):
            raise ValueError("Incompatible R1 model")
        agree(key, saved["policy"])
        records["files"][str(target.relative_to(dest))] = digest(target)
    if read_json(dest / "plan.json") != plan:
        raise ValueError("Plan changed while fitting")
    checked_record(dest / "lock.json", records)
    print(
        utc(),
        len(records["files"]),
        "calibrations",
        digest(dest / "lock.json"),
        flush=True,
    )


def validate_lock(dest):
    proof = read_json(dest / "lock.json")
    if proof["plan"] != digest(dest / "plan.json") or set(proof["files"]) != {
        f"policies/{name(k)}.json" for k in roster()
    }:
        raise ValueError("Missing R1 calibration or inconsistent plan")
    verify_files(dest, proof["files"])
    return digest(dest / "lock.json")


def evaluate(root, dest, fresh):
    locked = validate_lock(dest)
    memory, stats = receipts.read(root, "dev")
    inventory = {"lock": locked, "memory": stats, "files": {}}
    for key in roster():
        predictor = read_json(dest / "policies" / (name(key) + ".json"))["policy"]
        out = dest / "predictions"
        flags = out / (name(key) + ".npz")
        info = out / (name(key) + ".json")
        if not info.exists() or fresh:
            pred, record = source(root, key, "dev", fresh)
            then = perf_counter()
            decisions = {
                k: np.packbits(v, axis=1, bitorder="little")
                for k, v in readout.decisions(pred, memory, predictor)
            }
            elapsed = perf_counter() - then
            if flags.exists():
                check = load_npz(flags)
                if set(check) != set(decisions):
                    raise ValueError("Wrong archived R1 decisions")
                for rule, packed in decisions.items():
                    np.testing.assert_array_equal(check[rule], packed)
            else:
                out.mkdir(parents=True, exist_ok=True)
                trial.save_predictions(flags, decisions)
            checked_record(
                info,
                {
                    "key": list(key),
                    "lock": locked,
                    "source": fingerprint(pred),
                    "model": record["sha256"],
                    "flags": digest(flags),
                },
            )
            print(utc(), name(key), "estimated", round(elapsed, 3), flush=True)
        meta = read_json(info)
        if (meta["key"], meta["lock"], meta["flags"]) != (
            list(key),
            locked,
            digest(flags),
        ):
            raise ValueError("Inconsistent prediction")
        for f in (info, flags):
            inventory["files"][str(f.relative_to(dest))] = digest(f)
    checked_record(dest / "estimates.json", inventory)
    print(
        utc(), len(roster()), "forecasts", digest(dest / "estimates.json"), flush=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("phase", choices=("calibrate", "evaluate", "replay"))
    args = parser.parse_args()
    root, dest = args.prefix.resolve(), args.study.resolve()
    if root.is_relative_to(dest) or dest.is_relative_to(root):
        parser.error("Use separate prefix and R1 roots")
    plan = identify(root)
    path = dest / "plan.json"
    fresh = args.phase == "replay"
    if not path.exists() and (
        args.phase != "calibrate" or (dest.exists() and any(dest.iterdir()))
    ):
        parser.error("Use an empty directory for the first R1 calibration")
    if fresh:
        # Replay cannot create a missing reference output.
        validate_lock(dest)
        proof = read_json(dest / "estimates.json")
        verify_files(dest, proof["files"])
        folder = features_dir(root)
        verify_files(folder, read_json(folder / "manifest.json")["files"])
        rhythm.verify(root)
    checked_record(path, plan)
    if args.phase != "evaluate":
        calibrate(root, dest, plan, fresh)
    if args.phase != "calibrate":
        evaluate(root, dest, fresh)


if __name__ == "__main__":
    main()
