"""Extract the two fixed ID embeddings at confirmed prefix hours only."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from .. import reproduce, rhythm, runtime, trial
from ..common import (
    CAL_END,
    DEV_END,
    FIT_END,
    HERE,
    PEOPLE,
    PREFIX,
    corpus,
    digest,
    load_npz,
    read_json,
    source_digest,
    utc,
    verify_files,
    write_json,
)
from ..prepare import features_dir, join_questions
from ..windows import WindowBank


def selection(root):
    path = root / "selection.json"
    if digest(path) != digest(HERE / "reports/selection.json"):
        raise ValueError("Requires the original v1 model manifest")
    lock = read_json(path)
    rows = [j for j in lock["jobs"] if "primary" in j["groups"]]
    if len(rows) != 22:
        raise ValueError("Need the complete roster of primary models")
    for row in rows:
        folder = trial.experiment_folder(
            root, row["variant"], row["method"], row["seed"]
        )
        model = "statistics.npz" if row["method"] == "weekday" else "best.pt"
        for name in ("settings.json", "result.json", model, "support.json"):
            file = folder / name
            if digest(file) != lock["frozen_files"][str(file.relative_to(root))]:
                raise ValueError("Model inventory changed")
        yield folder, row["method"] + "-" + str(row["seed"])


def eligible(q, kind):
    receipt = (q["hour"] + 1) * 3600 + q["shift"] + q["received_s"]
    cutoff = np.where(
        q["hour"] < FIT_END, FIT_END, np.where(q["hour"] < CAL_END, CAL_END, DEV_END)
    )
    return (
        (q["kind"] == kind)
        & (q["received_s"] >= 0)
        & (receipt < cutoff * 3600)
        & (q["hour"] >= runtime.WARMUP)
        & (q["hour"] < DEV_END)
        & ~np.isin(q["choice"], ("", "unknown", "moving"))
    )


def extract(root, folder, output):
    engine = runtime.Engine(folder)
    profiles = engine.support()
    bank = WindowBank(root, engine.windows)
    arrays = {}
    for i, pid in enumerate(PEOPLE):
        q = join_questions(
            [(s, load_npz(corpus(root, pid, s) / "answers.npz")) for s in PREFIX]
        )
        # Match the existing support computation, including its batching.
        before = runtime._examples(root, pid)
        clocks = before["hour"].astype(np.int64) + i * 100_000
        trained = engine.predict(bank, codes=clocks, embeddings=True)[0]
        for kind, axis in enumerate(runtime.WIRE, 2):
            chosen = eligible(q, kind)
            hour = q["hour"][chosen].astype(np.int64)
            if np.any(np.diff(hour) <= 0):
                raise ValueError("Expected one decision per person, axis and clock")
            dev = hour[hour >= CAL_END] + i * 100_000
            unseen = engine.predict(bank, codes=dev, embeddings=True)[0][axis]
            prior = eligible(before, kind)
            np.testing.assert_array_equal(before["hour"][prior], hour[hour < CAL_END])
            x = np.concatenate([trained[axis][prior], unseen])
            if x.shape != (len(hour), 32) or not np.isfinite(x).all():
                raise ValueError("Invalid axis projection")
            valid = profiles[pid]["validation_axes"][axis]
            values = {
                "x": x,
                "hour": hour,
                "ready": bank.fresh[i, hour].astype(bool),
                "receipt": (hour + 1) * 3600
                + q["shift"][chosen]
                + q["received_s"][chosen],
                "label": q["choice"][chosen],
                "cal": np.array([valid[k] for k in ("n", "correct", "unknown")]),
            }
            arrays.update({f"{pid}_{axis}_{k}": v for k, v in values.items()})
    trial.save_predictions(output, arrays)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    root, dest = args.study.resolve(), args.output.resolve()
    if root.is_relative_to(dest) or dest.is_relative_to(root):
        raise ValueError("Use a separate output directory")
    reproduce.check_protocol()
    reproduce.check_corpus(root, "prefix")
    base = features_dir(root)
    verify_files(base, read_json(base / "manifest.json")["files"])
    rhythm.verify(root)
    spec = {
        "plan": source_digest(
            ("confirmation/PLAN.md", "confirmation/inputs.py", "runtime.py")
        ),
        "models": digest(root / "selection.json"),
        "data": digest(base / "manifest.json"),
    }
    marker = dest / "source.json"
    if marker.exists():
        if read_json(marker) != spec:
            raise ValueError("Inputs or protocol changed")
    else:
        if dest.exists() and any(dest.iterdir()):
            raise ValueError("Use a fresh confirmation directory")
        write_json(marker, spec, exclusive=True)
    files = {}
    for folder, name in selection(root):
        data = dest / (name + ".npz")
        proof = dest / (name + ".json")
        if proof.is_file():
            record = read_json(proof)
            if record["files"].keys() != {data.name}:
                raise ValueError("Wrong cache file")
            verify_files(dest, record["files"])
        else:
            extract(root, folder, data)
            write_json(proof, {"files": {data.name: digest(data)}}, exclusive=True)
        files[data.name] = digest(data)
        print(utc(), name, "verified", flush=True)
    if (dest / "manifest.json").exists():
        if files != read_json(dest / "manifest.json"):
            raise ValueError("Changed anchor inventory")
    else:
        write_json(dest / "manifest.json", files, exclusive=True)


if __name__ == "__main__":
    main()
