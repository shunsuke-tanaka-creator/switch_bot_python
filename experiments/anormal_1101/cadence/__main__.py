"""Run the follow-up in a temporary import namespace with a distinct data version.

This leaves every file and module of the primary experiment unchanged. The
generator, feature builders, neural and statistical training code are the
original sources, byte for byte. The child receives a *different copy* of
protocol.json with only the dataset name and the five random streams replaced.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from ..common import (
    HERE,
    PROTOCOL,
    VERSION,
    digest,
    read_json,
    source_digest,
    write_json,
)
from . import PLAN

PACKAGE = "synthetic_k1"


def protocol():
    if VERSION != PLAN["parent"] or PLAN["version"] == VERSION:
        raise ValueError("The extension needs its own version and the original parent")
    verified = read_json(HERE / "docs/generator-lock.json")
    for k in ("code", "inputs"):
        if verified["version"] != VERSION or source_digest(verified[k]) != verified[k]:
            raise ValueError("Use the exact frozen parent generator and inputs")
    stream = np.random.SeedSequence(PLAN["seed_origin"]).generate_state(7).tolist()
    seeds = PLAN["simulation_seeds"]
    order = ("2031", "2032", "2033", "test", "replication")
    if (
        set(seeds) != set(order)
        or stream
        != [seeds[k] for k in order] + [PLAN["exposure_seed"], PLAN["bootstrap_seed"]]
        or len(set(stream)) != len(stream)
        or set(stream).intersection(PROTOCOL["simulation_seeds"].values())
        or PLAN["seeds"] != PROTOCOL["locked_seeds"]
    ):
        raise ValueError("Follow-up seed schedule mismatch")
    return dict(PROTOCOL, dataset=PLAN["version"], simulation_seeds=seeds)


def stage(directory):
    config = protocol()
    target = directory / PACKAGE
    target.mkdir()
    sources = list(HERE.glob("*.py")) + list((HERE / "cadence").glob("*.py"))
    sources.extend(HERE / "cadence" / name for name in ("plan.json", "PLAN.md"))
    sources.extend((HERE / "assets").glob("*"))
    sources.append(HERE / "recipes" / (PLAN["recipe"] + ".json"))
    for src in sources:
        if not src.is_file() or src.is_symlink():
            raise ValueError("Unexpected study source")
        dest = target / src.relative_to(HERE)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        if digest(src) != digest(dest):
            raise ValueError("Damaged source copy")
    write_json(target / "protocol.json", config, exclusive=True)
    return target


def main():
    with tempfile.TemporaryDirectory(prefix="synthetic-k1-") as temp:
        stage(Path(temp))
        # The working directory stays the repository root, so research.* is
        # the same dependency as in the first experiment. No user-data imports.
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join((temp, str(HERE.parents[1]))),
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            MKL_DYNAMIC="FALSE",
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
        )
        cmd = [
            sys.executable,
            "-P",
            "-u",
            "-m",
            PACKAGE + ".cadence.pipeline",
            *sys.argv[1:],
        ]
        raise SystemExit(subprocess.run(cmd, env=env, check=False).returncode)


if __name__ == "__main__":
    main()
