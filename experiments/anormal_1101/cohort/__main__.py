"""Stage a private copy of the frozen simulator and import N1 only in a fresh interpreter."""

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

PACKAGE = "synthetic_n1"


def protocol():
    if PLAN["parent"] != VERSION or PLAN["version"] != "1201-n1":
        raise ValueError("Invoke this launcher from the parent repository")
    base = read_json(HERE / "docs/generator-lock.json")
    for k in ("code", "inputs"):
        if base["version"] != VERSION or source_digest(base[k]) != base[k]:
            raise ValueError("Original generator and inputs must be unchanged")
    seeds = PLAN["simulation_seeds"]
    series = [seeds[k] for k in ("2031", "2032", "2033", "test", "replication")]
    streams = [*series, PLAN["stress_seed"], PLAN["bootstrap_seed"]]
    if (
        streams
        != np.random.SeedSequence(PLAN["seed_origin"]).generate_state(7).tolist()
        or len(set(streams)) != 7
        or set(streams).intersection(PROTOCOL["simulation_seeds"].values())
        or PLAN["participants"] != [str(i) for i in range(1201, 1213)]
        or PLAN["seeds"] != PROTOCOL["locked_seeds"]
        or PLAN["bootstrap"] != PROTOCOL["bootstrap"]["replicates"]
        or PLAN["goal_gap"] != PROTOCOL["target_absolute"]
    ):
        raise ValueError("Different N1 design or seed assignment")
    return dict(
        PROTOCOL,
        dataset=PLAN["version"],
        participants=PLAN["participants"],
        simulation_seeds=seeds,
        stress=dict(PROTOCOL["stress"], seed=PLAN["stress_seed"]),
        bootstrap=dict(PROTOCOL["bootstrap"], seed=PLAN["bootstrap_seed"]),
    )


def substitute(path, old, new):
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise ValueError("Simulator source differs from the registered version")
    path.write_text(text.replace(old, new), encoding="utf-8")


def stage(directory):
    cfg = protocol()
    out = directory / PACKAGE
    out.mkdir()
    sources = list(HERE.glob("*.py")) + list((HERE / "assets").glob("*"))
    sources.extend(HERE / "recipes" / n for n in ("r39.json",))
    for group in ("cohort", "clock_shape", "cadence"):
        sources.extend((HERE / group).glob("*.py"))
    sources.extend(
        HERE / "cohort" / n
        for n in ("plan.json", "PLAN.md", "dialogues.csv", "people.csv")
    )
    sources.extend(HERE / "cadence" / n for n in ("plan.json", "PLAN.md"))
    for path in sources:
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected plain study inputs")
        rel = path.relative_to(HERE)
        src = HERE / "cohort/people.csv" if str(rel) == "assets/people.csv" else path
        target = out / rel
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, target)
        if digest(src) != digest(target):
            raise OSError("Staging copy changed")
    write_json(out / "protocol.json", cfg, exclusive=True)
    # Only the temporary simulator imports the new schedules and conversation bank.
    substitute(
        out / "sensors.py",
        "from .messages import Messages",
        "from .cohort.dialogues import Conversation as Messages",
    )
    substitute(
        out / "generate.py",
        "from .answers import responses",
        "from .cohort.dialogues import responses",
    )
    substitute(
        out / "generate.py",
        "GENERATOR = (\n",
        'GENERATOR = (\n    "client_policy.py",\n    "cohort/__init__.py",\n    "cohort/plan.json",\n    "cohort/dialogues.py",\n    "cohort/dialogues.csv",\n',
    )
    return out


def main():
    with tempfile.TemporaryDirectory(prefix="synthetic-n1-") as folder:
        stage(Path(folder))
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join((folder, str(HERE.parents[1]))),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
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
            PACKAGE + ".cohort.pipeline",
            *sys.argv[1:],
        ]
        raise SystemExit(subprocess.run(cmd, env=env, check=False).returncode)


if __name__ == "__main__":
    main()
