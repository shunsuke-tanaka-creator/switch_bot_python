"""Stage the N1 experimental engine with a U1 definition in a private temporary directory.

Unchanged execution, observation and evaluation modules are reused byte-for-byte.
The substitutions below act on new copies only and require an exact known input.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from ..cohort import __main__ as parent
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

PACKAGE = "synthetic_u1"
SOURCE = Path(__file__).resolve().parent
DEFINITION = (
    "__init__.py",
    "__main__.py",
    "model.py",
    "dialogues.py",
    "intensity.py",
    "people.csv",
    "dialogues.csv",
    "PLAN.md",
    "plan.json",
    "families.json",
    "parent.json",
    "REVIEW.md",
)


def protocol():
    base = parent.protocol()
    seeds = PLAN["simulation_seeds"]
    values = [seeds[k] for k in ("2031", "2032", "2033", "test", "replication")]
    values.extend([PLAN["stress_seed"], PLAN["bootstrap_seed"]])
    previous = set(PROTOCOL["simulation_seeds"].values()) | set(
        base["simulation_seeds"].values()
    )
    if (
        PLAN["version"] != "1301-u1"
        or PLAN["parent"] != VERSION
        or values
        != np.random.SeedSequence(PLAN["seed_origin"]).generate_state(7).tolist()
        or len(set(values)) != len(values)
        or set(values) & previous
        or PLAN["participants"] != [str(i) for i in range(1301, 1313)]
        or PLAN["seeds"] != PROTOCOL["locked_seeds"]
        or PLAN["neural"] != ["original", "within", "cross"]
        or PLAN["bootstrap"] != PROTOCOL["bootstrap"]["replicates"]
        or PLAN["goal_gap"] != PROTOCOL["target_absolute"]
    ):
        raise ValueError("U1 must use the registered definition")
    return dict(
        PROTOCOL,
        dataset=PLAN["version"],
        participants=PLAN["participants"],
        simulation_seeds=seeds,
        stress=dict(PROTOCOL["stress"], seed=PLAN["stress_seed"]),
        bootstrap=dict(PROTOCOL["bootstrap"], seed=PLAN["bootstrap_seed"]),
    )


def staging_changes(out):
    """Adapt only the known N1 sources, verified before staging. No runtime monkey-patching."""
    change = parent.substitute
    case = out / "cohort"
    # Preserve the original timing and realized trajectories. The modulation runs
    # after the schedule is finalized, before any of the sensors have been built.
    change(
        out / "scenario.py",
        "@dataclass(frozen=True)\nclass Episode:",
        "from .cohort.intensity import families, modulate\n\n"
        "FAMILIES = families(FAMILIES)\n\n@dataclass(frozen=True)\nclass Episode:",
    )
    change(
        out / "scenario.py",
        "    actual = drives + interventions.sum(axis=1)",
        "    modulate(interventions, episodes, split)\n    actual = drives + interventions.sum(axis=1)",
    )
    change(
        out / "generate.py",
        '    "cohort/dialogues.csv",\n',
        '    "cohort/dialogues.csv",\n    "cohort/intensity.py",\n    "cohort/families.json",\n',
    )

    # A person with four short notes per month need not have any long text.
    # Retain the 28-character cutoff and report an undefined ratio as missing.
    audit = out / "audit.py"
    change(
        audit,
        "unique_over_27=len(extra) / sum(v for _, v in extra),",
        "unique_over_27=len(extra) / sum(v for _, v in extra) if extra else None,",
    )
    change(
        audit,
        "long_message_distinct=_unique_ratio(long_strings),",
        "long_message_distinct=_unique_ratio(long_strings) if long_strings else None,",
    )

    data = case / "data.py"
    change(data, 'VERSION != "1201-n1"', 'VERSION != "1301-u1"')
    change(
        data,
        "from .dialogues import CONTEXTS, correspondence, first_month",
        "from .dialogues import CONTEXTS, turn_audit",
    )
    change(data, "from ..scenario import HOBBY, WORK\n", "")
    text = data.read_text(encoding="utf-8")
    a, b = text.index("def turn_audit("), text.index("def verify_schedules(")
    change(data, text[a:b], "")

    # Keep the same per-seed batches, primary and auxiliary objectives, calibration,
    # parameter reports, saving and resume paths. Only the readout varies.
    trainer = case / "training.py"
    change(
        trainer,
        '    extra, aux = model.target_set(labels["y"], objective, fit.pos_power)',
        "    extra, aux = {}, None",
    )
    change(
        trainer,
        "model.build(arch, bank.day_counts, view)",
        "model.build(arch, bank.day_counts, view, objective)",
    )
    change(
        trainer,
        '    head = (\n        None if objective == "original" else model.LocalHeads(objective, arch.readout)\n    )',
        "    head = None",
    )
    change(
        trainer,
        "    for k, w in net.state_dict().items():\n",
        '    for k, w in net.state_dict().items():\n        if k.startswith("attention."):\n            continue\n',
    )
    change(
        trainer,
        '            loss = base + PLAN["local_weight"] * extra',
        '            raise RuntimeError("U1 must not add local training targets")',
    )

    change(
        trainer,
        "    initial = signature(net, view)",
        "    initial = signature(net, view)\n"
        '    reader_start = signature(net.attention, "pooled") if hasattr(net, "attention") else None',
    )
    change(
        trainer,
        '        "local_parameters": 0\n        if head is None',
        '        "attention_initial": reader_start,\n        "local_parameters": 0\n        if head is None',
    )
    # Two pairing checks per architecture and seed: base parameters and all
    # stochastic draws across six fits, extra weights across the four readers.
    study = case / "study.py"
    change(
        study,
        "\n\ndef inventory(root, stamp, *, weights):",
        '\n    start = record["attention_initial"]\n'
        '    if key[2] == "original":\n'
        "        if start is not None:\n"
        '            raise ValueError("Unexpected extra weights")\n'
        '    elif not start or history.setdefault(common + "-reader", start) != start:\n'
        '        raise ValueError("Different initial attention weights")\n'
        "\n\ndef inventory(root, stamp, *, weights):",
    )
    change(study, "len(checks) != 21", "len(checks) != 42")

    # Change only the names of the three matched secondary contrasts.
    contrast = case / "contrasts.py"
    for a, b in (("local", "original"), ("change", "local"), ("change", "original")):
        rename = {"local": "within", "change": "cross", "original": "original"}
        change(contrast, f'("{a}", "{b}"),', f'("{rename[a]}", "{rename[b]}"),')
    review = case / "recheck.py"
    review.write_text(
        review.read_text(encoding="utf-8")
        .replace("1201-n1", "1301-u1")
        .replace("N1 assessment", "U1 assessment"),
        encoding="utf-8",
    )
    change(
        case / "bundles.py",
        '("plan.json", "people.csv", "dialogues.csv", "PLAN.md")',
        '("plan.json", "people.csv", "dialogues.csv", "families.json", "parent.json", "PLAN.md")',
    )

    for file in case.glob("*.py"):
        if file.name in DEFINITION or file.name == "figures.py":
            continue
        text = file.read_text(encoding="utf-8")
        if "N1" in text:
            file.write_text(
                text.replace("an N1", "a U1")
                .replace("N1", "U1")
                .replace("n1-inputs-", "u1-inputs-"),
                encoding="utf-8",
            )


def stage(directory):
    frozen = read_json(SOURCE / "parent.json")
    if source_digest(frozen) != frozen:
        raise ValueError("Restore the registered staging inputs")
    cfg = protocol()
    out = directory / PACKAGE
    parent.stage(directory).rename(out)
    write_json(out / "protocol.json", cfg)
    for item in DEFINITION:
        file = SOURCE / item
        if file.is_symlink() or not file.is_file():
            raise ValueError("Expected plain U1 inputs")
        target = out / "cohort" / item
        shutil.copyfile(file, target)
        if digest(target) != digest(file):
            raise OSError("Staging copy changed")
    shutil.copyfile(SOURCE / "people.csv", out / "assets" / "people.csv")
    staging_changes(out)
    return out


def main():
    with tempfile.TemporaryDirectory(prefix="synthetic-u1-") as folder:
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
