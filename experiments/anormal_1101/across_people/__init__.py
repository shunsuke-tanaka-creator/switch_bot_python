"""Fixed comparisons across independent fictional people. No training or selection."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "plan.json").read_text(encoding="utf-8"))


def identifiers(version):
    first = int(version.split("-")[0])
    if version not in PLAN["cohorts"]:
        raise ValueError("Unrecognized cohort")
    return [str(i) for i in range(first, first + 12)]


def arms(design):
    for method in PLAN["methods"]:
        for seed in [0] if method == "weekday" else PLAN["seeds"][design]:
            yield method, seed
