"""Separate synthetic participants and time-varying supervision for the N1 replication."""

import json
from pathlib import Path

PLAN = json.loads(Path(__file__).with_name("plan.json").read_text(encoding="utf-8"))
