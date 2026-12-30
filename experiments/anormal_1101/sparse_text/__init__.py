"""U1. Sparse, original messages and attention over one person's three resolutions."""

import json
from pathlib import Path

PLAN = json.loads(Path(__file__).with_name("plan.json").read_text(encoding="utf-8"))
