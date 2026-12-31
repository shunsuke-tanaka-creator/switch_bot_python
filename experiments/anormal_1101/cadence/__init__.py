"""Independent 1101-k1 cohort. See PLAN.md for the distinction from the primary experiment."""

from pathlib import Path

from ..common import read_json

HERE = Path(__file__).resolve().parent
PLAN = read_json(HERE / "plan.json")
