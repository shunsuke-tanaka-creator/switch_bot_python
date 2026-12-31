"""Generate U1 figures with the same scales, contrasts and colors as N1."""

import argparse
from pathlib import Path

from ..cohort.figures import Labels, make
from . import PLAN

U1 = Labels(
    "u1",
    PLAN,
    "読出し",
    ("末尾", "同一系列", "他系列"),
    ("同一−末尾", "他−同一", "他−末尾"),
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    make(args.tables, args.output, U1)
