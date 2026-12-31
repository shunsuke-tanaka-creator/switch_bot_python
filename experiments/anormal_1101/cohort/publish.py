"""Package N1 with the review instructions, without editing its registered launcher."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from ..common import HERE, digest
from .__main__ import PACKAGE, stage


def review_stage(folder):
    out = stage(folder)
    source = HERE / "cohort/REVIEW.md"
    if source.is_symlink() or not source.is_file():
        raise ValueError("A local review guide is required")
    target = out / "cohort/REVIEW.md"
    shutil.copyfile(source, target)
    if digest(source) != digest(target):
        raise OSError("Review guide copy changed")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="n1-release-") as directory:
        review_stage(Path(directory))
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join((directory, str(HERE.parents[1]))),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            HF_HUB_OFFLINE="1",
        )
        args = [
            sys.executable,
            "-P",
            "-u",
            "-m",
            PACKAGE + ".cohort.pipeline",
            str(args.root.resolve()),
            "publish",
            "--output",
            str(args.output.resolve()),
        ]
        raise SystemExit(subprocess.run(args, env=env, check=False).returncode)


if __name__ == "__main__":
    main()
