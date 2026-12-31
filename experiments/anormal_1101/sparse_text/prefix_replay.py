"""Independently reconstruct the inputs of a registered U1 fit from a fresh data export."""

from __future__ import annotations

import argparse
import filecmp
import importlib
import sys
import tempfile
import zipfile
from pathlib import Path

from ..common import digest, read_json, write_json
from . import PLAN
from .__main__ import PACKAGE, stage


def compare(a, b):
    if digest(a) != digest(b) or not filecmp.cmp(a, b, shallow=False):
        raise ValueError(f"Regenerated input differs: {a.name}")


def check(source, dest, temp=None):
    if source == dest or source in dest.parents:
        raise ValueError("Keep the check record outside the study area")
    if read_json(source / "training.json")["version"] != PLAN["version"]:
        raise ValueError("Expected U1")
    with tempfile.TemporaryDirectory(dir=temp, prefix="weekly-replay-") as name:
        root = Path(name)
        stage(root)
        if any(k == PACKAGE or k.startswith(PACKAGE + ".") for k in sys.modules):
            raise RuntimeError("Run with a fresh interpreter")
        sys.path.insert(0, name)
        try:
            bundles = importlib.import_module(PACKAGE + ".cohort.bundles")
            study = importlib.import_module(PACKAGE + ".cohort.study")
            study.validate(source)
            paths = bundles.dataset(source, prefix_only=True)
            archive = root / "anormal-1301-u1-prefix.zip"
            bundles.release.write_zip(archive, paths)
            target = root / "isolated"
            with zipfile.ZipFile(archive) as z:
                for file in paths:
                    if not (target / file).resolve().is_relative_to(target):
                        raise ValueError("Unexpected member outside replay folder")
                    if "test" in Path(file).parts or "replication" in Path(file).parts:
                        raise ValueError("A final stream is not a training input")
                    z.extract(file, target)
            study.prepare_once(target)
            compare(source / "training.json", target / "training.json")
            records = {}
            size = 0
            for f in study.manifests(target):
                compare(source / f.relative_to(target), f)
                for key, expected in read_json(f)["files"].items():
                    if Path(key).name != key:
                        raise ValueError("Expected plain feature filenames")
                    rec = f.parent / key
                    if digest(rec) != expected:
                        raise ValueError("Unverified array")
                    rel = rec.relative_to(target)
                    compare(source / rel, rec)
                    records[str(rel)] = expected
                    size += rec.stat().st_size
            if len(records) != 16:
                raise ValueError("Incomplete reconstruction")
            result = {
                "version": PLAN["version"],
                "training": digest(target / "training.json"),
                "data_files": len(paths),
                "files": records,
                "bytes": size,
                "archive": digest(archive),
            }
        finally:
            sys.path.remove(name)
            for key in list(sys.modules):
                if key == PACKAGE or key.startswith(PACKAGE + "."):
                    del sys.modules[key]
    if dest.exists() and read_json(dest) != result:
        raise ValueError("A different replay is already recorded")
    if not dest.exists():
        write_json(dest, result, exclusive=True)
    print(len(records), size, digest(dest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("record", type=Path)
    parser.add_argument("--temp", type=Path)
    args = parser.parse_args()
    check(args.source.resolve(), args.record.resolve(), args.temp)
