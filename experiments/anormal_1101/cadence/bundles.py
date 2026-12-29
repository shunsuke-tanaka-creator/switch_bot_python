"""Prepare 1101-k1 data, one sealed archive per training schedule, and the compact review kit.

Run from the repository root, python -m experiments.anormal_1101.cadence.bundles ROOT OUTPUT
or python -m experiments.anormal_1101.cadence.bundles REPLAY --compare REVIEW.
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
import tempfile
from itertools import product
from pathlib import Path

from ..common import digest, read_json, verify_files
from ..release import attach, write_zip
from . import HERE, PLAN, recheck
from .__main__ import PACKAGE, stage


def verify_workspace(root):
    """Use the exact locked runner in a namespaced, read-only model check."""
    with tempfile.TemporaryDirectory(prefix="k1-audit-") as scratch:
        stage(Path(scratch))
        if PACKAGE in sys.modules:
            raise RuntimeError("Run verification in a clean Python process")
        sys.path.insert(0, scratch)
        try:
            analysis = importlib.import_module(PACKAGE + ".cadence.analysis")
            pipeline = importlib.import_module(PACKAGE + ".cadence.pipeline")
            calibration = importlib.import_module(PACKAGE + ".cadence.calibration")
            if not (root / "selection.json").is_file():
                raise ValueError("Complete and seal the follow-up first")
            pipeline.register(root)
            seal = calibration.verify_seal(root)
            analysis.evaluation.verify_index(root, seal)
            analysis.verify(root, seal)
        finally:
            sys.path.remove(scratch)
            # Do not keep an unimportable staged module in an interactive session.
            for name in list(sys.modules):
                if name == PACKAGE or name.startswith(PACKAGE + "."):
                    del sys.modules[name]
    return seal


def source_paths(root, *, review=False):
    """Only registered shards and checks. Never scan the output directory."""
    version = PLAN["version"]
    registry = root / "registered.json"
    yield registry
    yield root / "selection.json"
    generator = read_json(registry)["generator"]
    for label, parts in (
        ("prefix", ("2031", "2032", "2033")),
        ("final", recheck.PATHS),
    ):
        if review and label == "prefix":
            continue
        checks = root / "checks" / label
        complete = checks / "complete.json"
        rows = read_json(complete)
        verify_files(root, rows)
        if read_json(checks / "summary.json")["status"] != "passed":
            raise ValueError("Quality checks did not pass")
        index = root / "corpus" / version / (label + ".json")
        if rows[index.relative_to(root).as_posix()] != digest(index):
            raise ValueError("Wrong year inventory")
        yield index
        yield complete
        shards = read_json(index)
        expected = {
            f"corpus/{version}/{part}/{pid}/manifest.json"
            for part, pid in product(parts, recheck.PEOPLE)
        }
        if set(shards) != expected:
            raise ValueError("Unexpected year or participant")
        verify_files(root, shards)
        for name in sorted(shards):
            path = root / name
            record = read_json(path)
            part, pid = path.parts[-3:-1]
            if (
                record["source"] != generator
                or record["version"] != version
                or record["branch"] != part
                or record["participant"] != pid
                or record["seed"] != PLAN["simulation_seeds"][part]
                or set(record["files"])
                != {"answers.npz", "episodes.json", "truth.npz", "stream.npz"}
            ):
                raise ValueError(f"Unexpected source: {name}")
            verify_files(path.parent, record["files"])
            yield path
            for item in ("truth.npz", "episodes.json") if review else record["files"]:
                yield path.parent / item
        if not review:
            vectors = root / "vectors" / version
            meta, data = vectors / (label + ".json"), vectors / (label + ".npz")
            header = read_json(meta)
            if header["data"] != digest(index) or header["sha256"] != digest(data):
                raise ValueError("Mismatched text encoder output")
            for file in (meta, data):
                if rows[file.relative_to(root).as_posix()] != digest(file):
                    raise ValueError("Missing text cache entry")
                yield file
            for name in sorted(rows):
                path = root / name
                if path.parent == checks and path.suffix in {".csv", ".json"}:
                    yield path


def weight_paths(root, arm, frozen):
    if arm not in PLAN["training"]:
        raise ValueError("Unknown arm")
    folder = root / "models" / arm
    prefix = folder.relative_to(root).as_posix() + "/"
    for key in sorted(frozen):
        if not key.startswith(prefix):
            continue
        path = root / key
        if (
            ".." in path.parts
            or path.name == "resume.pt"
            or path.suffix not in {".json", ".csv", ".pt", ".npz"}
            or digest(path) != frozen[key]
        ):
            raise ValueError("Only the sealed training artifacts can be included")
        yield path
    # Keep complete and interrupted attempts. Do not include temporary workspaces.
    names = {"grid.json"}
    for method in recheck.METHODS:
        for seed in recheck.seed_list(method):
            for suffix in (".json", "-request.json", ".log"):
                names.add(f"r39-{method}-s{seed}{suffix}")
    for path in sorted((folder / "attempts").glob("*/*")):
        if re.fullmatch(r"\d{8}T\d{12}Z", path.parent.name) and path.name in names:
            yield path


def review_paths(root):
    yield from source_paths(root, review=True)
    path = root / "predictions"
    yield path / "index.json"
    for arm, part, regime in product(recheck.ARMS, recheck.PATHS, recheck.REGIMES):
        folder = path / arm / part / regime
        marker = folder / "manifest.json"
        yield marker
        for key in read_json(marker)["files"]:
            if not key.endswith(".aux.npz"):
                yield folder / key
    final = root / "evaluation"
    marker = final / "manifest.json"
    yield marker
    for name in read_json(marker)["files"]:
        if Path(name).name != name or Path(name).suffix not in {".csv", ".json"}:
            raise ValueError("Expected evaluation tables")
        yield final / name


def publish(root, out):
    root, out = Path(root).resolve(), Path(out).resolve()
    if out.is_relative_to(root):
        raise ValueError("Use a separate delivery directory")
    seal = verify_workspace(root)
    result = recheck.check(root)
    if result["selection"] != seal:
        raise ValueError("Evaluation and training differ")
    inventory = read_json(root / "selection.json")["frozen_files"]
    bundles = {"data": {}, "review": {}}
    attach(bundles["data"], root, source_paths(root))
    attach(
        bundles["data"],
        HERE,
        [HERE / n for n in ("plan.json", "REVIEW.md")],
        "reference",
    )
    attach(bundles["review"], root, review_paths(root), "review")
    attach(
        bundles["review"],
        HERE,
        [HERE / n for n in ("recheck.py", "panel.py", "panel.html.in", "REVIEW.md")],
        "review",
    )
    included = {"registered.json"}
    for arm in PLAN["training"]:
        members = {}
        attach(members, root, weight_paths(root, arm, inventory))
        included.update(set(members).intersection(inventory))
        bundles["models-" + arm] = members
    if included != set(inventory):
        raise ValueError("Incomplete coverage of sealed files")
    info = {}
    for name, members in bundles.items():
        path = out / f"anormal-1101-k1-{name}.zip"
        write_zip(path, members)
        info[path.name] = {
            "bytes": path.stat().st_size,
            "files": len(members),
            "sha256": digest(path),
        }
    return {"selection": seal, "rechecked": result, "bundles": info}


def compare(root, review):
    """Compare all model output hashes, including those absent from the small kit."""
    seal = verify_workspace(root)
    reference = recheck.check(review)
    if reference["selection"] != seal:
        raise ValueError("Not a replay of the same sealed models")
    count = 0
    for case in product(recheck.ARMS, recheck.PATHS, recheck.REGIMES):
        path = Path("predictions", *case)
        a = read_json(root / path / "manifest.json")
        b = read_json(review / path / "manifest.json")
        for key in ("inputs", "origin", "from"):
            if a[key] != b[key]:
                raise ValueError(f"Different inputs: {case}")
        if set(a["files"]) != set(b["files"]):
            raise ValueError(f"Different forecasts: {case}")
        for name, sha in a["files"].items():
            if not name.endswith(".json"):
                if sha != b["files"][name]:
                    raise ValueError(f"Changed predictions: {case} {name}")
                continue
            row = read_json(root / path / name)
            before = read_json(review / path / name)
            for rec in (row, before):
                rec.pop("seconds")
            if row != before:
                raise ValueError(f"Changed probabilities or thresholds: {case} {name}")
            count += 1
    if count != 440:
        raise ValueError("Expected 440 distinct predictions")
    ref_dir = review / "evaluation"
    old = read_json(ref_dir / "manifest.json")["files"]
    new = read_json(root / "evaluation" / "manifest.json")["files"]
    if set(old) != set(new) or any(
        new[k] != old[k] for k in old if k != "inference.csv"
    ):
        raise ValueError("Different score tables")
    return {
        "status": "passed",
        "selection": seal,
        "forecasts": count,
        "score_tables": len(old) - 1,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", nargs="?", type=Path)
    p.add_argument("--compare", type=Path)
    args = p.parse_args()
    if (args.output is None) == (args.compare is None):
        p.error("Choose an output folder or --compare EXTRACTED_REVIEW")
    result = (
        compare(args.root.resolve(), args.compare.resolve())
        if args.compare
        else publish(args.root, args.output)
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
