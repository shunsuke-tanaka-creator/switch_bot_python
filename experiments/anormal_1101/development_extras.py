"""Portable inputs and decision traces for the two post-hoc v1 development studies."""

from __future__ import annotations

import argparse
from pathlib import Path

from .common import HERE, digest, read_json, source_digest, verify_files, write_json
from .duration_filter.study import FILES, models
from .release import attach, write_zip

CONFIRM = ("counts.csv", "summary.csv", "intervals.csv", "source.json", "manifest.json")
HISTORY = ("seeds.csv", "intervals.csv", "policies.json")


def checked(root, path, keys):
    """Check exact relative names *before* opening any manifest member."""
    if set(path) != set(keys):
        raise ValueError("Unexpected or missing file")
    verify_files(root, path)
    return [root / name for name in sorted(path)]


def matched(root, name, keys):
    check = read_json(root / "checks.json")
    saved = HERE / "reports" / name / "checks.json"
    if check != read_json(saved):
        raise ValueError("Does not match the published experiment")
    return [root / "checks.json", *checked(root, check["files"], keys)]


def confirmation_files(root, names):
    selected = matched(root, "confirmation", CONFIRM)
    data = read_json(root / "manifest.json")
    selected.extend(checked(root, data, [k + ".npz" for k in names]))
    spec = read_json(root / "source.json")
    if spec["models"] != digest(HERE / "reports/selection.json") or spec[
        "plan"
    ] != source_digest(
        ("confirmation/PLAN.md", "confirmation/inputs.py", "runtime.py")
    ):
        raise ValueError("Unregistered confirmation input")
    seal = source_digest(("confirmation/replay.py", "runtime.py"))
    for key in names:
        path = root / "results" / (key + ".npz.json")
        record = read_json(path)
        if record["source"] != {"code": seal, "data": data[key + ".npz"]}:
            raise ValueError("Incorrect confirmation trace")
        selected.append(path)
        receipt = root / (key + ".json")
        if read_json(receipt)["files"] != {key + ".npz": data[key + ".npz"]}:
            raise ValueError("Unregistered embedding")
        selected.append(receipt)
    return selected


def duration_files(root, names):
    decisions = ["decisions/" + k + ".npz" for k in names]
    selected = matched(root, "duration_filter", [*HISTORY, *decisions])
    spec = read_json(root / "policies.json")
    source = root / "source" / "inputs.json"
    setup = root / "setup.json"
    info = read_json(source)
    if (
        info["selection"] != digest(HERE / "reports/selection.json")
        or read_json(setup) != spec["version"]
        or spec["version"]["source"] != digest(source)
        or spec["version"]["code"] != source_digest(FILES)
    ):
        raise ValueError("Unregistered calibration or development scores")
    selected.extend((source, setup))
    selected.extend(
        checked(
            source.parent,
            {k + ".npz": v["digest"] for k, v in info["scores"].items()},
            [k + ".npz" for k in names],
        )
    )
    coef = {k + ".json": v for k, v in spec["coefficients"].items()}
    selected.extend(checked(root / "policies", coef, [k + ".json" for k in names]))
    return selected


def inventory(confirmation, duration):
    keys = [n for n, _ in models()]
    members = {}
    attach(
        members, confirmation, confirmation_files(confirmation, keys), "confirmation"
    )
    attach(members, duration, duration_files(duration, keys), "h1")
    return members


def compare(original, confirmation, duration, output):
    """Compare a fresh replay with the registered inputs and every output byte."""
    expected = inventory(original / "confirmation", original / "h1")
    count = {}
    for name, path in expected.items():
        group, subpath = name.split("/", 1)
        # --scores uses the archive inputs in place. Neither replay extracts embeddings.
        if group == "h1" and subpath.startswith("source/"):
            continue
        if (
            group == "confirmation"
            and subpath not in (*CONFIRM, "checks.json")
            and not subpath.startswith("results/")
        ):
            continue
        base = confirmation if group == "confirmation" else duration
        target = base / subpath
        if target.resolve() == path.resolve() or target.samefile(path):
            raise ValueError("Replay must be from a different working directory")
        if digest(target) != digest(path):
            raise ArithmeticError("Different replay output: " + name)
        count[group] = count.get(group, 0) + 1
    result = {
        "identical_files": count,
        "archive_members": len(expected),
        "source": source_digest(("development_extras.py", "confirmation/summary.py")),
    }
    write_json(output, result, exclusive=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("confirmation", type=Path)
    parser.add_argument("duration", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare", type=Path, help="Unpacked original archive")
    args = parser.parse_args()
    if args.compare:
        print(compare(args.compare, args.confirmation, args.duration, args.output))
    else:
        files = inventory(args.confirmation, args.duration)
        write_zip(args.output, files)
        print(len(files), "members", digest(args.output))


if __name__ == "__main__":
    main()
