"""Compare replayed forecast archives and score tables with a frozen reference.

Inference clocks and completion times are machine specific. Those fields are
explicitly outside the comparison. All forecast arrays (including continuous
scores before thresholding) and all scored hours remain in scope.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
from pathlib import Path

from .common import VERSION, digest, read_json, verify_files, write_json

RUNTIME = ("infer_s", "with_maps_s", "us_per_hour")
PROFILED = {"all_runs.csv", "primary_runs.csv", "primary_runs_mean.csv"}


def table_digest(path):
    """Normalize only three volatile columns. Keep row order, headers and full precision."""
    if path.name not in PROFILED:
        return digest(path)
    output = io.StringIO(newline="")
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        fields = next(rows)
        if len(set(fields)) != len(fields) or not set(RUNTIME) < set(fields):
            raise ValueError(f"Unexpected timing columns in {path.name}")
        keep = [i for i, k in enumerate(fields) if k not in RUNTIME]
        out = csv.writer(output, lineterminator="\n")
        out.writerow([fields[i] for i in keep])
        for row in rows:
            if len(row) != len(fields):
                raise ValueError(f"Bad row length in {path.name}")
            out.writerow([row[i] for i in keep])
    return hashlib.sha256(output.getvalue().encode("utf-8")).hexdigest()


def snapshot(root):
    from .inference import _verify_archive, prediction_dir

    root = Path(root)
    _verify_archive(root)
    selection = digest(root / "selection.json")
    directory = prediction_dir(root)
    index = directory / "index.json"
    forecasts = {k: v for k, v in read_json(index)["files"].items() if k.endswith(".npz")}
    folder = root / "evaluation" / VERSION
    manifest = read_json(folder / "manifest.json")
    if manifest["source"] != {"selection": selection, "forecasts": digest(index)}:
        raise ValueError("Scores belong to a different set of forecasts")
    files = manifest["files"]
    verify_files(folder, files)
    if not forecasts or not PROFILED <= set(files) or "verdict.json" not in files:
        raise ValueError("Incomplete evaluation")
    extra = {}
    if (root / "decision-policy.json").is_file():
        from .decision import POLICY, verify_supplement

        verify_supplement(root)
        extra = {
            "policy": digest(root / POLICY),
            "decision": digest(root / "decision" / "manifest.json"),
            "history": {
                name: digest(root / "diagnostics" / name)
                for name in ("history-test.csv", "history-test-people.csv")
            },
        }
    if (root / "score-history.json").is_file():
        from . import score_history

        score_history.verify(root)
        extra["score_history_policy"] = digest(root / score_history.POLICY)
        extra["score_history"] = digest(score_history.records(root, False) / "manifest.json")
    if (root / "reference-filter.json").is_file():
        from .reference_filter import load_policy, verify

        load_policy(root)
        verify(root, "test")
        extra.update(
            reference_policy=digest(root / "reference-filter.json"),
            reference_filter=digest(root / "filter" / "test" / "manifest.json"),
        )
    if (root / "personal-reference" / "test" / "manifest.json").is_file():
        from . import personal_reference

        personal_reference.verify(root, "test")
        extra["personal_reference"] = digest(root / personal_reference.DIR / "test" / "manifest.json")
    if (root / "reference-components" / "test" / "manifest.json").is_file():
        from . import reference_components

        reference_components.verify(root, "test")
        extra["reference_components"] = digest(root / reference_components.FOLDER / "test" / "manifest.json")
    if (root / "client" / "test" / "manifest.json").is_file():
        from . import client_sensitivity

        client_sensitivity.verify(root, "test")
        extra["client"] = digest(root / "client" / "test" / "manifest.json")
    if (root / "keyboard-aligned.json").is_file():
        from . import client_match

        client_match.verify(root, "test")
        extra["matched_policy"] = digest(root / "keyboard-aligned.json")
        extra["matched"] = digest(root / "keyboard-aligned" / "test" / "manifest.json")
    folder_audit = root / "diagnostics" / "keyboard" / "final"
    if (folder_audit / "audit.json").exists():
        extra["keyboard"] = {
            f: digest(folder_audit / f) for f in ("audit.json", "people.csv")
        }
    return dict(
        **extra,
        dataset=VERSION,
        selection=selection,
        corpus=digest(root / "corpus" / VERSION / "final.json"),
        forecasts=forecasts,
        excluded_csv_columns={k: list(RUNTIME) for k in sorted(PROFILED)},
        scores={k: table_digest(folder / k) for k in files},
        examples=digest(root / "diagnostics" / "examples.csv"),
    )


def compare(saved, actual):
    for field in ("forecasts", "scores"):
        want, have = saved[field], actual[field]
        if have != want:
            changed = sorted(k for k in want.keys() | have.keys() if want.get(k) != have.get(k))
            raise ValueError(f"{len(changed)} differing {field}. First difference: {changed[0]}")
    if saved != actual:
        raise ValueError("Replay reference differs in its metadata, data source or example timelines")
    return {
        "status": "passed",
        "forecast_files": len(actual["forecasts"]),
        "evaluation_files": len(actual["scores"]),
        "examples": True,
        "selection": actual["selection"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--record", type=Path, help="Save checksums from the original run without overwriting"
    )
    group.add_argument("--compare", type=Path, help="Check the replay against an existing checksum record")
    args = parser.parse_args()
    state = snapshot(args.root)
    if args.record:
        write_json(args.record, state, exclusive=True)
        print(args.record.name, digest(args.record))
    else:
        print(compare(read_json(args.compare), state))
