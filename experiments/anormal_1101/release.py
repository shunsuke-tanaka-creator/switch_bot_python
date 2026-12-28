"""Prepare auditable offline study archives. Never traverse a production data directory."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
import zipfile
from pathlib import Path

from .common import (
    HERE,
    PEOPLE,
    VERSION,
    corpus,
    digest,
    read_json,
    verify_files,
    write_json,
)

COMPRESSED = {".npz", ".png", ".pdf", ".gz", ".zip"}
RUN_FILES = ("best.pt", "statistics.npz", "settings.json", "result.json", "epochs.json")
CODE_SUFFIXES = {".py", ".md", ".txt", ".json", ".csv", ".tex", ".png", ".svg", ".in", ".bib", ".swift"}


def tree(folder, allowed):
    """Allow-list files by extension. No scratch, user-input or model-upload directories."""
    for path in sorted(folder.rglob("*")):
        if (
            path.is_file()
            and path.suffix in allowed
            and not any(p.startswith(".") or p == "__pycache__" for p in path.relative_to(folder).parts)
        ):
            yield path


def dataset_files(root, *, prefix_only=False):
    """Walk the signed-off manifest set, not the entire workspace."""
    sections = [("prefix", ("2031", "2032", "2033"))]
    if not prefix_only:
        sections.append(("final", ("test", "replication")))
    source = read_json(HERE / "docs" / "generator-lock.json")["code"]
    for name, parts in sections:
        if read_json(root / "checks" / name / "summary.json")["status"] != "passed":
            raise ValueError("Quality checks failed")
        index = root / "corpus" / VERSION / (name + ".json")
        shards = read_json(index)
        want = {
            str((corpus(root, pid, part) / "manifest.json").relative_to(root))
            for pid in PEOPLE
            for part in parts
        }
        if set(shards) != want:
            raise ValueError("Unexpected corpus index")
        verify_files(root, shards)
        yield index
        for leaf in sorted(shards):
            meta = root / leaf
            shard = read_json(meta)
            if shard["source"] != source:
                raise ValueError("Different generator in archived corpus")
            entries = shard["files"]
            if set(entries) != {"stream.npz", "answers.npz", "truth.npz", "episodes.json"}:
                raise ValueError("Unexpected shard contents")
            verify_files(meta.parent, entries)
            yield meta
            for key in entries:
                yield meta.parent / key
        parent = root / "vectors" / VERSION
        description, vectors = parent / (name + ".json"), parent / (name + ".npz")
        meta = read_json(description)
        if meta["data"] != digest(index) or meta["sha256"] != digest(vectors):
            raise ValueError("Vector cache does not match corpus")
        yield description
        yield vectors
        yield from tree(root / "checks" / name, {".json", ".csv"})


def selected_weights(root, lock):
    yield root / "selection.json"
    for row in lock["jobs"]:
        statistical = row["method"] == "weekday"
        name = "statistics.npz" if statistical else "best.pt"
        base = root / "runs" / row["variant"] / row["method"] / f"s{row['seed']}"
        files = [name, "result.json", "settings.json"]
        if "primary" in row["groups"]:
            files.append("support.json")
        for f in files:
            path = base / f
            if lock["frozen_files"].get(str(path.relative_to(root))) != digest(path):
                raise ValueError("Mismatched or unlocked model file")
            yield path


def trace_files(root, lock):
    """The training diary and all completed candidates, including unsuccessful designs."""
    represented = {(j["variant"], j["method"], j["seed"]) for j in lock["jobs"]}
    for record in sorted((root / "runs").glob("*/*/s*/settings.json")):
        folder = record.parent
        recipe, method, seed = folder.parts[-3:]
        official = (recipe, method, int(seed[1:])) in represented
        result = folder / "result.json"
        if result.is_file():
            weights = folder / ("statistics.npz" if method == "weekday" else "best.pt")
            if read_json(result)["sha256"] != digest(weights):
                raise ValueError("Invalid candidate weights")
        for key in RUN_FILES:
            # The model archive already has the official weights and metadata.
            if official and key != "epochs.json":
                continue
            if (folder / key).is_file():
                yield folder / key
    for name in ("ledger", "diagnostics", "attempts", "benchmarks"):
        yield from tree(root / name, {".csv", ".json"})
    yield from tree(root / "evaluation" / VERSION, {".npz", ".csv", ".json"})


def attach(members, root, files, subdir=""):
    root = root.resolve()
    for f in files:
        path = f.resolve(strict=True)
        relative = path.relative_to(root)
        name = (Path(subdir) / relative).as_posix()
        if (
            f.is_symlink()
            or not path.is_file()
            or name.startswith("/")
            or ".." in Path(name).parts
            or name in members
            or name.endswith("SHA256SUMS")
        ):
            raise ValueError("Unexpected archive path or duplicate")
        members[name] = path


def check_zip(path, signatures):
    inventory = path.stem + ".SHA256SUMS"
    with zipfile.ZipFile(path) as saved:
        items = saved.namelist()
        if len(items) != len(signatures) + 1 or set(items) != set(signatures) | {inventory}:
            raise ValueError("Archive membership mismatch")
        for key, value in signatures.items():
            with saved.open(key) as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != value:
                    raise ValueError(f"Release verification failed for {key}")
        manifest = "".join(f"{value}  {name}\n" for name, value in signatures.items())
        if saved.read(inventory).decode("utf-8") != manifest:
            raise ValueError("Corrupt checksum manifest")


def write_zip(path, members):
    """Stable member order, metadata and digests. Existing inconsistent files are not overwritten."""
    signatures = {name: digest(members[name]) for name in sorted(members)}
    if path.exists():
        check_zip(path, signatures)
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / path.name
        with zipfile.ZipFile(temp, "x") as bundle:
            for name in signatures:
                src = members[name]
                entry = zipfile.ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                entry.compress_type = (
                    zipfile.ZIP_STORED if src.suffix in COMPRESSED else zipfile.ZIP_DEFLATED
                )
                with (
                    src.open("rb") as source,
                    bundle.open(entry, "w", force_zip64=src.stat().st_size >= 2**31) as target,
                ):
                    shutil.copyfileobj(source, target, 1024 * 1024)
            manifest = "".join(f"{value}  {name}\n" for name, value in signatures.items())
            bundle.writestr(zipfile.ZipInfo(path.stem + ".SHA256SUMS"), manifest.encode("utf-8"))
        check_zip(temp, signatures)
        temp.replace(path)


def write_models(path, members, root):
    """Keep replay checksums with the frozen weights, independent of the source workspace."""
    from .replay_audit import snapshot

    with tempfile.TemporaryDirectory() as tmp:
        reference = Path(tmp) / "replay-reference.json"
        write_json(reference, snapshot(root), exclusive=True)
        complete = dict(members)
        attach(complete, Path(tmp), [reference])
        write_zip(path, complete)
    return len(complete)


def write_review(path, members, results):
    """Include the hourly view and its exact inputs, independent of the ML environment."""
    from .timeline import final_view, save

    with tempfile.TemporaryDirectory() as tmp:
        view = Path(tmp) / "timeline.html"
        save(view, final_view(results))
        complete = dict(members)
        attach(complete, Path(tmp), [view], "review")
        write_zip(path, complete)
    return len(complete)


BUNDLES = ("data", "models", "study", "review")


def review_files(root):
    """Small independent verification kit. No text, weights or per-episode logs."""
    folder = root / "evaluation" / VERSION
    for name in (
        "hourly-test-observed.npz",
        "verdict.json",
        "intervals.csv",
        "person_counts.csv",
        "primary_runs_mean.csv",
        "primary_runs.csv",
        "contrasts.csv",
        "interactions.csv",
        "factorials.csv",
        "timing_intervals.csv",
        "side_intervals.csv",
        "missing_effects.csv",
        "latency_mean.csv",
        "transitions_mean.csv",
        "identification_mean.csv",
        "answers_mean.csv",
        "strata_mean.csv",
        "group_intervals.csv",
        "adaptation_mean.csv",
        "identity_switch_mean.csv",
        "state_effects.csv",
    ):
        yield folder / name
    yield root / "benchmarks" / "warm.csv"


def data_members(root, *, prefix_only=False):
    from .reproduce import check_protocol

    check_protocol()
    baseline = read_json(HERE / "docs" / "generator-lock.json")
    references = list(baseline["code"]) + [
        "__init__.py",
        "daybook.py",
        "client_view.py",
        "client_policy.py",
        "client_audit.py",
        "client_swift.py",
        "inspect_input.py",
        "interop/ClientContract.swift",
        "docs/keyboard-source.json",
        "docs/keyboard.md",
        "docs/implementation.md",
        "reports/prefix/keyboard/feedback.json",
        "quality.py",
        "audit.py",
        "wording.py",
        "docs/dataset.md",
        "docs/wording.md",
        "docs/protocol.md",
        "docs/generator-lock.json",
        "docs/prefix-sample.csv",
    ]
    members = {}
    attach(members, root, dataset_files(root, prefix_only=prefix_only))
    attach(members, HERE, [HERE / f for f in references], "reference")
    for part in (("prefix",) if prefix_only else ("prefix", "final")):
        folder = root / "diagnostics" / "keyboard" / part
        if (folder / "audit.json").exists():
            members_dir = f"reference/reports/{part}/keyboard"
            files = [folder / "audit.json", folder / "people.csv"]
            files.extend(folder / name for name in ("inputs.csv", "swift.json") if (folder / name).exists())
            attach(members, folder, files, members_dir)
    attach(members, HERE / "docs", [HERE / "docs" / "READ-DATA.md"])
    return members


def development_data(root, output):
    """Portable 2031–2033 data only. No selection, training, or contact with the final year."""
    path = output / f"anormal-{VERSION}-development-data.zip"
    members = data_members(root.resolve(), prefix_only=True)
    write_zip(path, members)
    print(path.name, len(members), path.stat().st_size, digest(path), flush=True)


def publish(root, output, figures=None, only=None):
    from .inference import _verify_archive
    from .recheck import verify

    root = root.resolve()
    lock = _verify_archive(root)
    results = root / "evaluation" / VERSION
    verify_files(results, read_json(results / "manifest.json")["files"])
    verify(results, lab=root)
    labels = tuple(only or BUNDLES)
    if not set(labels) <= set(BUNDLES) or len(set(labels)) != len(labels):
        raise ValueError("Invalid bundle selection")
    sets = {k: {} for k in labels}
    if "data" in sets:
        sets["data"] = data_members(root)
    if "models" in sets:
        attach(sets["models"], root, selected_weights(root, lock))
    if "study" in sets:
        attach(sets["study"], root, trace_files(root, lock))
        attach(sets["study"], HERE, tree(HERE, CODE_SUFFIXES), "experiments/anormal_1101")
    if "review" in sets:
        attach(sets["review"], root, review_files(root), "review")
        attach(
            sets["review"],
            HERE,
            [
                HERE / "reports" / "prefix" / "keyboard" / "feedback.json",
                HERE / "reports" / "development" / "winners.csv",
                HERE / "reports" / "development" / "leave-out.csv",
            ],
            "review",
        )
        bands = root / "condition-bands"
        if bands.is_dir():
            names = ("scenarios", "patterns", "settings", "membership")
            attach(sets["review"], root, (bands / f"{k}.csv" for k in names), "review")
            attach(sets["review"], HERE, [HERE / "docs" / "condition-bands.md"], "review")
        attach(sets["review"], root, tree(root / "diagnostics" / "keyboard", {".json", ".csv"}), "review")
        attach(sets["review"], HERE, [HERE / "docs" / "keyboard.md", HERE / "docs" / "keyboard-source.json"], "review")
        attach(
            sets["review"],
            HERE,
            (HERE / k for k in (
                "protocol.json", "recheck.py", "plan.json", "docs/review.md", "timeline.py", "timeline.html.in"
            )),
            "review",
        )
    if (root / "decision-policy.json").is_file() and any(k != "data" for k in labels):
        from .decision import POLICY, verify_supplement

        verify_supplement(root)
        if "models" in sets:
            attach(sets["models"], root, [root / POLICY])
        for key in ("study", "review"):
            if key in sets:
                files = [root / "decision" / name for name in ("intervals.csv", "performance.csv", "manifest.json")]
                attach(sets[key], root, files, "review" if key == "review" else "")
        if "review" in sets:
            attach(sets["review"], HERE, [HERE / "docs/decision.md", HERE / "docs/history.md"], "review")
            history = [root / "diagnostics" / f"history-test{suffix}.csv" for suffix in ("", "-people")]
            attach(sets["review"], root, history, "review")
            attach(sets["review"], root, [root / POLICY], "review")
    if (root / "score-history.json").is_file() and any(k != "data" for k in labels):
        from . import score_history

        score_history.verify(root)
        if "models" in sets:
            attach(sets["models"], root, [root / score_history.POLICY])
        if "study" in sets:
            score_history.verify(root, pilot=True)
            attach(sets["study"], root, tree(root / score_history.OUTPUT, {".csv", ".json"}))
        if "review" in sets:
            attach(sets["review"], root, [root / score_history.POLICY], "review")
            attach(sets["review"], HERE, [HERE / "docs/score-history.md"], "review")
            attach(sets["review"], root, tree(score_history.records(root, False), {".csv"}), "review")
    if (root / "reference-filter.json").is_file() and any(k != "data" for k in labels):
        from . import reference_filter

        reference_filter.load_policy(root)
        reference_filter.verify(root, "test")
        if "models" in sets:
            attach(sets["models"], root, [root / reference_filter.POLICY])
        if "study" in sets:
            reference_filter.verify(root, "dev")
            attach(sets["study"], root, tree(root / "filter", {".npz", ".json", ".csv"}))
        if "review" in sets:
            attach(sets["review"], HERE, [HERE / "docs" / "reference-filter.md"], "review")
            attach(sets["review"], root, tree(root / "filter" / "test", {".csv"}), "review")
    if (root / "personal-reference" / "test" / "manifest.json").is_file():
        from . import personal_reference

        personal_reference.verify(root, "test")
        if "study" in sets:
            personal_reference.verify(root, "dev")
            attach(sets["study"], root, tree(root / personal_reference.DIR, {".npz", ".json", ".csv"}))
        if "review" in sets:
            attach(sets["review"], root, tree(root / personal_reference.DIR / "test", {".csv"}), "review")
            attach(sets["review"], HERE, [HERE / "docs/personal-reference.md"], "review")
    if (root / "reference-components" / "test" / "manifest.json").is_file():
        from . import reference_components

        reference_components.verify(root, "test")
        if "study" in sets:
            reference_components.verify(root, "dev")
            attach(sets["study"], root, tree(root / reference_components.FOLDER, {".npz", ".json", ".csv"}))
        if "review" in sets:
            attach(sets["review"], root, tree(root / reference_components.FOLDER / "test", {".csv"}), "review")
            attach(sets["review"], HERE, [HERE / "docs/reference-components.md"], "review")
    if (root / "client" / "test" / "manifest.json").is_file():
        from . import client_sensitivity

        client_sensitivity.verify(root, "test")
        if "study" in sets:
            client_sensitivity.verify(root, "dev")
            attach(sets["study"], root, tree(root / "client", {".npz", ".json", ".csv"}))
        if "review" in sets:
            attach(sets["review"], root, tree(root / "client", {".csv"}), "review")
            attach(sets["review"], HERE, [HERE / "docs" / "client-sensitivity.md"], "review")
    if (root / "keyboard-aligned.json").is_file():
        from . import client_match

        aligned = root / client_match.DIR
        client_match.verify(root, "test")
        if "models" in sets:
            attach(sets["models"], root, [root / client_match.POLICY])
            # The regular model archive already includes the original r39 cells.
            files = [p for p in client_match.portable(root) if p.is_relative_to(aligned)]
            attach(sets["models"], root, files)
        if "study" in sets:
            client_match.verify(root, "dev")
            for subset in ("dev", "test", "attempts"):
                attach(sets["study"], root, tree(aligned / subset, {".npz", ".json", ".csv"}))
            attach(sets["study"], root, (aligned / "runs").glob("*/*/s*/epochs.json"))
            attach(sets["study"], root, [aligned / "development.csv", aligned / "origin.json"])
        if "review" in sets:
            attach(sets["review"], HERE, [HERE / "docs" / "client-aligned.md"], "review")
            attach(sets["review"], root, [aligned / "availability.csv"], "review")
            for subset in ("dev", "test"):
                attach(sets["review"], root, tree(aligned / subset, {".csv"}), "review")
    if figures and "study" in sets:
        attach(sets["study"], figures, tree(figures, {".png", ".pdf"}), "figures")
    if figures and "review" in sets:
        attach(sets["review"], figures, tree(figures, {".pdf"}), "review/figures")
    for label, members in sets.items():
        path = output / f"anormal-{VERSION}-{label}.zip"
        # Separate checksum manifests allow extraction of several archives into one folder.
        if label == "models":
            count = write_models(path, members, root)
        elif label == "review":
            count = write_review(path, members, results)
        else:
            write_zip(path, members)
            count = len(members)
        print(path.name, count, path.stat().st_size, digest(path), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--figures", type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--only", choices=BUNDLES, nargs="+")
    choice.add_argument("--development-data", action="store_true")
    args = parser.parse_args()
    if args.development_data:
        if args.figures:
            parser.error("Development data include no analysis figures")
        development_data(args.root, args.output)
    else:
        publish(args.root, args.output, args.figures, args.only)
