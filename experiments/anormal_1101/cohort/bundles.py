"""Self-checking releases. No directory walk over user-supplied data or interactive answers."""

from __future__ import annotations

from itertools import product

import numpy as np

from .. import prepare, release
from ..common import (
    FINALS,
    HERE,
    HOURS,
    PEOPLE,
    PREFIX,
    VERSION,
    corpus,
    digest,
    read_json,
    verify_files,
)
from ..windows import targets
from . import PLAN, data, development, forecast, prediction, results, study
from . import training as tr

RAW = {"stream.npz", "answers.npz", "truth.npz", "episodes.json"}


def shard_paths(root, label, *, truth_only=False):
    if VERSION != PLAN["version"] or label not in ("prefix", "final"):
        raise ValueError("Only the registered N1 cohort can be released")
    index = root / "corpus" / VERSION / (label + ".json")
    periods = PREFIX if label == "prefix" else FINALS
    rows = read_json(index)
    expected = {
        str((corpus(root, pid, period) / "manifest.json").relative_to(root))
        for pid, period in product(PEOPLE, periods)
    }
    if set(rows) != expected:
        raise ValueError("Missing N1 year or participant")
    verify_files(root, rows)
    generator = read_json(root / "registered.json")["generator"]
    yield index
    for key in sorted(rows):
        path = root / key
        info = read_json(path)
        period, pid = path.parts[-3:-1]
        if (
            info["version"] != VERSION
            or info["source"] != generator
            or info["participant"] != pid
            or info["branch"] != period
            or info["hours"] != HOURS[period]
            or info["seed"] != PLAN["simulation_seeds"][period]
            or set(info["files"]) != RAW
        ):
            raise ValueError("Unexpected synthetic shard")
        verify_files(path.parent, info["files"])
        yield path
        for name in ("truth.npz", "episodes.json") if truth_only else sorted(RAW):
            yield path.parent / name


def section(root, label):
    yield from shard_paths(root, label)
    base = root / "checks" / label
    if read_json(base / "summary.json")["status"] != "passed":
        raise ValueError("N1 quality gate failed")
    complete = read_json(base / "complete.json")
    verify_files(root, complete)
    vectors = root / "vectors" / VERSION
    schema = vectors / (label + ".json")
    cache = vectors / (label + ".npz")
    header = read_json(schema)
    source = root / "corpus" / VERSION / (label + ".json")
    if header["sha256"] != digest(cache) or header["data"] != digest(source):
        raise ValueError("Wrong text cache")
    for path in (schema, cache, source):
        if complete[str(path.relative_to(root))] != digest(path):
            raise ValueError("Unsigned N1 text or corpus record")
    yield schema
    yield cache
    yield base / "complete.json"
    for name in sorted(complete):
        path = root / name
        if path.parent == base and path.suffix in (".csv", ".json"):
            yield path
    policy = read_json(base / "policy.json")["files"]
    if set(policy) != {"conversations.csv", "prompts.csv"}:
        raise ValueError("Unexpected quality records")
    verify_files(base, policy)
    yield base / "policy.json"
    for name in sorted(policy):
        yield base / name


def dataset(root, *, prefix_only=False):
    data.verify(root)
    files = [root / "registered.json", *section(root, "prefix")]
    if not prefix_only:
        data.verify(root, final=True)
        files.extend(section(root, "final"))
    members = {}
    release.attach(members, root, files)
    for name in ("plan.json", "people.csv", "dialogues.csv", "PLAN.md"):
        members["definition/" + name] = HERE / "cohort" / name
    return members


def weights(root, lock):
    yield from (root / k for k in ("training.json", "trained.json", "selection.json"))
    for key in tr.roster():
        yield from study.trace(root, key)
        yield prediction.paths(root / "development/values", key)[0]
        name = tr.task_name(key)
        records = sorted((root / "attempts" / name).glob("*.json"))
        if not records or any(
            read_json(p)["spec"]["key"] != list(key) for p in records
        ):
            raise ValueError("Missing training attempt")
        yield from records
    for key in development.finalists(lock["winners"]):
        yield tr.dest(root, key) / "support.json"
    for name in (*development.SUMMARY, "complete.json"):
        yield root / "development" / name
    yield root / "predictions/index.json"
    for p, c in forecast.branches():
        yield from forecast.view_files(root / "coverage", p, c)
        for k, _ in forecast.cases(lock, p, c):
            yield prediction.paths(forecast.dest(root, p, c), k)[0]
    for name in ("training-a323785.json", "prefix-replay.json"):
        history = root / "preflight" / name
        if history.exists():
            yield history


def compact_dev(root):
    prefix = prepare.features_dir(root)
    labels = targets(root, "dev", read_json(prefix / "catalog.json"))["y"]
    keys = list(tr.roster())
    flags = np.empty((len(keys), *labels.shape), bool)
    folder = root / "development/values"
    for i, key in enumerate(keys):
        record = read_json(prediction.paths(folder, key)[0])
        values = prediction.read_arrays(folder, key, record)
        flags[i] = values["prob"] >= np.asarray(record["cut"], np.float32)
    from ..cadence.evaluation import pack
    from ..trial import save_predictions

    cache = root / "checks/portable"
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / "development.npz"
    contents = {
        "names": np.asarray([tr.task_name(k) for k in keys]),
        "flags": pack(flags),
    }
    if path.exists():
        with np.load(path, allow_pickle=False) as previous:
            for k, arr in contents.items():
                np.testing.assert_array_equal(previous[k], arr)
    else:
        save_predictions(path, contents)
    return path


def review(root):
    report = root / "evaluation"
    files = [
        report / "complete.json",
        *(report / name for name in read_json(report / "complete.json")["files"]),
    ]
    files.extend(
        root / name
        for name in ("registered.json", "selection.json", "feedback-proof.json")
    )
    files.extend(root / "development" / name for name in development.SUMMARY)
    for label in ("prefix", "final"):
        files.extend(shard_paths(root, label, truth_only=True))
    members = {}
    release.attach(members, root, files, "review")
    members["review/development/flags.npz"] = compact_dev(root)
    for name in ("recheck.py", "REVIEW.md", "plan.json", "PLAN.md"):
        members["review/" + name] = HERE / "cohort" / name
    return members


def publish(root, output):
    if root == output or root in output.parents:
        raise ValueError("Keep releases outside the N1 study root")
    lock = forecast.proof(root)
    study.validate(root)
    results.proof(root)
    if read_json(root / "feedback-proof.json")["registered_selection"] != digest(
        root / "selection.json"
    ):
        raise ValueError("Confirm the keyboard exercise first")
    model_files = {}
    release.attach(model_files, root, weights(root, lock))
    for label, members in (
        ("data", dataset(root)),
        ("models", model_files),
        ("review", review(root)),
    ):
        path = output / f"anormal-{VERSION}-{label}.zip"
        release.write_zip(path, members)
        print(path.name, len(members), path.stat().st_size, digest(path), flush=True)
