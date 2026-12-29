"""Score the follow-up only after all hourly forecasts have been committed and verified."""

from __future__ import annotations

import csv
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from .. import outcomes, prepare
from ..common import (
    CLOCK,
    FINALS,
    HOURS,
    PEOPLE,
    PREFIX,
    PROFILES,
    PROTOCOL,
    VERSION,
    corpus,
    digest,
    load_npz,
    read_json,
    utc,
    verify_files,
    write_json,
)
from ..metrics import confusions, ema_metrics, ratio, statistics
from ..quality import dump_csv
from ..reproduce import check_corpus
from . import PLAN, contrasts, evaluation, readout, training, views


def catalog(root):
    """Rebuild dictionaries from displayed training answers, verify against all three input caches."""
    with tempfile.TemporaryDirectory(dir=root) as name:
        work = Path(name)
        catalogs = {}
        for pid in PEOPLE:
            for part, q, _ in views.filtered_questions(root, pid, PREFIX[:2]):
                path = corpus(work, pid, part)
                path.mkdir(parents=True)
                np.savez_compressed(path / "answers.npz", **q)
            catalogs[pid] = prepare.training_catalog(work, pid)
        relative = prepare.features_dir(".") / "catalog.json"
        write_json(work / relative, catalogs)
        for arm in PLAN["training"]:
            meta = read_json(views.directory(root, arm) / "manifest.json")
            if meta["files"][str(relative)] != digest(work / relative):
                raise ValueError("The ID dictionaries do not match the training views")
    return catalogs


def long_episodes(ledger, active):
    events = [rec for rec in ledger if rec["scale"] == 2]
    if len(events) != 4 or {e["kind"] for e in events} != set(range(4)):
        raise ValueError("Unexpected long episode roster")
    accounted = np.zeros(len(active), bool)
    for event in events:
        lo, hi = event["start"], event["stop"]
        if not 0 <= lo < hi <= len(active) or accounted[lo:hi].any():
            raise ValueError("Overlapping or truncated long episode")
        accounted[lo:hi] = True
    np.testing.assert_array_equal(accounted, active)
    return events


def targets(root, part, catalogs):
    if part not in FINALS:
        raise ValueError("Score only registered future paths")
    rows, episodes, change = [], [], []
    for pid in PEOPLE:
        path = corpus(root, pid, part)
        truth = load_npz(path / "truth.npz")
        y = truth["y"].astype(bool)
        if y.shape != (HOURS[part], 3):
            raise ValueError("Incomplete truth")
        episodes.append(long_episodes(read_json(path / "episodes.json"), y[:, 2]))
        change.append(int(truth["change"]))
        displayed = {
            k: q for k, q, _ in views.filtered_questions(root, pid, (*PREFIX, part))
        }
        ema, ids = prepare.questionnaire_targets(
            displayed[part], HOURS[part], catalogs[pid]
        )
        rows.append((y, ema, ids))
    data = {
        k: np.stack(v) for k, v in zip(("y", "ema", "ids"), zip(*rows), strict=True)
    }
    return dict(data, episodes=episodes, change=change)


def auxiliary(truth, predicted):
    """Same forced-choice ID and answer-only MAE definitions as in the first study."""
    for name in ("ids", "ema"):
        a = predicted[name]
        if a.shape != truth[name].shape or not np.isfinite(a).all():
            raise ValueError("Invalid auxiliary output")
    ids = truth["ids"]
    n = (ids != -1).sum((0, 1))
    correct = (predicted["ids"] == ids) & (ids >= 0)
    place, behavior = ratio(correct.sum((0, 1)), n)
    ema = ema_metrics(truth["ema"], predicted["ema"])
    return {
        "place_n": int(n[0]),
        "behavior_n": int(n[1]),
        "place": float(place),
        "behavior": float(behavior),
        "mae": ema["mae"],
        "mae_now": ema["mae_now"],
        "mae_daily": ema["mae_daily"],
    }


def event_metrics(episodes, flags):
    """End-of-hour alarms. Report an ongoing alert separately from a fresh onset."""
    if len(episodes) != len(flags) or any(len(events) != 4 for events in episodes):
        raise ValueError("Each person must have exactly four long events")
    rows = outcomes.event_outcomes(episodes, flags)
    if any(r["horizon"] != "long" for r in rows):
        raise ValueError("Long episodes only")

    def early(value):
        return int(value is not None and value <= 24)

    for r in rows:
        r["within24"] = early(r["first_h"])
        r["new_within24"] = early(r["onset_h"])
    fields = ("detected", "within24", "capped_h", "new_within24", "already_on")
    return {
        "found" if k == "detected" else k: np.asarray([r[k] for r in rows])
        .reshape(-1, 4)
        .mean(1)
        for k in fields
    }, rows


def measure(truth, hit):
    y = truth["y"]
    if hit.shape != y.shape or hit.dtype != bool or y.dtype != bool:
        raise ValueError("Invalid forecasts or labels")
    counts = confusions(y, hit)
    any_count = confusions(y.any(-1), hit.any(-1))
    if not np.all(counts.sum(-1) == y.shape[1]):
        raise ValueError("Every hour must be scored")
    stats = statistics(counts)
    f1 = stats["f1"]
    events, detail = event_metrics(truth["episodes"], hit)
    metrics = dict(
        macro=f1.mean(1),
        **dict(zip(CLOCK, f1.T, strict=True)),
        any_fpr=statistics(any_count)["fpr"],
        long_fpr=stats["fpr"][:, 2],
        **events,
    )
    matrix = np.column_stack([metrics[k] for k in contrasts.MEASURES])
    raw = np.concatenate([counts, any_count[:, None]], axis=1)
    names = [
        f"{clock}_{field}"
        for clock in (*CLOCK, "any")
        for field in ("tp", "fp", "fn", "tn")
    ]
    support = [dict(zip(names, row.ravel().tolist(), strict=True)) for row in raw]
    return matrix, support, detail


def _metrics(row):
    return dict(zip(contrasts.MEASURES, row.tolist(), strict=True))


def check_coverage(rows):
    """Compare common device-side counts across the different server views."""
    counts = {}
    for row in rows:
        key = tuple(row[c] for c in ("arm", "part", "regime"))
        pid = row["pid"]
        if (
            key not in set(evaluation.cases())
            or pid not in PEOPLE
            or (key, pid) in counts
        ):
            raise ValueError("Unexpected participant or received condition")
        common = tuple(
            int(row[c])
            for c in (
                "opportunities",
                "displayed",
                "answered",
                "visible_answers",
                "bins",
                "original",
                "transmitted",
            )
        )
        if (
            not 0
            <= int(row["retained"])
            <= common[-1]
            <= common[-2]
            <= common[-3]
            == HOURS[key[1]] * 12
        ):
            raise ValueError("Invalid five-minute coverage")
        if key[0] != "timely" and int(row["retained"]) != common[-1]:
            raise ValueError("Unscheduled pulse rejection")
        counts[key, pid] = common
    for arm, part, regime in evaluation.cases():
        for pid in PEOPLE:
            own = counts.get(((arm, part, regime), pid))
            base = counts.get((("dense", part, regime), pid))
            if own is None or own != base:
                raise ValueError("Different or incomplete device observations")
            all_bins = counts.get((("dense", part, "all"), pid))
            if all_bins is None or own[:-1] != all_bins[:-1]:
                raise ValueError("Changed questions or original observations")


def collect(root):
    """Read the prediction bitsets, keeping reference aliases paired and separate."""
    catalogs = catalog(root)
    truth = {part: targets(root, part, catalogs) for part in FINALS}
    samples = defaultdict(dict)
    tables = defaultdict(list)
    times = []
    for case in evaluation.cases():
        arm, part, regime = case
        view = evaluation.reference(case)
        directory = evaluation.location(root, view)
        path = evaluation.location(root, case)
        with (path / "coverage.csv").open(encoding="utf-8", newline="") as f:
            tables["coverage"].extend(csv.DictReader(f))
        ref = truth[part]
        for task in training.tasks():
            name = training.name(task)
            method, seed = task[2:]
            context = {
                "arm": arm,
                "part": part,
                "regime": regime,
                "method": method,
                "seed": seed,
            }
            aux = auxiliary(ref, load_npz(directory / (name + ".aux.npz")))
            tables["auxiliary"].append(dict(context, **aux))
            if view == case:
                timings = read_json(directory / (name + ".json"))["seconds"]
                times.append(
                    dict(context, **{f"d{n}_s": timings[str(n)] for n in readout.DAYS})
                )
            packed = load_npz(directory / (name + ".npz"))["flags"]
            values = evaluation.unpack(packed, HOURS[part])
            if values.shape != (len(readout.READOUTS), len(PEOPLE), HOURS[part], 3):
                raise ValueError("An hourly decision was omitted")
            for rule, hit in zip(readout.READOUTS, values, strict=True):
                key = (*case, rule)
                result, support, episodes = measure(ref, hit)
                samples[key, method][seed] = result
                fields = dict(context, rule=rule)
                tables["seeds"].append(dict(fields, **_metrics(result.mean(0))))
                for pid, row, count in zip(PEOPLE, result, support, strict=True):
                    tables["people"].append(
                        dict(
                            fields,
                            pid=pid,
                            pattern=PROFILES[pid].pattern,
                            **_metrics(row),
                            **count,
                        )
                    )
                tables["events"].extend(dict(fields, **row) for row in episodes)
                recovery = outcomes.adaptation(ref["y"], hit, ref["change"])
                tables["adaptation"].extend(dict(fields, **row) for row in recovery)
        print(utc(), "scored", *case, flush=True)
    check_coverage(tables["coverage"])
    tables["intervals"], tables["effects"] = contrasts.compare(samples)
    return tables, times


def source(root, seal):
    return {
        "version": VERSION,
        "seal": seal,
        "forecasts": digest(root / "predictions/index.json"),
        "branches": digest(root / "checks/final/complete.json"),
        "replicates": PROTOCOL["bootstrap"]["replicates"],
        "bootstrap_seed": PLAN["bootstrap_seed"],
        "units": ["participant", "seed"],
        "readouts": list(readout.READOUTS),
        "hours_per_branch": {p: len(PEOPLE) * HOURS[p] for p in FINALS},
    }


def verify(root, seal):
    path = root / "evaluation"
    meta = read_json(path / "manifest.json")
    if meta["source"] != source(root, seal):
        raise ValueError("Mismatched evaluation sources")
    verify_files(path, meta["files"])
    return read_json(path / "anchor.json")


def score(root, seal):
    evaluation.verify_index(root, seal)
    for label in ("prefix", "final"):
        check_corpus(root, label)
        verify_files(root, read_json(root / "checks" / label / "complete.json"))
    folder = root / "evaluation"
    if not folder.exists():
        with tempfile.TemporaryDirectory(dir=root) as scratch:
            dest = Path(scratch) / "tables"
            tables, times = collect(root)
            for name, rows in tables.items():
                dump_csv(dest / (name + ".csv"), rows)
            dump_csv(dest / "inference.csv", times)
            write_json(dest / "anchor.json", contrasts.primary(tables["intervals"]))
            write_json(
                dest / "manifest.json",
                {
                    "source": source(root, seal),
                    "files": {p.name: digest(p) for p in sorted(dest.iterdir())},
                    "rows": {
                        **{k: len(v) for k, v in tables.items()},
                        "inference": len(times),
                    },
                },
            )
            dest.rename(folder)
    verdict = verify(root, seal)
    print(utc(), "follow-up only", verdict, flush=True)
