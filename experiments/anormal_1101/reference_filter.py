"""A second pass of the *same* r39 detector, using its own previous alarms.

No simulator truth can enter the filtered bank. All models see the same hourly
observations. The per-model decisions never influence any other model.
See docs/reference-filter.md. The primary comparison is unaffected.
"""

from __future__ import annotations

import argparse
import base64
import copy
from pathlib import Path
from time import perf_counter

import numpy as np

from .common import (
    DEV_END,
    FIT_END,
    PEOPLE,
    PROTOCOL,
    VERSION,
    corpus,
    digest,
    read_json,
    source_digest,
    verify_files,
    write_json,
)
from .decision import labels, probabilities
from .history import periods
from .inference import _verify_archive, prediction_base
from .metrics import choose_thresholds, confusions, statistics
from .network import MODES
from .reference import SPAN, WEEK
from .rhythm import directory
from .runtime import Engine
from .scoring import save_rows
from .transitions import elapsed
from .trial import experiment_folder, save_predictions
from .uncertainty import comparisons, paired_effect
from .windows import WindowBank, pooled_innovations, pooled_lookback

POLICY = "reference-filter.json"
SOURCE = (
    "reference_filter.py",
    "docs/reference-filter.md",
    "protocol.json",
    "recipes/r39.json",
    "history.py",
    "metrics.py",
    "uncertainty.py",
    "reference.py",
    "windows.py",
    "runtime.py",
    "network.py",
    "trial.py",
    "weekday.py",
    "rhythm.py",
    "decision.py",
    "transitions.py",
)
SEEDS = PROTOCOL["development_seeds"]
RULES = ("raw", "filtered", "recalibrated")
# The 28 x 24-hour bank and 8 earlier weekly matches at each position.
PRIOR = 28 * 24 - 1 + SPAN * WEEK


def adjust(source, alarms):
    """Reject flagged historical *references*. Keep all currently observed values."""
    if (
        source.ndim != 3
        or source.shape[-1] % 3
        or alarms.shape != source.shape[:2]
        or alarms.dtype != bool
        or not np.isfinite(source).all()
    ):
        raise ValueError(
            "Need finite hourly deviations and aligned binary first-pass alarms"
        )
    result = np.empty_like(source)
    for i, series in enumerate(source):
        z, _, observed = np.split(series, 3, -1)
        keep = (observed > 0) & ~alarms[i, :, None]
        numerator = np.zeros_like(z, dtype=np.float32)
        denominator = np.full_like(numerator, 4)
        for week in range(1, 1 + SPAN):
            lag = week * WEEK
            numerator[lag:] += np.where(keep[:-lag], z[:-lag], 0)
            denominator[lag:] += keep[:-lag]
        value = np.where(observed > 0, z - numerator / denominator, 0).clip(-5, 5)
        result[i] = np.concatenate([value, abs(value), observed], -1)
    return result


def encode_past(flags):
    if flags.dtype != bool or flags.shape != (len(PEOPLE), PRIOR):
        raise ValueError("Unexpected prior decisions")
    return base64.b64encode(np.packbits(flags).tobytes()).decode("ascii")


def decode_past(text):
    raw = np.frombuffer(base64.b64decode(text, validate=True), dtype=np.uint8)
    flags = (
        np.unpackbits(raw)[: len(PEOPLE) * PRIOR]
        .reshape(len(PEOPLE), PRIOR)
        .astype(bool)
    )
    if encode_past(flags) != text:
        raise ValueError("Invalid prefix bit stream")
    return flags


def hourly_source(bank):
    """Exactly align the oldest reference hour needed for the very first daily input."""

    def read(part):
        return np.load(
            directory(bank.root, part) / "hour.npy", mmap_mode="r", allow_pickle=False
        )

    w = bank.windows
    if (
        w.anchor_gap != 1
        or not w.pooled
        or max(w.offsets()[1]) + pooled_lookback(w) != PRIOR
    ):
        raise ValueError("Use only the r39 windows")
    original = read("prefix")
    if bank.part == "prefix":
        return original
    if bank.part == "test" and bank.condition == "observed":
        return np.concatenate([original[:, -PRIOR:], read("test")], 1)
    raise ValueError("Unexpected period")


def second_bank(bank, source, alarms):
    """Shallow copy. No other signal, model, cache file or model selection changes."""
    size = bank.rhythm["hour"].shape[1]
    if len(alarms) != len(PEOPLE) or source.shape[1] != size + (
        pooled_lookback(bank.windows) if bank.base else 0
    ):
        raise ValueError("Reference timeline is misaligned")
    h = adjust(source, alarms)
    view = copy.copy(bank)
    view.rhythm = {
        **bank.rhythm,
        "hour": h[:, -size:],
        "day": pooled_innovations(h, bank.windows.pool_hours)[:, -size:],
    }
    return view


def job_list():
    for method in MODES:
        for seed in [0] if method == "weekday" else SEEDS:
            yield method, seed, f"{method}-s{seed}"


def load_policy(root):
    policy = read_json(root / POLICY)
    if policy["version"] != VERSION or policy["source"] != source_digest(SOURCE):
        raise ValueError("Filter or data version changed")
    if set(policy["models"]) != {name for _, _, name in job_list()}:
        raise ValueError("Incomplete reference-filter policy")
    for method, seed, name in job_list():
        rec = policy["models"][name]
        meta = read_json(experiment_folder(root, "r39", method, seed) / "result.json")
        if (rec["threshold"], rec["weights"]) != (meta["threshold"], meta["sha256"]):
            raise ValueError("Filter model changed")
        decode_past(rec["prior"])
    return policy


def provenance(root, part):
    if part == "test":
        return {
            "selection": digest(root / "selection.json"),
            # The overall index includes the completion time and machine-specific timings.
            "first": {
                name: digest(
                    prediction_base(
                        root,
                        {"variant": "r39", "method": method, "seed": seed},
                        "test",
                        "observed",
                    ).with_suffix(".npz")
                )
                for method, seed, name in job_list()
            },
            "policy": digest(root / POLICY),
        }
    if part != "dev":
        raise ValueError("Unsupported period")
    return {
        "definitions": source_digest(SOURCE),
        "first": {
            name: {
                item: digest(experiment_folder(root, "r39", method, seed) / item)
                for item in ("result.json", "cal.npz", "dev.npz")
            }
            for method, seed, name in job_list()
        },
    }


def verify(root, part):
    path = root / "filter" / part
    meta = read_json(path / "manifest.json")
    if meta["source"] != provenance(root, part) or meta["policy"] != digest(
        root / POLICY
    ):
        raise ValueError("Reference-filter inputs changed")
    expected = {"performance.csv", "intervals.csv", "effects.csv"}
    for _, _, name in job_list():
        expected.update((name + ".npz", name + ".json"))
    if set(meta["files"]) != expected:
        raise ValueError("Missing reference-filter outputs")
    verify_files(path, meta["files"])
    return meta


def compute_one(bank, source, engine, raw, part, rec, start, calibration):
    """Inference consumes first-pass predictions. Only calibration can supply labels."""
    if part == "dev":
        first = probabilities(engine.folder / "cal.npz")
        old = first[:, :, 2] >= engine.cut[2]
        previous = np.pad(old, ((0, 0), (FIT_END, 0)))
        np.testing.assert_array_equal(
            choose_thresholds(calibration, first)[0], engine.cut
        )
    else:
        if calibration is not None:
            raise ValueError("Final inference may not fit thresholds")
        previous = decode_past(rec["prior"])
    decisions = np.concatenate([previous, raw[:, :, 2] >= engine.cut[2]], axis=1)
    view = second_bank(bank, source, decisions)
    if part == "dev":
        p = engine.predict(view, "cal")[0]["prob"]
        rec = {
            "weights": engine.result["sha256"],
            "threshold": engine.result["threshold"],
            "recalibrated": choose_thresholds(calibration, p)[0].tolist(),
            "prior": encode_past(decisions[:, -PRIOR:]),
        }
    results = engine.predict(view, part)[0]["prob"]
    print(
        engine.method,
        engine.result["seed"],
        part,
        round(perf_counter() - start, 2),
        "s",
        flush=True,
    )
    return results, rec


def diagnostic_sets(root, part, truth):
    years = ("2033",) if part == "dev" else ("2033", "test")

    def long_values(pid, year):
        with np.load(corpus(root, pid, year) / "truth.npz", allow_pickle=False) as z:
            return z["y"][:, 2].astype(bool)

    series = np.stack(
        [np.concatenate([long_values(pid, y) for y in years]) for pid in PEOPLE]
    )
    n = truth.shape[1]
    np.testing.assert_array_equal(truth[:, :, 2], series[:, -n:])
    past, clear = periods(series, n, 1)
    eligible = past.any(1) & clear.any(1)
    age = elapsed(truth)[:, :, 2]
    return {
        "after_24h": ~truth[:, :, 2] & (age > 0) & (age <= 24),
        "past": past & eligible[:, None],
        "clear": clear & eligible[:, None],
    }


def summarize(data, truth, groups):
    """All development seeds, repeated positions for the deterministic method only."""
    details, intervals, effects = [], [], []
    base = {}
    for rule in RULES:
        all_methods = []
        for method in MODES:
            counts = []
            for m, seed, name in job_list():
                if m != method:
                    continue
                raw, filtered, record = data[name]
                p = raw if rule == "raw" else filtered
                key = "recalibrated" if rule == "recalibrated" else "threshold"
                alert = p >= np.asarray(record[key], np.float32)
                matrix = confusions(truth, alert)
                counts.append(matrix)
                stats = statistics(matrix)
                row = {
                    "rule": rule,
                    "method": method,
                    "seed": seed,
                    "macro": float(stats["f1"].mean()),
                    "long": float(stats["f1"][:, 2].mean()),
                    "long_recall": float(stats["recall"][:, 2].mean()),
                    "long_fpr": float(stats["fpr"][:, 2].mean()),
                }
                for label, mask in groups.items():
                    denom = mask.sum(1)
                    keep = denom > 0
                    num = (alert[:, :, 2] & mask).sum(1)
                    row[label] = (
                        float((num[keep] / denom[keep]).mean()) if keep.any() else None
                    )
                    row[label + "_people"] = int(keep.sum())
                    row[label + "_hours"] = int(denom.sum())
                details.append(row)
            grid = np.stack(counts)[:, :, None]
            if rule == "raw":
                base[method] = grid
            else:
                effects.append(
                    {
                        "method": method,
                        "rule": rule,
                        **paired_effect(grid, base[method]),
                    }
                )
            all_methods.append(
                np.repeat(grid, len(SEEDS), 0) if method == "weekday" else grid
            )
        intervals.extend(
            {"rule": rule, **r} for r in comparisons(np.stack(all_methods))
        )
    return {"performance": details, "intervals": intervals, "effects": effects}


def run(root, part):
    path = root / "filter" / part
    if (path / "manifest.json").is_file():
        load_policy(root)
        verify(root, part)
        return
    path.mkdir(parents=True, exist_ok=True)
    origin = provenance(root, part)
    calibrated = None
    if part == "dev":
        if (root / "selection.json").exists():
            raise ValueError("Filter calibration belongs before final selection")
        calibrated = labels(root, "cal")
        models = {}
    else:
        lock = _verify_archive(root)
        if not (root / "evaluation" / VERSION / "manifest.json").is_file():
            raise ValueError("Run the primary evaluation first")
        models = load_policy(root)["models"]
        frozen = {
            (j["method"], j["seed"]): j for j in lock["jobs"] if j["variant"] == "r39"
        }
    data = {}
    files = {}
    bank = None
    for method, seed, name in job_list():
        tick = perf_counter()
        engine = Engine(experiment_folder(root, "r39", method, seed))
        if (engine.method, engine.result["variant"], engine.result["seed"]) != (
            method,
            "r39",
            seed,
        ):
            raise ValueError("Unexpected checkpoint")
        if bank is None:
            bank = WindowBank(
                root, engine.windows, "prefix" if part == "dev" else "test"
            )
            source = hourly_source(bank)
            plain = second_bank(bank, source, np.zeros(source.shape[:2], bool))
            for field in ("hour", "day"):
                np.testing.assert_array_equal(plain.rhythm[field], bank.rhythm[field])
            del plain
        if part == "dev":
            raw = probabilities(engine.folder / "dev.npz")
        else:
            job = frozen[method, seed]
            if (job["threshold"], job["sha256"]) != (
                engine.result["threshold"],
                engine.result["sha256"],
            ):
                raise ValueError("First-pass weights differ")
            raw = probabilities(
                prediction_base(root, job, "test", "observed").with_suffix(".npz")
            )
        out, meta = path / (name + ".npz"), path / (name + ".json")
        if meta.is_file():
            saved = read_json(meta)
            if saved["source"] != origin or saved["output"] != digest(out):
                raise ValueError("Incomplete or stale filter cache")
            filtered, rec = probabilities(out), saved["settings"]
        else:
            filtered, rec = compute_one(
                bank, source, engine, raw, part, models.get(name), tick, calibrated
            )
            if filtered.shape != raw.shape or not np.isfinite(filtered).all():
                raise ValueError("Invalid predictions")
            save_predictions(out, {"prob": filtered})
            write_json(
                meta,
                {"source": origin, "settings": rec, "output": digest(out)},
                exclusive=True,
            )
        if (
            rec["weights"] != engine.result["sha256"]
            or rec["threshold"] != engine.result["threshold"]
        ):
            raise ValueError("Filter cache does not match the first pass")
        if part == "test" and rec != models[name]:
            raise ValueError("Changed filter settings")
        models[name] = rec
        files[out.name], files[meta.name] = digest(out), digest(meta)
        data[name] = (raw, filtered, rec)

    if part == "dev":
        policy = {"version": VERSION, "source": source_digest(SOURCE), "models": models}
        if not (root / POLICY).is_file():
            write_json(root / POLICY, policy, exclusive=True)
        elif read_json(root / POLICY) != policy:
            raise ValueError("Conflicting filter calibration")
    # This is the first read of the target labels of the scored period.
    truth = labels(root, part)
    if part == "dev" and truth.shape[1] + FIT_END + calibrated.shape[1] != DEV_END:
        raise ValueError("Prefix size mismatch")
    for key, rows in summarize(data, truth, diagnostic_sets(root, part, truth)).items():
        table = path / f"{key}.csv"
        save_rows(table, rows)
        files[table.name] = digest(table)
    write_json(
        path / "manifest.json",
        {"source": origin, "files": files, "policy": digest(root / POLICY)},
        exclusive=True,
    )
    verify(root, part)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("part", choices=("dev", "test"))
    args = parser.parse_args()
    run(args.root, args.part)
