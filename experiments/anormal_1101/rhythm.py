"""Optional signal summaries derived *solely* from the common observation vectors.

No person profile in the simulator, intervention values, wall-clock years, labels,
timestamps of later observations, or answer files are read here. Thus the same
transform can be replayed for missing-modality conditions. The normalization
parameters are fitted on each person's training interval once.
"""

from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path

import numpy as np

from .common import (
    DEV_END,
    FIT_END,
    HOURS,
    PEOPLE,
    VERSION,
    digest,
    read_json,
    source_digest,
    write_json,
)
from .features import COL, D
from .prepare import features_dir

MEASURES = (
    "typing_pace",
    "edit_share",
    "pause_share",
    "length",
    "frequency",
    "walk_rate",
    "steps",
    "stride",
    "speed",
    "outer_door",
    "inner_door",
    "session_sin",
    "session_cos",
    "door_sin",
    "door_cos",
    "charging",
)
DIM = len(MEASURES) * 3
CHANNELS = ("micro", "hour", "day")


def _movement(steps, observed, bin_offset):
    """Log rate of the observed increments only, over at most four hours.

    Counters reset at midnight. A first observation does not justify assuming
    that the person spent all preceding hours walking (or standing still).
    """
    t = np.arange(len(steps)) + bin_offset
    rate = np.full(len(t), np.nan, np.float32)
    seen = np.flatnonzero(observed)
    prev, current = seen[:-1], seen[1:]
    excess = steps[current] - steps[prev]
    delta = current - prev
    keep = (t[current] // 288 == t[prev] // 288) & (delta <= 48) & (excess >= 0)
    rate[current[keep]] = np.log1p(excess[keep] * 12 / delta[keep])
    return rate


def measure(micro, normalization, hour_offset=0):
    """Point measurements. Missing values remain NaN until masked reduction.

    Invert the training-only normalization up to its original clipping. Counts
    come from log1p. For one long pause, deduct its maximum from the sum of
    inter-key intervals. With multiple pauses that sum is not identifiable.
    """
    x = micro.reshape(-1, micro.shape[-1])
    center, scale = normalization

    def field(name):
        i = COL[name]
        return x[:, i] * scale[i] + center[i]

    def known(name):
        return x[:, COL[name] + D] > 0

    def count(name):
        return np.rint(np.maximum(0, np.expm1(field(name))))

    coverage = known("observed_session")
    session = coverage & (x[:, COL["observed_session"]] > 0) & known("key_count")
    n, edits, stops = map(count, ("key_count", "delete_count", "pause_count"))
    gaps = np.maximum(n - 1, 1)
    total = field("mean_interval") * gaps - field("max_interval") * (stops == 1)
    ms = 60000 * total / np.maximum(1, gaps - stops)
    pace = np.log(np.clip(ms, 35, 2000))
    usable = (
        session
        & known("mean_interval")
        & known("max_interval")
        & known("pause_count")
        & (stops <= 1)
        & (gaps - stops >= 2)
        & (ms > 0)
    )

    # The within-bin context age prevents counting carried-forward readings as new.
    recent = session & known("health_age") & (field("health_age") <= 1 / 12)
    step = np.expm1(field("steps")).clip(min=0)
    movement = _movement(step, recent & known("steps"), 12 * hour_offset)
    # Binary positive readings remain positive after centering and clipping,
    # even if undoing the z-score would return less than 0.5.
    door = known("door_open") & (x[:, COL["door_open"]] > 0)
    sine, cosine = field("hour_sin"), field("hour_cos")
    values = (
        np.where(usable, pace, np.nan),
        np.where(session & known("delete_count"), np.sqrt(edits / np.maximum(n, 1)), np.nan),
        np.where(session & known("pause_count"), np.sqrt(stops / gaps), np.nan),
        np.where(session, field("key_count"), np.nan),
        np.where(coverage, session, np.nan),
        movement,
        *(np.where(recent & known(k), field(k), np.nan) for k in ("steps", "stride", "speed")),
        *(np.where(known(k), x[:, COL[k]] > 0, np.nan) for k in ("door_open", "room_open")),
        np.where(session, sine, np.nan),
        np.where(session, cosine, np.nan),
        np.where(door, sine, np.nan),
        np.where(door, cosine, np.nan),
        np.where(recent & known("charging"), field("charging"), np.nan),
    )
    return np.stack(values, -1).astype(np.float32)


def summarize(x, width):
    """Reduce the preceding width bins at the end of *each* hour, counting valid events."""
    if len(x) % 12:
        raise ValueError("Only complete hours can be released")
    present = np.isfinite(x)
    end = np.arange(12, len(x) + 1, 12)
    start = np.maximum(0, end - width)

    def measured_sum(v):
        prefix = np.zeros((len(v) + 1, v.shape[1]), np.float64)
        np.cumsum(v, axis=0, dtype=np.float64, out=prefix[1:])
        return prefix[end] - prefix[start]

    count = measured_sum(present)
    total = measured_sum(np.where(present, x, 0))
    return np.where(count > 0, total / count.clip(min=1), np.nan).astype(np.float32)


def summary_views(x):
    return {"micro": x, "hour": summarize(x, 12), "day": summarize(x, 288)}


def _moments(x):
    good = np.isfinite(x)
    count = good.sum(0)
    y = np.where(good, x, 0)
    return count, y.sum(0, dtype=np.float64), np.square(y, dtype=np.float64).sum(0, dtype=np.float64)


def fit_baseline(x, hourly):
    """Estimate personal moments. Hourly moments shrink towards the same clock hour.

    The within-day bin and day views use the person's overall distribution,
    retaining time-of-use shifts and sparse activity outside normal hours.
    """
    n, s, squares = _moments(x)
    avg = s / np.maximum(1, n)
    std = np.sqrt((squares / np.maximum(1, n) - avg**2).clip(min=1e-10))
    fallback = np.stack((avg, std))
    if not hourly:
        return fallback.astype(np.float32)[None, :]
    table = []
    for h in range(24):
        obs, total, square = _moments(x[h::24])
        mu = (total + 20 * avg) / (obs + 20)
        moment = (square + 20 * (avg**2 + std**2)) / (obs + 20)
        table.append((mu, moment))
    table = np.array(table)
    estimates = []
    for k in range(168):
        obs, total, square = _moments(x[k::168])
        prior, second = table[k % 24]
        center = (total + 12 * prior) / (obs + 12)
        second = (square + 12 * second) / (obs + 12)
        sigma = np.sqrt((second - center**2).clip(min=1e-10))
        estimates.append((center, np.maximum(sigma, 0.30 * std)))
    return np.asarray(estimates, np.float32)


def standardize(x, baseline, offset=0):
    """Signed and two-sided deviations, accompanied by the presence flags."""
    if len(baseline) == 1:
        mean, sd = baseline[0]
    else:
        period = (np.arange(len(x)) + offset) % len(baseline)
        mean, sd = baseline[period, 0], baseline[period, 1]
    known = np.isfinite(x)
    value = np.where(known, (x - mean) / np.maximum(sd, 1e-5), 0).clip(-5, 5)
    return np.concatenate([value, np.abs(value), known], -1).astype(np.float32, copy=False)


def directory(root, part="prefix", condition="observed"):
    features_dir(root, part, condition)  # also validates the names
    return Path(root) / "rhythm" / VERSION / part / condition


def _signature(root, part, condition):
    prefix = features_dir(root)
    local = features_dir(root, part, condition)
    return dict(
        source=source_digest(("rhythm.py",)),
        prefix=digest(prefix / "manifest.json"),
        local=digest(local / "manifest.json"),
        version=VERSION,
        features=list(MEASURES),
        dim=DIM,
        split=part,
        condition=condition,
    )


def _open(folder, key):
    return np.load(folder / (key + ".npy"), mmap_mode="r", allow_pickle=False)


def build(root, part="prefix", condition="observed"):
    """Atomic, reusable cache. Inference cannot refit the training transform."""
    if part == "prefix" and condition != "observed":
        raise ValueError("Only observed prefix inputs are available for fitting")
    dest = directory(root, part, condition)
    dest.mkdir(parents=True, exist_ok=True)
    sig = _signature(root, part, condition)
    with (dest / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = dest / "manifest.json"
        if path.is_file():
            if read_json(path)["specification"] != sig:
                raise ValueError("Conflict in rhythm cache. Archive the old cache first")
            return dest
        if part != "prefix":
            build(root)
        hours = DEV_END if part == "prefix" else HOURS[part]
        normalizers = _open(features_dir(root), "stats")
        observed = _open(features_dir(root, part, condition), "micro")
        if part != "prefix":
            prior = _open(features_dir(root), "micro")
        buffers = {}
        for k in CHANNELS:
            shape = (len(PEOPLE), hours, *((12,) if k == "micro" else ()), DIM)
            buffers[k] = np.lib.format.open_memmap(dest / (k + ".partial"), "w+", np.float16, shape)
        moments = {k: [] for k in CHANNELS}
        for i, pid in enumerate(PEOPLE):
            series = observed[i]
            start, pad = 0, 0
            if part != "prefix":
                pad = 24 + 4  # rolling day plus maximum interval between two counter readings
                start = DEV_END - pad
                series = np.concatenate([prior[i, -pad:], series], axis=0)
            signals = summary_views(measure(series, normalizers[i, 0], start))
            for name, x in signals.items():
                rate = 12 if name == "micro" else 1
                if part == "prefix":
                    stats = fit_baseline(x[: FIT_END * rate], name == "hour")
                    moments[name].append(stats)
                else:
                    stats = _open(directory(root), name + "_stats")[i]
                z = standardize(x[pad * rate :], stats, (start + pad) * rate)
                buffers[name][i] = z.reshape(buffers[name][i].shape)
            print("rhythm", part, condition, pid, flush=True)
        files = {}
        for k in CHANNELS:
            buffers[k].flush()
            os.replace(dest / (k + ".partial"), dest / (k + ".npy"))
            files[k + ".npy"] = digest(dest / (k + ".npy"))
            if part == "prefix":
                name = k + "_stats.npy"
                np.save(dest / name, np.stack(moments[k]), allow_pickle=False)
                files[name] = digest(dest / name)
        write_json(path, dict(specification=sig, files=files), exclusive=True)
        return dest


def verify(root, part="prefix", condition="observed"):
    """Verify digests before adjudication and when copying trained bundles."""
    dest = directory(root, part, condition)
    meta = read_json(dest / "manifest.json")
    if meta["specification"] != _signature(root, part, condition):
        raise ValueError("Incompatible rhythm features")
    for name, sha in meta["files"].items():
        if digest(dest / name) != sha:
            raise ValueError(f"Corrupt rhythm cache: {name}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--part", default="prefix")
    p.add_argument("--condition", default="observed")
    args = p.parse_args()
    build(args.root, args.part, args.condition)
    verify(args.root, args.part, args.condition)


if __name__ == "__main__":
    main()
