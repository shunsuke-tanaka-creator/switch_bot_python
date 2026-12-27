"""Common evaluation clocks, sample indices and strictly past multi-rate feature windows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from research.data import TEXT_DIM

from .answers import AXES
from .common import (
    CAL_END,
    DEV_END,
    FINALS,
    FIT_END,
    HOURS,
    PEOPLE,
    PREFIX,
    WARMUP,
    corpus,
    load_npz,
    read_json,
)
from .features import COL, D
from .prepare import features_dir, join_questions, questionnaire_targets

RANGES = {
    "train": (WARMUP, FIT_END),
    "cal": (FIT_END, CAL_END),
    "dev": (CAL_END, DEV_END),
    **{part: (DEV_END, DEV_END + HOURS[part]) for part in FINALS},
}


@dataclass(frozen=True)
class Windows:
    """All models receive the SAME three ordered series and known calendar phase."""

    hours: int = 24
    days: int = 28
    annual: bool = False
    residual: bool = False
    text: bool = True
    history: bool = True
    rhythm: bool = False
    pooled: bool = False
    micro_hours: int = 1

    def __post_init__(self):
        if (
            self.hours < 1
            or self.days < 1
            or not 1 <= self.micro_hours <= WARMUP
            or (self.pooled and not self.rhythm)
        ):
            raise ValueError("Positive window sizes and available rhythm summaries are required")

    def offsets(self):
        daily = np.arange(self.days - 1, -1, -1, dtype=np.int32) * 24
        if self.annual:
            # Same weekday in the previous year, then thinning by whole weeks.
            # Missing early historical positions stay zero; no wrap-around.
            distant = np.array([378, 371, 364, 357, 350, 294, 238, 182, 140, 112, 84, 70, 56, 49, 42, 35])
            daily = np.r_[distant[distant >= self.days] * 24, daily]
        return np.arange(self.hours - 1, -1, -1, dtype=np.int32), daily

    @property
    def steps(self):
        h, d = self.offsets()
        return (12 * self.micro_hours, len(h), len(d))


def ids_for(part):
    start, stop = RANGES[part]
    return np.arange(start, stop, dtype=np.int64)[None, :] + np.arange(len(PEOPLE))[:, None] * 100_000


def unpack(codes):
    return np.divmod(codes, 100_000)


def _open(path, name):
    return np.load(path / (name + ".npy"), mmap_mode="r", allow_pickle=False)


def recent_bins(data, previous, person, time, length):
    """Complete, already released hours. Expected shape P × hours × 12 × features."""
    if length == 1:
        return data[person, time]
    steps = time[:, None] - np.arange(length - 1, -1, -1)
    recent = data[person[:, None], np.maximum(0, steps)]
    start = steps < 0
    if start.any():
        if previous is None:
            recent[start] = 0
        else:
            rows, cols = np.where(start)
            recent[rows, cols] = previous[person[rows], steps[rows, cols]]
    return recent.reshape(len(person), -1, data.shape[-1])


class WindowBank:
    """Share read-only observation arrays between fits. Targets are held separately."""

    def __init__(self, root, windows=Windows(), part="prefix", condition="observed"):
        self.root = Path(root)
        self.windows = windows
        self.part = part
        self.condition = condition
        self.offset_h, self.offset_d = windows.offsets()
        prefix = features_dir(root)
        self.catalog = read_json(prefix / "catalog.json")
        self.counts = np.array([[len(self.catalog[pid][axis]) for axis in AXES] for pid in PEOPLE])
        self.day_counts = np.zeros((len(PEOPLE), 2, self.counts.max()), dtype=np.int64)
        for i, pid in enumerate(PEOPLE):
            for k, axis in enumerate(AXES):
                self.day_counts[i, k, : self.counts[i, k]] = list(self.catalog[pid][axis].values())
        path = features_dir(root, part, condition)
        self.micro = _open(path, "micro")
        self.history = _open(path, "history")
        self.fresh = _open(path, "fresh")
        self.visibility = _open(path, "visibility")
        self.base = 0 if part == "prefix" else DEV_END
        # Only hourly and daily streams require a suffix from the prior years at inference.
        self.pad = 0 if not self.base else max(int(self.offset_h.max()), int(self.offset_d.max()), 1)
        self.source = {}
        for k in ("hour", "day"):
            source = _open(path, k)
            if self.pad or windows.residual:
                prior = _open(prefix, k) if self.pad else None
                if self.pad:
                    needed = self.pad + (24 * 7 * 12 if windows.residual else 0)
                    source = np.concatenate([prior[:, -needed:], source], axis=1)
                if windows.residual:
                    source = deviation(source, daily=k == "day")
                if self.pad:
                    source = source[:, -(self.pad + HOURS[part]) :]
            self.source[k] = source
        self.rhythm = {}
        if windows.rhythm:
            from .rhythm import build, directory

            here = build(root, part, condition)
            self.rhythm["micro"] = _open(here, "micro")
            for k in ("hour", "day"):
                channel = _open(here, k)
                if self.pad:
                    past = _open(directory(root), k)
                    channel = np.concatenate([past[:, -self.pad :], channel], axis=1)
                self.rhythm[k] = channel
            if windows.pooled:
                h = self.rhythm["hour"]
                # Extra observations before the oldest possible daily window are
                # needed at the first 23 clocks of the new partition.
                if self.pad:
                    extra = _open(directory(root), "hour")[:, -self.pad - 23 : -self.pad]
                    h = np.concatenate([extra, h], axis=1)
                self.rhythm["day"] = pooled_innovations(h)[:, -self.rhythm["hour"].shape[1] :]
        self.preceding = {}
        if self.base and windows.micro_hours > 1:
            previous = windows.micro_hours - 1
            self.preceding["x"] = _open(prefix, "micro")[:, -previous:]
            if windows.rhythm:
                self.preceding["signals"] = _open(directory(root), "micro")[:, -previous:]
        self.phase = _open(path, "phase")
        self.condition_mask = _open(path, "stress")

    def input(self, codes):
        person, hour = unpack(codes)
        t = hour - self.base
        if (t < 0).any() or (t >= self.micro.shape[1]).any():
            raise IndexError("Input timestamps outside this partition")
        length = self.windows.micro_hours
        states = [recent_bins(self.micro, self.preceding.get("x"), person, t, length)]
        signals = []
        if self.rhythm:
            v = recent_bins(self.rhythm["micro"], self.preceding.get("signals"), person, t, length)
            signals.append(v.astype(np.float32))
        for k, lag in (("hour", self.offset_h), ("day", self.offset_d)):
            times = (t + self.pad)[:, None] - lag
            strip = self.source[k][person[:, None], np.maximum(0, times)]
            if times.min() < 0:
                strip[times < 0] = 0
            states.append(strip)
            if self.rhythm:
                view = self.rhythm[k][person[:, None], np.maximum(0, times)].astype(np.float32)
                if times.min() < 0:
                    view[times < 0] = 0
                signals.append(view)
        if not self.windows.text:
            for view in states:
                view[..., -TEXT_DIM:] = 0
                for field in ("text_chars", "commit_chars"):
                    view[..., [COL[field], D + COL[field]]] = 0
        history = self.history[person, t]
        if not self.windows.history:
            history.fill(0)
            history.reshape(len(t), 2, 4, 10)[..., :5] = 3
        phase = self.phase[t]
        if not self.windows.annual:
            phase.fill(0)
        result = dict(x=tuple(states), person=person, history=history, phase=phase)
        if signals:
            result["signals"] = tuple(signals)
        return result

    def supervise(self, codes):
        """Reconstruction/next targets cannot cross the training boundary."""
        person, hour = unpack(codes)
        if self.base or np.max(hour) >= FIT_END:
            raise ValueError("Learning may only use training data")
        stop = np.minimum(hour + 1, FIT_END - 1)
        future = self.source["hour"][person, stop]
        mask = future[:, D : 2 * D] > 0
        mask[hour + 1 >= FIT_END] = False
        if not self.windows.text:
            mask[:, [COL["commit_chars"], COL["text_chars"]]] = False
        return future, mask

    def positions(self, part):
        if (self.base and part != self.part) or (not self.base and part in FINALS):
            raise ValueError("Invalid split")
        return ids_for(part)


def pooled_innovations(signals):
    """Rolling daily sums of signed hourly departures from matched personal baselines.

    Unit-variance independent deviations would have unit variance after division
    by sqrt(n). This is a feature transform, not a normality or independence
    assumption for inference. Magnitudes saturate to limit isolated shocks.
    """
    n = signals.shape[-1] // 3
    result = np.empty_like(signals)
    for i, x in enumerate(signals):
        end = np.arange(1, len(x) + 1)
        start = np.maximum(end - 24, 0)

        def accum(values):
            total = np.zeros((len(values) + 1, n), np.float64)
            np.cumsum(values, axis=0, dtype=np.float64, out=total[1:])
            return total[end] - total[start]

        valid = x[:, 2 * n :] > 0
        count = accum(valid)
        total = accum(np.where(valid, x[:, :n], 0))
        z = np.clip(total / np.sqrt(count.clip(min=1)), -5, 5)
        result[i, :, :n] = z
        result[i, :, n : 2 * n] = np.abs(z)
        result[i, :, 2 * n :] = count > 0
    return result


def deviation(x, daily):
    """Personal residuals against *past* matched contexts, preserving the masks.

    The original normalized values remain available where there is insufficient history.
    The training mean/SD remain fixed. Reference counts are based on observed dimensions.
    """
    out = x.copy()
    step = 24 if daily else 24 * 7
    offsets = (14, 21, 28, 35, 42, 56, 63, 77, 84) if daily else tuple(range(1, 13))
    fields = [
        COL[v]
        for v in (
            "key_count",
            "delete_count",
            "commit_chars",
            "pause_count",
            "mean_interval",
            "max_interval",
            "steps",
            "distance",
            "energy",
            "speed",
            "observed_session",
            "door_open",
            "room_open",
            "flights",
            "battery",
            "charging",
            "asymmetry",
        )
    ]
    for i in range(len(x)):
        values = x[i][:, fields]
        known = x[i][:, np.array(fields) + D] > 0
        den = np.zeros_like(values)
        cumulative = np.zeros_like(values)
        for k in offsets:
            n = k * step
            cumulative[n:] += values[:-n] * known[:-n]
            den[n:] += known[:-n]
        delta = np.where(known & (den >= 3), cumulative / np.maximum(1, den), 0)
        out[i][:, fields] = np.clip(values - delta, -7, 7)
    return out


def targets(root, part, catalog):
    """Read just one scoring/learning interval. Final predictions can be made without this call."""
    lo, hi = RANGES[part]
    files = (part,) if part in FINALS else (PREFIX[:2] if part == "train" else PREFIX[2:])
    origin = DEV_END if part in FINALS else (0 if part == "train" else FIT_END)
    output = []
    for pid in PEOPLE:
        blocks = [corpus(root, pid, s) for s in files]
        truth = []
        for folder in blocks:
            with np.load(folder / "truth.npz", allow_pickle=False) as z:
                truth.append(z["y"])
        questions = join_questions(
            [(s, load_npz(folder / "answers.npz")) for s, folder in zip(files, blocks)]
        )
        n = sum(map(len, truth))
        ema, ids = questionnaire_targets(
            questions, n, catalog[pid], cutoff=hi - origin if part not in FINALS else None
        )
        sl = slice(lo - origin, hi - origin)
        output.append((np.concatenate(truth)[sl], ema[sl], ids[sl]))
    return {k: np.stack(v) for k, v in zip(("y", "ema", "ids"), zip(*output))}


def batch_targets(values, codes):
    subject, t = unpack(codes)
    return {k: array[subject, t - WARMUP] for k, array in values.items()}
