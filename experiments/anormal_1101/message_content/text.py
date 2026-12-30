"""J1 observation transformations. No labels, other people's histories or future means."""

from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np

from research.data import TEXT_DIM

from ..aggregate import _rolling_sum
from ..common import FIT_END, HOURS, PREFIX, corpus, load_npz

HISTORY = 56
TYPES = ("sentence", "identity", "blank", "person", "clock")
GROUPS = ("absent", "own", "other", "new", "mixed")


def received(stream):
    """Release a non-empty commit only when its entire session arrived by the hour edge."""
    bins = stream["session_bin"].astype(np.int64)
    if len(bins) > 1 and (np.diff(bins) <= 0).any():
        raise ValueError("Need distinct, ordered message bins")
    if len(bins) and bins[0] < 0:
        raise ValueError("Negative event time")
    arrival = (bins + 1) * 300 - stream["end_offset"] + stream["receipt_lag"]
    use = (arrival <= (bins // 12 + 1) * 3600) & (stream["text"] != "")
    return bins[use], stream["text"][use]


def commits(root, pid):
    start = 0
    times, words = [], []
    for year in PREFIX:
        bins, text = received(load_npz(corpus(root, pid, year) / "stream.npz"))
        if len(bins) and bins[-1] >= HOURS[year] * 12:
            raise ValueError("Out of period commit")
        times.append(bins + start * 12)
        words.append(text)
        start += HOURS[year]
    return np.concatenate(times), np.concatenate(words)


def random_id(word):
    """Word identity is stable even if the corpus, person or observation order changes."""
    if not word:
        raise ValueError("No ID for an empty commit")
    seed = int.from_bytes(
        hashlib.sha256(("1101-J1:" + word).encode()).digest()[:16], "little"
    )
    x = np.random.Generator(np.random.PCG64(seed)).standard_normal(TEXT_DIM)
    return (x / np.linalg.norm(x)).astype(np.float32)


def _preceding(v, n):
    """Totals over the past n rows before each row, with optional trailing dimensions."""
    total = np.zeros((len(v) + 1, *v.shape[1:]), dtype=np.float64)
    np.cumsum(v, axis=0, dtype=np.float64, out=total[1:])
    return total[:-1] - total[np.maximum(0, np.arange(len(v)) - n)]


def centers(hours, v):
    """Each human gets a separate call. The summaries use whole completed hours."""
    if v.shape != (len(hours), TEXT_DIM) or not np.isfinite(v).all():
        raise ValueError("Mismatched sentence array")
    if not len(hours):
        return v.copy(), v.copy()
    if np.any(hours < 0) or np.any(np.diff(hours) < 0):
        raise ValueError("Need ordered nonnegative hours")
    totals = np.zeros(((int(hours[-1]) // 24 + 1) * 24, TEXT_DIM + 1), dtype=np.float64)
    np.add.at(totals[:, :-1], hours, v)
    np.add.at(totals[:, -1], hours, 1)
    prior = _preceding(totals, HISTORY * 24)[hours]
    avg = prior[:, :-1] / np.maximum(1, prior[:, -1:])
    same = _preceding(totals.reshape(-1, 24, TEXT_DIM + 1), HISTORY).reshape(
        totals.shape
    )[hours]
    matched = (same[:, :-1] + 8 * avg) / (same[:, -1:] + 8)
    return avg, matched


def departure(v, m):
    difference = v - m
    return (
        difference / np.maximum(1e-6, np.linalg.norm(difference, axis=1, keepdims=True))
    ).astype(np.float32)


def variants(bins, words, lookup, identities):
    v = np.stack([lookup[w] for w in words])
    avg, same = centers(bins // 12, v)
    yield "sentence", v
    yield "identity", np.stack([identities[w] for w in words])
    yield "person", departure(v, avg)
    yield "clock", departure(v, same)


def views(bins, v, hours):
    """The same three text aggregations as the full sensor pipeline. No re-encoding."""
    micro = np.zeros((hours, 12, TEXT_DIM), dtype=np.float32)
    micro.reshape(-1, TEXT_DIM)[bins] = v
    count = np.bincount(bins // 12, minlength=hours).astype(np.float32)[:, None]
    hour = micro.sum(1) / np.maximum(count, 1)
    day = _rolling_sum(hour, 24) / np.maximum(
        _rolling_sum((count > 0).astype(np.float32), 24), 1
    )
    for a in (micro, hour, day):
        a *= np.sqrt(TEXT_DIM)
    return micro, hour, day


def training_set(record):
    bins, words = record
    return set(words[bins < FIT_END * 12])


def groups(bins, words, own, anyone, hours):
    """Analysis only. Classify a whole hour as mixed if its commits span categories."""
    if not own.issubset(anyone):
        raise ValueError("Training reference excludes own messages")
    labels = np.zeros(hours, np.uint8)
    seen = Counter()
    for t, w in zip(bins // 12, words, strict=True):
        category = 1 if w in own else 2 if w in anyone else 3
        if labels[t] and labels[t] != category:
            labels[t] = 4
        else:
            labels[t] = category
        seen[GROUPS[category]] += 1
    return labels, seen
