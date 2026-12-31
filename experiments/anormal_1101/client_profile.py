"""Transport only the training normalization and causal tail between partitions.

This avoids distributing a second multi-gigabyte feature cache. The reader
can reconstruct the aligned inputs directly from the released dataset.
"""

from __future__ import annotations

import copy

import numpy as np

from . import rhythm
from .aggregate import reduce_observations, transform
from .answers import AXES, causal_histories
from .client_inputs import read_array, restrict_pulses, streams
from .client_train import reduced
from .common import (
    DEV_END,
    FIT_END,
    PEOPLE,
    PREFIX,
    corpus,
    load_npz,
)
from .encode import text_map
from .features import hours_to_features
from .prepare import features_dir, join_questions
from .windows import RANGES, Windows, pooled_lookback, pooled_views

CLOCKS = Windows(pooled=True, rhythm=True, anchor_gap=1)
PAD = max(int(k.max()) for k in CLOCKS.offsets())
WARM = 24 + 4


def tail(path, endpoint=DEV_END):
    """Sufficient warm-up for each of the three clocks, ending strictly before evaluation."""
    if endpoint < FIT_END:
        raise ValueError("The normalizers include the whole training interval")
    f, r = features_dir(path), rhythm.directory(path)
    return {
        "stats": read_array(f, "stats"),
        "micro_stats": read_array(r, "micro_stats"),
        "hour_stats": read_array(r, "hour_stats"),
        "micro": read_array(f, "micro")[:, endpoint - WARM : endpoint],
        "hour": read_array(f, "hour")[:, endpoint - PAD : endpoint],
        "day": read_array(f, "day")[:, endpoint - PAD : endpoint],
        "signals_hour": read_array(r, "hour")[
            :, endpoint - PAD - pooled_lookback(CLOCKS) : endpoint
        ],
        "endpoint": np.asarray(endpoint),
    }


def make_views(root, pid, part, state, vectors):
    """Produce evaluation inputs only. No access to the evaluation truth or scores."""
    first, stop = RANGES[part]
    hours = stop - first
    if int(state["endpoint"]) != first:
        raise ValueError("Profile cutoff does not match the evaluation clock")
    i = PEOPLE.index(pid)
    years = PREFIX if part == "dev" else (*PREFIX, part)
    rows = [(y, load_npz(corpus(root, pid, y) / "answers.npz")) for y in years]
    q = join_questions(list(reduced(rows)))
    views = {"history": causal_histories(q, stop)[first:]}
    source, start, skip = streams(root, pid, part)
    sparse = restrict_pulses(source, 0)
    raw = hours_to_features(sparse, start, vectors)
    hour = reduce_observations(raw)
    day = reduce_observations(hour, 24)
    stats = state["stats"][i]
    for name, arr, scaling in zip(
        rhythm.CHANNELS, (raw, hour, day), stats, strict=True
    ):
        views[name] = transform(arr[skip:], scaling)
    history = np.concatenate([state["micro"][i], views["micro"]])
    series = rhythm.measure(history, stats[0], first - WARM)
    for name, x, rate in (
        ("micro", series, 12),
        ("hour", rhythm.summarize(series, 12), 1),
    ):
        z = rhythm.standardize(
            x[WARM * rate :], state[name + "_stats"][i], first * rate
        )
        views["signals_" + name] = z.astype(np.float16).reshape(
            hours, *((12,) if rate == 12 else ()), rhythm.DIM
        )
    return views


def aligned_bank(bank, part, state):
    """Use the original ID dictionary in this view. A second copy serves the matched fit."""
    if bank.windows != CLOCKS or part not in ("dev", "test"):
        raise ValueError("Only r39 is registered for this comparison")
    first, stop = RANGES[part]
    if bank.base not in (0, first) or bank.micro.shape[1] != stop - bank.base:
        raise ValueError("Bank is not aligned with the evaluation period")
    vectors = text_map(bank.root, finals=part == "test")
    fields = {}
    for i, pid in enumerate(PEOPLE):
        person = make_views(bank.root, pid, part, state, vectors)
        for k, x in person.items():
            if i == 0:
                fields[k] = np.empty((len(PEOPLE), *x.shape), x.dtype)
            fields[k][i] = x
    n = stop - first
    view = copy.copy(bank)
    view.part, view.base, view.pad = part, first, PAD
    view.micro, view.history = fields["micro"], fields["history"]
    view.phase = bank.phase[-n:]
    for k in ("fresh", "condition_mask", "visibility"):
        setattr(view, k, getattr(bank, k)[:, -n:])
    view.source = {k: np.concatenate([state[k], fields[k]], 1) for k in ("hour", "day")}
    h = np.concatenate([state["signals_hour"], fields["signals_hour"]], 1)
    hour, day = pooled_views(h, bank.windows, PAD + n)
    view.rhythm = {"micro": fields["signals_micro"], "hour": hour, "day": day}
    return view


def with_catalog(bank, catalog):
    """Use only confirmations seen during training by the corresponding detector."""
    view = copy.copy(bank)
    view.catalog = catalog
    view.counts = np.asarray([[len(catalog[p][k]) for k in AXES] for p in PEOPLE])
    view.day_counts = np.zeros((len(PEOPLE), 2, view.counts.max()), np.int64)
    for i, pid in enumerate(PEOPLE):
        for k, axis in enumerate(AXES):
            mapping = catalog[pid][axis]
            view.day_counts[i, k, : len(mapping)] = list(mapping.values())
    return view


def check_tail(root):
    """Hold out the last six months of prefix observations to audit the exact input reconstruction."""
    from .client_train import DIR
    from .windows import WindowBank

    original = WindowBank(root, CLOCKS)
    training = WindowBank(root / DIR, CLOCKS)
    view = aligned_bank(original, "dev", tail(root / DIR, RANGES["dev"][0]))
    view = with_catalog(view, training.catalog)
    np.testing.assert_array_equal(view.day_counts, training.day_counts)
    n = view.micro.shape[1]
    errors = {}
    for name, a, b in [
        ("history", view.history, training.history[:, -n:]),
        ("micro", view.micro, training.micro[:, -n:]),
        ("hour", view.source["hour"], training.source["hour"][:, -(n + PAD) :]),
        ("day", view.source["day"], training.source["day"][:, -(n + PAD) :]),
        ("signals_micro", view.rhythm["micro"], training.rhythm["micro"][:, -n:]),
        ("signals_hour", view.rhythm["hour"], training.rhythm["hour"][:, -(n + PAD) :]),
        ("signals_day", view.rhythm["day"], training.rhythm["day"][:, -(n + PAD) :]),
    ]:
        delta = 0.0
        for x, y in zip(a, b, strict=True):
            delta = max(delta, float(np.max(np.abs(x - y))))
            np.testing.assert_allclose(x, y, atol=1e-6, rtol=0)
        errors[name] = delta
    return errors
