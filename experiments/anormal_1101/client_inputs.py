"""Two post-training availability changes at the observation boundary.

No labels, predictions or simulator state enter this module. The original
feature stores are read-only. Only the chosen target period is perturbed.
"""

from __future__ import annotations

import copy
from datetime import date, timedelta

import numpy as np

from . import rhythm
from .aggregate import reduce_observations, transform
from .answers import KINDS, causal_histories
from .client_policy import visible_questions
from .common import PEOPLE, PREFIX, corpus, load_npz
from .encode import text_map
from .features import COL, D, hours_to_features, join_streams
from .prepare import PAD_HOURS, features_dir, join_questions, tail_stream
from .sensors import SENSOR_OFFSET
from .windows import RANGES, pooled_lookback, pooled_views

FACTORS = {
    "observed": (False, False),
    "prompts": (True, False),
    "pulse": (False, True),
    "both": (True, True),
}


def read_array(folder, name):
    return np.load(folder / (name + ".npy"), mmap_mode="r", allow_pickle=False)


def restrict_pulses(stream, first):
    """Keep existing pulses in bins with typing, irrespective of session arrival.

    The simulated device is already in use before the pulse. Do not condition
    retention on a response, receipt latency, or any later sensor value.
    """
    beats = stream["heartbeat"]
    if not 0 <= first < len(beats):
        raise ValueError("Invalid first bin")
    if np.any(stream["end_offset"] + 2 < SENSOR_OFFSET):
        raise ValueError("Session opening before the heartbeat is not guaranteed")
    keep = np.arange(len(beats)) < first
    keep[stream["session_bin"]] = True
    return dict(stream, heartbeat=np.where(keep, beats, -1))


def restrict_history(questions, first, stop):
    """Only displayed questions can contribute answers after the cutoff."""
    active = questions["hour"] >= first
    schedule = {k: questions[k][active] for k in ("hour", "shift", "kind")}
    show = np.ones(len(active), bool)
    show[active] = visible_questions(schedule)
    valid = questions["response_s"] >= 0
    counts = {
        "opportunities": int(active.sum()),
        "displayed": int((active & show).sum()),
        "answers": int((active & valid).sum()),
        "retained": int((active & show & valid).sum()),
    }
    for i, name in enumerate(KINDS):
        mask = active & valid & (questions["kind"] == i)
        counts["answers_" + name] = int(mask.sum())
        counts["retained_" + name] = int((mask & show).sum())
    q = {k: a[show] for k, a in questions.items()}
    return causal_histories(q, stop)[first:], counts


def streams(root, pid, part):
    if part == "dev":
        inputs = load_npz(corpus(root, pid, "2033") / "stream.npz")
        return inputs, date(2033, 1, 1), 181 * 24
    if part != "test":
        raise ValueError("Only development and primary test are registered")
    last = tail_stream(load_npz(corpus(root, pid, "2033") / "stream.npz"))
    current = load_npz(corpus(root, pid, part) / "stream.npz")
    return (
        join_streams([last, current]),
        date(2034, 1, 1) - timedelta(hours=PAD_HOURS),
        PAD_HOURS,
    )


def alternative(root, pid, part, vectors):
    first, stop = RANGES[part]
    years = PREFIX if part == "dev" else (*PREFIX, part)
    q = join_questions(
        [(y, load_npz(corpus(root, pid, y) / "answers.npz")) for y in years]
    )
    updated, counts = restrict_history(q, first, stop)
    source, start, skip = streams(root, pid, part)
    sparse = restrict_pulses(source, skip * 12)
    for data, key in ((source, "heartbeat"), (sparse, "remaining")):
        counts[key] = int((data["heartbeat"][skip * 12 :] >= 0).sum())
    raw = hours_to_features(sparse, start, vectors)
    hourly = reduce_observations(raw)
    daily = reduce_observations(hourly, 24)
    i = PEOPLE.index(pid)
    stats = read_array(features_dir(root), "stats")[i]
    views = {
        k: transform(x[skip:], st)
        for k, x, st in zip(rhythm.CHANNELS, (raw, hourly, daily), stats, strict=True)
    }
    if views["micro"].shape[0] != stop - first:
        raise ValueError("Incomplete target interval")
    # The pulse affects presence masks and measured zero counts. It cannot
    # change text, sensors, actual non-empty sessions, or their raw timing.
    unchanged = np.ones(views["micro"].shape[-1], bool)
    for field in (
        "heartbeat_age",
        "collection_enabled",
        "key_count",
        "delete_count",
        "observed_session",
        "commit_chars",
    ):
        unchanged[[COL[field], D + COL[field]]] = False
    path = features_dir(root, "prefix" if part == "dev" else part)
    for key, value in views.items():
        old = read_array(path, key)[i, -(stop - first) :]
        np.testing.assert_allclose(
            old[..., unchanged], value[..., unchanged], rtol=0, atol=1e-6
        )
        if key == "micro":
            event = COL["observed_session"]
            for z, label in ((old, "covered"), (value, "covered_remaining")):
                counts[label] = int((z[..., event + D] > 0).sum())
            np.testing.assert_array_equal(old[..., event] > 0, value[..., event] > 0)
    # Match rhythm.build with the original counter warm-up, matched weekday
    # baseline and precision. Day signals are pooled *after* re-centering.
    pad = 24 + 4
    prior = read_array(features_dir(root), "micro")[i, first - pad : first]
    series = np.concatenate([prior, views["micro"]])
    signals = rhythm.measure(series, stats[0], first - pad)
    for name, arr, rate in (
        ("micro", signals, 12),
        ("hour", rhythm.summarize(signals, 12), 1),
    ):
        baseline = read_array(rhythm.directory(root), name + "_stats")[i]
        dev = rhythm.standardize(arr[pad * rate :], baseline, first * rate)
        views["signals_" + name] = dev.astype(np.float16).reshape(
            stop - first, *((12,) if rate == 12 else ()), rhythm.DIM
        )
    views["history"] = updated
    return views, dict(person=pid, bins=(stop - first) * 12, **counts)


def inputs(root, part):
    vectors = text_map(root, finals=part == "test")
    arrays, records = {}, []
    for i, pid in enumerate(PEOPLE):
        person, row = alternative(root, pid, part, vectors)
        for k, v in person.items():
            if i == 0:
                arrays[k] = np.empty((len(PEOPLE), *v.shape), v.dtype)
            arrays[k][i] = v
        records.append(row)
    return arrays, records


def period_bank(bank, part, fields=None):
    """Slice the original period, retaining *only* the necessary prior observations."""
    start, stop = RANGES[part]
    n = stop - start
    w = bank.windows
    if w.residual or w.micro_hours != 1 or w.fixed_day or not w.pooled:
        raise ValueError("Unregistered clock for the client supplement")
    past = features_dir(bank.root)
    view = copy.copy(bank)
    view.part, view.base = part, start
    pad = view.pad = max(int(bank.offset_h.max()), int(bank.offset_d.max()), 1)
    if fields is None:
        fields = {
            "micro": bank.micro[:, -n:],
            "signals_micro": bank.rhythm["micro"][:, -n:],
            "signals_hour": read_array(rhythm.directory(bank.root, bank.part), "hour")[
                :, -n:
            ],
            **{k: bank.source[k][:, -n:] for k in ("hour", "day")},
        }
    view.micro = fields["micro"]
    view.history = bank.history[:, -n:]
    view.phase = bank.phase[-n:]
    for k in ("fresh", "condition_mask", "visibility"):
        setattr(view, k, getattr(bank, k)[:, -n:])
    view.source = {}
    for name in ("hour", "day"):
        prior = read_array(past, name)[:, start - pad : start]
        view.source[name] = np.concatenate([prior, fields[name]], 1)
    length = pad + pooled_lookback(w)
    prior = read_array(rhythm.directory(bank.root), "hour")[:, start - length : start]
    if prior.shape[1] != length:
        raise ValueError("Insufficient prefix for rolling references")
    hour, day = pooled_views(
        np.concatenate([prior, fields["signals_hour"]], 1), w, pad + n
    )
    view.rhythm = {"micro": fields["signals_micro"], "hour": hour, "day": day}
    return view


def conditions(bank, part, fields):
    """The same factor combination is used for every seed and every method."""
    plain = period_bank(bank, part)
    ids = bank.positions(part)
    sample = ids[
        :, np.unique(np.r_[0:25, 168, np.arange(0, ids.shape[1], 167), -1])
    ].ravel()
    old, new = bank.input(sample), plain.input(sample)
    for key in old:
        if key in ("x", "signals"):
            for a, b in zip(old[key], new[key], strict=True):
                np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_array_equal(old[key], new[key])
    sparse = period_bank(bank, part, fields)
    out = {}
    for name, (prompts, pulse) in FACTORS.items():
        view = copy.copy(sparse if pulse else plain)
        if prompts:
            view.history = fields["history"]
        out[name] = view
    return out
