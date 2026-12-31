"""M1 state and score histories. No label, other person or future observation is used."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch

from .. import score_history, trial
from ..network import torch_batch
from ..runtime import Engine
from ..windows import WindowBank

LAGS = {
    "daily": tuple(range(1, 9)),
    "offset": tuple(range(8, 58, 7)),
    "weekly": tuple(range(7, 57, 7)),
    "remote": tuple(range(35, 85, 7)),
}
PAST = 24 * max(map(max, LAGS.values()))
OMIT = {"minus_short": 0, "minus_medium": 1, "minus_long": 2}
EXTRA = {
    "history": 0,
    "scores": 6,
    "state": 96,
    **dict.fromkeys(LAGS, 288),
    **dict.fromkeys(OMIT, 224),
}
RULES = ("raw", *EXTRA)


class Record(NamedTuple):
    prob: np.ndarray
    state: np.ndarray

    def take(self, i, j=None):
        return Record(self.prob[:, i:j], self.state[:, i:j])

    def extend(self, other):
        return Record(
            *(np.concatenate((a, b), axis=1) for a, b in zip(self, other, strict=True))
        )


def statistical(signals):
    parts = []
    for strip in signals:
        z, _, present = np.split(strip, 3, axis=2)
        if z.shape[-1] != 16 or np.any((present == 0) & (z != 0)):
            raise ValueError("Expected masked rhythm deviations")
        mu = z.sum(1) / np.maximum(1, present.sum(1))
        parts.append(np.concatenate([mu, np.abs(mu)], axis=1))
    return np.stack(parts, axis=1)


@torch.inference_mode()
def capture(engine, bank, codes):
    if codes.ndim != 2 or np.any(np.diff(codes, axis=1) != 1):
        raise ValueError("Need contiguous personal hours")
    rows = []
    scores = []
    if engine.statistical:
        scores.append(engine.predict(bank, codes=codes)[0]["prob"])
    for i in range(0, codes.size, 512):
        batch = bank.input(codes.ravel()[i : i + 512])
        if engine.statistical:
            rows.append(statistical(batch["signals"]))
        else:
            obs = torch_batch(batch)
            model = engine.state
            taps = model.encode(obs["x"], obs["person"], obs["phase"], obs["signals"])
            rows.append(taps.numpy())
            out = model.heads(obs, taps)
            scores.append(torch.sigmoid(out["logits"]).numpy())
    result = Record(
        np.concatenate(scores).reshape(*codes.shape, 3),
        np.concatenate(rows).reshape(*codes.shape, 3, 32),
    )
    if not all(np.isfinite(a).all() for a in result):
        raise ValueError("Invalid M1 state or score")
    return result


def open_model(root, key):
    method, seed = key
    loc = trial.experiment_folder(root, "r39", method, seed)
    engine = Engine(loc)
    if (
        engine.method != method
        or engine.windows.steps != (12, 24, 28)
        or engine.spec["variant"] != "r39"
    ):
        raise ValueError("Wrong base model")
    return engine, WindowBank(root, engine.windows)


def past_average(x, shifts):
    """The first PAST hours are strictly before the interval being represented."""
    if (
        x.ndim < 3
        or x.shape[1] <= PAST
        or not shifts
        or min(shifts) < 1
        or max(shifts) * 24 > PAST
    ):
        raise ValueError("Require positive, available past-day offsets")
    result = np.zeros_like(x[:, PAST:], dtype=np.float64)
    for step in shifts:
        gap = 24 * step
        result += x[:, PAST - gap : -gap]
    return result / len(shifts)


def details(record, key):
    """The same 8 past samples per comparison, no time-of-week wrap-around."""
    if key not in EXTRA or record.state.shape != (*record.prob.shape, 32):
        raise ValueError("Unsupported M1 representation")
    if key == "history":
        return None
    if key == "scores":
        x = score_history.logits(record.prob)
        diff = x[:, PAST:] - past_average(x, LAGS["weekly"])
        return np.concatenate((diff, np.abs(diff)), axis=2)
    x = record.state
    raw = x[:, PAST:].astype(np.float64)
    if key == "state":
        return raw.reshape(*raw.shape[:2], -1)
    shifts = LAGS["weekly" if key in OMIT else key]
    delta = raw - past_average(x, shifts)
    if key in OMIT:
        delta = np.delete(delta, OMIT[key], axis=2)
    return np.concatenate([raw, delta, np.abs(delta)], axis=2).reshape(
        *raw.shape[:2], -1
    )
