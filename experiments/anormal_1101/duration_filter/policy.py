"""Estimate the observation update on Q1, then select gain and threshold on Q2."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit

from .. import score_history as prior
from ..metrics import choose_thresholds, confusions, statistics
from .forward import GAINS, carry

RULES = ("raw", "history", "repeat", "innovation", "age", "blend")


def fit_heads(p, y, fixed):
    z = prior.logits(p)
    if z.shape != y.shape or y.dtype != bool or z.shape[1] != prior.FIRST:
        raise ValueError("Use only the first calibration quarter")
    center, scale = fixed["center"], fixed["scale"]
    np.testing.assert_allclose(z.mean((0, 1)), center, rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        np.maximum(z.std((0, 1)), 0.01), scale, rtol=0, atol=1e-9
    )
    x = prior.history((z - center) / scale).reshape(-1, 27)

    def fit(values):
        v = np.ascontiguousarray(values)
        return [prior.logistic(v, y[:, :, j].ravel()) for j in range(3)]

    return {
        "center": center,
        "scale": scale,
        "current": fit(x[:, :3]),
        "past": fit(x[:, 3:]),
        "full": fixed["weights"]["personal"],
        "base_logit": logit(y.mean((0, 1))).tolist(),
    }


def margins(values, heads):
    if len(heads) != 3:
        raise ValueError("Need one logistic regression per scale")
    x = np.ascontiguousarray(values)
    return np.column_stack(
        [x @ np.asarray(h["coef"][:-1]) + h["coef"][-1] for h in heads]
    )


def candidate_scores(p, model, laws):
    """Only scores enter this function. Every series starts at an empty history."""
    z = (prior.logits(p) - model["center"]) / model["scale"]
    x = prior.history(z).reshape(-1, 27)
    full = margins(x, model["full"]).reshape(z.shape)
    past = margins(x[:, 3:], model["past"]).reshape(z.shape)
    point = margins(x[:, :3], model["current"]).reshape(z.shape)
    history = expit(full)
    repeat, innovation, aged = [], [], []
    for j, law in enumerate(laws):
        raw = point[:, :, j] - model["base_logit"][j]
        novel = full[:, :, j] - past[:, :, j]
        repeat.append(carry(expit(point[:, 0, j]), raw, law, aging=False))
        innovation.append(carry(history[:, 0, j], novel, law, aging=False))
        aged.append(carry(history[:, 0, j], novel, law, aging=True))
    duration = np.stack(aged, axis=-1)
    blend = expit(
        0.5 * (full[:, :, None, :] + logit(np.clip(duration, 1e-12, 1 - 1e-12)))
    )
    return {
        name: a.astype(np.float32)
        for name, a in (
            ("history", history[:, :, None, :]),
            ("repeat", np.stack(repeat, axis=-1)),
            ("innovation", np.stack(innovation, axis=-1)),
            ("age", duration),
            ("blend", blend),
        )
    }


def tune(z, y):
    if z.ndim != 4 or z.shape[2] not in (1, len(GAINS)) or z[:, :, 0].shape != y.shape:
        raise ValueError("Expected parallel gain choices for each scale")
    cuts = []
    results = []
    for i in range(z.shape[2]):
        sample = z[:, :, i, :]
        cut, _ = choose_thresholds(y, sample)
        cuts.append(cut)
        results.append(statistics(confusions(y, sample >= cut))["f1"].mean(0))
    index = np.argmax(results, axis=0)
    return {
        "index": index.tolist(),
        "cuts": np.stack(cuts)[index, np.arange(3)].tolist(),
        "grid_f1": np.stack(results).tolist(),
        "grid_cut": np.stack(cuts).tolist(),
    }


def calibrate(p, truth, law, fixed):
    if p.shape != truth.shape or p.shape[1] != 181 * 24 or truth.dtype != bool:
        raise ValueError("Use the registered calibration half-year")
    boundary = prior.FIRST
    raw_cut = choose_thresholds(truth, p)[0]
    np.testing.assert_array_equal(raw_cut, np.asarray(fixed["cuts"]["raw"], np.float32))
    heads = fit_heads(p[:, :boundary], truth[:, :boundary], fixed)
    choices = {}
    for name, values in candidate_scores(p[:, boundary:], heads, law).items():
        choices[name] = tune(values, truth[:, boundary:])
    np.testing.assert_array_equal(choices["history"]["cuts"], fixed["cuts"]["personal"])
    return {
        "heads": heads,
        "tuning": choices,
        "raw": raw_cut.tolist(),
        "gains": list(GAINS),
    }


def apply(p, model, laws):
    if model["gains"] != list(GAINS):
        raise ValueError("Unknown gain policy")
    alarms = {"raw": p >= np.asarray(model["raw"], np.float32)}
    for name, scores in candidate_scores(p, model["heads"], laws).items():
        rule = model["tuning"][name]
        chosen = np.stack(
            [scores[:, :, i, h] for h, i in enumerate(rule["index"])], axis=2
        )
        alarms[name] = chosen >= np.asarray(rule["cuts"], np.float32)
    if tuple(alarms) != RULES:
        raise ValueError("Unexpected output order")
    return alarms
