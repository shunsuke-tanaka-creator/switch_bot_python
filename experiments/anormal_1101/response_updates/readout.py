"""R1 logistic readouts. Fit on Q1, choose thresholds on Q2, freeze for Q3+Q4."""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from .. import score_history as original
from ..metrics import choose_thresholds
from . import receipts

EXTRA = {
    "personal": 0,
    "forecast": 14,
    "receipt": 26,
    "answer": 38,
    "residual": 48,
    "both": 60,
    "week": 60,
}
RULES = ("raw", *EXTRA)


def predictors(pred, memory):
    if pred["prob"].shape != (*memory.age.shape[:2], 3):
        raise ValueError("Different forecast and feedback periods")
    n, t = memory.source.shape[:2]
    now = np.concatenate(
        (pred["ema"].reshape(n, t, 10), pred["confidence"], pred["margin"]), axis=2
    )
    timing, values, error = receipts.feedback(pred, memory)
    yield "personal", None
    yield "forecast", now
    yield "receipt", np.concatenate((now, timing), axis=2)
    yield "answer", np.concatenate((now, timing, values), axis=2)
    yield "residual", np.concatenate((now, timing, error), axis=2)
    yield "both", np.concatenate((now, timing, values, error), axis=2)
    yield (
        "week",
        np.concatenate((now, *receipts.feedback(pred, memory.delayed())), axis=2),
    )


def matrices(pred, memory, reference):
    current = original.logits(pred["prob"])
    x = original.history((current - reference["center"]) / reference["scale"])
    base = original.matrices(x, "personal")[0]
    for rule, aux in predictors(pred, memory):
        if aux is None:
            yield rule, base
        else:
            if (
                aux.shape != (*current.shape[:2], EXTRA[rule])
                or not np.isfinite(aux).all()
            ):
                raise ValueError("Incomplete auxiliary inputs")
            yield rule, np.concatenate((base, aux.reshape(len(base), -1)), axis=1)


def normalize(x, mu, sd):
    if (
        x.shape[1] != 27 + len(mu)
        or len(mu) != len(sd)
        or np.any(np.asarray(sd) < 0.25)
    ):
        raise ValueError("Unexpected R1 normalization")
    if len(mu):
        x[:, 27:] = (x[:, 27:] - mu) / sd
    return x


def fit(pred, memory, truth):
    z = original.logits(pred["prob"])
    if (
        truth.shape != z.shape
        or truth.shape[1] != receipts.FIRST
        or truth.dtype != bool
    ):
        raise ValueError("Use Q1 for regression")
    result = {
        "center": z.mean((0, 1)).tolist(),
        "scale": np.maximum(0.01, z.std((0, 1))).tolist(),
        "weights": {},
    }
    for key, x in matrices(pred, memory, result):
        aux = x[:, 27:]
        center = aux.mean(0).tolist()
        scale = np.maximum(0.25, aux.std(0)).tolist()
        x = normalize(x, center, scale)
        result["weights"][key] = {
            "center": center,
            "scale": scale,
            "models": [original.logistic(x, truth[:, :, k].ravel()) for k in range(3)],
        }
    return result


def scores(pred, memory, policy):
    for key, x in matrices(pred, memory, policy):
        record = policy["weights"][key]
        x = normalize(x, record["center"], record["scale"])
        values = []
        for entry in record["models"]:
            theta = np.asarray(entry["coef"], dtype=float)
            if not np.isfinite(theta).all() or theta.shape != (1 + x.shape[1],):
                raise ValueError("Invalid R1 regression coefficients")
            values.append(expit(x @ theta[:-1] + theta[-1]))
        yield (
            key,
            np.stack(values, axis=-1).reshape(pred["prob"].shape).astype(np.float32),
        )


def slice_time(pred, start, end):
    return {name: value[:, start:end] for name, value in pred.items()}


def calibrate(pred, memories, truth, raw):
    first, n = receipts.FIRST, receipts.HALF
    if pred["prob"].shape != truth.shape or truth.shape[1] != n:
        raise ValueError("Calibration requires Q1 and Q2")
    np.testing.assert_array_equal(choose_thresholds(truth, pred["prob"])[0], raw)
    result = fit(slice_time(pred, 0, first), memories["first"], truth[:, :first])
    result["cuts"] = {"raw": raw}
    for rule, values in scores(slice_time(pred, first, n), memories["second"], result):
        result["cuts"][rule] = choose_thresholds(truth[:, first:], values)[0].tolist()
    return result


def decisions(pred, memory, policy):
    if pred["prob"].shape[1] != receipts.END - receipts.HALF:
        raise ValueError("Score only the 2033 development period")
    cuts = policy["cuts"]
    yield "raw", pred["prob"] >= np.asarray(cuts["raw"], np.float32)
    for rule, values in scores(pred, memory, policy):
        yield rule, values >= np.asarray(cuts[rule], np.float32)
