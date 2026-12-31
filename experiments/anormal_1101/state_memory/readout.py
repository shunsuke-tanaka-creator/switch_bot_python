"""Fixed-budget M1 readout fit. Time-aware reference changes upstream of the linear heads."""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from .. import score_history
from ..metrics import choose_thresholds
from . import views

FIRST = score_history.FIRST
HALF = 181 * 24
SECOND = HALF - FIRST
DEV = 184 * 24


def anchors(x):
    z = score_history.logits(x)
    return {
        "center": z.mean((0, 1)).tolist(),
        "scale": np.maximum(0.01, z.std((0, 1))).tolist(),
    }


def score_history_matrix(x, reference):
    z = (score_history.logits(x) - reference["center"]) / reference["scale"]
    return score_history.matrices(score_history.history(z), "personal")[0]


def projection(record, rule, base, reference=None):
    """Learn all scaling parameters from Q1. Return a fresh matrix for each treatment."""
    detail = views.details(record, rule)
    n = views.EXTRA[rule]
    if not n:
        return base, {"center": [], "scale": []}
    x = detail.reshape(len(base), n)
    if reference is None:
        reference = {
            "center": x.mean(0).tolist(),
            "scale": np.maximum(0.05, x.std(0)).tolist(),
        }
    if (
        len(reference["center"]) != n
        or len(reference["scale"]) != n
        or min(reference["scale"]) < 0.05
    ):
        raise ValueError("M1 normalization mismatch")
    x -= reference["center"]
    x /= reference["scale"]
    x /= np.sqrt(3 if rule == "scores" else 32)
    return np.concatenate([base, x], axis=1), reference


def classify(matrix, models, shape):
    output = []
    for record in models:
        theta = np.asarray(record["coef"], dtype=float)
        if not np.isfinite(theta).all() or theta.shape != (matrix.shape[1] + 1,):
            raise ValueError("M1 readout had unexpected coefficients")
        output.append(expit(matrix @ theta[:-1] + theta[-1]))
    return np.stack(output, axis=1).astype(np.float32).reshape(shape)


def calibrate(record, truth, raw):
    if (
        truth.shape != record.prob[:, views.PAST :].shape
        or truth.shape[1] != HALF
        or truth.dtype != bool
    ):
        raise ValueError("Use full calibration only")
    np.testing.assert_array_equal(
        choose_thresholds(truth, record.prob[:, views.PAST :])[0], raw
    )
    fit = record.take(0, views.PAST + FIRST)
    tune = record.take(FIRST)
    ref = anchors(fit.prob[:, views.PAST :])
    base = score_history_matrix(fit.prob[:, views.PAST :], ref)
    aux = score_history_matrix(tune.prob[:, views.PAST :], ref)
    rules = {}
    for key in views.EXTRA:
        design, normalizer = projection(fit, key, base)
        models = [
            score_history.logistic(design, truth[:, :FIRST, k].ravel())
            for k in range(3)
        ]
        del design
        values = classify(
            projection(tune, key, aux, normalizer)[0], models, truth[:, FIRST:].shape
        )
        cut, score = choose_thresholds(truth[:, FIRST:], values)
        rules[key] = {
            "transform": normalizer,
            "models": models,
            "cut": cut.tolist(),
            "cal": score,
        }
    return {"raw": raw, "reference": ref, "rules": rules}


def decisions(record, policy):
    current = record.prob[:, views.PAST :]
    if current.shape[1] != DEV:
        raise ValueError("Use development period with sufficient preceding history")
    yield "raw", current >= np.asarray(policy["raw"], np.float32)
    base = score_history_matrix(current, policy["reference"])
    for rule in views.EXTRA:
        entry = policy["rules"][rule]
        x, _ = projection(record, rule, base, entry["transform"])
        values = classify(x, entry["models"], current.shape)
        del x
        yield rule, values >= np.asarray(entry["cut"], np.float32)
