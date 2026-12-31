"""Positive-class F1 per person and horizon. All averaging axes are explicit."""

from __future__ import annotations

import numpy as np

from .common import PROTOCOL

PARAM = PROTOCOL["threshold_grid"]
GRID = np.round(np.arange(PARAM["low"], PARAM["high"] + 1e-8, PARAM["step"]), 6).astype(np.float32)


def ratio(num, den):
    x, y = np.broadcast_arrays(num, den)
    return np.divide(x, y, out=np.zeros_like(x, dtype=float), where=y != 0)


def confusions(labels, hit, mask=None, axis=1):
    labels, hit = np.broadcast_arrays(labels.astype(bool), hit.astype(bool))
    if mask is None:
        valid = True
    else:
        valid = np.broadcast_to(mask, labels.shape)
    return np.stack(
        [
            np.sum(v & valid, axis=axis, dtype=np.int64)
            for v in (hit & labels, hit & ~labels, ~hit & labels, ~hit & ~labels)
        ],
        -1,
    )


def statistics(counts):
    tp, fp, fn, tn = np.moveaxis(counts, -1, 0)
    f1 = ratio(2 * tp, 2 * tp + fp + fn)
    return dict(
        f1=f1,
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        fpr=ratio(fp, fp + tn),
        specificity=ratio(tn, tn + fp),
        fraction=ratio(tp + fn, tp + fn + fp + tn),
        both_f1=(f1 + ratio(2 * tn, 2 * tn + fn + fp)) / 2,
    )


def choose_thresholds(truth, probability):
    """Histogram scan. >= is used for both grid search and inference."""
    if np.shape(truth) != np.shape(probability) or truth.shape[-1] != 3:
        raise ValueError("Expected matched person x time x 3 arrays")
    if not np.all(np.isfinite(probability)) or np.any((probability < 0) | (probability > 1)):
        raise FloatingPointError("Non-finite or invalid probability")
    n, times, k = truth.shape
    bins = np.searchsorted(GRID, probability, side="right")
    histogram = (bins + (len(GRID) + 1) * np.arange(n * k).reshape(n, 1, k)).ravel()

    def above(weights):
        h = np.bincount(histogram, weights=weights, minlength=n * k * (len(GRID) + 1))
        return h.reshape(n, k, -1)[..., :0:-1].cumsum(-1)

    tp = above(truth.ravel())
    predicted = above(None)
    f1 = ratio(2 * tp, predicted + truth.sum(1)[:, :, None]).mean(0)
    index = f1.argmax(1)
    return GRID[::-1][index].copy(), float(f1[np.arange(k), index].mean())


def ema_metrics(values, estimates):
    valid = values > 0
    errors = np.abs(values - estimates)
    counts = valid.sum(axis=(0, 1))
    mae = ratio((errors * valid).sum(axis=(0, 1), dtype=np.float64), counts)
    per_scope = ratio(mae.sum(axis=-1), (counts > 0).sum(-1))
    return dict(
        ema_count=counts.tolist(),
        mae_scale=mae.tolist(),
        mae_now=float(per_scope[0]),
        mae_daily=float(per_scope[1]),
        mae=float(per_scope.mean()),
    )


def summarize(truth, predictions, cut):
    if not all(np.isfinite(v).all() for v in predictions.values()):
        raise FloatingPointError("Predictions must be finite")
    flags = predictions["prob"] >= np.asarray(cut, np.float32)
    y = truth["y"].astype(bool)
    counts = confusions(y, flags)
    scores = statistics(counts)
    binary = statistics(confusions(y.any(-1), flags.any(-1)))
    ids = truth["ids"]
    available = ids != -1
    confirmed = available.sum((0, 1))
    same = (predictions["ids"] == ids) & (ids >= 0)
    acc = ratio(same.sum((0, 1)), confirmed)
    return dict(
        macro=float(scores["f1"].mean()),
        horizon=scores["f1"].mean(0).tolist(),
        f1_any=float(binary["f1"].mean()),
        both_f1=float(scores["both_f1"].mean()),
        any_fpr=float(binary["fpr"].mean()),
        fpr=scores["fpr"].mean(0).tolist(),
        recall=scores["recall"].mean(0).tolist(),
        counts=counts.tolist(),
        confirmed=confirmed.tolist(),
        place=float(acc[0]),
        behavior=float(acc[1]),
        unknown=(ids == -2).sum((0, 1)).tolist(),
        **ema_metrics(truth["ema"], predictions["ema"]),
    )


def rows_to_fields(rows, shape):
    return {k: np.concatenate(v).reshape(*shape, *v[0].shape[1:]) for k, v in rows.items()}
