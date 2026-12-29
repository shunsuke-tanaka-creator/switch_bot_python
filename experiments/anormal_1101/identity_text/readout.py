"""Supervised ID vectors. One bank per participant, fitted model and ID axis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DIM = 32
RULES = ("state", "period", "presence", "message", "fixed")


def design(times, states, available, text, rule):
    if rule not in RULES:
        raise ValueError("Not an I1 treatment")
    length = len(times)
    if (
        times.shape != available.shape
        or states.shape != (length, DIM)
        or text.shape != states.shape
        or not np.isfinite(text).all()
        or not np.isfinite(states).all()
        or np.any(text[~available] != 0)
    ):
        raise ValueError("Wrong I1 text or state")
    norms = np.linalg.norm(states, axis=1, keepdims=True)
    if (norms < 1e-8).any():
        raise ValueError("Zero state")
    channels = [np.ones((length, 1)), states / norms]
    if rule != "state":
        angle = 2 * np.pi * (times % 24 + 0.5) / 24
        phase = np.stack(
            [np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)], 1
        )
        channels.extend((phase / np.sqrt(2), np.eye(7)[(times // 24 + 2) % 7]))
    if rule in ("presence", "message", "fixed"):
        channels.append(available[:, None])
    if rule in ("message", "fixed"):
        size = np.linalg.norm(text, axis=1, keepdims=True)
        if np.any(available & (size[:, 0] < 1e-10)):
            raise ValueError("Missing embedding for an observed text")
        channels.append(text / np.where(available[:, None], size, 1))
    return np.concatenate(channels, axis=1)


def unit(scores, counts):
    """Return a square-root frequency vector. Never allocate mass to unconfirmed IDs."""
    n = counts.sum(-1, keepdims=True)
    if np.any(n <= 0):
        raise ValueError("Need a confirmation from another day")
    positive = np.where(counts > 0, np.maximum(scores, 0), 0) + 0.1 * counts / n
    return np.sqrt(positive / positive.sum(-1, keepdims=True))


def exclude_days(x, y, day, inverse, weights):
    """Delete a block via the ridge hat matrix. Do not invert one large system per row."""
    leverage = x @ inverse
    actual = x @ weights
    error = y - actual
    _, group, sizes = np.unique(day, return_inverse=True, return_counts=True)
    # Scalar leave-one-out handles the usual single question per axis per day.
    h = (leverage * x).sum(1)
    scores = y - error / (1 - h[:, None])
    counts = y.sum(0) - y
    for g in np.flatnonzero(sizes > 1):
        selected = group == g
        block = np.eye(sizes[g]) - leverage[selected] @ x[selected].T
        scores[selected] = y[selected] - np.linalg.solve(block, error[selected])
        counts[selected] = y[~selected].sum(0)
    return unit(scores, counts)


@dataclass
class PersonalIDs:
    keys: dict
    inverse: np.ndarray
    weights: np.ndarray
    counts: np.ndarray

    @classmethod
    def learn(cls, x, labels, day):
        if len(labels) != len(x) or len(day) != len(x):
            raise ValueError("Need matching training rows")
        keys = {k: i for i, k in enumerate(dict.fromkeys(labels))}
        if not 1 <= len(keys) <= DIM:
            raise ValueError("Outside the synthetic ID vocabulary")
        y = np.eye(DIM)[[keys[k] for k in labels]]
        inverse = np.linalg.inv(x.T @ x + np.eye(x.shape[1]))
        weights = inverse @ (x.T @ y)
        return cls(keys, inverse, weights, y.sum(0)), exclude_days(
            x, y, day, inverse, weights
        )

    def predict(self, row):
        z = unit(row @ self.weights, self.counts)
        return z, tuple(self.keys)[z.argmax()]

    def observe(self, row, label):
        if label not in self.keys and len(self.keys) >= DIM:
            raise ValueError("Outside the synthetic ID vocabulary")
        i = self.keys.setdefault(label, len(self.keys))
        target = np.zeros(DIM)
        target[i] = 1
        # Exact recursive least squares with unit prior precision.
        v = self.inverse @ row
        gain = v / (1 + row @ v)
        self.weights += np.outer(gain, target - row @ self.weights)
        self.inverse -= np.outer(gain, v)
        self.counts[i] += 1
