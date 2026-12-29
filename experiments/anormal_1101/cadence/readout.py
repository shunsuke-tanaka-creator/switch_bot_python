"""Use one frozen detector with three daily suffixes, calibrated by quarter.

No model choice is made here. All four factorial readouts plus the original
prediction are scored. Only detection scores enter the auxiliary heads.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from ..duration_probe import visible
from ..metrics import choose_thresholds
from ..score_history import FIRST, history, logistic, logits
from . import PLAN

DAYS = tuple(PLAN["suffix_days"])
READOUTS = tuple(PLAN["readouts"])
COLUMNS = {"point": 3, "duration": 9, "history": 27, "multi": 33}


class Suffix:
    """Preserve timestamps, short and hourly inputs and the base detector's parameters."""

    def __init__(self, bank, days):
        if (
            days not in DAYS
            or bank.windows.days != DAYS[-1]
            or bank.windows.annual
            or not bank.windows.pooled
            or bank.windows.fixed_day
        ):
            raise ValueError("Expected 28 consecutive pooled daily readings in r39")
        self.bank = bank
        self.days = days
        self.windows = bank.windows
        self.day_counts = bank.day_counts

    def positions(self, part):
        return self.bank.positions(part)

    def input(self, codes):
        return visible(self.bank.input(codes), self.days)


def predict(engine, bank, part, original=None):
    values, elapsed = [], {}
    if original is None:
        original, elapsed[DAYS[-1]] = engine.predict(bank, part)
    for days in DAYS[:-1]:
        result, elapsed[days] = engine.predict(Suffix(bank, days), part)
        values.append(result["prob"])
    values.append(original["prob"])
    # The last slot is the original full-length forecast, kept bit-for-bit.
    return np.stack(values, axis=2), original, elapsed


def stacked_logits(p):
    if np.ndim(p) != 4 or np.shape(p)[2:] != (len(DAYS), 3):
        raise ValueError("Expected probabilities by person, hour, suffix and horizon")
    return np.stack([logits(x) for x in np.moveaxis(p, 2, 0)], axis=2)


def designs(z):
    """One readout per factorial cell. z already uses fixed location/scale."""
    n, t = z.shape[:2]
    if z.shape != (n, t, 3, 3) or not np.isfinite(z).all():
        raise ValueError("Invalid standardized evidence")
    full = z[:, :, -1, :]
    current = full.reshape(n * t, 3)
    shorter = z[:, :, :2, :].reshape(n * t, 6)
    long = history(full).reshape(n * t, 27)
    result = {
        "point": np.ascontiguousarray(current),
        "duration": np.column_stack([current, shorter]),
        "history": long,
        "multi": np.column_stack([long, shorter]),
    }
    return result


def fit(truth, p, cut):
    """Q1 fits transforms, Q2 sets thresholds. Base selection used the whole half-year."""
    y = np.asarray(truth, bool)
    if y.shape != p.shape[:2] + (3,) or y.shape[1] != 181 * 24:
        raise ValueError("Calibration must cover exactly 2033 H1")
    np.testing.assert_array_equal(
        choose_thresholds(y, p[:, :, -1])[0], np.asarray(cut, np.float32)
    )
    z = stacked_logits(p[:, :FIRST])
    center = z.mean((0, 1))
    scale = np.maximum(z.std((0, 1)), 0.01)
    design = designs((z - center) / scale)
    heads = {}
    for name, x in design.items():
        heads[name] = [logistic(x, y[:, :FIRST, h].ravel()) for h in range(3)]
    policy = {
        "days": list(DAYS),
        "center": center.tolist(),
        "scale": scale.tolist(),
        "heads": heads,
        "cuts": {"raw": np.asarray(cut, np.float32).tolist()},
    }
    for name, a in scores(p[:, FIRST:], policy):
        if name != "raw":
            policy["cuts"][name] = choose_thresholds(y[:, FIRST:], a)[0].tolist()
    return policy


def scores(p, policy):
    """No labels or sensors are accepted for reading out a new segment."""
    if tuple(policy["days"]) != DAYS or set(policy["heads"]) != set(COLUMNS):
        raise ValueError("Unknown readout")
    z = stacked_logits(p)
    center, scale = (np.asarray(policy[k]) for k in ("center", "scale"))
    if center.shape != (3, 3) or scale.shape != (3, 3) or not np.all(scale >= 0.01):
        raise ValueError("Invalid normalization")
    x = designs((z - center) / scale)
    yield "raw", p[:, :, -1]
    for name in READOUTS[1:]:
        coeff = np.asarray([h["coef"] for h in policy["heads"][name]])
        if coeff.shape != (3, COLUMNS[name] + 1) or not np.all(np.isfinite(coeff)):
            raise ValueError("Invalid head weights")
        values = expit(x[name] @ coeff[:, :-1].T + coeff[:, -1])
        yield name, values.reshape(*p.shape[:2], 3).astype(np.float32)


def decisions(p, policy):
    if set(READOUTS) != set(policy["cuts"]):
        raise ValueError("Incomplete cutoffs")
    flags = []
    for name, prob in scores(p, policy):
        cut = np.asarray(policy["cuts"][name], np.float32)
        if cut.shape != (3,) or not np.all((cut > 0) & (cut < 1)):
            raise ValueError("Invalid cutoffs")
        flags.append(prob >= cut)
    return np.stack(flags, axis=0)
