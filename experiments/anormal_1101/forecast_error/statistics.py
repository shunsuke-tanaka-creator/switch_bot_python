"""E1 time-of-week baseline with out-of-fold, per-person prediction tables."""

from __future__ import annotations

import numpy as np

from .. import weekday
from ..windows import unpack
from . import intervals as iv

SLOTS = 168
CONTEXTS = 4
FIELDS = iv.N * 3


def context(signals):
    z, m = iv.summary(signals, prefix=True)
    return np.where(m == 0, 0, np.where(z < -0.5, 1, np.where(z <= 0.5, 2, 3))).astype(
        np.int8
    )


def folds(n):
    """Contiguous, common time blocks. Keep target labels off their own predictor."""
    if n < 5:
        raise ValueError("At least five hours required")
    index = np.arange(n)
    for test in np.array_split(index, 5):
        yield test, (index < test[0] - 24) | (index > test[-1] + 24)


def addresses(slot, group):
    if group.shape != (len(slot), 3, iv.N):
        raise ValueError("Incompatible contexts")
    return (
        (slot[:, None] * FIELDS + np.arange(FIELDS)) * CONTEXTS
        + group.reshape(len(slot), FIELDS)
    ).ravel()


def table(where, z, m, allow):
    """One person's (hour, measure, context, predicted quantity) table."""
    if allow.shape != z.shape[:2] or z.shape != m.shape:
        raise ValueError("Wrong table shape")
    allowed = allow[:, :, None]
    size = SLOTS * FIELDS * CONTEXTS

    def pool(values):
        total = np.bincount(where, weights=values.ravel(), minlength=size)
        return total.reshape(SLOTS, FIELDS, CONTEXTS)

    def shrink(values, valid):
        count = pool(valid)
        total = pool(np.where(valid, values, 0))
        prior = total.sum(0) / np.maximum(1, count.sum(0))
        return (total + 12 * prior) / (count + 12)

    level = shrink(z, allowed & (m > 0))
    rate = shrink(m, np.broadcast_to(allowed, z.shape))
    return np.stack((level, rate), -1).astype(np.float32)


def split_fit(slot, group, z, m, eligible):
    where = addresses(slot, group)
    preds = np.empty((*z.shape, 2), dtype=np.float32)
    for test, train in folds(len(z)):
        cohort = table(where, z, m, eligible & train[:, None])
        cols = where.reshape(len(z), 3, iv.N)[test]
        preds[test] = cohort.reshape(-1, 2)[cols]
    return preds, table(where, z, m, eligible)


def from_table(tables, subject, slot, group):
    idx = addresses(slot, group).reshape(len(slot), 3, iv.N)
    return tables.reshape(len(tables), -1, 2)[subject[:, None, None], idx]


def fit_tables(bank, rule, y):
    codes = bank.positions("train")
    if codes.shape != y.shape[:2] or rule not in iv.RULES[2:]:
        raise ValueError("Require matching training columns and a forecast rule")
    allowed = iv.training_mask(y, rule)
    tables = []
    train = np.empty((*codes.shape, 3, iv.N, 2), np.float32)
    for i, who in enumerate(codes):
        group, z, m = [], [], []
        person, time = unpack(who)
        if not np.all(person == i) or not np.all(np.diff(time) == 1):
            raise ValueError("Discontinuous or mixed training hours")
        for start in range(0, len(time), 1024):
            part = bank.input(who[start : start + 1024])["signals"]
            amount, rate = iv.summary(part)
            z.append(amount)
            m.append(rate)
            group.append(context(part))
        train[i], fitted = split_fit(
            weekday.slot(time),
            np.concatenate(group),
            np.concatenate(z),
            np.concatenate(m),
            allowed[i],
        )
        tables.append(fitted)
    return np.stack(tables), train


class ProfileBank:
    """Extend only the logistic features. Preserve all original ID and EMA inputs."""

    def __init__(self, bank, rule, tables=None, crossfit=None, audit=None):
        if rule not in iv.RULES[1:] or (rule != "direct" and tables is None):
            raise ValueError("Missing E1 table")
        self.bank = bank
        self.rule = rule
        self.tables = tables
        self.crossfit = crossfit
        self.audit = audit
        self.start = int(unpack(bank.positions("train")[0, :1])[1][0])

    def __getattr__(self, key):
        return getattr(self.bank, key)

    def input(self, codes):
        obs = self.bank.input(codes)
        signals = obs["signals"]
        z, m = iv.summary(signals)
        if self.rule == "direct":
            extra = iv.additional(self.rule, z, m)
        else:
            person, time = unpack(codes)
            if self.crossfit is not None:
                t = time - self.start
                if np.any(t < 0) or np.any(t >= self.crossfit.shape[1]):
                    raise ValueError("Training table cannot supply other periods")
                predicted = self.crossfit[person, t]
            else:
                predicted = from_table(
                    self.tables, person, weekday.slot(time), context(signals)
                )
            mu, p = predicted[..., 0], predicted[..., 1]
            extra = iv.additional(self.rule, z, m, mu, p)
            if self.audit is not None:
                self.audit.add(person, z, m, mu, p)
        # weekday.statistics_input concatenates phase without transforming it.
        # Using this slot avoids modifying the locked statistical model.
        obs["phase"] = np.concatenate([obs["phase"], extra.reshape(len(z), -1)], 1)
        return obs
