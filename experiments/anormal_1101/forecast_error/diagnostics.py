"""Forecast residuals are audited on observations only, before loading dev labels."""

from __future__ import annotations

import numpy as np

from ..common import CLOCK, PEOPLE
from .intervals import N


class Quality:
    def __init__(self):
        self.totals = np.zeros((len(PEOPLE), 3, 5), np.float64)

    def add(self, person, z, m, mu, p):
        if (
            any(v.shape != (len(person), 3, N) for v in (z, m, mu, p))
            or np.any((person < 0) | (person >= len(PEOPLE)))
            or np.any((m < 0) | (m > 1) | (p < 0) | (p > 1))
            or not all(np.isfinite(v).all() for v in (z, m, mu, p))
        ):
            raise ValueError("Invalid observation or forecast")
        observed = m > 0

        def total(x):
            return x.sum(axis=-1, dtype=np.float64)

        batch = np.stack(
            (
                np.full((len(person), 3), N),
                total(observed),
                total(observed * abs(z - mu)),
                total(observed * abs(z)),
                total((p - m) ** 2),
            ),
            axis=-1,
        )
        np.add.at(self.totals, person, batch)

    def tap(self, net, args, result):
        z, m, mu, logits = result["expected"]
        self.add(
            args[0]["person"].numpy(),
            z.numpy(),
            m.numpy(),
            mu.numpy(),
            logits.sigmoid().numpy(),
        )

    def report(self, hours=4416):
        rows = []
        for pid, record in zip(PEOPLE, self.totals, strict=True):
            for h, (n, count, error, zero, squared) in zip(CLOCK, record, strict=True):
                if n != hours * N or count > n or n == 0:
                    raise ValueError("Incomplete E1 forecast coverage")
                rows.append(
                    {
                        "person": pid,
                        "scope": h,
                        "entries": int(n),
                        "observed": int(count),
                        "sum_abs": float(error),
                        "zero_sum_abs": float(zero),
                        "sum_squared": float(squared),
                        "mae": float(error / count) if count else None,
                        "zero_mae": float(zero / count) if count else None,
                        "rate_mse": float(squared / n),
                    }
                )
        return rows
