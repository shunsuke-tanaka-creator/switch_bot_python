"""Same clock and report policy for all four methods. No intervention data are read here."""

from __future__ import annotations

import numpy as np

from .. import rhythm
from ..clock_shape import shape
from ..common import CAL_END, DEV_END, FINALS, HOURS
from ..reference import SPAN, WEEK, recenter
from ..windows import WindowBank, unpack


def daily_clock(hourly, origin=0):
    """Every output uses at most the 24 released hours ending at the corresponding index."""
    if hourly.ndim != 3:
        raise ValueError("Expected persons, hours and deviations")
    values = np.empty((*hourly.shape[:2], shape.EXTRA["clock"]), np.float32)
    for i, person in enumerate(hourly):
        values[i] = shape.coefficients(person, "clock", offset=origin)
    return values


def extend(past, adjusted, base, pad):
    """Recover 23 hours before the leftmost query, including their own 8-week references.

    WindowBank keeps only 27 days of preceding recentered hours at the year
    boundary. Using a shorter first Fourier window would lose information in
    the oldest daily tokens queried in January.
    """
    length = pad + 23
    need = length + WEEK * SPAN
    if pad < 1 or past.shape[1] != base or base < need:
        raise ValueError("Missing prehistory for daily contrasts")
    prior = recenter(past[:, -need:], 1)[:, -length:]
    np.testing.assert_array_equal(prior[:, 23:], adjusted[:, :pad])
    return np.concatenate((prior[:, :23], adjusted), 1)


class Calendar:
    """Attach the same per-day C1 features at calibration, development and inference."""

    def __init__(self, source, part):
        self.source = source
        windows = source.windows
        if not (
            windows.steps == (12, 24, 28)
            and windows.pooled
            and windows.anchor_gap == 1
            and not windows.fixed_day
        ):
            raise ValueError("Expected the r39 clock")
        current = source.rhythm["hour"]
        if part in FINALS:
            if (
                source.part != part
                or source.base != DEV_END
                or current.shape[1] != HOURS[part] + source.pad
            ):
                raise ValueError("Unexpected final-year observations")
            past = np.load(
                rhythm.directory(source.root) / "hour.npy",
                mmap_mode="r",
                allow_pickle=False,
            )
            expanded = extend(past, current, source.base, source.pad)
            self.daily = daily_clock(expanded, source.base - source.pad - 23)[:, 23:]
        else:
            if source.base or part not in ("cal", "dev"):
                raise ValueError("Expected the training and calibration prefix")
            end = CAL_END if part == "cal" else DEV_END
            self.daily = daily_clock(current[:, :end])
        self.daily.setflags(write=False)

    def attach(self, batch, codes, statistical):
        person, t = unpack(codes)
        local = t - self.source.base + self.source.pad
        times = local[:, None] - self.source.offset_d
        if times.min() < 0 or times.max() >= self.daily.shape[1]:
            raise ValueError("N1 daily observations do not span the requested window")
        daily = self.daily[person[:, None], times]
        if statistical:
            batch["phase"] = np.concatenate(
                (
                    batch["phase"],
                    daily[:, -1],
                    daily[:, -7:].mean(1),
                    daily[:, -14:].mean(1),
                ),
                1,
            )
        else:
            a, b, c = batch["signals"]
            batch["signals"] = (a, b, np.concatenate((c, daily), axis=-1))
        return batch


class Observations:
    """Reuse one source bank across all fits in a process without changing it."""

    def __init__(self, source, view, part, *, statistical=False, calendar=None):
        self.source_bank = source
        self.statistical = statistical
        self.scope = part
        if view not in ("clock", "pooled"):
            raise ValueError("Unregistered daily representation")
        self.calendar = None
        if view == "clock":
            self.calendar = calendar if calendar is not None else Calendar(source, part)
            if self.calendar.source is not self.source_bank:
                raise ValueError("Cannot combine arms with different observations")

    def __getattr__(self, name):
        return getattr(self.source_bank, name)

    def input(self, codes):
        _, hours = unpack(codes)
        if self.scope == "cal" and (hours >= CAL_END).any():
            raise ValueError("Training and calibration cannot access later hours")
        values = self.source_bank.input(codes)
        if self.calendar is None:
            return values
        return self.calendar.attach(values, codes, self.statistical)

    def positions(self, part):
        allowed = ("train", "cal") if self.scope == "cal" else (self.scope,)
        if part not in allowed:
            raise ValueError("Different study partition")
        return self.source_bank.positions(part)


class Banks:
    """Only one period and stress condition can be active in an instance."""

    def __init__(self, root, windows, part, condition="observed"):
        self.scope = part
        self.base = WindowBank(
            root, windows, part if part in FINALS else "prefix", condition
        )
        self.calendar = None

    def get(self, view, method):
        if self.calendar is None and view == "clock":
            self.calendar = Calendar(self.base, self.scope)
        return Observations(
            self.base,
            view,
            self.scope,
            statistical=method == "weekday",
            calendar=self.calendar,
        )
