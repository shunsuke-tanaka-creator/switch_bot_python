"""Original weekly correspondence, eligibility and a separate reconstruction of observed text."""

from __future__ import annotations

import calendar
import csv
import re
import unicodedata
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..answers import responses as opportunities
from ..client_policy import visible_questions
from ..common import BRANCH_YEAR, SPLITS
from ..scenario import CHAT, HOBBY, MEET, REST, WORK
from . import PLAN

CHANNEL = 711
CONTEXTS = tuple(f"m{i:02d}" for i in range(1, 13))
KINDS = ("work", "hobby", "life")
ELIGIBLE = {"work": (WORK, MEET), "hobby": (HOBBY,), "life": (CHAT, REST)}
COLUMNS = ("first", "second", "third", "fourth")


def topic(pid, period, month):
    if not 1 <= month <= 12:
        raise ValueError("Invalid month")
    n = PLAN["participants"].index(pid) + SPLITS.index(period) + month - 1
    return KINDS[n % 3]


def normalized(text):
    return "".join(
        c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum()
    )


@lru_cache
def correspondence():
    bank = {}
    unique = set()
    with (
        Path(__file__)
        .with_name("dialogues.csv")
        .open(encoding="utf-8", newline="") as f
    ):
        for r in csv.DictReader(f):
            k = (r["pid"], r["period"], int(r["month"]))
            if k in bank or topic(*k) != r["context"]:
                raise ValueError("Wrong story assignment or repeated month")
            story = tuple(r[field] for field in COLUMNS)
            for text in story:
                value = normalized(text)
                if (
                    not value
                    or text != text.strip()
                    or value in unique
                    or re.search(r"[|｜／{}◯<>\r\n]|[、,]$", text)
                    or not re.search("[ぁ-ゖァ-ヶ一-龥々]", text)
                ):
                    raise ValueError("Missing, duplicated or invalid Japanese text")
                unique.add(value)
            bank[k] = story
    expected = {
        (p, s, m) for p in PLAN["participants"] for s in SPLITS for m in range(1, 13)
    }
    if set(bank) != expected or len(unique) != len(expected) * PLAN["turns"]:
        raise ValueError("Require twelve complete stories per participant and period")
    return bank


def offsets(pid, period):
    seed = [PLAN["simulation_seeds"][period], PLAN["participants"].index(pid), CHANNEL]
    return np.random.default_rng(seed).integers(0, PLAN["start_jitter_h"], (12, 4))


class Conversation:
    """Release at most one text within each slot; never advance the turn on an empty slot."""

    def __init__(self, person, split):
        self.pid = person.pid
        self.period = split
        year = BRANCH_YEAR[split]
        self.first = [date(year, m, 1).timetuple().tm_yday - 1 for m in range(1, 13)]
        self.offset = offsets(self.pid, split)
        self.used = set()
        self.next = [0] * 12
        self.pairs = []  # The parent records same-day replies. U1 has none.
        self.last = -1

    def __call__(self, task, place, hour, month, day):
        timestamp = day * 24 + hour
        if timestamp <= self.last:
            raise ValueError("Text opportunities must be strictly chronological")
        self.last = timestamp
        m = month - 1
        relative = day - self.first[m]
        slot = min(3, relative // 7)
        if relative < 0 or not 0 <= m < 12 or not 0 <= hour < 24:
            raise ValueError("Invalid opportunity")
        if (m, slot) in self.used or task not in ELIGIBLE[
            topic(self.pid, self.period, month)
        ]:
            return ""
        if (relative - 7 * slot) * 24 + hour < self.offset[m, slot]:
            return ""
        word = correspondence()[self.pid, self.period, month][self.next[m]]
        self.used.add((m, slot))
        self.next[m] += 1
        return word


def responses(*args, **kwargs):
    rows = opportunities(*args, **kwargs)
    keep = visible_questions(rows)
    return {k: v[keep] for k, v in rows.items()}


def turn_audit(pid, period, stream, truth):
    """Rebuild all potential slots from keyboard timing, without using a message to choose one."""
    hours = stream["session_bin"] // 12
    length = (
        sum(calendar.monthrange(BRANCH_YEAR[period], i)[1] for i in range(1, 13)) * 24
    )
    # Keyboard channel 20 first draws a uniform variate per five-minute bucket,
    # then the commit coin per session. Neither draw sees the released text.
    rng = np.random.default_rng(
        [PLAN["simulation_seeds"][period], PLAN["participants"].index(pid), 20]
    )
    rng.random(12 * length)
    task = truth["task"][hours]
    can_commit = rng.random(len(hours)) < (
        0.37 + 0.06 * (task == WORK) + 0.09 * (task == CHAT)
    )
    # Keep the first candidate per hour, including those with a withheld message.
    endowment = np.flatnonzero(can_commit)
    _, idx = np.unique(hours[endowment], return_index=True)
    candidates = endowment[idx]
    schedule = offsets(pid, period)
    used = np.zeros(len(hours), bool)
    records = []
    summary = {}
    total_days = 0
    for month in range(1, 13):
        days = calendar.monthrange(BRANCH_YEAR[period], month)[1]
        kind = topic(pid, period, month)
        valid = candidates[np.isin(task[candidates], ELIGIBLE[kind])]
        n = 0
        for j, dom in enumerate(PLAN["message_slots"]):
            cutoff = 24 * (total_days + dom - 1) + int(schedule[month - 1, j])
            until = 24 * (
                total_days + min(7 * (j + 1), days) if j < 3 else total_days + days
            )
            match = valid[(hours[valid] >= cutoff) & (hours[valid] < until)]
            if not match.size:
                continue
            i = int(match[0])
            message = correspondence()[pid, period, month][n]
            if stream["text"][i] != message or used[i]:
                raise ValueError(
                    "A release was omitted, repeated, mistimed or out of order"
                )
            used[i] = True
            n += 1
            day, hour = divmod(int(hours[i]), 24)
            if truth["month"][day] != month:
                raise ValueError("Calendar and keyboard days differ")
            records.append(
                {
                    "person": pid,
                    "period": period,
                    "context": kind,
                    "month": month,
                    "slot": j + 1,
                    "turn": n,
                    "day": day + 1,
                    "day_of_month": day - total_days + 1,
                    "hour": hour,
                    "session": i,
                    "text": message,
                }
            )
        summary[CONTEXTS[month - 1] + "_turns"] = n
        total_days += days
    np.testing.assert_array_equal(used, stream["text"] != "")
    return records, summary
