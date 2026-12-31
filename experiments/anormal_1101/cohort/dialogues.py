"""Work and hobby correspondence spanning several days. Never sees event labels."""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

from ..answers import responses as opportunities
from ..client_policy import visible_questions
from ..common import SPLITS
from ..messages import Messages, compatible
from ..scenario import HOBBY, HOME, WORK
from . import PLAN

CONTEXTS = ("work", "hobby")
CONTEXT = {WORK: "work", HOBBY: "hobby"}


def first_month(pid, period, kind):
    i = PLAN["participants"].index(pid)
    q = SPLITS.index(period)
    return 1 + 2 * ((i + 2 * q + 3 * CONTEXTS.index(kind)) % 6)


@lru_cache
def correspondence():
    turns = {}
    with Path(__file__).with_name("dialogues.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = row["pid"], row["period"], row["context"]
            values = tuple(
                row[field] for field in ("first", "second", "third", "fourth")
            )
            if key in turns or any(not text or text != text.strip() for text in values):
                raise ValueError("Invalid or repeated conversation")
            turns[key] = values
    people = PLAN["participants"]
    expected = {(p, s, c) for p in people for s in SPLITS for c in CONTEXTS}
    if (
        set(turns) != expected
        or len({v for row in turns.values() for v in row}) != len(turns) * PLAN["turns"]
    ):
        raise ValueError("Expected one original message per turn")
    return turns


class Sequence:
    """Allow only the next turn for the right person, activity and dates."""

    def __init__(self, pid, period):
        self.starts = {key: first_month(pid, period, key) for key in CONTEXTS}
        self.topic = {key: correspondence()[pid, period, key] for key in CONTEXTS}
        self.positions = dict.fromkeys(CONTEXTS, 0)
        self.last_day = -1

    def next_turn(self, task, day, month):
        key = CONTEXT.get(task)
        if key is None or day == self.last_day:
            return None
        pos = self.positions[key]
        start = self.starts[key]
        if pos >= PLAN["turns"] or not start <= month < start + 2:
            return None
        if day < self.last_day:
            raise ValueError("Commitments must be in chronological order")
        self.positions[key] += 1
        self.last_day = day
        return self.topic[key][pos]


class Conversation(Messages):
    """Use the original timing and the hand-authored series only for eligible commitments."""

    def __init__(self, person, split):
        super().__init__(person, split)
        self.series = Sequence(person.pid, split)

    def __call__(self, task, place, hour, month, day):
        message = self.series.next_turn(task, day, month)
        if message is None:
            return super().__call__(task, place, hour, month, day)
        topic = (
            "work." + self.person.work if task == WORK else "hobby." + self.person.hobby
        )
        if message in self.recent or not compatible(
            message, topic, hour, month, place == HOME
        ):
            raise ValueError("Incompatible message in an original series")
        self.message_number += 1
        self.history.append(message)
        self.recent.add(message)
        if len(self.history) > 800:
            expired = self.history.pop(0)
            if expired not in self.history:
                self.recent.discard(expired)
        return message


def responses(*args, **kwargs):
    """Keep only displayed invitations including ignored ones. Decisions use no answers."""
    rows = opportunities(*args, **kwargs)
    keep = visible_questions(rows)
    return {k: v[keep] for k, v in rows.items()}
