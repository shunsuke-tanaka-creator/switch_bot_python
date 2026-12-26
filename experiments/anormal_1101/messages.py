"""A local collection of Japanese conversations. No API calls, model scores or causes.

A line is a small scene. '／' separates complete alternate utterances, '｜'
starts possible replies/continuations, and {…/…} varies concrete details within
the scene. Alternatives must make sense with every continuation on that line.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from functools import lru_cache

from .common import HERE, PROTOCOL
from .scenario import (
    CHAT,
    CHORE,
    ERRAND,
    HOBBY,
    HOME,
    MEAL,
    MEET,
    PREP,
    REST,
    TRAVEL,
    WALK,
    WORK,
)

FILES = ("assets/everyday.txt", "assets/calendar.txt", "assets/projects.txt", "assets/interests.txt")
TERM = re.compile(r"\{([^{}]*)\}")


@lru_cache
def read_scenes():
    scenes = defaultdict(list)
    for path in FILES:
        section = None
        for line in (HERE / path).read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1]
                continue
            if not section or len(line.split("｜")) > 2:
                raise ValueError(line)
            turns = [s.split("／") for s in line.split("｜")]
            if any(
                not part or "{" in TERM.sub("", part) or "}" in TERM.sub("", part)
                for choices in turns
                for part in choices
            ):
                raise ValueError(line)
            scenes[section].append(turns)
    return scenes


class Messages:
    def __init__(self, person, split):
        self.person = person
        self.r = random.Random(10000 * PROTOCOL["simulation_seeds"][split] + int(person.pid))
        self.scenes = read_scenes()
        self.deck = defaultdict(list)
        self.recent = set()
        self.history = []

    def topic(self, task, place, hour, month, day):
        r = self.r.random
        if task == WORK:
            return "work." + self.person.work if r() < 0.82 else "office"
        if task == MEET:
            return "meet" if r() < 0.67 else "work." + self.person.work
        if task == HOBBY:
            return "hobby." + self.person.hobby if r() < 0.78 else "chat"
        if task == TRAVEL:
            return "travel"
        if task == ERRAND:
            return "errand"
        if task == MEAL:
            return "meal"
        if task == CHORE:
            return "chore"
        if r() < 0.19 and 7 <= hour < 22:
            return "month." + str(month)
        if task == WALK:
            return "walk"
        if task == PREP or (hour < 9 and place == HOME):
            return "morning"
        if hour >= 20 and place == HOME and r() < 0.56:
            return "evening"
        if task == REST and r() < 0.28:
            return "hobby." + self.person.hobby
        if task in (CHAT, REST) and r() < 0.24:
            return "voice." + self.person.voice
        return "chat" if task == CHAT else "rest"

    def draw(self, topic):
        deck = self.deck[topic]
        if not deck:
            deck.extend(range(len(self.scenes[topic])))
            self.r.shuffle(deck)
        turns = self.scenes[topic][deck.pop()]
        # Brief replies and longer notes occur in every voice, at different rates.
        prob = {"brief": 0.67, "plain": 0.82, "soft": 0.85}[self.person.voice]
        parts = [self.r.choice(turns[0])]
        if len(turns) > 1 and (parts[0].endswith("、") or self.r.random() < prob):
            parts.append(self.r.choice(turns[1]))
        return TERM.sub(lambda m: self.r.choice(m[1].split("/")), "".join(parts))

    def __call__(self, task, place, hour, month, day):
        topic = self.topic(task, place, hour, month, day)
        for _ in range(12):
            message = self.draw(topic)
            if message not in self.recent:
                break
        self.history.append(message)
        self.recent.add(message)
        if len(self.history) > 800:
            self.recent.discard(self.history.pop(0))
        return message
