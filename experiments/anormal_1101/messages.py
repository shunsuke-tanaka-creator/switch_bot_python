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

TURNS = "assets/turns.txt"
THREADS = "assets/threads.txt"
FILES = (
    "assets/everyday.txt",
    "assets/calendar.txt",
    "assets/projects.txt",
    "assets/interests.txt",
    "assets/notes.txt",
    TURNS,
    THREADS,
)
TERM = re.compile(r"\{([^{}]*)\}")


@lru_cache
def read_scenes(turns_only=False):
    scenes = defaultdict(list)
    for path in FILES:
        if path == THREADS or (path == TURNS) != turns_only:
            continue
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


@lru_cache
def read_threads():
    scenes = defaultdict(list)
    section = None
    for line in (HERE / THREADS).read_text(encoding="utf8").splitlines():
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            continue
        fields = [s.split("／") for s in line.split("｜")]
        if (
            len(fields) != 3
            or not section
            or any(
                token.count("◯") != 1 or "{" in TERM.sub("", token) or "}" in TERM.sub("", token)
                for group in fields[1:]
                for token in group
            )
        ):
            raise ValueError(line)
        scenes[section].append(fields)
    return scenes


def compatible(text, topic, hour, month, at_home):
    """Reject specific clock, season and location conflicts, before producing a session."""
    if (hour < 6 or hour > 16) and any(
        k in text for k in ("木陰", "朝の光", "日差し", "日向", "光が入って", "青空", "日なた")
    ):
        return False
    if 5 <= month <= 9 and any(k in text for k in ("毛布", "あったかい靴下", "厚手の", "カイロ")):
        return False
    if (
        topic == "hobby.run"
        and at_home
        and any(
            w in text
            for w in (
                "走ってきた",
                "走った後",
                "軽く走って",
                "ジョギングを終えて",
                "帰りが楽だった",
                "走れた気がする",
            )
        )
    ):
        return False
    if topic == "morning" and (hour < 4 or hour > 11):
        return False
    return not any(
        text.count(word) > 1
        for word in ("バター", "全粒粉", "牛乳", "イースト", "おはよ", "確認し", "先に食べ", "おやすみ")
    )


class Messages:
    def __init__(self, person, split):
        self.person = person
        self.r = random.Random(10000 * PROTOCOL["simulation_seeds"][split] + int(person.pid))
        self.scenes = read_scenes()
        self.turns = read_scenes(True)
        self.deck = defaultdict(list)
        self.recent = set()
        self.history = []
        self.threads = read_threads()
        self.waiting = {}
        self.pairs = []
        self.message_number = 0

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
            night = 18 if 4 <= month <= 9 else 17
            return "walk" if 6 <= hour < night else "walk.afterdark"
        if 4 <= hour <= 11 and (task == PREP or (hour < 9 and place == HOME)):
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

    def link(self, topic, main):
        """Optionally include the preceding conversational turn about the same situation."""
        probability = {"brief": 0.49, "plain": 0.69, "soft": 0.72}[self.person.voice]
        if topic not in self.turns or self.r.random() >= probability:
            return main
        # Keep replies brief when the main point already has a long explanation.
        if len(main) > 53:
            return main
        for _ in range(4):
            choices = self.r.choice(self.turns[topic])[0]
            lead = TERM.sub(lambda m: self.r.choice(m[1].split("/")), self.r.choice(choices))
            if any(lead[i : i + 4] in main for i in range(len(lead) - 3)):
                continue
            if any(
                word in main and word in lead
                for word in (
                    "ありがとう",
                    "おはよ",
                    "了解",
                    "承知",
                    "手が空",
                    "昼",
                    "ひと息",
                    "確認",
                    "見つか",
                    "予定",
                    "昨日",
                    "件",
                    "出発",
                    "お腹",
                    "風",
                    "写真",
                    "連絡",
                    "起き",
                )
            ):
                continue
            if (
                topic == "meal"
                and any(w in main for w in ("満足", "おなかいっぱい", "食べ終", "お腹いっぱい"))
                and any(
                    w in lead
                    for w in ("箸を", "食べ始め", "すいた", "ぺこぺこ", "いただきます", "先に食べ")
                )
            ):
                continue
            if lead.endswith("？") and main.endswith("？"):
                continue
            return lead + main
        return main

    def thread(self, topic, day, hour):
        pending = self.waiting.pop(topic, None)
        if pending:
            first_day, first_hour, index, reply = pending
            if day == first_day and 0 < hour - first_hour <= 6 and reply not in self.recent:
                self.pairs.append((index, self.message_number))
                return reply
        if topic not in self.threads or hour > 19 or self.r.random() > 0.22:
            return None
        for _ in range(3):
            nouns, starts, replies = self.r.choice(self.threads[topic])
            noun = self.r.choice(nouns)

            def expand(options):
                phrase = self.r.choice(options).replace("◯", noun)
                return TERM.sub(lambda m: self.r.choice(m[1].split("/")), phrase)

            text, reply = expand(starts), expand(replies)
            if text not in self.recent:
                self.waiting[topic] = (day, hour, self.message_number, reply)
                return text
        return None

    def __call__(self, task, place, hour, month, day):
        topic = self.topic(task, place, hour, month, day)
        message = self.thread(topic, day, hour)
        if message is None:
            for _ in range(18):
                proposal = self.link(topic, self.draw(topic))
                if compatible(proposal, topic, hour, month, place == HOME):
                    message = proposal
                    if message not in self.recent:
                        break
        if message is None:
            raise RuntimeError(f"No coherent phrase for {topic}/{hour}/{month}")
        self.message_number += 1
        self.history.append(message)
        self.recent.add(message)
        if len(self.history) > 800:
            expired = self.history.pop(0)
            if expired not in self.history:
                self.recent.discard(expired)
        return message
