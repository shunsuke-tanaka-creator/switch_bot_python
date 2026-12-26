"""Subjective keyboard replies on a private, read-only overlay of the prefix.

The original timelines, estimates, labels and calibration remain immutable. The
overlay delegates every field except this person's received EMA history.
"""

from __future__ import annotations

import json
from datetime import timedelta

import numpy as np

from research.data import SCALES, dt

from .answers import KINDS, causal_histories, score_fields
from .common import CAL_END, DEV_END, PEOPLE, PREFIX, corpus, load_npz
from .prepare import join_questions
from .runtime import timestamp
from .windows import unpack

SCOPES = ("current", "daily")
CAPTIONS = ("気分のよさ", "疲労", "ストレス", "集中度", "眠気")


def ask_scores(scope, read=input):
    if scope not in SCOPES:
        raise ValueError("Unknown scale group")
    print("今の状態を教えてください" if scope == "current" else "今日全体の状態を振り返りますか？")
    print("1（低い）から5（高い）まで。答えない項目は空のまま送信できます。")
    scores = []
    for label in CAPTIONS:
        value = read(label + "  ").strip()
        if value and value not in ("1", "2", "3", "4", "5"):
            raise ValueError("1〜5のいずれかを入力するか、空のまま送信してください。")
        scores.append(int(value or 0))
    return scores if any(scores) else None


def score_row(pid, scope, scores, hour, response=10, delay=12):
    if pid not in PEOPLE or scope not in SCOPES or not CAL_END <= hour < DEV_END:
        raise ValueError("Replay is only available for registered development examples")
    if not 0 < response <= delay or len(scores) != len(SCALES) or not any(scores):
        raise ValueError("Invalid response")
    if any(type(v) is not int or not 0 <= v <= 5 for v in scores):
        raise ValueError("Invalid score")
    moment = timestamp(hour)
    answered = (moment + timedelta(seconds=response)).isoformat()
    event = f"keyboard-{pid}-{scope}-{hour}"
    return dict(
        kind="narrative",
        id=event,
        participant=pid,
        at=answered,
        payload=dict(
            participant_id=pid,
            event_id=event,
            received_at=(moment + timedelta(seconds=delay)).isoformat(),
            question_shown_at=moment.isoformat(),
            detected_at=moment.isoformat(),
            answered_at=answered,
            question={"kind": KINDS[SCOPES.index(scope)]},
            answer=dict(free_text=json.dumps(score_fields(scores))),
        ),
    )


def add_replies(pid, original, additions):
    """Replay at answer availability, never at the date a question was later reviewed."""
    fields = ("kind", "hour", "shift", "received_s", "choice", "scores")
    appended = {k: [] for k in fields}
    for item in additions:
        row = item["row"]
        payload = row["payload"]
        h = item["hour"]
        if pid != row["participant"] or pid != payload["participant_id"] or pid not in PEOPLE:
            raise ValueError("A reply cannot be transferred to another participant")
        if not CAL_END <= h < DEV_END or dt(payload["detected_at"]) != timestamp(h):
            raise ValueError("Not a development reply")
        scope = KINDS[:2].index(payload["question"]["kind"])
        answer = json.loads(payload["answer"]["free_text"])
        if (
            set(answer) - set(SCALES)
            or not answer
            or any(type(v) is not int or not 1 <= v <= 5 for v in answer.values())
        ):
            raise ValueError("Unexpected item in reply")
        received = max(dt(payload["received_at"]), dt(payload["answered_at"]), dt(row["at"]))
        lag = int((received - timestamp(h)).total_seconds())
        if lag < 0:
            raise ValueError("Backdated reply")
        values = [scope, h, 0, lag, "", [answer.get(k, 0) for k in SCALES]]
        for k, value in zip(fields, values):
            appended[k].append(value)
    return (
        {key: np.concatenate([original[key], appended[key]]) for key in fields} if additions else original
    )


class WithReplies:
    """Proxy for explicit replay, deliberately unavailable to training or scoring."""

    def __init__(self, bank, pid, history):
        if bank.part != "prefix" or bank.condition != "observed":
            raise ValueError("Only prefix replay is supported")
        self.bank = bank
        self.index = PEOPLE.index(pid)
        self.updated = history

    def __getattr__(self, key):
        return getattr(self.bank, key)

    def input(self, codes):
        person, t = unpack(codes)
        if np.any(t < CAL_END) or np.any(t >= DEV_END) or np.any(person != self.index):
            raise ValueError("Only this person's development hours can be replayed")
        data = self.bank.input(codes)
        data["history"] = self.updated[t]
        return data

    def positions(self, part):
        raise ValueError("Keyboard replies are excluded from all registered comparisons")

    def supervise(self, codes):
        raise ValueError("Keyboard replies never update registered weights")


def replay_history(root, pid, records, bank):
    additions = [item for item in records if item["row"]["kind"] == "narrative"]
    if not additions:
        return bank
    original = join_questions([(s, load_npz(corpus(root, pid, s) / "answers.npz")) for s in PREFIX])
    history = causal_histories(add_replies(pid, original, additions), DEV_END)
    return WithReplies(bank, pid, history)
