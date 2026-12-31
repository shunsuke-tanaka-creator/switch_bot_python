"""Delayed and partial keyboard replies affect only the intended participant and scope."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.anormal_1101.answers import causal_histories
from experiments.anormal_1101.common import CAL_END, DEV_END
from experiments.anormal_1101.ema_replay import (
    WithReplies,
    add_replies,
    ask_scores,
    score_row,
)


def test_prompt_only_uses_answered_items():
    it = iter(["4", "", "3", "2", "1"])
    assert ask_scores("current", lambda _: next(it)) == [4, 0, 3, 2, 1]
    assert ask_scores("daily", lambda _: "") is None
    with pytest.raises(ValueError):
        ask_scores("current", lambda _: "6")
    with pytest.raises(ValueError):
        score_row("1101", "daily", [0] * 5, CAL_END)


def test_delayed_reply_influences_only_one_current_item_after_arrival():
    base = dict(
        hour=np.array([0, 24, 48]),
        kind=np.zeros(3, int),
        shift=np.zeros(3, int),
        received_s=np.full(3, 20),
        choice=np.array([""] * 3),
        scores=np.full((3, 5), 4),
    )
    pid, hour = "1101", CAL_END
    reply = dict(hour=hour, row=score_row(pid, "current", [2, 0, 0, 0, 0], hour, delay=3600))
    original = causal_histories(base, DEV_END)
    merged = causal_histories(add_replies(pid, base, [reply]), DEV_END)
    np.testing.assert_array_equal(original[: hour + 2], merged[: hour + 2])
    assert merged[hour + 2, 0, 0] == 3.5
    np.testing.assert_array_equal(original[:, 1], merged[:, 1])
    np.testing.assert_array_equal(original[:, 0, 1:5], merged[:, 0, 1:5])
    with pytest.raises(ValueError, match="another participant"):
        add_replies("1102", base, [reply])
    fake = SimpleNamespace(
        part="prefix", condition="observed", input=lambda codes: dict(history=original[codes])
    )
    overlay = WithReplies(fake, pid, merged)
    assert overlay.input(np.array([hour + 2]))["history"][0, 0, 0] == 3.5
    assert fake.input(np.array([hour + 2]))["history"][0, 0, 0] == 4
    for time in [hour - 1, DEV_END, 100_000 + hour]:
        with pytest.raises(ValueError):
            overlay.input(np.array([time]))
    with pytest.raises(ValueError):
        overlay.positions("dev")
    with pytest.raises(ValueError):
        overlay.supervise(np.array([hour]))


def test_cannot_fake_timestamp():
    row = score_row("1104", "daily", [1, 3, 4, 0, 1], CAL_END)
    with pytest.raises(ValueError, match="development"):
        add_replies("1104", {}, [dict(row=row, hour=CAL_END + 1)])
