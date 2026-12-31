"""Do not introduce extra keyboard prompts or edit an already answered question."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.anormal_1101 import keyboard
from experiments.anormal_1101.cohort import feedback
from experiments.anormal_1101.common import (
    CAL_END,
    DEV_END,
    FIT_END,
    PEOPLE,
    write_json,
)


def test_displayed_but_unanswered_prompt_only():
    first = CAL_END - FIT_END
    q = {
        "hour": first + np.arange(-1, 7),
        "kind": np.array([2, 2, 2, 2, 2, 0, 1, 3]),
        "shift": np.array([0, 0, 0, 0, -600, 0, 0, 0]),
        "response_s": np.array([-1, -1, 7, -1, -1, -1, -1, -1]),
        "received_s": np.array([-1, -1, -1, 6, -1, -1, -1, -1]),
    }
    fresh = np.ones(DEV_END, bool)
    assert feedback.offered(q, "place", fresh) == [CAL_END]
    assert feedback.offered(q, "current", fresh) == [CAL_END + 4]
    assert feedback.offered(q, "daily", fresh) == [CAL_END + 5]
    assert feedback.offered(q, "task", fresh) == [CAL_END + 6]
    fresh[CAL_END] = False
    with pytest.raises(ValueError, match="history"):
        feedback.offered(q, "place", fresh)


def test_separate_axes_and_missed_opportunities_remain_chronological(tmp_path):
    pid = PEOPLE[0]
    choices = {"place": [CAL_END], "task": [CAL_END + 6]}

    def record(t, axis, row):
        write_json(
            tmp_path / f"{t:06d}.json",
            {"hour": t, "axis": axis, "pid": pid, "row": row},
        )

    record(CAL_END, "place", None)
    record(CAL_END + 6, "task", keyboard.label_row(pid, "task", "task_17", CAL_END + 6))
    rows = feedback.records(tmp_path, pid, choices)
    assert len(rows) == 2 and rows[0]["row"] is None
    with pytest.raises(ValueError, match="personal"):
        feedback.records(tmp_path, PEOPLE[1], choices)
    with pytest.raises(ValueError, match="personal"):
        feedback.records(tmp_path, pid, {**choices, "place": [CAL_END + 1]})
    record(
        CAL_END + 6, "task", keyboard.label_row(pid, "place", "place_17", CAL_END + 6)
    )
    with pytest.raises(ValueError, match="prompt"):
        feedback.records(tmp_path, pid, choices)
