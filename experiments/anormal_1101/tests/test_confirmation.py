"""Late answers, separate axes, unchanged thresholds, and independent training days."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.anormal_1101.common import CAL_END, DEV_END, FIT_END, WARMUP
from experiments.anormal_1101.confirmation.inputs import eligible
from experiments.anormal_1101.confirmation.replay import (
    DIM,
    POLICIES,
    History,
    kernel,
    replay,
)


def samples():
    t = np.array(
        [
            *(WARMUP + 24 * np.arange(6)),
            FIT_END,
            FIT_END + 24,
            CAL_END,
            CAL_END + 1,
            CAL_END + 2,
        ]
    )
    ids = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    return {
        "hour": t,
        "receipt": (t + 1) * 3600 + 1,
        "x": np.eye(DIM)[ids],
        "label": np.array(["task_1" if k else "task_0" for k in ids]),
        "ready": np.array([False] * 8 + [True, False, True]),
        "cal": np.array([2, 2, 0]),
    }


def test_confirmation_strict_future_barrier_and_axis():
    a = samples()
    counts, trace = replay(a, "behavior", "original")
    assert counts["eligible_profile"] == 1
    assert counts["passed_right"] == 3 and counts["shown_right"] == 2
    assert counts["added"] == 0 and not trace[1][3]
    with pytest.raises(ValueError):
        replay(a, "place", "original")
    a["hour"][-1] = DEV_END
    with pytest.raises(ValueError):
        replay(a, "behavior", "context")


@pytest.mark.parametrize("rule", POLICIES)
def test_unavailable_feedback_cannot_change_a_decision(rule):
    a = samples()
    a["receipt"][-3] += 3600
    _, first = replay(a, "behavior", rule)
    a["label"][-3] = "task_2"
    b, other = replay(a, "behavior", rule)
    assert first[:2] == other[:2]
    assert b["added"] == (2 if rule.endswith("_live") else 0)
    if not rule.endswith("_live"):
        assert first == other
    a["label"][-1] = "task_2"
    assert replay(a, "behavior", rule)[1] == other


def test_kernel_and_no_same_day_label_in_training():
    h = History(5)
    e = np.eye(DIM)
    h.add(WARMUP, e[0], "task_a")
    h.add(WARMUP + 5, e[0], "task_a")
    h.add(WARMUP + 25, e[1], "task_b")
    np.testing.assert_array_equal(h.encode(WARMUP, e[0], "context"), e[1])
    prior = h.encode(FIT_END, e[0], "time")
    np.testing.assert_allclose(np.linalg.norm(prior), 1)
    assert h.encode(FIT_END, e[0], "context")[1] < prior[1]
    h.add(CAL_END, e[2], "task_c")
    with pytest.raises(ValueError):
        h.encode(CAL_END, e[0], "context")
    values = kernel(168, e[0], np.array([0, 24]), e[:2], clock_only=True)
    np.testing.assert_array_equal(values, [3.0, 1.0])


def test_only_answers_delivered_before_each_cut_are_eligible():
    h = np.array([WARMUP - 1, WARMUP, FIT_END - 1, CAL_END - 1, CAL_END, DEV_END - 1])
    q = {
        "hour": h,
        "received_s": np.array([1, 1, 2, 1, 1, 50]),
        "shift": np.zeros(len(h)),
        "kind": np.full(len(h), 2),
        "choice": np.full(len(h), "place_123"),
    }
    np.testing.assert_array_equal(eligible(q, 2), [0, 1, 0, 0, 1, 0])
    assert not eligible(q, 3).any()
    q["choice"][4] = "unknown"
    q["received_s"][1] = -1
    assert not eligible(q, 2).any()


def test_same_people_and_positive_display_denominator_for_all_arms():
    from experiments.anormal_1101.confirmation import summary as s
    from experiments.anormal_1101.confirmation.replay import REASONS

    rows = []
    for method in s.MODES:
        for seed in [0] if method == "weekday" else s.PROTOCOL["locked_seeds"]:
            for person in s.PEOPLE:
                for axis in s.WIRE:
                    for policy in POLICIES:
                        improved = int(policy == "context_live")
                        rows.append(
                            {
                                "method": method,
                                "seed": seed,
                                "person": person,
                                "axis": axis,
                                "policy": policy,
                                "n": 10,
                                "train": 50,
                                "ready": 8,
                                "cal_n": 5,
                                "cal_correct": 4,
                                "cal_missing": 0,
                                "eligible_profile": 1,
                                "added": 0,
                                **dict.fromkeys(REASONS, 0),
                                "passed": 2 * improved,
                                "no_candidate": 10 - 2 * improved,
                                "shown": 2 * improved,
                                "shown_right": improved,
                            }
                        )
    summary, effects = s.analyze(rows)
    assert len(summary) == 40 and len(effects) == 264
    for row in summary:
        assert row["responses"] == 10 * len(s.PEOPLE)
        if row["policy"] == "context_live":
            assert row["correct_rate"] == row["wrong_rate"] == 0.1
            assert row["precision"] == 0.5
        else:
            assert row["precision"] is None
    diff = next(
        x
        for x in effects
        if x["policy"] == "context_live"
        and x["reference"] == "context"
        and x["metric"] == "display_rate"
        and x["method"] == "weekday"
    )
    np.testing.assert_allclose([diff["lo"], diff["hi"]], [0.2, 0.2])
    rows[-1]["ready"] = 3
    with pytest.raises(ValueError):
        s.analyze(rows)
