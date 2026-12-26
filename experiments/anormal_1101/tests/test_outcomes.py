"""Edge cases for delay, adaptation, stratification and UI estimates."""

import numpy as np
import pytest

from experiments.anormal_1101.metrics import confusions
from experiments.anormal_1101.outcomes import (
    adaptation,
    adaptation_summary,
    daily_counts,
    delay_summary,
    event_outcomes,
    identity_outcomes,
    stratified,
)


def test_capped_delay_and_onsets_distinguish_preexisting_alerts():
    alerts = np.zeros((1, 36, 3), bool)
    ledger = [
        [dict(start=a, stop=b, scale=0, name="example") for a, b in [(0, 2), (4, 7), (8, 11), (14, 16)]]
    ]
    alerts[0, [0, 6, 7, 8, 10], 0] = True
    found = event_outcomes(ledger, alerts)
    assert [v["detected"] for v in found] == [1, 1, 1, 0]
    assert [v["first_h"] for v in found] == [1, 3, 1, None]
    assert [v["capped_h"] for v in found] == [1, 3, 1, 2]
    assert [v["already_on"] for v in found] == [0, 0, 1, 0]
    assert [v["onset_h"] for v in found] == [1, 3, 3, None]
    assert delay_summary(found)["short"]["detection_rate"] == 0.75


def test_only_negatives_enter_recovery_windows():
    n = 24 * 110
    flags = np.zeros((5, n, 3), bool)
    y = np.zeros_like(flags)
    flags[1, 60 * 24 : 70 * 24, 0] = True  # ten days high, then seven low
    flags[2, 60 * 24 :, 1] = True
    y[3, 60 * 24 : 90 * 24, 2] = True  # no eligible hours after change
    y[4, : 40 * 24, 2] = True  # no stable period
    marks = adaptation(y, flags, [60] * 5)
    assert [v["recovery_d"] for v in marks] == [7, 17, None, None, None]
    assert [v["capped_d"] for v in marks] == [7, 17, 28, None, None]
    assert [v["censored"] for v in marks] == [0, 0, 1, None, None]
    assert adaptation_summary(marks)["assessable"] == 3
    with pytest.raises(ValueError):
        adaptation(y, flags, [52] * 5)


def test_no_positive_recall_is_undefined_and_people_are_not_pooled():
    flags = np.zeros((2, 48, 3), bool)
    y = np.zeros_like(flags)
    y[0, :2, 0] = True
    flags[0, :2, 0] = True
    flags[1, 0, 1] = True
    np.testing.assert_array_equal(daily_counts(y, flags).sum(1), confusions(y, flags))
    rows = stratified(
        y,
        flags,
        [("subset", "both", np.ones((1, 48), bool)), ("subset", "one", np.array([[True], [False]]))],
    )
    assert rows[0]["f1"] == 0.5 and rows[0]["recall"] == 1
    assert rows[1]["recall"] is None and rows[1]["fp"] == 1
    assert rows[1]["fpr"] == pytest.approx(1 / 96)
    assert rows[4]["f1"] == 1 and rows[4]["people"] == 1


def test_unknown_and_suppressed_are_separate():
    truth = np.array([[[0, 0], [-2, -1], [1, 1]]])
    data = dict(
        ids=np.array([[[0, 1], [0, 1], [1, 0]]]),
        candidate=np.array([[[0, 0], [1, 1], [-1, 1]]]),
        display=np.array([[[0, -1], [-1, 0], [-1, -1]]]),
    )
    info = identity_outcomes(truth, truth, data)
    assert info[0]["n"] == 3 and info[0]["forced"] == pytest.approx(2 / 3)
    assert info[0]["known_only"] == 1 and info[0]["unseen"] == 1
    assert info[0]["display_acc"] == 1 and info[0]["candidate_acc"] == 0.5
    assert info[1]["n"] == 2 and info[1]["display_acc"] is None
