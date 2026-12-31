import numpy as np
import pytest

from experiments.anormal_1101.transitions import elapsed, intervals, profile


def test_age_left_censoring_and_no_wrap():
    truth = np.zeros((2, 8, 3), int)
    truth[0, :, 0] = [1, 1, 0, 0, 1, 1, 1, 0]
    age = elapsed(truth)
    assert age[0, :, 0].tolist() == [0, 0, 1, 2, 1, 2, 3, 1]
    assert not np.any(age[1])
    assert not np.any(age[:, :, 1:])
    with pytest.raises(ValueError):
        elapsed(truth[:, :, 0])


def test_person_weight_and_repeated_opportunities():
    truth = np.zeros((3, 55, 3), bool)
    truth[0, 1:50, 2] = True
    truth[1, 2:15, 2] = True
    truth[1, 16:21, 2] = True
    alarm = np.zeros_like(truth)
    alarm[0, 1:25, 2] = True
    alarm[1, 15, 2] = True
    records = profile(list(intervals(truth)), alarm)
    q = {(r["phase"], r["first_hour"]): r for r in records if r["horizon"] == "long"}
    d1 = q["after_start", 1]
    assert (d1["n"], d1["people"], d1["alerts"], d1["alert_rate"]) == (42, 2, 24, 0.5)
    assert q["after_start", 25]["people"] == 1
    assert q["after_start", 49]["n"] == 1
    assert q["after_start", 73]["alert_rate"] is None
    # The one-hour gap between the two spells is counted only until the new onset.
    r = q["after_end", 1]
    assert r["n"] == 5 + 1 + 24
    assert r["alert_rate"] == pytest.approx((0 + 1 / 25) / 2)
    assert q["negative", 0]["people"] == 3
    assert q["positive", 0]["people"] == 2
    assert q["positive", 0]["n"] + q["negative", 0]["n"] == 3 * 55
