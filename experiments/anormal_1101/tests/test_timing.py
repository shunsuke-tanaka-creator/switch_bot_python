import numpy as np
import pytest

from experiments.anormal_1101.common import PEOPLE
from experiments.anormal_1101.network import MODES
from experiments.anormal_1101.outcomes import event_outcomes
from experiments.anormal_1101.timing import (
    components,
    persistent_hours,
    timing_intervals,
)


def test_sustained_false_alarms_include_ends_of_window():
    assert persistent_hours([0, 0, 0], 1) == 0
    assert persistent_hours([1] * 24 + [0] + [1] * 23) == 24
    assert persistent_hours([1, 1, 0, 1, 0, 1, 1, 1], 2) == 5
    with pytest.raises(ValueError):
        persistent_hours([[1, 0], [0, 1]])


def scenario(succeed):
    y = np.zeros((3, 72, 3), bool)
    flags = np.zeros_like(y)
    y[0, 4:6, 0] = 1
    y[1, 12:13, 0] = 1
    y[1, 24:25, 0] = 1
    flags[0, 5:30, 0] = 1
    flags[0, 38:40, 1] = 1
    flags[1, 23:26, 2] = 1
    flags[1, 24:25, 0] = succeed
    episodes = [
        [dict(scale=0, name="a", start=4, stop=6)],
        [dict(scale=0, name="b", start=i, stop=i + 1) for i in (12, 24)],
        [],
    ]
    rec = [
        dict(person=PEOPLE[i], assessable=i != 2, censored=(1, 0, None)[i], capped_d=(28, 10, None)[i])
        for i in range(3)
    ]
    return components(y, flags, event_outcomes(episodes, flags), rec)


def test_continuation_is_counted_in_duration_but_not_new_firing():
    r = scenario(True)
    assert r["any", "false_starts_per_720_normal_h", True].tolist() == [[720, 70], [720, 70], [0, 72]]
    assert r["any", "persistent_false_hour_rate", True][:, 0].tolist() == [24, 0, 0]
    assert r["any", "pooled_false_hour_rate", True][:, 0].tolist() == [26, 2, 0]
    assert r["short", "within_1h", False][:, 0].tolist() == [0, 1, 0]
    assert r["short", "fraction_before_detection", True][:, 0].tolist() == [0.5, 1, 0]


def test_pool_events_within_each_draw_before_averaging_seeds():
    seeds = [37, 73]
    cases = {
        (m, s): scenario(m == "independent" and s == 37)
        for m in MODES
        for s in ([0] if m == "weekday" else seeds)
    }
    results = list(timing_intervals(cases, seeds, 5000))
    index = {(r["metric"], r["contrast"]): r for r in results}
    r = index["detection_rate", "independent"]
    assert (r["support"], r["people"]) == (3, 2)
    assert r["estimate"] == pytest.approx((2 / 3 + 1 / 3) / 2)
    assert r["lo"] == pytest.approx(0) and r["hi"] == pytest.approx(1)
    assert index["detection_rate", "independent-best"]["estimate"] == pytest.approx(1 / 6)
    assert index["capped_d", "weekday"]["estimate"] == 19
    assert index["capped_d", "weekday"]["seed_sd"] is None
    assert index["capped_d", "weekday"]["people"] == 2
    assert index["fraction_before_detection", "independent-best"]["estimate"] == pytest.approx(-1 / 6)
    cases["independent", 37]["short", "detection_rate", False][1, 1] += 1
    with pytest.raises(ValueError, match="denominators"):
        list(timing_intervals(cases, seeds, 100))
