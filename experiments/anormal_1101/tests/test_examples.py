import numpy as np
import pytest

from experiments.anormal_1101.examples import select, timeline


def test_case_is_chosen_before_reading_any_model_predictions():
    y = np.zeros((24 * 18, 3), bool)
    plans = np.zeros(18, bool)
    plans[[0, 9, 11, 12]] = True
    y[220:222, 0] = True
    y[300:302, 0] = True
    cases = [dict(scale=0, start=a, stop=a + 2, name="A") for a in (300, 220)]
    assert select(y, plans, cases, 0) == (220, 222, 3, "A")
    assert select(y, plans, cases, None)[:3] == (264, 288, 0)
    with pytest.raises(ValueError):
        select(y, plans, cases, 2)


def test_case_chart_keeps_any_alarms_and_seed_disagreement():
    y = np.zeros((48, 3), bool)
    y[24:, 2] = 1
    h = np.zeros(48, bool)
    h[12:36] = True
    pred = np.zeros((2, 48, 3), bool)
    pred[0, 24:, 2] = True
    pred[1, 24, 1] = True
    daily = list(timeline(y, h, {"test": pred}, 2, 24, 48, 0))
    assert len(daily) == 1
    assert daily[0]["target"] == 1 and daily[0]["session"] == 0.5 and daily[0]["test"] == 0.5
    hourly = list(timeline(y, h, {"test": pred}, None, 24, 48, 0))
    assert hourly[0]["test"] == 1 and hourly[1]["test"] == 0.5
