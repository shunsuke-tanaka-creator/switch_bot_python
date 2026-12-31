import numpy as np
import pytest

from experiments.anormal_1101.id_switch import scores, switch_delays


def test_windows_do_not_cross_unknowns_or_other_people():
    y = np.array([[1, 1, 2, 2, -1, 3, 3, 4, 4, 4, -2, 1], [-2] * 12])
    z = np.array([[1, 1, 1, 2, 3, 2, 4, 3, 3, 3, 4, 4], [1] * 12])
    success, elapsed, early = switch_delays(y, z)
    assert success.tolist() == [True, False]
    assert elapsed.tolist() == [2, 3]
    assert early.tolist() == [False, True]
    place, behavior = scores(np.stack((y, y), -1), np.stack((z, y), -1))
    assert place["people"] == 1 and place["switches"] == 2
    assert place["success"] == 0.5 and place["capped_h"] == 2.5
    assert behavior["same_f1"] == 1 and behavior["change_f1"] == 1 and behavior["delay_h"] == 1
    with pytest.raises(ValueError):
        scores(y, z)


def test_zero_available_pairs():
    r = scores(np.full((2, 4, 2), -1), np.zeros((2, 4, 2)))[0]
    assert r["pairs"] == 0 and r["change_f1"] is None and r["success"] is None
