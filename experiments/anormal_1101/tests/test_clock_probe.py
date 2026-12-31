import numpy as np
import pytest

from experiments.anormal_1101.clock_probe import compare


def test_midnight_alignment_and_no_cross_person_average_of_the_timestamps():
    codes = np.arange(48)[None, :] + np.arange(3)[:, None] * 100000
    y = np.zeros((3, 48, 3), bool)
    y[:, 6::24, 2] = 1
    base = y.astype(float)
    other = base.copy()
    other[:, 6::24, 2] = 0
    records = list(compare(y, base, other, 0.5, codes))
    changed = {(r["start"], r["stop"]): r for r in records if r["horizon"] == "long" and r["switched"]}
    assert changed[1, 6]["changed"] == 0
    assert changed[7, 12]["changed"] == pytest.approx(1 / 6)
    assert changed[0, 23]["changed"] == pytest.approx(1 / 24)
    assert changed[0, 23]["f1"] == 0
    assert changed[0, 0]["n"] == 6
    other[1, 47, 2] = 1
    with pytest.raises(AssertionError):
        list(compare(y, base, other, 0.5, codes))
