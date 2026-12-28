from types import SimpleNamespace

import numpy as np
import pytest

from experiments.anormal_1101 import reference_filter as rf
from experiments.anormal_1101.reference import WEEK, recenter
from experiments.anormal_1101.windows import Windows, pooled_innovations, pooled_views


def source(hours, n=3):
    rng = np.random.default_rng(13)
    z = rng.normal(size=(n, hours, 4)).astype(np.float32)
    obs = rng.random(z.shape) > 0.2
    z[~obs] = 0
    return np.concatenate([z, np.abs(z), obs], axis=-1)


def test_removing_one_past_match_preserves_the_current_observation_and_masks():
    x = np.zeros((2, 10 * WEEK, 3), np.float32)
    x[:, :, 2] = 1
    x[:, 11, 0] = 4
    x[:, 11 + WEEK, 0] = 2
    x[:, 11 + 2 * WEEK, 2] = 0
    flags = np.zeros(x.shape[:2], bool)
    np.testing.assert_array_equal(rf.adjust(x, flags), recenter(x, 1))
    flags[1, 11] = True
    out = rf.adjust(x, flags)
    assert out[1, 11, 0] == 4
    assert out[0, 11 + WEEK, 0] == pytest.approx(2 - 4 / 5)
    assert out[1, 11 + WEEK, 0] == 2
    assert out[1, 11 + 3 * WEEK, 0] == pytest.approx(-2 / 5)
    np.testing.assert_array_equal(out[:, 11 + 2 * WEEK, :], 0)
    assert out[1, 11 + 9 * WEEK, 0] == out[0, 11 + 9 * WEEK, 0]
    np.testing.assert_array_equal(out[:, :, 1], np.abs(out[:, :, 0]))


def test_marks_require_seven_days_before_affecting_a_readout_and_never_cross_people():
    x = source(2800)
    flags = np.zeros(x.shape[:2], bool)
    original = rf.adjust(x, flags)
    flags[0, -400:] = True
    guarded = rf.adjust(x, flags)
    np.testing.assert_array_equal(guarded[:, : -400 + WEEK], original[:, : -400 + WEEK])
    np.testing.assert_array_equal(guarded[1:], original[1:])
    assert np.max(abs(guarded[0] - original[0])) > 0.01
    np.testing.assert_array_equal(
        rf.adjust(x[:, :2750], flags[:, :2750]), guarded[:, :2750]
    )
    with pytest.raises(ValueError):
        rf.adjust(x, flags.astype(float))


def test_alignment_across_splits_includes_the_oldest_lag_of_the_first_day():
    n = len(rf.PEOPLE)
    x = source(rf.PRIOR + 1024, n)
    rng = np.random.default_rng(104)
    flags = rng.random(x.shape[:2]) < 0.2
    size = 512 + 27 * 24
    w = Windows(anchor_gap=1, pooled=True, rhythm=True)
    tail = x[:, 512:]
    old_hour, old_day = pooled_views(tail, w, size)
    bank = SimpleNamespace(
        windows=w,
        base=100,
        rhythm={"hour": old_hour, "day": old_day, "micro": object()},
    )
    empty = rf.second_bank(bank, tail, np.zeros(tail.shape[:2], bool))
    for key in ("day", "hour"):
        np.testing.assert_array_equal(empty.rhythm[key], bank.rhythm[key])
    past = rf.encode_past(flags[:, 512:-512])
    old = rf.decode_past(past)
    np.testing.assert_array_equal(old, flags[:, 512:-512])
    update = rf.second_bank(bank, tail, np.concatenate([old, flags[:, -512:]], 1))
    complete = rf.adjust(x, flags)
    np.testing.assert_array_equal(update.rhythm["hour"], complete[:, -size:])
    np.testing.assert_array_equal(
        update.rhythm["day"], pooled_innovations(complete)[:, -size:]
    )
    assert bank.rhythm["micro"] is update.rhythm["micro"]
    assert bank.rhythm["hour"] is old_hour
    with pytest.raises(ValueError):
        rf.decode_past("AA==")
    with pytest.raises(ValueError):
        rf.second_bank(bank, tail[:, 1:], flags[:, 513:])


def test_summary_keeps_the_same_alarms_for_both_second_pass_thresholds():
    rng = np.random.default_rng(29)
    y = rng.random((5, 48, 3)) < 0.25
    p = np.where(y, 0.7, 0.1).astype(np.float32)
    rec = {"threshold": [0.8] * 3, "recalibrated": [0.6] * 3}
    rows = {name: (p, p, rec) for _, _, name in rf.job_list()}
    stages = rf.summarize(rows, y, {"past": np.zeros(y.shape[:2], bool)})
    assert len(stages["performance"]) == 30
    assert len(stages["effects"]) == 8
    for r in stages["performance"]:
        assert r["past"] is None
        assert r["macro"] == int(r["rule"] == "recalibrated")
    for r in stages["effects"]:
        assert r["difference"] == int(r["rule"] == "recalibrated")
    assert (
        len([r for r in stages["intervals"] if r["contrast"] == "independent-best"])
        == 12
    )
