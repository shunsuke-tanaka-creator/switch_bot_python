from types import SimpleNamespace

import numpy as np
import pytest

from experiments.anormal_1101.cadence import readout
from experiments.anormal_1101.metrics import choose_thresholds
from experiments.anormal_1101.windows import Windows


def cube(hours=40):
    return np.random.default_rng(256).uniform(0, 1, (2, hours, 3, 3)).astype(np.float32)


def test_factorial_inclusion_and_no_lookahead():
    p = cube(1620)
    a = readout.designs(readout.stacked_logits(p))
    b = readout.designs(readout.stacked_logits(p[:, :1500]))
    for rule, width in readout.COLUMNS.items():
        assert a[rule].shape == (3240, width)
        np.testing.assert_array_equal(
            b[rule], a[rule].reshape(2, -1, width)[:, :1500].reshape(-1, width)
        )
    np.testing.assert_array_equal(a["multi"][:, :27], a["history"])
    np.testing.assert_array_equal(a["duration"][:, :3], a["point"])
    np.testing.assert_array_equal(a["duration"][:, 3:], a["multi"][:, 27:])
    np.testing.assert_array_equal(a["history"][:, :3], a["point"])
    assert not a["history"][[0, 1620], 3:].any()


def test_q2_answers_do_not_train_heads_and_future_scores_do_not_change_past():
    p = cube(181 * 24)
    y = p[:, :, 0] + p[:, :, 2] > 1.2
    cut = choose_thresholds(y, p[:, :, 2])[0]
    original = readout.fit(y, p, cut)
    changed = y.copy()
    changed[:, readout.FIRST :] = ~changed[:, readout.FIRST :]
    other = readout.fit(changed, p, choose_thresholds(changed, p[:, :, 2])[0])
    assert original["heads"] == other["heads"]
    assert original["cuts"] != other["cuts"]
    check = readout.decisions(p, original)
    np.testing.assert_array_equal(check[0], p[:, :, 2] >= cut)
    p[:, 170:] = 0.5
    np.testing.assert_array_equal(
        check[:, :, :170], readout.decisions(p, original)[:, :, :170]
    )
    with pytest.raises(ValueError, match="Calibration"):
        readout.fit(y[:, :-1], p[:, :-1], cut)
    with pytest.raises(ValueError, match="Incomplete"):
        readout.decisions(p, dict(original, cuts={}))
    with pytest.raises(ValueError, match="suffix"):
        readout.stacked_logits(p[:, :, 1:])


def test_only_the_daily_suffix_is_replaced_for_all_detectors():
    state = (np.ones((1, 12, 2)), np.ones((1, 24, 2)), np.arange(56).reshape(1, 28, 2))
    original = {"x": state, "signals": state, "history": np.full((1, 2), 5.0)}
    bank = SimpleNamespace(
        windows=Windows(days=28, rhythm=True, pooled=True),
        input=lambda indices: original,
        positions=lambda name: name,
        day_counts=np.zeros(1),
    )
    for d in readout.DAYS:
        view = readout.Suffix(bank, d)
        smaller = view.input([0])
        assert view.windows is bank.windows and view.day_counts is bank.day_counts
        assert view.positions("dev") == "dev"
        for attr in ("signals", "x"):
            assert (
                smaller[attr][0] is original[attr][0]
                and smaller[attr][1] is original[attr][1]
            )
            np.testing.assert_array_equal(smaller[attr][2], original[attr][2][:, -d:])
        assert smaller["history"] is original["history"]
    with pytest.raises(ValueError, match="28"):
        readout.Suffix(bank, 4)
