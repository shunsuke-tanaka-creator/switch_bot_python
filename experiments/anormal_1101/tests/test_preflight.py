import copy

import numpy as np
import pytest

from experiments.anormal_1101.metrics import choose_thresholds, summarize
from experiments.anormal_1101.preflight import check_outputs, check_saved


def test_wrong_id_or_calibration_threshold_or_stale_metric_are_detected():
    rng = np.random.default_rng(731)
    y = rng.random((3, 96, 3)) > 0.7
    truth = dict(y=y, ids=rng.integers(-1, 4, size=(3, 96, 2)), ema=rng.integers(0, 6, size=(3, 96, 2, 5)))
    pred = dict(
        prob=rng.random(y.shape),
        ids=np.zeros_like(truth["ids"]),
        ema=np.ones_like(truth["ema"]),
        confidence=np.zeros((3, 96, 2)),
        margin=np.zeros((3, 96, 2)),
    )
    cut, _ = choose_thresholds(y, pred["prob"])
    score = summarize(truth, pred, cut)
    check_saved(truth, pred, cut, score, calibration=True)
    with pytest.raises(AssertionError):
        check_saved(truth, pred, cut + 0.01, score, calibration=True)
    with pytest.raises(AssertionError):
        check_saved(truth, pred, cut, dict(score, macro=score["macro"] + 0.01))
    assert max(check_outputs(pred, pred).values()) == 0
    changed = copy.deepcopy(pred)
    changed["ids"][2, 27, 1] = 2
    with pytest.raises(AssertionError):
        check_outputs(changed, pred)
