"""Forward-only filter checks, including censoring and an independent transition matrix."""

import numpy as np
import pytest

from experiments.anormal_1101.duration_filter import forward as f
from experiments.anormal_1101.duration_filter import policy as p


def test_age_estimator_does_not_invent_either_boundary():
    labels = np.array([[1, 1, 0, 1, 1, 0, 1, 1, 1]], bool)
    x = f.learn(labels)
    assert x["width"] == 1
    assert x["at_risk"] == [2, 2, 0]
    assert x["exits"] == [0, 1, 0]
    np.testing.assert_allclose(x["initial"], [0.4, 0.4, 0.2, 0])
    # No transition connects two people, and no positive age is observable.
    with pytest.raises(ValueError):
        f.learn(np.array([[0, 0, 0], [1, 1, 1]], bool))


def test_open_tail_forward_matches_independent_markov_chain():
    obs = np.array([[-3.0, 2.0, 0.1, 7.0, -1.5, 0.02, -3.5, 0.4]])
    law = {
        "onset": 0.1,
        "end": 0.5,
        "initial": [0.2, 0.8, 0],
        "hazards": [0.5, 0.8, 0.3],
    }
    chain = np.array(
        [[0.9, 0.1, 0, 0], [0.5, 0, 0.5, 0], [0.8, 0, 0, 0.2], [0.3, 0, 0, 0.7]]
    )
    result = f.carry(np.array([0.4]), obs, law, aging=True)
    for t, gain in enumerate(f.GAINS):
        prior = np.array([0.6, 0.08, 0.32, 0])
        for k in range(obs.shape[1]):
            if k:
                prior = prior @ chain
                prior[1:] *= np.exp(gain * obs[0, k])
                prior /= prior.sum()
            assert abs(result[0, k, t] - prior[1:].sum()) < 1e-12


def test_equal_hazards_reduce_to_geometric_case_with_stable_extremes():
    labels = np.tile([1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0], (5, 1)).astype(bool)
    law = f.learn(labels)
    law["hazards"] = [law["end"]] * len(law["hazards"])
    x = np.random.default_rng(5).normal(size=(7, 130)) * 50
    init = np.linspace(0, 1, 7)
    np.testing.assert_allclose(
        f.carry(init, x, law, aging=True),
        f.carry(init, x, law, aging=False),
        atol=5e-14,
    )
    with pytest.raises(ValueError):
        f.carry(init, x, law, aging=False, gains=[0.0])


def test_interventions_on_future_scores_cannot_change_the_past_or_peers():
    rng = np.random.default_rng(41)
    laws = [f.learn(rng.random((4, 148)) < 0.4) for _ in range(3)]
    model = {"center": [0] * 3, "scale": [1] * 3, "base_logit": [-0.6] * 3}
    for k, n in (("full", 27), ("past", 24), ("current", 3)):
        model[k] = [{"coef": rng.normal(size=n + 1).tolist()} for _ in range(3)]
    x = rng.random((4, 72, 3))
    before = p.candidate_scores(x, model, laws)
    x[2] = 1 - x[2]
    x[:, 37:] = 0.1
    after = p.candidate_scores(x, model, laws)
    for k in before:
        np.testing.assert_array_equal(
            before[k][[0, 1, 3], :37], after[k][[0, 1, 3], :37]
        )
        assert (
            np.isfinite(before[k]).all()
            and before[k].min() >= 0
            and before[k].max() <= 1
        )


def test_ties_keep_first_gain_and_highest_threshold():
    y = np.ones((2, 8, 3), bool)
    z = np.full((2, 8, len(f.GAINS), 3), 0.4, np.float32)
    scored = p.tune(z, y)
    np.testing.assert_array_equal(scored["index"], [0, 0, 0])
    np.testing.assert_array_equal(scored["cuts"], np.full(3, 0.4, np.float32))
