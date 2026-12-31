"""Attention diagnostics must hold the input, recurrent states and readout heads fixed."""

import numpy as np
import pytest
import torch

from experiments.anormal_1101.cohort import prediction
from experiments.anormal_1101.sparse_text import trace
from experiments.anormal_1101.sparse_text import trace_stats as stats
from experiments.anormal_1101.tests.test_sparse_text_reader import build


@pytest.mark.parametrize("reader", ["within", "cross"])
@pytest.mark.parametrize("view", ["pooled", "clock"])
@pytest.mark.parametrize("method", ["single", "shared", "independent"])
@torch.no_grad()
def test_zero_corrections_and_nonzero_replay(method, view, reader):
    net, batch = build(method, view, reader)
    with pytest.raises(ValueError, match="inference"):
        trace.compare(net.train(), batch)
    net.eval()
    prob, location = trace.compare(net, batch)
    assert prob.shape == (6, 12, 3) and location.shape == (12, 3, 3)
    for p in prob:
        np.testing.assert_array_equal(net(batch)["logits"].sigmoid().numpy(), p)
    for pool in net.attention:
        pool.adjust.weight.normal_(0, 0.15)
    prob2, location2 = trace.compare(net, batch)
    np.testing.assert_array_equal(prob2[0], net(batch)["logits"].sigmoid().numpy())
    np.testing.assert_array_equal(prob2[4], prob[0])
    np.testing.assert_array_equal(location, location2)
    stats.validate_location(location)
    assert all((prob2[0] != v).any() for v in prob2[1:])
    assert prediction.fingerprint(prob2[0]) != prediction.fingerprint(prob2[1])


def test_perturb_one_stream_and_keep_other_queries():
    net, _ = build("independent", "clock", "cross")
    for pool in net.attention:
        torch.nn.init.eye_(pool.adjust.weight)
    h = [torch.randn(3, n, 32) for n in stats.STEPS]
    read = trace.remove_correction(net, h)
    torch.testing.assert_close(net.read(h), read[0], atol=0, rtol=0)
    for j in range(3):
        torch.testing.assert_close(read[-2][:, j], h[j][:, -1])
        for i in range(3):
            torch.testing.assert_close(
                read[1 + i][:, j], h[j][:, -1] if i == j else read[0][:, j]
            )
        pool = net.attention[j]
        end = h[j][:, -1]
        torch.testing.assert_close(
            read[-1][:, j], end + pool(h[j], torch.zeros_like(end))
        )


def test_lag_is_in_steps_and_entropy_handles_zero_probability():
    w = torch.tensor([[0, 0, 0, 1], [0.25] * 4, [1, 0, 0, 0]], dtype=torch.float64)
    a = trace.position_stats(w).numpy()
    np.testing.assert_allclose(a, [[0, 1, 0], [1.5, 0.25, 1], [3, 0, 0]])
    with pytest.raises(ValueError):
        trace.position_stats(w * 0.9)
    with pytest.raises(ValueError):
        stats.validate_location(np.full((12, 3, 3), np.nan))


def test_scales_are_averaged_per_person_and_no_recalibration():
    y = np.zeros((2, 10, 3), bool)
    y[0, 0, 0] = True
    y[1, 3, 1] = True
    v = np.repeat(y[None], 6, axis=0)
    v[2, 0, 1, 0] = True
    scores, t, b = stats.compare(y, v)
    np.testing.assert_allclose(scores[0, :, 0], [1 / 3, 1 / 3])
    np.testing.assert_allclose(scores[2, 0], [2 / 9, 2 / 3, 0, 0])
    assert b[2, 0, 0] == 1 and t[2, 0, 0] == 1
    with pytest.raises(ValueError):
        stats.compare(y, v[1:])


def test_joint_intervals_use_the_macro_family_only():
    rng = np.random.default_rng(4)
    weights = stats.weight_matrix()
    assert weights.shape == (5000, 84) and np.array_equal(
        weights, stats.weight_matrix()
    )
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    values = np.zeros((60, 7, 12, 4))
    values[..., 1:] = rng.standard_normal(values[..., 1:].shape)
    assert stats.joint(values, weights)[-1] == 0
    values[1, ..., 0] = rng.standard_normal((7, 12))
    mean, _, _, critical = stats.joint(values, weights)
    one = weights @ values[1, ..., 0].ravel()
    np.testing.assert_allclose(critical, np.quantile(abs(one - mean[1, 0]), 0.95))
    assert len(list(stats.keys())) == 84 and len(set(stats.keys())) == 84


def test_refuse_incomplete_registration_and_unpublished_weights(tmp_path):
    with pytest.raises(FileNotFoundError):
        trace.signature(tmp_path)
    with trace.staged() as dev:
        assert set(stats.keys()) == {
            k for k in dev.tr.roster() if k[2] in ("within", "cross")
        }
        assert dev.VERSION == "1301-u1"
