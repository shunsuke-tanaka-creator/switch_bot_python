"""Every clock used once. Compare control's analytic F1 gradient with autograd."""

import numpy as np
import pytest
import torch

from experiments.anormal_1101.objectives import batches, logistic_penalty, soft_f1_loss
from experiments.anormal_1101.trial import Fit


def test_unmodified_order_and_personal_tail_coverage():
    pos = np.arange(4 * 57).reshape(4, 57)
    a = list(batches(pos, 16, 37, 2, False))
    np.testing.assert_array_equal(
        np.concatenate(a), np.random.default_rng([37, 2]).permutation(pos.ravel())
    )
    b = list(batches(pos, 16, 37, 2, True))
    assert all(len(np.unique(x // 57)) == 1 for x in b)
    assert sum(len(x) < 16 for x in b) == 4
    np.testing.assert_array_equal(np.sort(np.concatenate(b)), pos.ravel())
    np.testing.assert_array_equal(np.concatenate(list(batches(pos, 16, 37, 2, True))), np.concatenate(b))
    with pytest.raises(ValueError):
        Fit(soft_f1=0.25)


def test_statistical_objective_matches_autograd():
    rng = np.random.default_rng(371)
    target = (rng.random((4, 72, 3)) < 0.13).astype(float)
    target[1, :, 0] = 0
    z = torch.tensor(rng.normal(size=target.shape), requires_grad=True)
    expected = sum(soft_f1_loss(g, torch.tensor(t)) for g, t in zip(z, target)) * (3 / len(z))
    expected.backward()
    actual, grad = logistic_penalty(z.detach().sigmoid().numpy().reshape(-1, 3), target.reshape(-1, 3), 4)
    assert actual == pytest.approx(expected.item(), abs=1.0e-12)
    np.testing.assert_allclose(grad, z.grad.numpy().reshape(-1, 3), rtol=1.0e-12, atol=1.0e-12)
    assert not grad.reshape(target.shape)[1, :, 0].any()


def test_group_mask_over_whole_day_series_keeps_observation_flags():
    from experiments.anormal_1101.objectives import INDEX, mask_deviations

    n = len(INDEX)
    source = torch.randn(32, 28, n * 3)
    torch.testing.assert_close(mask_deviations(source, 0), source)
    off = mask_deviations(source, 1)
    torch.testing.assert_close(off[:, :, 2 * n :], source[:, :, 2 * n :])
    assert not off[:, :, : 2 * n].count_nonzero()
    torch.manual_seed(37)
    mixed = mask_deviations(torch.ones_like(source), 0.4)
    assert (mixed == mixed[:, :1]).all()
    assert (mixed[:, :, :n] == mixed[:, :, n : 2 * n]).all() and (mixed[:, :, 2 * n :] == 1).all()
    assert (mixed[:, :, 0] == 0).any() and (mixed[:, :, 0] == 1).any()
    for j, group in enumerate(INDEX):
        assert (mixed[:, :, j] == mixed[:, :, INDEX.index(group)]).all()


def test_split_focal_gradient_retains_exact_short_loss():
    from experiments.anormal_1101.network import losses

    with pytest.raises(ValueError):
        Fit(keep_short_bce=True)
    z = torch.linspace(-3, 3, steps=12).view(4, 3).requires_grad_(True)
    labels = (torch.arange(12).view(4, 3) % 2).float()
    esti = dict(logits=z, ema=torch.ones(4, 2, 5), similarity=torch.zeros(4, 2, 3))
    data = dict(y=labels, ema=torch.ones(4, 2, 5), ids=torch.zeros(4, 2, dtype=torch.long))

    def grad(power, keep):
        scalar, _ = losses(esti, data, torch.tensor([2.0, 3.0, 1.5]), focal=power, keep_short_bce=keep)
        return torch.autograd.grad(scalar, z)[0]

    plain, focal, piece = grad(0.0, False), grad(1.5, False), grad(1.5, True)
    torch.testing.assert_close(plain[:, 0], piece[:, 0], atol=0, rtol=0)
    torch.testing.assert_close(focal[:, 1:], piece[:, 1:], atol=0, rtol=0)
    assert not torch.equal(focal[:, 0], piece[:, 0])
