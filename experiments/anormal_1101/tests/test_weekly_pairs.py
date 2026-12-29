"""W1 pairing, loss scale, isolation of histories, and training controls."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from experiments.anormal_1101.weekly_pairs import pairs
from experiments.anormal_1101.windows import ids_for, unpack


def test_matched_schedule_partitions_all_training_hours_and_has_no_targets():
    codes = ids_for("train")
    blocks = list(pairs.batches(codes, 37, 1))
    assert len(blocks) == 791 and len(blocks[-1].codes) == 224
    assert sum(len(b.left) for b in blocks) == 100800
    np.testing.assert_array_equal(
        np.sort(np.concatenate([b.codes for b in blocks])), codes.ravel()
    )
    for b in blocks:
        u, t = unpack(b.codes)
        np.testing.assert_array_equal(u[b.left], u[b.right])
        np.testing.assert_array_equal(t[b.left] % 168, t[b.right] % 168)
        assert np.all(t[b.left] != t[b.right])
        np.testing.assert_array_equal(np.sort(b.shuffled), b.right)
        assert np.all(b.right != b.shuffled)
    rng = torch.get_rng_state()
    for key in (1, 2):
        block = next(pairs.batches(codes, 37, key))
        assert np.array_equal(block.codes, blocks[0].codes) == (key == 1)
    np.testing.assert_array_equal(rng, torch.get_rng_state())
    with pytest.raises(ValueError, match="contiguous"):
        list(pairs.batches(codes[:, ::-1], 37, 1))


def test_opposite_orientations_and_equal_labels():
    g = torch.tensor(
        [[3.0, 2.0, 1.0], [1.0, -4.0, 0.0], [7.0, 1.0, 2.0], [2.0, 8.0, 3.0]],
        requires_grad=True,
    )
    y = torch.tensor([[1, 0, 1], [0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=torch.bool)
    a, b = [0, 2], [1, 3]
    value, n = pairs.rank(g, y, a, b)
    np.testing.assert_array_equal(n, [2, 1, 0])
    expected = (
        F.softplus(torch.tensor([-2.0, -5.0])).mean() + F.softplus(torch.tensor(-7.0))
    ) / 3
    torch.testing.assert_close(value, expected)
    torch.testing.assert_close(pairs.rank(g, y, b, a)[0], value)
    value.backward()
    assert g.grad[0, 0] < 0 and g.grad[3, 1] < 0 and g.grad[2, 1] > 0
    assert torch.all(g.grad[:, 2] == 0) and torch.all(g.grad[:2, 1] == 0)


def test_same_batch_different_matched_and_rotated_eligibility():
    block = pairs.Block(
        np.arange(4), np.array([0, 2]), np.array([1, 3]), np.array([3, 1])
    )
    x = torch.ones(4, 3, 32)
    head = torch.nn.Parameter(torch.zeros(3, 32))
    y = torch.tensor([[1, 0, 0], [0, 0, 0], [0, 0, 0], [1, 0, 0]])
    x[:, 0, 0] = torch.tensor([3.0, 0.0, 0.0, 2.0])
    results = {k: pairs.extra(k, x, head, y, torch.ones(3), block) for k in pairs.RULES}
    assert results["repeat"][0].item() == 0 and results["unmatched"][0].item() == 0
    assert results["local"][0].item() == pytest.approx(np.log(2))
    assert results["matched"][0].item() == pytest.approx(np.log(2) / 3)
    results["matched"][0].backward()
    assert head.grad[0, 0] < 0 and torch.all(head.grad[1:] == 0)


def test_odd_slots_never_contribute_a_spurious_pair():
    grid = np.array([np.arange(338), np.arange(338) + 100000])
    block = next(pairs.batches(grid, 127, 3, 676))
    assert len(block.left) == 336
    rest = np.delete(block.codes, np.r_[block.left, block.right])
    who, hour = unpack(rest)
    assert sorted(zip(who, hour % 168, strict=True)) == [(0, 0), (0, 1), (1, 0), (1, 1)]
