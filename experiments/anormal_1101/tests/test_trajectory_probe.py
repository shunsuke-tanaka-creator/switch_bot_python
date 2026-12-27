import numpy as np
import pytest
import torch

from experiments.anormal_1101.common import PEOPLE
from experiments.anormal_1101.network import NEURAL, Architecture, MultiRate
from experiments.anormal_1101.trajectory_probe import SUBSETS, increments, switched_taps


@pytest.mark.parametrize("method", NEURAL)
@pytest.mark.parametrize("kind", ["fixed", "local", "context"])
def test_all_switches_leave_other_readouts_intact(method, kind):
    net = MultiRate(
        Architecture(method, trajectory=kind, tapered=True), np.ones((len(PEOPLE), 2, 3), np.int64)
    )
    batch = dict(
        x=tuple(torch.randn(4, t, 98) for t in [12, 24, 28]),
        person=torch.arange(4),
        phase=torch.zeros(4, 6),
        history=torch.zeros(4, 2, 40),
    )
    with pytest.raises(ValueError):
        switched_taps(net, batch)
    net.eval()
    for link in net.temporal.links:
        torch.nn.init.normal_(link[-1].weight)
    taps = switched_taps(net, batch)
    torch.testing.assert_close(net.heads(batch, taps[7])["logits"], net(batch)["logits"], rtol=0, atol=0)
    assert not torch.allclose(taps[0], taps[7])
    for i in range(8):
        for level in range(3):
            torch.testing.assert_close(taps[i, :, level], taps[7 if SUBSETS[i, level] else 0, :, level])


def test_additive_and_interacting_increments():
    x, y, z = SUBSETS.T.astype(float)
    observed = increments(3 * x + 6 * x * y - z + 12 * x * y * z)
    np.testing.assert_allclose(observed, [10, 7, 3])
    with pytest.raises(ValueError):
        increments(np.ones(7))
