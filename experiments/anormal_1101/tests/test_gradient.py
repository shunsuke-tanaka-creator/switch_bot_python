import numpy as np
import torch

from experiments.anormal_1101.gradient import balanced_groups, cosines, gradients


def test_balanced_panels_and_opposing_losses():
    batch = balanced_groups()
    assert len(np.unique(batch)) == batch.size
    assert batch.shape == (24, 192)
    for b in batch:
        np.testing.assert_array_equal(np.bincount(b // 100_000), np.repeat(16, 12))
    g = np.array([[1.0, 0], [-5.0, 0], [0, 1.0]])
    terms = list(cosines(g))
    assert [v["cosine"] for v in terms] == [-1, 0, 0]
    assert [v["negative"] for v in terms] == [1, 0, 0]


def test_probe_does_not_write_gradients_or_include_biases():
    class Small(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.streams = torch.nn.Linear(2, 3)

        def forward(self, batch):
            return {"logits": self.streams(batch)}

    net = Small().eval()
    result = gradients(net, torch.ones((6, 2)), torch.zeros((6, 3)), torch.ones(3))
    assert result.shape == (3, 6)
    assert all(p.grad is None for p in net.parameters())
    assert [v["cosine"] for v in cosines(result)] == [0, 0, 0]
