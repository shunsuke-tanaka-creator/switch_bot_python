"""Supplementary control at equal hidden width and identical initial predictions."""

import numpy as np
import pytest
import torch

from experiments.anormal_1101.common import PEOPLE
from experiments.anormal_1101.network import Architecture, MultiRate
from experiments.anormal_1101.trial import seed_all


@pytest.mark.parametrize("kind", ["last", "context"])
def test_tying_sums_gradients_then_untied_streams_diverge(kind):
    def make(method):
        seed_all(73)
        return MultiRate(
            Architecture(method, paired_initial=True, trajectory=kind, dropout=0),
            np.ones((len(PEOPLE), 2, 4), np.int64),
        )

    shared, independent = make("shared"), make("independent")
    assert shared.cfg.widths == independent.cfg.widths == (32, 32, 32)
    for name, w in shared.named_parameters():
        torch.testing.assert_close(w, independent.get_parameter(name), atol=0, rtol=0)
    for field, w in shared.streams[0].named_parameters():
        copies = [s.get_parameter(field) for s in independent.streams]
        assert len(set(v.data_ptr() for v in copies)) == 3
        for v in copies:
            torch.testing.assert_close(w, v, rtol=0, atol=0)
    sample = dict(
        x=tuple(torch.randn(6, t, 98) for t in (12, 24, 28)),
        person=torch.arange(6),
        phase=torch.randn(6, 6),
        history=torch.zeros(6, 2, 40),
    )
    tied, free = shared(sample)["logits"], independent(sample)["logits"]
    torch.testing.assert_close(tied, free, atol=0, rtol=0)
    tied.square().sum().backward()
    free.square().sum().backward()
    for field, w in shared.streams[0].named_parameters():
        expected = sum(s.get_parameter(field).grad for s in independent.streams)
        torch.testing.assert_close(w.grad, expected, atol=1.0e-6, rtol=1.0e-5)
    torch.optim.AdamW(independent.parameters(), lr=0.002).step()
    a, b, c = (cell.weight_ih_l0 for cell in independent.streams)
    assert not torch.equal(a, b) and not torch.equal(b, c)
    with pytest.raises(ValueError):
        MultiRate(Architecture("shared", paired_initial=True, tapered=True), np.ones((12, 2, 4)))
