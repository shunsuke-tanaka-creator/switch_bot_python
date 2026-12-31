import pytest
import torch
from torch import nn

from experiments.anormal_1101.connection_probe import disable


def test_one_both_and_exceptional_exit_are_temporary():
    module = nn.Module()
    layer = nn.Linear(2, 4, bias=False)
    module.modulator = layer
    x = torch.randn(5, 2)
    expected = layer(x)
    with pytest.raises(ValueError):
        with disable(module):
            pass
    module.eval()
    with disable(module):
        assert not layer(x).count_nonzero()
    module.links = nn.ModuleList([nn.Linear(2, 3), nn.Linear(2, 3)])
    with pytest.raises(RuntimeError):
        with disable(module):
            assert not any(link(x).count_nonzero() for link in module.links)
            assert not layer(x).count_nonzero()
            raise RuntimeError
    torch.testing.assert_close(layer(x), expected)
    assert all(link(x).count_nonzero() for link in module.links)
