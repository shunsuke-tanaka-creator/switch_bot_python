"""Daily sequence supervision never reads future labels or faster input streams."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.anormal_1101 import windows
from experiments.anormal_1101.common import PEOPLE
from experiments.anormal_1101.network import NEURAL, Architecture, MultiRate
from experiments.anormal_1101.trial import seed_all


def test_training_targets_exclude_prefix_and_future(monkeypatch):
    monkeypatch.setattr(windows, "WARMUP", 48)
    monkeypatch.setattr(windows, "FIT_END", 160)
    y = np.zeros((2, 112, 3))
    y[1, :, 2] = np.arange(112) + 1
    bank = SimpleNamespace(windows=windows.Windows(days=4), base=0, offset_d=np.arange(3, -1, -1) * 24)
    codes = np.array([96, 100_048, 100_119])
    result = windows.path_targets({"y": y}, codes, bank, 4)
    np.testing.assert_array_equal(result["path_target"], [[0] * 4, [0, 0, 0, 1], [0, 24, 48, 72]])
    np.testing.assert_array_equal(result["path_valid"], [[0, 1, 1, 1], [0, 0, 0, 1], [0, 1, 1, 1]])
    bank.windows = windows.Windows(days=4, fixed_day=True)
    fixed = windows.path_targets({"y": y}, np.array([100_070, 100_071, 100_072]), bank, 2)
    np.testing.assert_array_equal(fixed["path_target"], [[0, 0], [0, 24], [0, 24]])
    for code in (47, 160):
        with pytest.raises(ValueError):
            windows.path_targets({"y": y}, np.array([code]), bank, 2)
    bank.base = 160
    with pytest.raises(ValueError):
        windows.path_targets({"y": y}, codes, bank, 4)


@pytest.mark.parametrize("method", NEURAL)
def test_path_is_causal_and_training_only(method):
    seed_all(73)
    cfg = Architecture(method, tapered=True, path_loss=0.25, dropout=0)
    net = MultiRate(cfg, np.ones((len(PEOPLE), 2, 3), np.int64))
    x = tuple(torch.randn(2, t, 98) for t in (12, 24, 10))
    batch = dict(x=x, person=torch.arange(2), phase=torch.zeros(2, 6), history=torch.zeros(2, 2, 40))
    values = net(batch)
    pred = values["daily_path"]
    assert pred.shape == (2, 10)
    d = torch.autograd.grad(pred[0, :4].sum(), net.path_head.weight)[0]
    assert d.abs().sum() > 0
    net.eval()
    direct = net(batch)
    assert "daily_path" not in direct
    torch.testing.assert_close(values["logits"], direct["logits"], rtol=2e-5, atol=2e-6)
    # Earlier daily states are not influenced by the faster series or later
    # daily tokens, even in the single-stream concatenation.
    x[0].normal_()
    x[1].normal_()
    x[2][:, 4:].normal_()
    net.train()
    amended = net(batch)["daily_path"]
    torch.testing.assert_close(pred[:, :4], amended[:, :4])
    assert not torch.allclose(pred[:, 4:], amended[:, 4:])
