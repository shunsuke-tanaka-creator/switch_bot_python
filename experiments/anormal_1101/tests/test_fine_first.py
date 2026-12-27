"""Distinguish upward connections from a change of order in the one-state model."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.anormal_1101.common import PEOPLE, read_json
from experiments.anormal_1101.network import NEURAL, MultiRate
from experiments.anormal_1101.sweep import recipe_file
from experiments.anormal_1101.trial import materialize_config, seed_all


def model(method, bridge, omit=-1):
    seed_all(73)
    arch, _, _ = materialize_config(read_json(recipe_file("r17")), method)
    return MultiRate(
        replace(arch, bridge=bridge, omit=omit), np.ones((len(PEOPLE), 2, 4), np.int64)
    ).eval()


@pytest.mark.parametrize("method", NEURAL)
def test_initialization_changes_only_order_and_single_state_is_continuous(method):
    net = model(method, "latest")
    streams = [torch.randn(5, k, 40) for k in (12, 24, 28)]
    actual = net.fine_first(streams)
    if method == "single":
        matched = model(method, "fine_first").fine_first(streams)
        torch.testing.assert_close(actual, matched)
        out = net.streams[0](torch.cat(streams, 1))[0]
        states = [out[:, i - 1] for i in (12, 36, 64)]
    else:
        states = [
            net.streams[k if method == "independent" else 0](x)[0][:, -1] for k, x in enumerate(streams)
        ]
    expected = torch.stack([proj(h).tanh() for proj, h in zip(net.projections, states)], 1)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    actual.sum().backward()
    assert all(m[-1].weight.grad.norm() > 0 for m in net.links)
    assert (
        net.describe((12, 24, 28))["encoder_mac"]
        - model(method, "none").describe((12, 24, 28))["encoder_mac"]
        == 2 * (32 + 40) * 6
    )


@pytest.mark.parametrize("method", NEURAL)
def test_fine_correction_changes_only_aligned_inputs_and_passes_gradients(method):
    net = model(method, "latest")
    for m in net.links:
        torch.nn.init.xavier_normal_(m[-1].weight)
    seen = []
    for stream in net.streams:
        stream.register_forward_pre_hook(lambda mod, args: seen.append(args[0]))
    x = [torch.randn(4, n, 40, requires_grad=True) for n in (12, 24, 28)]
    original = net.fine_first(x)
    assert torch.equal(seen[0], x[0])
    for k in (1, 2):
        assert torch.equal(seen[k][:, :-1], x[k][:, :-1])
        assert 0 < (seen[k][:, -1] - x[k][:, -1]).abs().max() <= 0.500001
    original[:, 2].sum().backward()
    assert all(v.grad.abs().sum() > 0 for v in x)
    if method != "single":
        for k in range(3):
            dropped = model(method, "latest", k)
            dropped.load_state_dict(net.state_dict())
            y = list(x)
            y[k] = 3 * x[k] + 4
            torch.testing.assert_close(dropped.fine_first(x), dropped.fine_first(y), atol=0, rtol=0)


def test_guard_against_mismatched_daily_clock():
    with pytest.raises(ValueError, match="coincide"):
        materialize_config(dict(windows=dict(fixed_day=True), arch=dict(bridge="latest")), "shared")
    with pytest.raises(ValueError, match="Order-only"):
        model("independent", "fine_first")
