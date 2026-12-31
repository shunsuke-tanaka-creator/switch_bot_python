"""Controls get the same learned connections. Only the one-cell control carries state."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.anormal_1101.common import PEOPLE, read_json
from experiments.anormal_1101.network import NEURAL, MultiRate
from experiments.anormal_1101.sweep import recipe_file
from experiments.anormal_1101.trial import materialize_config, seed_all


def make_config(method):
    arch, _, _ = materialize_config(read_json(recipe_file("r10")), method)
    return arch


def make_net(arch):
    return MultiRate(arch, np.ones((len(PEOPLE), 2, 4), np.int64)).eval()


@pytest.mark.parametrize("method", NEURAL)
@pytest.mark.parametrize("bridge", ["state", "bias"])
def test_initial_zero_links_preserve_state_rules(method, bridge):
    seed_all(37)
    _, win, _ = materialize_config(read_json(recipe_file("r10")), method)
    base = make_net(make_config(method))
    net = make_net(replace(base.cfg, bridge=bridge))
    missing, extra = net.load_state_dict(base.state_dict(), strict=False)
    assert not extra and len(missing) == 4 and all(k.startswith("links.") for k in missing)
    data = [
        tuple(torch.randn(9, k, 98) for k in win.steps),
        torch.arange(9),
        torch.zeros(9, 6),
        tuple(torch.randn(9, k, 48) for k in win.steps),
    ]
    first = net.encode(*data)
    torch.testing.assert_close(first, base.encode(*data), rtol=1e-5, atol=2e-6)
    first.square().sum().backward()
    for link in net.links:
        assert link[-1].weight.grad.norm().item() > 0
    assert net.describe(win.steps)["encoder_mac"] > base.describe(win.steps)["encoder_mac"]


@pytest.mark.parametrize("bridge", ["state", "bias"])
def test_slow_context_flows_to_both_faster_levels_and_omission_blocks_it(bridge):
    seed_all(73)
    arch = replace(make_config("independent"), bridge=bridge)
    net = make_net(arch)
    for layer in net.links:
        torch.nn.init.xavier_uniform_(layer[-1].weight)
    p = [torch.randn(6, k, 40, requires_grad=True) for k in [3, 6, 7]]
    taps = net.linked(p)
    taps[:, 0].sum().backward()
    assert all(v.grad.abs().sum() > 0 for v in p)
    for i in range(3):
        ablated = make_net(replace(arch, omit=i))
        ablated.load_state_dict(net.state_dict())
        changed = p.copy()
        changed[i] = 8 * p[i] + 4
        torch.testing.assert_close(ablated.linked(p), ablated.linked(changed), atol=0, rtol=0)


def test_bridge_respects_overall_budget():
    totals = []
    for method in NEURAL:
        for link in ("none", "state", "bias"):
            net = make_net(replace(make_config(method), bridge=link))
            totals.append(net.describe((12, 24, 28))["parameters"])
    assert max(totals) / min(totals) < 1.05
    with pytest.raises(ValueError):
        make_net(replace(make_config("independent"), bridge="state", separate_gradients=True))
