"""Inspect gate order and causal paths independently of the optimized forward pass."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from experiments.anormal_1101.common import PEOPLE, read_json
from experiments.anormal_1101.daily_update import UpdateGate, recent_writes
from experiments.anormal_1101.network import NEURAL, MultiRate
from experiments.anormal_1101.sweep import recipe_file
from experiments.anormal_1101.trial import materialize_config, seed_all


@pytest.mark.parametrize("days", [1, 2, 3, 9, 28])
def test_partial_memory_is_exact_cell_decomposition(days):
    seed_all(54)
    cell = nn.LSTM(7, 13, batch_first=True).double()
    batch = torch.randn(5, days, 7, dtype=torch.double)
    states, (_, last_cell) = cell(batch)
    h = c = direct = batch.new_zeros(5, 13)
    # Run the elementary recurrence and propagate only the earlier direct
    # contribution through the last two forget gates.
    for step, x in enumerate(batch.unbind(1)):
        values = x @ cell.weight_ih_l0.T + cell.bias_ih_l0 + h @ cell.weight_hh_l0.T + cell.bias_hh_l0
        i, f, g, o = values.chunk(4, dim=1)
        c = f.sigmoid() * c + i.sigmoid() * g.tanh()
        h = o.sigmoid() * c.tanh()
        if step < days - 2:
            direct = c
        else:
            direct = f.sigmoid() * direct
    torch.testing.assert_close(last_cell[0], c, rtol=1e-12, atol=1e-13)
    expected = o.sigmoid() * (c - direct).tanh()
    recent = recent_writes(cell, batch, states)
    torch.testing.assert_close(expected, recent, rtol=1e-12, atol=1e-13)
    if days > 2:
        replay = cell(batch[:, -2:])[0][:, -1]
        assert (recent - replay).abs().max() > 1e-4
    with pytest.raises(ValueError, match="aligned"):
        recent_writes(cell, batch, states[:, :-1])


def example(method):
    args, windows, _ = materialize_config(read_json(recipe_file("r17")), method)
    x = tuple(torch.randn(7, t, 98) for t in windows.steps)
    d = tuple(torch.randn(7, t, 48) for t in windows.steps)
    return args, (x, torch.arange(7), torch.zeros(7, 6), d)


def make(args):
    seed_all(99)
    return MultiRate(args, np.ones((len(PEOPLE), 2, 3), np.int64))


@pytest.mark.parametrize("method", NEURAL)
def test_single_forward_stream_and_matched_initialization(method):
    args, batch = example(method)
    base = make(args).eval()
    original = base.encode(*batch)
    counts = base.describe((12, 24, 28))
    fixed = make(replace(args, daily_update="fixed")).eval()
    obs = fixed.encode(*batch)
    torch.testing.assert_close(obs[:, :2], original[:, :2])
    assert not torch.allclose(obs[:, 2], original[:, 2])
    assert fixed.describe((12, 24, 28))["parameters"] == counts["parameters"]
    for mode in ("within", "cross"):
        model = make(replace(args, daily_update=mode)).eval()
        calls = []
        for layer in model.streams:
            layer.register_forward_hook(lambda m, x, y: calls.append(x[0].size(1)))
        updated = model.encode(*batch)
        assert calls == ([64] if method == "single" else [12, 24, 28])
        torch.testing.assert_close(obs, updated, rtol=1e-6, atol=1e-7)
        updated.square().sum().backward()
        assert model.update_gate.link[-1].weight.grad.norm() > 0
        assert all(cell.weight_hh_l0.grad.norm() > 0 for cell in model.streams)
        assert model.describe((12, 24, 28))["encoder_mac"] > counts["encoder_mac"]


def test_cross_scale_link_can_use_fast_inputs_only_when_enabled():
    taps = torch.randn(10, 3, 32, requires_grad=True)
    r = torch.randn(10, 32)
    for mode in ("within", "cross"):
        gate = UpdateGate(mode, 32)
        with torch.no_grad():
            gate.link[-1].weight.normal_()
        out = gate(taps, r)
        dz = torch.autograd.grad(out[:, 2].sum(), taps)[0]
        assert (dz[:, :2].abs().sum().item() > 0) == (mode == "cross")
        assert torch.isfinite(dz).all()


@pytest.mark.parametrize("omitted", [0, 1, 2])
def test_omission_is_before_daily_update(omitted):
    args, _ = example("independent")
    net = make(replace(args, daily_update="cross", omit=omitted)).eval()
    with torch.no_grad():
        net.update_gate.link[-1].weight.normal_()
    streams = [torch.randn(4, n, args.projection, requires_grad=True) for n in (12, 24, 28)]
    vec = net.daily_writes(streams)
    assert torch.count_nonzero(vec[:, omitted]) == 0
    vec.sum().backward()
    assert [s.grad.abs().sum().item() > 0 for s in streams] == [k != omitted for k in range(3)]


def test_without_carry_has_no_hidden_access_to_older_direct_writes():
    args, batch = example("independent")
    base = make(replace(args, carry=False)).eval()
    update = make(replace(args, carry=False, daily_update="cross")).eval()
    torch.testing.assert_close(base.encode(*batch), update.encode(*batch))
    with pytest.raises(ValueError, match="unmodified"):
        make(replace(args, bridge="state", daily_update="fixed"))
