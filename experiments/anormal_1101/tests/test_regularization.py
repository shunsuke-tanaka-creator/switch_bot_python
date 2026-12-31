"""Training noise must preserve clocks. Constrained gates may not create an implicit bypass."""

import numpy as np
import pytest
import torch

from experiments.anormal_1101.common import PEOPLE, read_json
from experiments.anormal_1101.network import NEURAL, Architecture, MultiRate
from experiments.anormal_1101.rhythm import DIM
from experiments.anormal_1101.sweep import recipe_file
from experiments.anormal_1101.trial import materialize_config, seed_all


def estimator(cfg):
    return MultiRate(cfg, np.ones((len(PEOPLE), 2, 4), np.int64))


def observations(window):
    return dict(
        x=tuple(torch.randn(11, n, 98) for n in window.steps),
        signals=tuple(torch.randn(11, n, DIM) for n in window.steps),
        history=torch.zeros(11, 2, 40),
        phase=torch.zeros(11, 6),
        person=torch.zeros(11, dtype=torch.long),
    )


def test_mask_is_locked_over_time_but_not_across_examples():
    seed_all(37)
    model = estimator(Architecture("shared", locked_dropout=0.4))
    x = torch.ones((19, 12, 40))
    y = model._mask_series(x)
    assert torch.equal(y, y[:, :1].expand_as(y))
    assert (y == 0).any() and (y > 1).any() and not torch.equal(y[1], y[2])
    assert torch.equal(model.eval()._mask_series(x), x)
    with pytest.raises(ValueError):
        estimator(Architecture("shared", locked_dropout=1))


@pytest.mark.parametrize("method", NEURAL)
def test_local_routing_does_not_use_unconstrained_joint_readout(method):
    seed_all(37)
    arch, win, _ = materialize_config(read_json(recipe_file("r06")), method)
    net = estimator(arch).eval()
    data = observations(win)
    taps = net.encode(data["x"], data["person"], data["phase"], data["signals"])
    routes = net.routes(taps.flatten(1))
    assert (routes.diagonal(dim1=1, dim2=2) >= 0.75).all()
    torch.testing.assert_close(routes.sum(-1), torch.ones(11, 3))
    prediction = net(data)
    output = prediction["logits"]
    torch.testing.assert_close(output, net(data)["logits"], rtol=0, atol=0)
    output.sum().backward()
    assert all(s.weight_hh_l0.grad.abs().sum() > 0 for s in net.streams)
    assert net.mix[0].weight.grad is None
    assert net.specialists.grad.abs().sum() > 0 and net.gates.weight.grad.abs().sum() > 0
    assert net.signal_projection.weight.grad.abs().sum() > 0
    assert all(torch.isfinite(v).all() for v in prediction.values())


@pytest.mark.parametrize("name", ["r03", "r05", "r06", "r07"])
def test_equal_input_shapes_and_parameter_budget(name):
    cfg = read_json(recipe_file(name))
    dims = []
    windows = []
    for m in NEURAL:
        arch, w, _ = materialize_config(cfg, m)
        windows.append(w)
        dims.append(estimator(arch).describe(w.steps)["parameters"])
    assert max(dims) / min(dims) < 1.05
    assert len(set(windows)) == 1 and windows[0].rhythm


def test_day_mask_does_not_apply_to_other_resolutions():
    seed_all(37)
    cfg = Architecture("single", locked_dropout=0, day_dropout=0.6)
    model = estimator(cfg)
    series = torch.ones(30, 5, 40)
    for k in (0, 1):
        assert torch.equal(series, model._mask_series(series, k))
    masked = model._mask_series(series, 2)
    assert not torch.equal(masked, series)
    assert torch.equal(masked, masked[:, :1].expand_as(masked))
    assert torch.equal(model.eval()._mask_series(series, 2), series)


def test_longer_clock_has_smaller_state_but_controls_get_equivalent_budget():
    seed_all(73)
    params = []
    for method in NEURAL:
        cfg, win, _ = materialize_config(read_json(recipe_file("r09")), method)
        net = estimator(cfg)
        dims = cfg.widths
        assert dims == ((40, 36, 12) if method == "independent" else (60, 60, 60))
        assert [s.hidden_size for s in net.streams] == (
            list(dims) if method == "independent" else [dims[0]]
        )
        assert [layer.in_features for layer in net.projections] == list(dims)
        params.append(net.describe(win.steps)["parameters"])
        vals = net(observations(win))
        (vals["logits"].mean() + vals["ema"].mean()).backward()
        assert all(s.weight_hh_l0.grad.abs().sum() > 0 for s in net.streams)
        assert all(layer.weight.grad.abs().sum() > 0 for layer in net.projections)
    assert max(params) / min(params) < 1.05


@pytest.mark.parametrize("fusion", ["concat", "modulated"])
def test_task_gradient_separation_preserves_forward_routes(fusion):
    seed_all(73)
    cfg = Architecture("independent", fusion=fusion, separate_gradients=True)
    net = estimator(cfg)
    if fusion == "modulated":
        torch.nn.init.normal_(net.modulator[-1].weight, std=0.2)
    x = torch.randn(5, 3, 32, requires_grad=True)
    _, auxiliary, near, slow = net.representations(x)
    assert torch.equal(auxiliary, near) and torch.equal(near, slow)
    for vec, zeros in ((near, [2]), (slow, [0, 1]), (auxiliary, [])):
        grad = torch.autograd.grad(vec.sum(), x, retain_graph=True)[0]
        active = grad.abs().sum((0, 2)) > 0
        assert active.tolist() == [k not in zeros for k in range(3)]
    _, z, a, b = net.eval().representations(x)
    assert z is a and a is b


def test_day_modulation_starts_as_identity_and_respects_ablations():
    seed_all(37)
    data = torch.randn(10, 3, 32)
    model = estimator(Architecture("independent", fusion="modulated"))
    assert torch.equal(model._join(data), data.flatten(1))
    for j in range(3):
        model = estimator(Architecture("independent", fusion="modulated", omit=j))
        torch.nn.init.normal_(model.modulator[-1].weight)
        x = data.clone()
        x[:, j] = 0
        viewed = model._join(x).view_as(x)
        assert not viewed[:, j].any()
        if j == 2:
            assert torch.equal(viewed, x)
        else:
            assert not torch.equal(viewed, x)
