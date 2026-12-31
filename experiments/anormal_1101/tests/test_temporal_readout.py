"""Cross-scale dependence and within-window references with equal training budgets."""

import numpy as np
import pytest
import torch

from experiments.anormal_1101.common import PEOPLE
from experiments.anormal_1101.connection_probe import disable
from experiments.anormal_1101.network import NEURAL, Architecture, MultiRate
from experiments.anormal_1101.temporal_readout import summarize_states
from experiments.anormal_1101.trial import materialize_config, seed_all


def network(method, **kw):
    seed_all(97)
    return MultiRate(Architecture(method, **kw), np.ones((len(PEOPLE), 2, 3), np.int64))


def sample():
    return dict(
        x=tuple(torch.randn(3, t, 98) for t in [12, 24, 28]),
        person=torch.arange(3),
        phase=torch.zeros(3, 6),
        history=torch.zeros(3, 2, 40),
    )


@pytest.mark.parametrize(
    "layer,n,expected",
    [
        (0, 12, [11, 10.5, 4]),
        (1, 24, [23, 22, 8.5]),
        (2, 28, [27, 26, 13]),
        (2, 10, [9, 8, 2]),
        (2, 7, [6, 5, 5]),
    ],
)
def test_previous_reference_has_no_wraparound(layer, n, expected):
    z = torch.arange(n, dtype=torch.float32).view(1, n, 1)
    summary = summarize_states(z, layer).flatten()
    torch.testing.assert_close(summary, torch.tensor(expected, dtype=z.dtype))


@pytest.mark.parametrize("method", NEURAL)
@pytest.mark.parametrize("tapered", [True, False])
def test_recurrent_encoding_and_initial_readout_identical(method, tapered):
    common = network(method, tapered=tapered).eval()
    x = sample()
    original = common.encode(x["x"], x["person"], x["phase"])
    z = common.trajectories(common.projected(x["x"], x["person"], x["phase"]))
    taps = common.projections if tapered else [common.tap] * 3
    torch.testing.assert_close(original, torch.stack([f(a[:, -1]) for f, a in zip(taps, z)], 1).tanh())
    outputs = []
    for kind in ("fixed", "local", "context"):
        net = network(method, tapered=tapered, trajectory=kind).eval()
        prediction = net(x)["logits"]
        outputs.append(prediction)
        assert not torch.equal(common(x)["logits"], prediction)
    torch.testing.assert_close(outputs[0], outputs[1])
    torch.testing.assert_close(outputs[1], outputs[2])
    outputs[-1].sum().backward()
    assert all(f[-1].weight.grad.abs().sum() > 0 for f in net.temporal.links)
    # Activate the coarser correction and isolate just that link.
    with torch.no_grad():
        for f in net.temporal.links:
            f[-1].weight.fill_(0.6)
        altered = net(x)["logits"]
        assert not torch.equal(altered, outputs[-1])
        with disable(net):
            torch.testing.assert_close(net(x)["logits"], outputs[0])
        torch.testing.assert_close(net(x)["logits"], altered)


@pytest.mark.parametrize("omit", [0, 1, 2])
def test_omitted_stream_does_not_survive_in_correction(omit):
    net = network("independent", trajectory="context", tapered=True, omit=omit).eval()
    with torch.no_grad():
        for f in net.temporal.links:
            f[-1].weight.fill_(0.8)
        x = sample()
        y = net(x)["logits"]
        x["x"][omit].normal_(0, 8)
        torch.testing.assert_close(net(x)["logits"], y, rtol=0, atol=0)


def test_no_history_reduces_to_final_states_and_parameter_tolerance():
    x = sample()
    endpoints = network("independent", tapered=True, carry=False).eval()(x)["logits"]
    net = network("independent", tapered=True, carry=False, trajectory="context").eval()
    torch.testing.assert_close(endpoints, net(x)["logits"])
    sizes = [
        network(m, tapered=True, trajectory="context").describe([12, 24, 28])["parameters"] for m in NEURAL
    ]
    assert max(sizes) / min(sizes) < 1.05
    with pytest.raises(ValueError):
        materialize_config(dict(arch=dict(trajectory="fixed"), windows=dict(annual=True)), "independent")
    with pytest.raises(ValueError):
        network("independent", trajectory="context", bridge="state")
