import pytest
import torch

from experiments.anormal_1101.hourly_links.model import Aligned
from experiments.anormal_1101.hourly_links.study import tasks
from experiments.anormal_1101.network import NEURAL, Architecture, MultiRate


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(123)
    torch.set_num_threads(1)


def example(method, rule):
    cfg = Architecture(method=method, tapered=True, bridge="latest")
    net = Aligned(cfg, torch.ones(12, 2, 4), rule)
    for link in net.links:
        torch.nn.init.normal_(link[-1].weight)
    n = 12 if rule == "recent" else 288
    inputs = [torch.randn(2, length, 40) for length in (n, 24, 28)]
    return net.eval(), inputs


@pytest.mark.parametrize("method", NEURAL)
@pytest.mark.parametrize("rule", ["recent", "extended"])
def test_same_control_as_previous_implementation(method, rule):
    model, inputs = example(method, rule)
    original = MultiRate(model.cfg, model.day_counts).eval()
    original.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(
        model.fine_first(inputs), original.fine_first(inputs), rtol=0, atol=0
    )


@pytest.mark.parametrize("method", NEURAL)
def test_hourly_link_matches_prefix_replay_and_never_copies_future(method):
    model, inputs = example(method, "aligned")
    captured = []
    target = model.streams[1 if method == "independent" else 0]
    hook = target.register_forward_pre_hook(
        lambda _, args: captured.append(args[0].detach().clone())
    )
    model.fine_first(inputs)
    changed = [v.clone() for v in inputs]
    changed[0][:, 120:] += 4
    model.fine_first(changed)
    hook.remove()
    now, later = [v for v in captured if v.shape[1] == 24]
    assert torch.equal(now[:, :10], later[:, :10])
    assert not torch.equal(now[:, 10:], later[:, 10:])
    for j in range(24):
        h = model.streams[0](inputs[0][:, : 12 * (j + 1)])[0][:, -1]
        tap = torch.tanh(model.projections[0](h))
        delta = 0.5 * torch.tanh(model.links[0](tap))
        torch.testing.assert_close(now[:, j], inputs[1][:, j] + delta)


@pytest.mark.parametrize("method", NEURAL)
def test_capacity_and_gradients(method):
    net, inputs = example(method, "aligned")
    ext, _ = example(method, "extended")
    ext.load_state_dict(net.state_dict())
    a, b = [model.describe((288, 24, 28)) for model in (net, ext)]
    assert a["parameters"] == b["parameters"]
    assert a["encoder_mac"] > b["encoder_mac"]
    net.fine_first(inputs).square().sum().backward()
    assert all(p.grad.abs().sum() > 0 for p in net.links.parameters())
    with torch.no_grad():
        net.links[0][-1].weight.zero_()
        ext.links[0][-1].weight.zero_()
        torch.testing.assert_close(net.fine_first(inputs), ext.fine_first(inputs))
        with pytest.raises(ValueError, match="Misaligned"):
            net.fine_first((inputs[0][:, :-12], *inputs[1:]))


def test_schedule():
    roster = list(tasks())
    assert len(roster) == len(set(roster)) == 28
    assert sum(k[1] == "weekday" for k in roster) == 1


def test_effects_keep_clock_person_and_seed_paired():
    import numpy as np

    from experiments.anormal_1101.hourly_links import results

    # No time/seed/person variation. A one-hour TP replaces one FN in
    # the aligned independent condition only, so the exact gain is 1/3.
    original = np.broadcast_to([1, 0, 1, 10], (4, 3, 12, 1, 3, 4))
    blocks = {k: original.copy() for k in results.SETTINGS}
    blocks["aligned"][2] = [2, 0, 0, 10]
    rows = list(results.effects(blocks))
    assert len(rows) == 196
    for r in rows:
        if r["setting"] == "aligned-extended":
            ref = 1 / 3 if r["contrast"].startswith("independent") else 0
            assert r["estimate"] == pytest.approx(ref)
            assert r["lo"] == pytest.approx(ref)
            assert r["hi"] == pytest.approx(ref)
