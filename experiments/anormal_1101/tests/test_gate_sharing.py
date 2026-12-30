"""Verify G1 gradients, physical sharing and the ordinary saved inference graph."""

import copy

import pytest
import torch

from experiments.anormal_1101 import network, trial
from experiments.anormal_1101.common import HERE, PEOPLE, read_json
from experiments.anormal_1101.gate_sharing import gates


def model(method="independent", seed=73):
    arch, _, _ = trial.materialize_config(read_json(HERE / "recipes/a09.json"), method)
    torch.manual_seed(seed)
    return network.MultiRate(arch, torch.ones(len(PEOPLE), 2, 7)).eval()


def sample():
    steps = (5, 7, 4)
    torch.manual_seed(56)
    return {
        "person": torch.arange(3),
        "x": tuple(torch.randn(3, length, network.OBS) for length in steps),
        "signals": tuple(
            torch.randn(3, length, network.RHYTHM_DIM) for length in steps
        ),
        "phase": torch.randn(3, 6),
        "history": torch.randn(3, 80),
    }


@pytest.mark.parametrize("mask", gates.MASKS)
def test_mask_gradient_is_sum_for_tied_rows_and_local_for_independent(mask):
    batch = sample()
    base = model()
    net = gates.GateSharing(copy.deepcopy(base), mask)
    original = base(batch)
    test = net(batch)
    assert torch.equal(test["logits"], original["logits"])
    assert torch.equal(test["logits"], model("shared")(batch)["logits"])
    for out in (test, original):
        (out["logits"].square().sum() + out["ema"].sum()).backward()
    count = 0
    for field in gates.BLOCKS:
        grad = torch.stack([getattr(m, field).grad for m in base.streams])
        for index, m in enumerate(net.core.streams):
            g = getattr(m, field).grad
            assert (g is not None) and torch.isfinite(g).all()
            for i, rows in enumerate(g.chunk(4)):
                if gates.flags(mask)[i]:
                    expected = grad[index].chunk(4)[i]
                else:
                    expected = (
                        grad.sum(0).chunk(4)[i]
                        if index == 0
                        else torch.zeros_like(rows)
                    )
                    count += rows.numel() * int(index > 0)
                torch.testing.assert_close(rows, expected, rtol=1e-5, atol=5e-8)
    assert count == (4 - sum(gates.flags(mask))) * 4736
    optim = torch.optim.AdamW(net.parameters(), lr=0.01)
    optim.step()
    with torch.inference_mode():
        fitted = net(batch)
        state = net.expand()
        assert gates.check_tied(state, mask) == count
        base.load_state_dict(state, strict=True)
        rep = base(batch)
        for k, v in fitted.items():
            assert torch.equal(v, rep[k])
    net.train()
    optim.zero_grad(set_to_none=True)
    net(batch)["logits"].sum().backward()
    assert net.core.streams[0].weight_hh_l0.grad.abs().sum() > 0


def test_ablations_reject_bad_masks_and_unshared_rows():
    assert len(set(gates.MASKS)) == 16
    assert gates.flags("none") == (False,) * 4
    assert gates.flags("g") == (False, False, True, False)
    assert gates.flags("io") == (True, False, False, True)
    reference = model()
    for invalid in ("of", "gg", "", "all"):
        with pytest.raises(ValueError, match="Invalid"):
            gates.flags(invalid)
    with pytest.raises(ValueError, match="three"):
        gates.GateSharing(model("single"), "g")
    reference.streams[1].bias_ih_l0.data[32] += 1
    with pytest.raises(ValueError, match="Untied"):
        gates.check_tied(reference.state_dict(), "g")
    assert gates.check_tied(reference.state_dict(), "f") == 4736 * 3


def test_factorial_is_complete_and_reuses_only_seven_controls():
    from experiments.anormal_1101.gate_sharing import study, training

    all_models, new = set(training.roster()), set(training.new_trials())
    assert len(all_models) == 52
    assert len(list(training.new_trials())) == len(new) == 45
    assert all_models - new == set(study.control_keys())
    assert new.isdisjoint(study.control_keys())
    assert len([key for key in new if key[0] == "single"]) == 3
    assert training.size("ifgo") == 71153
    assert training.size("none") == training.size("single") == 52209
    assert training.size("f") == training.size("g") == 56945
    for invalid in ("hidden", "igf", "fgig"):
        with pytest.raises(ValueError):
            training.size(invalid)


def test_decomposition_preserves_all_replicates_and_splits_pair_interactions():
    import numpy as np

    from experiments.anormal_1101.gate_sharing import effects as e

    baseline = np.arange(21).reshape(7, 3) / 100

    def value(m):
        i, f, g, o = gates.flags(m)
        return baseline + 0.01 * i + 0.03 * g - 0.07 * o + 0.12 * f * g

    data = {m: value(m) for m in gates.MASKS}
    alloc, joint = e.decomposition(data)
    for key, expected in zip(gates.GATES, [0.01, 0.06, 0.09, -0.07], strict=True):
        np.testing.assert_allclose(alloc[key], expected, atol=1e-14)
    for key, observed in joint.items():
        np.testing.assert_allclose(observed, 0.12 if key == "fg" else 0, atol=1e-14)
    assert len(e.SAME_SIZE) == 27
    assert e.CENTRAL in e.SAME_SIZE
    data.pop("fg")
    with pytest.raises(ValueError, match="sixteen"):
        e.decomposition(data)


def test_bootstrap_selects_best_after_averaging_and_covers_all_named_pairs():
    import numpy as np

    from experiments.anormal_1101.gate_sharing import effects as e
    from experiments.anormal_1101.uncertainty import comparisons

    rng = np.random.default_rng(962)
    counts = {k: rng.integers(1, 10, (3, 6, 8, 3, 4)) for k in e.CANDIDATES}
    counts["weekday"][:] = counts["weekday"][0]
    rows, half = e.tables(counts, replicates=120)
    assert len(rows) == 236 and half > 0
    same = [r for r in rows if r["kind"] == "same_size" and r["scope"] == "macro"]
    assert len(same) == 27
    for r in same:
        assert r["joint_hi"] - r["joint_lo"] == pytest.approx(2 * half)
    conventional = comparisons(
        np.stack([counts[k] for k in ("single", "none", "ifgo", "weekday")]),
        replicates=120,
    )
    for r in rows:
        if r["label"] != "ifgo-best":
            continue
        ref = next(
            v
            for v in conventional
            if v["scope"] == r["scope"] and v["contrast"] == "independent-best"
        )
        for k in ("estimate", "lo", "hi"):
            assert r[k] == pytest.approx(ref[k], abs=1e-12)
    counts["weekday"][1, 0, 0, 0, 0] += 1
    with pytest.raises(ValueError, match="weekday"):
        e.tables(counts, replicates=120)
