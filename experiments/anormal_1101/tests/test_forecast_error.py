"""E1: cutoff times, auxiliary gradients, paired controls and held-out statistics."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from experiments.anormal_1101 import network, trial
from experiments.anormal_1101.common import PEOPLE, read_json
from experiments.anormal_1101.forecast_error import intervals as iv
from experiments.anormal_1101.forecast_error import model, statistics, training


def make(method="independent", rule="error", seed=73):
    arch, _, _ = trial.materialize_config(read_json(training.RECIPE), method)
    torch.manual_seed(seed)
    n = torch.ones(len(PEOPLE), 2, 7)
    if rule == "base":
        return network.MultiRate(arch, n).eval()
    return model.ForecastModel(arch, n, rule).eval()


def sample(days=28):
    torch.manual_seed(23)
    lengths = (12, 24, days)
    signals = []
    for n in lengths:
        z = torch.randn(3, n, iv.N)
        m = (torch.rand_like(z) > 0.3).float()
        signals.append(torch.cat((z * m, abs(z) * m, m), -1))
    return {
        "x": tuple(torch.randn(3, n, network.OBS) for n in lengths),
        "person": torch.arange(3),
        "signals": tuple(signals),
        "phase": torch.randn(3, 6),
        "history": torch.zeros(3, 80),
    }


@pytest.mark.parametrize("method", network.NEURAL)
def test_later_inputs_and_feedback_cannot_reach_forecast(method):
    base = make(method)
    batch = sample()
    expected = base(batch)["expected"][2:]
    # The prior for a given time scale may use coarser prefixes in the single
    # model. No branch may read a finer one or any suffix newer than the cutoff.
    for level in range(3):
        changed = copy.deepcopy(batch)
        changed["history"].fill_(1)
        for k, n in enumerate(iv.STEPS):
            for stream in ("x", "signals"):
                strip = changed[stream][k]
                if k < level:
                    strip.fill_(0)
                else:
                    strip[:, -n:].fill_(0)
        alternative = base(changed)["expected"][2:]
        for a, b in zip(expected, alternative, strict=True):
            assert torch.equal(a[:, level], b[:, level])


@pytest.mark.parametrize("method", network.NEURAL)
def test_new_terms_start_at_r39_and_do_not_change_upstream_rng(method):
    batch = sample(days=2)
    ref = make(method, "base")
    initial = torch.get_rng_state()
    original = ref(batch)
    npars = ref.describe((12, 24, 28))["parameters"]
    for rule in iv.RULES[1:]:
        net = make(method, rule)
        assert torch.equal(torch.get_rng_state(), initial)
        out = net(batch)
        for k in ("ema", "similarity", "logits", "next", "reconstruction"):
            assert torch.equal(out[k], original[k])
        info = net.describe((12, 24, 28))
        assert info["parameters"] - npars == (4608 if rule == "direct" else 10848)
        assert (
            info["encoder_mac"] - info["added_mac"]
            == ref.describe((12, 24, 28))["encoder_mac"]
        )


def test_output_path_detaches_prediction_but_auxiliary_loss_trains_streams():
    net = make()
    with torch.no_grad():
        for layer in net.transform:
            layer.weight.normal_()
    batch = sample()
    net(batch)["logits"].sum().backward()
    assert all(parameter.grad is None for parameter in net.predictors.parameters())
    assert all(torch.count_nonzero(layer.weight.grad) for layer in net.transform)
    net.zero_grad(set_to_none=True)
    out = net(batch)
    loss = model.prediction_loss(out["expected"], torch.ones((3, 3), dtype=torch.bool))
    loss.backward()
    for layer in net.streams:
        assert torch.count_nonzero(layer.weight_ih_l0.grad)
    assert all(torch.count_nonzero(p.grad) for p in net.predictors.parameters())


def test_eligibility_stops_at_person_and_training_boundaries():
    y = np.zeros((2, 52, 3), np.int8)
    y[0, 24] = 1
    for rule in ("error", "paired", "inclusive"):
        mask = iv.training_mask(y, rule)
        for h, length in enumerate(iv.HOURS):
            expected = np.arange(52) >= length - 1
            np.testing.assert_array_equal(mask[1, :, h], expected)
            if rule != "inclusive":
                expected[24 : 24 + length] = False
            np.testing.assert_array_equal(mask[0, :, h], expected)
    assert not iv.training_mask(y[:, :5], "paired")[:, :, 2].any()


def test_zero_observations_mask_values_not_rate_loss():
    data = sample()
    for s in data["signals"]:
        s[..., 2 * iv.N :] = 0
    z, m = iv.summary(data["signals"])
    assert not z.any() and not m.any()
    mu, p = torch.ones_like(z), torch.full_like(m, 0.2)
    residual = iv.additional("error", z, m, mu, p)
    assert not residual[:, :, : 2 * iv.N].any()
    assert torch.equal(residual[:, :, 2 * iv.N : 3 * iv.N], -p)
    allow = torch.ones(3, 3, dtype=torch.bool)
    loss = model.prediction_loss((z, m, mu, torch.zeros_like(m)), allow)
    assert float(loss) == pytest.approx(np.log(2))
    assert not model.prediction_loss((z, m, mu, p), ~allow).item()


def test_interval_targets_match_statistical_inputs_and_cutoffs():
    q = sample()["signals"]
    arrays = [x.numpy() for x in q]
    z, m = iv.summary(arrays)
    for prefix in (True, False):
        for a, b in zip(
            iv.summary(q, prefix=prefix), iv.summary(arrays, prefix=prefix), strict=True
        ):
            np.testing.assert_allclose(a.numpy(), b, atol=3e-7)
    for i, n in enumerate(iv.STEPS):
        z0 = arrays[i][:, -n:, : iv.N]
        valid = arrays[i][:, -n:, -iv.N :]
        np.testing.assert_allclose(m[:, i], valid.mean(1))
        np.testing.assert_allclose(
            z[:, i], (z0 * valid).sum(1) / valid.sum(1).clip(min=1)
        )
    for rule in iv.RULES[1:]:
        residual = iv.additional(rule, z, m, 0.4 * z, 0.25 * m)
        assert residual.shape == (3, 3, iv.width(rule))
    with pytest.raises(ValueError):
        iv.before((q[0], q[1], q[2][:, :1]))


def test_statistical_profile_respects_context_person_and_slot_shrinkage():
    group = np.full((4, 3, iv.N), 2, np.int8)
    group[3] = 1
    slot = np.array([8, 8, 7, 8])
    z = np.broadcast_to(np.array([1.0, 2.0, 3.0, -3.0])[:, None, None], group.shape)
    m = np.ones_like(z)
    m[1] = 0
    where = statistics.addresses(slot, group)
    chart = statistics.table(where, z, m, np.ones((4, 3), bool))
    pair = np.stack((chart, chart * 0))
    new = statistics.from_table(pair, np.array([0, 0, 1, 0]), slot, group)
    assert new[0, 0, 0, 0] == pytest.approx((1 + 12 * 2) / 13)
    assert new[0, 0, 0, 1] == pytest.approx((1 + 12 * 2 / 3) / 14)
    assert new[3, 1, 2, 0] == pytest.approx(-3.0)
    assert not new[2].any()


def test_crossfit_excludes_holdout_and_24_hours_on_each_side():
    n = 400
    hours = np.arange(n)
    context = np.ones((n, 3, iv.N), np.int8)
    z = np.zeros_like(context, dtype=np.float32)
    eligible = np.ones((n, 3), bool)
    for test, train in statistics.folds(n):
        assert not train[test].any()
        assert not np.any(np.abs(hours[train, None] - test[None, :]) <= 24)
    test, train = list(statistics.folds(n))[2]
    z[~train] = 1
    fit, chart = statistics.split_fit(
        hours % 168, context, z, np.ones_like(z), eligible
    )
    assert not fit[test, ..., 0].any()
    assert chart[..., 0].max() > 0


def test_e1_roster_preserves_three_paired_seeds_and_one_statistical_run():
    assert len(set(training.roster())) == 50
    assert len(set(training.active())) == 40
    assert {k[2] for k in training.active() if k[1] == "weekday"} == {0}
    for method in network.NEURAL:
        for rule in iv.RULES:
            assert {
                s for r, m, s in training.roster() if m == method and r == rule
            } == {37, 73, 127}


def test_forecast_diagnostic_counts_exclude_unobserved_values_only():
    from experiments.anormal_1101.forecast_error.diagnostics import Quality

    stats = Quality()
    pids = np.arange(len(PEOPLE))
    z = np.full((len(PEOPLE), 3, iv.N), 1.0)
    m = np.full_like(z, 0.5)
    m[1, 0] = 0
    z[1, 0] = -3.0
    mu = np.full_like(z, 0.75)
    p = np.full_like(z, 0.25)
    stats.add(pids, z, m, mu, p)
    first = stats.report(1)
    assert first[0]["mae"] == 0.25
    assert first[0]["zero_mae"] == 1.0
    assert first[3]["mae"] is None and first[3]["observed"] == 0
    assert first[3]["entries"] == iv.N
    assert first[3]["rate_mse"] == 0.0625
    with pytest.raises(ValueError):
        stats.report(2)


def test_forward_audit_leaves_the_predictions_unchanged():
    from experiments.anormal_1101.forecast_error.diagnostics import Quality

    net = make()
    batch = sample()
    audit = Quality()
    with torch.inference_mode():
        normal = net(batch)
        handle = net.register_forward_hook(audit.tap)
        with_audit = net(batch)
        handle.remove()
    assert audit.totals[:3, :, 0].sum() == 9 * iv.N
    assert not audit.totals[3:].any()
    for k in ("logits", "ema", "similarity"):
        assert torch.equal(with_audit[k], normal[k])


def test_seal_cannot_be_faked_by_an_empty_roster(tmp_path):
    from experiments.anormal_1101.common import write_json
    from experiments.anormal_1101.forecast_error import forecast, study

    write_json(tmp_path / "plan.json", {"files": {}, "tasks": []})
    with pytest.raises(ValueError, match="Different E1"):
        study.inventory(tmp_path, tmp_path)
    with pytest.raises(FileNotFoundError):
        forecast.run(tmp_path, tmp_path, 1, False)
    assert not (tmp_path / "estimates.json").exists()
