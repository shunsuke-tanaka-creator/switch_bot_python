"""Check scale-specific supervision, N1 year boundaries, paired draws and resume."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.anormal_1101 import network, trial
from experiments.anormal_1101.cohort import PLAN, inputs, model, study, training
from experiments.anormal_1101.common import CAL_END, HERE, PEOPLE, WARMUP, read_json
from experiments.anormal_1101.reference import recenter
from experiments.anormal_1101.windows import Windows, unpack


def test_design_preserves_search_budget():
    tasks = list(training.roster())
    assert len(set(tasks)) == 132
    counts = Counter(key[0] for key in tasks)
    assert [counts[m] for m in network.MODES] == [42, 42, 42, 6]
    for method in network.MODES:
        filters = {(k[1], k[2]) for k in tasks if k[0] == method}
        assert len(filters) == 6
    specs = [training.specification(k, "proof") for k in tasks]
    assert all(
        s["windows"] == specs[0]["windows"] and s["fit"] == specs[0]["fit"]
        for s in specs
    )
    assert [s["settings"]["alpha"] for s in specs[-6:]] == PLAN["weekday_alpha"] * 2
    with pytest.raises(ValueError):
        training.task_name(("independent", "clock", "change", 0))


def test_no_other_person_or_future_in_auxiliary_targets():
    y = np.zeros((2, 64, 3), int)
    y[0, -1] = 1
    y[1, 30:35] = 1
    v, valid = model.transitions(y)
    assert valid[..., 0].all()
    np.testing.assert_array_equal(v[..., 0], y)
    for k, d in enumerate((1, 4, 24)):
        assert not valid[:, :d, k, 1:].any()
        assert valid[:, d:, k, 1:].all()
        assert not v[1, :30, k].any()
        assert v[1, 30, k, 1] == 1 and v[1, 34 + d, k, 2] == 1
        assert v[1, 30, k, 2] == 0
    y[1, 36:] = 1
    np.testing.assert_array_equal(model.transitions(y)[0][:, :36], v[:, :36])
    with pytest.raises(ValueError, match="binary"):
        model.transitions(np.full_like(y, -1))


def test_missing_comparisons_contribute_zero_gradient():
    target, weight = model.target_set(
        np.random.default_rng(31).integers(2, size=(3, 72, 3)), "change", 0.55
    )
    v = network.torch_batch({k: a[0] for k, a in target.items()})
    h = model.LocalHeads("change", 32)
    logits = torch.randn(72, 3, 3, requires_grad=True)
    h.forward = lambda _: logits
    h.loss(None, v, weight).backward()
    valid = v["local_valid"]
    assert not logits.grad[~valid].any() and (logits.grad[valid] != 0).all()


def test_local_head_keeps_gradients_on_its_own_tap():
    t = torch.ones(2, 3, 32, requires_grad=True)
    h = model.LocalHeads("change", 32)
    assert not h(t).any()
    with torch.no_grad():
        h.weight.fill_(0.2)
    h(t)[:, 1].sum().backward()
    assert (t.grad[:, 1] > 0).all()
    assert not t.grad[:, 0].any() and not t.grad[:, 2].any()


def signals(rng, hours):
    z = rng.standard_normal((2, hours, 16)).astype(np.float32)
    valid = rng.random(z.shape) < 0.7
    z *= valid
    return np.concatenate((z, np.abs(z), valid), -1)


def test_day_contrasts_do_not_reset_on_january_first():
    raw = signals(np.random.default_rng(30), 2520)
    base, pad = 2400, 648
    adjusted = recenter(raw, 1)
    short = adjusted[:, base - pad :]
    history = inputs.extend(raw[:, :base], short, base, pad)
    np.testing.assert_array_equal(history, adjusted[:, base - pad - 23 :])
    expected = inputs.daily_clock(adjusted)[:, base - pad :]
    actual = inputs.daily_clock(history, base - pad - 23)[:, 23:]
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0)
    with pytest.raises(ValueError, match="prehistory"):
        inputs.extend(raw[:, :4], short, 4, pad)


def test_clock_has_no_future_and_no_cross_person_data():
    raw = signals(np.random.default_rng(30), 104)
    expected = inputs.daily_clock(raw)
    raw[0] = 0
    raw[1, 63:] = 0
    np.testing.assert_array_equal(inputs.daily_clock(raw)[1, :63], expected[1, :63])


def test_observation_classes_use_the_same_added_signals():
    win = Windows(rhythm=True, pooled=True, anchor_gap=1)
    rng = np.random.default_rng(7)
    source = SimpleNamespace(
        windows=win,
        rhythm={"hour": signals(rng, 800)},
        base=0,
        pad=0,
        offset_d=win.offsets()[1],
    )

    def obs(codes):
        return {
            "phase": np.zeros((len(codes), 6), np.float32),
            "signals": (None, None, np.zeros((len(codes), 28, 48))),
        }

    source.input = obs
    clock = inputs.Calendar(source, "cal")
    recurrent = inputs.Observations(source, "clock", "cal", calendar=clock)
    statistical = inputs.Observations(
        source, "clock", "cal", calendar=clock, statistical=True
    )
    x = np.array([754, 100733])
    day = recurrent.input(x)["signals"][2][:, :, 48:].astype(np.float32)
    prior = statistical.input(x)["phase"][:, 6:]
    np.testing.assert_array_equal(
        prior,
        np.concatenate((day[:, -1], day[:, -7:].mean(1), day[:, -14:].mean(1)), 1),
    )
    with pytest.raises(ValueError):
        recurrent.input(np.array([CAL_END]))
    with pytest.raises(ValueError):
        recurrent.positions("dev")


class Tiny:
    def __init__(self, extra=False):
        self.extra = extra
        self.day_counts = np.ones((len(PEOPLE), 2, 4), dtype=int)
        self.catalog = {}
        self.windows = Windows(rhythm=True, pooled=True, anchor_gap=1)

    def positions(self, part):
        assert part in ("train", "cal")
        return WARMUP + np.arange(58)[None, :] + np.arange(2)[:, None] * 100000

    def input(self, codes):
        rng = np.random.default_rng(codes.sum())

        def draw(*dims):
            return rng.standard_normal((len(codes), *dims), dtype=np.float32)

        x = tuple(draw(n, network.OBS) for n in self.windows.steps)
        z = [draw(n, 48) for n in self.windows.steps]
        history = draw(2, 40)
        phase = draw(6)
        if self.extra:
            z[-1] = np.concatenate([z[-1], draw(28, 96)], -1)
        return {
            "x": x,
            "signals": tuple(z),
            "history": history,
            "person": unpack(codes)[0],
            "phase": phase,
        }

    def supervise(self, codes):
        return np.zeros((len(codes), network.OBS), np.float32), np.ones(
            (len(codes), network.D), bool
        )


def small_data():
    return {
        "y": np.random.default_rng(5).integers(2, size=(2, 58, 3)).astype(bool),
        "ids": np.zeros((2, 58, 2), np.int64),
        "ema": np.full((2, 58, 2, 5), 3, np.float32),
    }


@pytest.mark.parametrize("method", network.NEURAL)
def test_same_initialization_and_losses_as_r39(method):
    base, clock = Tiny(), Tiny(True)
    cfg, _, fit = trial.materialize_config(read_json(HERE / training.RECIPE), method)
    y = small_data()
    weights = torch.ones(3)

    def create(view, source):
        trial.seed_all(37)
        m = model.build(cfg, source.day_counts, view)
        return m, torch.optim.AdamW(
            m.parameters(), lr=fit.lr, weight_decay=fit.weight_decay
        )

    a, opt = create("pooled", base)
    start = training.signature(a, "pooled")
    old, _ = trial.train_epoch(a, opt, y, base, weights, fit, 37, 1)
    b, opt = create("pooled", base)
    rec = training.train_epoch(b, None, opt, y, base, weights, None, fit, 37, 1)
    np.testing.assert_array_equal(old, rec["loss"][:5])
    assert training.signature(a, "pooled") == training.signature(b, "pooled")
    c, opt = create("clock", clock)
    assert start == training.signature(c, "clock")
    other = training.train_epoch(c, None, opt, y, clock, weights, None, fit, 37, 1)
    assert rec["schedule"] == other["schedule"] and other["hours"] == 116
    np.testing.assert_array_equal(rec["loss"], other["loss"])


def test_weights_only_replay_and_resume(tmp_path):
    bank = Tiny(True)
    y = small_data()
    spec = training.specification(("independent", "clock", "change", 37), "test")
    spec["fit"].update(epochs=2, batch=32)
    spec["windows"] = asdict(bank.windows)
    info = training.neural(tmp_path, bank, y, y["y"], spec)
    replay = training.neural(tmp_path, bank, y, y["y"], spec)
    assert info["sha256"] == replay["sha256"] and info["local_parameters"] == 297
    net, windows, threshold = model.load(tmp_path / "best.pt")
    assert windows == bank.windows and threshold.tolist() == info["threshold"]
    assert "local" not in net.state_dict()
    assert tuple(net.cfg.widths) == (40, 36, 12)


def test_mismatch_cannot_be_sealed(tmp_path):
    with pytest.raises(FileNotFoundError):
        study.inventory(tmp_path, "cal", weights=False)


def test_statistical_profile_sees_the_original_hour_and_day_arrays():
    signals = {"hour": object(), "day": object()}
    bank = SimpleNamespace(source=signals)
    wrapped = inputs.Observations(bank, "pooled", "cal", statistical=True)
    assert wrapped.source is signals
    assert wrapped.source_bank is bank
