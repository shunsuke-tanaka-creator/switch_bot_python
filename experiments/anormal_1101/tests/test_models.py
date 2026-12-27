"""Exercise all four estimators and the locked scoring rule on independent toy arrays."""

from itertools import product

import numpy as np
import pytest
import torch

from experiments.anormal_1101.metrics import (
    GRID,
    choose_thresholds,
    confusions,
    statistics,
)
from experiments.anormal_1101.network import (
    NEURAL,
    Architecture,
    MultiRate,
    losses,
    mask_current,
    torch_batch,
)
from experiments.anormal_1101.trial import FORMAT, load_model, save_pt, seed_all
from experiments.anormal_1101.weekday import (
    fit_logistic,
    slot,
    smooth,
    statistics_input,
)
from experiments.anormal_1101.windows import Windows, deviation, ids_for, unpack


def fake_data(n=17):
    rng = np.random.default_rng(6)
    history = np.zeros((n, 2, 4, 10), np.float32)
    history[..., :5] = 3
    x = []
    for length in Windows().steps:
        y = rng.normal(size=(n, length, 98)).astype(np.float32)
        y[:, :, 33:66] = 1
        x.append(y)
    return dict(
        x=tuple(x),
        phase=rng.normal(size=(n, 6)).astype(np.float32),
        history=history.reshape(n, 2, 40),
        person=np.arange(n) % 12,
    )


def test_thresholds_include_ties_and_match_brute_force():
    rng = np.random.default_rng(1)
    y = rng.random((5, 51, 3)) < 0.3
    p = rng.choice(GRID, y.shape)
    cut, score = choose_thresholds(y, p)
    brute = [statistics(confusions(y, p >= c))["f1"].mean(0) for c in GRID]
    np.testing.assert_allclose(np.max(brute, 0).mean(), score)
    np.testing.assert_array_equal(GRID[::-1][np.argmax(brute[::-1], axis=0)], cut)
    np.testing.assert_array_equal(choose_thresholds(np.zeros_like(y), p)[0], np.repeat(GRID[-1], 3))


def test_subject_then_horizon_macro():
    # Subject 1 is perfect on 3 positive clocks, subject 2 misses 1 positive.
    # Pooling all positives would instead return 6/7.
    y = np.array([[[1], [1], [1]], [[0], [1], [0]]], bool)
    p = np.array([[[1], [1], [1]], [[0], [0], [0]]], bool)
    assert statistics(confusions(y, p))["f1"].mean() == 0.5


@pytest.mark.parametrize("method,fusion", list(product(NEURAL, ["concat", "gated"])))
def test_multi_task_gradients_and_reload(method, fusion, tmp_path):
    seed_all(111)
    cfg = Architecture(method, fusion=fusion)
    counts = np.full((12, 2, 9), 5)
    net = MultiRate(cfg, counts)
    n = 17
    obs = torch_batch(fake_data(n))
    aux = mask_current(obs, 1)
    out = net(obs)
    assert len(net.streams) == (3 if method == "independent" else 1)
    assert out["place"].shape == out["behavior"].shape == (n, 32)
    assert out["current"].shape == out["daily"].shape == (n, 5)
    assert out["next"].shape == out["reconstruction"].shape == (n, 98)
    assert out["ema"].min() >= 1 and out["ema"].max() <= 5
    assert not torch.equal(out["place"], out["behavior"])
    torch.testing.assert_close(out["place"].norm(dim=1), torch.ones(n))
    target = dict(
        y=torch.randint(2, (n, 3)),
        ema=torch.randint(1, 6, (n, 2, 5)).float(),
        ids=torch.randint(9, (n, 2)),
        future=torch.rand(n, 98),
        future_mask=torch.ones(n, 33, dtype=torch.bool),
    )
    cost, _ = losses(out, target, torch.ones(3), reconstruction=aux)
    cost.backward()
    for layer in net.streams:
        assert torch.isfinite(layer.weight_hh_l0.grad).all() and layer.weight_hh_l0.grad.abs().sum() > 0
    file = tmp_path / "toy.pt"
    save_pt(
        file,
        dict(
            format=FORMAT,
            arch=vars(cfg),
            windows=vars(Windows()),
            weights=net.state_dict(),
            cut=[0.1, 0.2, 0.3],
        ),
    )
    loaded, _, _ = load_model(file)
    torch.testing.assert_close(net.eval()(obs)["logits"], loaded(obs)["logits"])


def test_same_capacity_and_no_shared_state():
    for fusion in ("concat", "gated"):
        nets = [MultiRate(Architecture(method, fusion=fusion), np.ones((12, 2, 8))) for method in NEURAL]
        sizes = [net.describe(Windows().steps)["parameters"] for net in nets]
        assert max(sizes) / min(sizes) < 1.05
        obs = torch_batch(fake_data())
        for net in nets:
            before = net.encode(obs["x"], obs["person"], obs["phase"])
            x = list(obs["x"])
            x[2] = x[2] + 0.5
            after = net.encode(x, obs["person"], obs["phase"])
            if net.cfg.method == "single":
                assert not torch.equal(before[:, 1], after[:, 1])
            else:
                torch.testing.assert_close(before[:, :2], after[:, :2])


def test_clock_and_annual_offsets():
    assert int(slot(0)) == 49
    assert int(slot(23)) == 72
    assert min(Windows(annual=True).offsets()[1]) == 0
    for section in ("train", "cal", "dev", "test"):
        person, t = unpack(ids_for(section))
        assert (person[:, 0] == np.arange(12)).all()
        np.testing.assert_array_equal(t[0], t[-1])
        assert (np.diff(t[0]) == 1).all()
    assert unpack(ids_for("dev"))[1].max() < unpack(ids_for("test"))[1].min()


def test_no_wrap_in_weekly_reference():
    x = np.ones((1, 3400, 98), np.float32)
    for daily in (True, False):
        original = deviation(x, daily)
        y = x.copy()
        y[:, 2500:] = 2
        changed = deviation(y, daily)
        np.testing.assert_array_equal(changed[:, :2500], original[:, :2500])
        assert original[0, 0, 0] == 1 and original[0, -1, 0] == 0


def test_weekday_profiles_and_optimizer():
    n = 128
    fixed = smooth(np.ones((168, 1)), np.full((168, 3), 0.3), 5.0, 0.3)
    np.testing.assert_allclose(fixed, 0.3)
    obs = fake_data(n)
    profile = {
        k + suffix: np.full((12, 168, 98), v, dtype=np.float32)
        for k in ("hour", "day")
        for suffix, v in (("_mean", 0), ("_sd", 1))
    }
    x = statistics_input(obs, profile, np.arange(n), 2)
    y = np.random.default_rng(3).binomial(1, 0.5, (n, 3))
    result = fit_logistic(x, y, 0.02, 0.55, 300)
    assert result["converged"] and np.isfinite(result["beta"]).all()
