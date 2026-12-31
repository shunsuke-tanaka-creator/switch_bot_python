"""C1 time alignment, missingness, capacity budget, and exact zero-start checks."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.anormal_1101 import trial
from experiments.anormal_1101.clock_shape import shape, training
from experiments.anormal_1101.common import HERE, PEOPLE, read_json
from experiments.anormal_1101.network import NEURAL, MultiRate
from experiments.anormal_1101.windows import Windows


def raw(z):
    filled = np.nan_to_num(z)
    return np.concatenate([filled, np.abs(filled), np.isfinite(z)], axis=-1)


def direct(z, endpoint, offset, relative):
    lo = max(0, endpoint - 23)
    item = z[lo : endpoint + 1]
    keep = np.isfinite(item)
    if np.sum(keep) < 2:
        return np.zeros(6)
    h = np.arange(lo, endpoint + 1)[keep] + offset + 0.5
    if relative:
        h -= endpoint + offset + 1
    x = item[keep] - item[keep].mean()
    moment = np.exp(1j * np.pi / 12 * np.outer([1, 2], h)) @ x * np.sqrt(2 / len(x))
    moment *= 5 / np.maximum(5, np.abs(moment))
    return np.r_[np.abs(moment), moment.real, moment.imag]


@pytest.mark.parametrize("offset", [0, 19, 8760])
def test_all_clock_components_match_direct_masked_sum(offset):
    rng = np.random.default_rng(113)
    z = rng.normal(size=(53, 16)) * 3
    z[rng.random(z.shape) < 0.6] = np.nan
    z[:, 1] = np.nan
    z[0, 1] = 3
    z[:, 2] = 4
    z[:, 3] = np.nan
    x = raw(z)
    magnitude = shape.coefficients(x, "magnitude", offset=offset)
    for kind in ("relative", "clock"):
        c = shape.coefficients(x, kind, offset=offset)
        np.testing.assert_array_equal(c[:, :32], magnitude)
        for i in range(len(z)):
            for j in (0, 1, 2, 3, 7):
                expected = direct(z[:, j], i, offset, kind == "relative")
                np.testing.assert_allclose(c[i, j::16], expected, atol=3e-6, rtol=0)
        # Appending future observations cannot revise a historical feature.
        early = shape.coefficients(x[:39], kind, offset=offset)
        np.testing.assert_array_equal(early, c[:39])
        np.testing.assert_array_equal(c[:, 1::16], 0)


def test_clock_basis_preserves_morning_evening_sign_when_the_day_sum_cancels():
    z = np.zeros((24, 16))
    z[7, 2], z[19, 2] = 1, -1
    assert z.sum() == 0
    x = raw(z)
    shifted = raw(np.roll(z, 12, axis=0))
    a = shape.coefficients(x, "clock")[-1, 2::16]
    b = shape.coefficients(shifted, "clock")[-1, 2::16]
    assert a[0] > 0.5
    np.testing.assert_allclose(a[:2], b[:2], atol=1e-6)
    np.testing.assert_allclose(a[2:], -b[2:], atol=1e-6)
    np.testing.assert_allclose(
        shape.coefficients(x, "relative"),
        shape.coefficients(x, "relative", offset=8),
        atol=1e-6,
    )
    assert not np.allclose(
        shape.coefficients(x, "clock"), shape.coefficients(x, "clock", offset=8)
    )
    x[0, 0] = 1
    x[0, 32] = 0
    with pytest.raises(ValueError, match="masked"):
        shape.coefficients(x, "clock")


def toy():
    rng = np.random.default_rng(7)
    windows = Windows(rhythm=True, pooled=True, anchor_gap=1)
    hourly = np.stack([raw(rng.normal(size=(700, 16))) for _ in range(2)])

    def obs(codes):
        return {
            "signals": tuple(
                np.zeros((len(codes), n, 48), np.float32) for n in windows.steps
            ),
            "phase": np.zeros((len(codes), 6), np.float32),
        }

    return SimpleNamespace(
        windows=windows,
        base=0,
        part="prefix",
        offset_d=windows.offsets()[1],
        rhythm={"hour": hourly},
        input=obs,
    )


def test_each_person_and_day_uses_its_own_window_end_including_statistics():
    source = toy()
    x = shape.ClockBank(source, "clock")
    stat = shape.ClockBank(source, "clock", statistical=True)
    ids = np.array([692, 100693])
    a, b, c = x.input(ids)["signals"]
    assert a.shape == (2, 12, 48) and b.shape == (2, 24, 48) and c.shape == (2, 28, 144)
    phase = stat.input(ids)["phase"]
    assert phase.shape == (2, 6 + 96 * 3)
    for i, end in enumerate([692, 693]):
        expected = x.daily[i, end - source.offset_d]
        np.testing.assert_array_equal(c[i, :, 48:], expected)
        np.testing.assert_allclose(
            phase[i, 6:],
            np.r_[expected[-1], expected[-7:].mean(0), expected[-14:].mean(0)],
        )
    with pytest.raises(ValueError):
        x.input(np.array([123]))
    with pytest.raises(ValueError):
        shape.ClockBank(source, "clock", until="test")


@pytest.mark.parametrize("method", NEURAL)
def test_initial_logits_exact_and_day_projection_can_learn(method, tmp_path):
    cfg, windows, _ = trial.materialize_config(
        read_json(HERE / "recipes/r39.json"), method
    )
    torch.manual_seed(711)
    model = MultiRate(cfg, np.ones((len(PEOPLE), 2, 5), np.int64)).eval()
    obs = {
        "signals": tuple(torch.randn(4, n, 48) for n in windows.steps),
        "phase": torch.zeros(4, 6),
        "person": torch.tensor([0, 0, 1, 1]),
        "history": torch.zeros(4, 2, 40),
        "x": tuple(torch.randn(4, n, 98) for n in windows.steps),
    }
    first = model(obs)
    count = model.describe(windows.steps)
    rng = torch.get_rng_state()
    shape.augment(model, "clock")
    assert torch.equal(rng, torch.get_rng_state())
    a, b, c = obs["signals"]
    obs["signals"] = a, b, torch.cat([c, torch.randn(4, 28, 96)], -1)
    second = model(obs)
    for k in first:
        assert torch.equal(first[k], second[k]), k
    second["logits"].sum().backward()
    assert model.signal_projection.weight.grad.abs().sum() > 0
    info = shape.describe(model, windows.steps)
    assert info["parameters"] - count["parameters"] == 3840
    assert info["encoder_mac"] - count["encoder_mac"] == 28 * 3840
    trial.save_pt(
        tmp_path / "test.pt",
        {
            "weights": model.state_dict(),
            "format": training.FORMAT,
            "cut": [0.5] * 3,
            "spec": {"arch": vars(cfg), "rule": "clock", "windows": vars(windows)},
        },
    )
    net, spec, cut = training.load_model(tmp_path / "test.pt")
    assert spec == windows and np.all(cut == 0.5)
    assert torch.equal(net(obs)["logits"], first["logits"])


def test_registered_grid_and_first_day_distinguish_a_continuing_alert():
    from experiments.anormal_1101.clock_shape import results, study

    keys = set(study.tasks())
    assert len(keys) == 30
    assert all((k, "weekday", 0) in keys for k in shape.EXTRA)
    assert results.CENTER == ("clock", "relative")
    assert len(set(results.PAIRS)) == 7
    cases = [[{"name": "A", "scale": 2, "start": 3, "stop": 40}]]
    flags = np.zeros((1, 40, 3), bool)
    flags[0, 2:5, 2] = True
    flags[0, 27, 2] = True
    (event,) = results.long_events(cases, flags)
    assert (event["first_24h"], event["onset_24h"], event["onset_h"]) == (1, 0, 25)
    flags[0, 26, 2] = True
    assert results.long_events(cases, flags)[0]["onset_24h"] == 1


def test_magnitude_and_clock_input_have_registered_parameter_counts():
    for rule, n in shape.EXTRA.items():
        b = torch.nn.Linear(48, 40, bias=False)
        layer = shape.ClockProjection(b, rule)
        assert layer.weight.numel() == (1280 if rule == "magnitude" else 3840)
        with pytest.raises(ValueError, match="components"):
            layer(torch.rand(2, 28, n + 50))
