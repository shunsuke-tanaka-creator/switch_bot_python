"""Native-clock gradient boundaries, state semantics, causality and controls."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.anormal_1101 import carry
from experiments.anormal_1101.common import PEOPLE
from experiments.anormal_1101.native.state import advance, unroll
from experiments.anormal_1101.native.steps import calendar_days, forecast
from experiments.anormal_1101.network import NEURAL, Architecture, MultiRate
from experiments.anormal_1101.trial import seed_all


def make(method, n=2, hours=72):
    seed_all(37)
    cfg = Architecture(method, rhythm=True, tapered=True)
    net = MultiRate(cfg, np.ones((len(PEOPLE), 2, 3), np.int64)).eval()
    data = {
        "person": torch.arange(n).repeat_interleave(hours),
        "phase": torch.zeros(n * hours, 6),
        "signals": tuple(torch.randn(n * hours, k, 48) for k in (12, 1, 1)),
        "x": tuple(torch.randn(n * hours, k, 98) for k in (12, 1, 1)),
    }
    return net, data


def segment(data, lo, hi):
    ix = np.arange(2 * 72).reshape(2, 72)[:, lo:hi].ravel()
    return {
        k: tuple(z[ix] for z in v) if isinstance(v, tuple) else v[ix]
        for k, v in data.items()
    }


@pytest.mark.parametrize("method", NEURAL)
def test_detached_training_matches_full_replay_and_chunking(method):
    net, data = make(method)
    full, end = advance(net, data, 2, 72)
    assert len(end) == (1 if method == "single" else 3)
    assert all(not x.requires_grad for pair in end for x in pair)
    with torch.no_grad():
        reference, ref_end = advance(net, data, 2, 72)
        a, entry = advance(net, segment(data, 0, 24), 2, 24)
        b, after = advance(net, segment(data, 24, 72), 2, 48, entry)
    torch.testing.assert_close(reference, full)
    torch.testing.assert_close(
        torch.cat([a.view(2, 24, 3, -1), b.view(2, 48, 3, -1)], 1).flatten(0, 1), full
    )
    for i in range(len(end)):
        for j in range(2):
            torch.testing.assert_close(after[i][j], end[i][j])
            torch.testing.assert_close(ref_end[i][j], end[i][j])
    if method != "single":
        legacy, _ = carry.advance(net, data, 2, 72, None)
        torch.testing.assert_close(full, legacy)
    # Changing the second day after 12:00 cannot rewrite the first 36 hours.
    # Nothing from the replacement daily observation is visible before 00:00.
    for key in ("x", "signals"):
        for series in data[key]:
            series[36:72] += 2
    with torch.no_grad():
        changed, _ = advance(net, data, 2, 72)
    torch.testing.assert_close(changed[:36], reference[:36], rtol=0, atol=0)
    torch.testing.assert_close(changed[:47, 2], reference[:47, 2], rtol=0, atol=0)
    torch.testing.assert_close(changed[72:], reference[72:], rtol=0, atol=0)


def test_serial_taps_follow_event_time_without_a_second_state():
    net, data = make("single", 1, 48)
    micro, hour, day = net.projected(
        **{k: data[k] for k in ("x", "person", "phase", "signals")}
    )
    before = None
    expected = []
    for t in range(48):
        examples = [micro[t], hour[t]]
        if t % 24 == 23:
            examples.append(day[t])
        y, before = net.streams[0](torch.cat(examples).unsqueeze(0), before)
        if not t:
            held = torch.zeros_like(y[:, 0])
        if t % 24 == 23:
            held = y[:, -1]
        row = (y[:, 11], y[:, 12], held)
        expected.append(
            torch.stack([f(x).tanh() for f, x in zip(net.projections, row)], dim=1)
        )
    actual, _ = advance(net, data, 1, 48)
    torch.testing.assert_close(torch.cat(expected), actual)


@pytest.mark.parametrize("limit", (12, 24, 28, 313))
def test_both_recurrent_gradient_paths_are_cut(limit):
    seed_all(37)
    net = torch.nn.LSTM(4, 5, batch_first=True)
    x = torch.randn(2, limit + 2, 4, requires_grad=True)
    y, state = unroll(net, x, None, limit)
    ref, _ = net(x)
    torch.testing.assert_close(y, ref)
    y[:, -1].sum().backward()
    assert x.grad[:, :limit].count_nonzero() == 0
    assert x.grad[:, limit:].count_nonzero() > 0
    assert not any(t.requires_grad for t in state)


def test_control_optimizes_the_same_people_and_days_and_forbids_evaluation():
    p = len(PEOPLE)
    a = np.arange(p * 72).reshape(p, 72)
    grouped = calendar_days(a)
    assert grouped.shape == (3, p * 24)
    np.testing.assert_array_equal(grouped[1].reshape(p, 24), a[:, 24:48])
    np.testing.assert_array_equal(np.sort(grouped.ravel()), a.ravel())
    bank = SimpleNamespace(part="prefix", windows=SimpleNamespace(fixed_day=True))
    for part in ("train", "test", "replication"):
        with pytest.raises(ValueError):
            forecast(None, bank, part, stream=True)


def test_s1_matching_preserves_seeds_people_and_weekday():
    from experiments.anormal_1101.native.results import ARMS, estimate

    rng = np.random.default_rng(74)
    counts = rng.integers(0, 7, size=(4, 3, 12, 3, 3, 4))
    counts[-1] = counts[-1, :1]
    arms = {k: counts.copy() for k in ARMS}
    arms["stream"][2, ..., 0] += 3
    rows = list(estimate(arms))
    assert len(rows) == 5 * 8 * 4 + 4 * 3 * 4
    positive = next(
        r
        for r in rows
        if (r["setting"], r["contrast"], r["scope"])
        == ("stream-window", "independent", "macro")
    )
    assert positive["lo"] > 0
    zero = [r for r in rows if r["setting"] == "switch-base"]
    assert len(zero) == 12
    assert all(r["estimate"] == r["lo"] == r["hi"] == 0 for r in zero)


def test_held_out_state_cannot_overwrite_a_source_run(tmp_path):
    from experiments.anormal_1101.native.fit import register, tasks

    assert len(set(tasks())) == 18
    for src, dst in (
        (tmp_path, tmp_path),
        (tmp_path, tmp_path / "runs"),
        (tmp_path / "runs", tmp_path),
    ):
        with pytest.raises(ValueError):
            register(src, dst)
    assert not list(tmp_path.iterdir())


def test_s1_replay_compares_typed_arrays_and_all_outputs(tmp_path):
    from experiments.anormal_1101.native.replay import compare

    file = tmp_path / "dev.npz"
    x = np.zeros(8, np.float32)
    y = np.ones(4, np.int16)
    np.savez(file, prob=x, ids=y)
    assert compare(file, {"ids": y, "prob": x}) == x.nbytes + y.nbytes
    with pytest.raises(ValueError):
        compare(file, {"prob": x})
    with pytest.raises(ArithmeticError):
        compare(file, {"ids": y, "prob": x.reshape(4, 2)})
    with pytest.raises(ArithmeticError):
        compare(file, {"ids": y.astype(np.int64), "prob": x})
    x[0] = -0.0
    with pytest.raises(ArithmeticError):
        compare(file, {"ids": y, "prob": x})
