"""Continuous replay must be independent of chunk boundaries, people and future observations."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.anormal_1101.carry import advance, check_supported, mix
from experiments.anormal_1101.common import PEOPLE
from experiments.anormal_1101.network import Architecture, MultiRate
from experiments.anormal_1101.trial import seed_all
from experiments.anormal_1101.windows import Windows


def observations(n, h):
    return dict(
        x=tuple(torch.randn(n, h, k, 98) for k in (12, 1, 1)),
        signals=tuple(torch.randn(n, h, k, 48) for k in (12, 1, 1)),
    )


def timed(data, start, stop):
    n = data["x"][0].shape[0]
    return dict(
        person=torch.arange(n).repeat_interleave(stop - start),
        phase=torch.zeros(n * (stop - start), 6),
        **{k: tuple(z[:, start:stop].flatten(0, 1) for z in group) for k, group in data.items()},
    )


def full(data, stop):
    def stack(x):
        a, b, c = x
        return a[:, :stop].flatten(1, 2), b[:, :stop, 0], c[:, 23:stop:24, 0]

    return {k: stack(v) for k, v in data.items()}


def test_last_completed_day_and_admissible_config():
    a = Windows(fixed_day=True)
    q = np.array([0, 1, 21, 22, 23, 24, 46, 47, 48, 576])
    np.testing.assert_array_equal(a.day_end(q), [-1, -1, -1, -1, 23, 23, 23, 47, 47, 575])
    np.testing.assert_array_equal(Windows().day_end(q), q)
    net = Architecture("independent")
    check_supported(net, a)
    for bad in (replace(net, method="single"), replace(net, bridge="bias"), replace(net, omit=0)):
        with pytest.raises(ValueError):
            check_supported(bad, a)
    with pytest.raises(ValueError):
        check_supported(net, Windows())


@pytest.mark.parametrize("method", ["independent", "shared"])
@pytest.mark.parametrize("tapered", [False, True])
def test_carry_matches_direct_full_history_and_no_future_or_person_transfer(method, tapered):
    seed_all(37)
    arch = Architecture(method, rhythm=True, tapered=tapered, raw_day_weight=0.45)
    net = MultiRate(arch, np.ones((len(PEOPLE), 2, 3), np.int64)).eval()
    data = observations(3, 96)
    together, ref = advance(net, timed(data, 0, 96), 3, 96, None)
    together = together.view(3, 96, 3, -1)
    segments = []
    state = None
    for a, b in [(0, 24), (24, 72), (72, 96)]:
        last, state = advance(net, timed(data, a, b), 3, b - a, state)
        segments.append(last.view(3, b - a, 3, -1))
    torch.testing.assert_close(torch.cat(segments, 1), together, rtol=2.0e-5, atol=2.0e-6)
    for original, split in zip(ref, state):
        for u, v in zip(original, split):
            torch.testing.assert_close(u, v, rtol=2.0e-5, atol=2.0e-6)
    for stop in (24, 25, 47, 48, 60, 96):
        direct = net.encode(person=torch.arange(3), phase=torch.zeros(3, 6), **full(data, stop))
        torch.testing.assert_close(direct, together[:, stop - 1], rtol=2.0e-5, atol=2.0e-6)
    # Changing day four of everyone and all days of subject 2 must not affect
    # earlier decisions of subjects 0 and 1. The last day tap is held to midnight.
    for values in data.values():
        for z in values:
            z[2] = 0
            z[:, 72:] = 0
    modified, _ = advance(net, timed(data, 0, 96), 3, 96, None)
    modified = modified.view(3, 96, 3, -1)
    torch.testing.assert_close(modified[:2, :72], together[:2, :72], rtol=0, atol=0)
    torch.testing.assert_close(modified[:2, :95, 2], together[:2, :95, 2], rtol=0, atol=0)


def test_only_selected_taps_change():
    x = torch.randn(4, 3, 32)
    y = mix(x, torch.zeros_like(x), (2,))
    assert (y[:, :2] == 0).all()
    torch.testing.assert_close(y[:, 2], x[:, 2])


def test_forecast_archive_covers_each_arm_and_clock():
    from experiments.anormal_1101.carry import PROBES, verify_arrays

    reset = dict(prob=np.zeros((2, 24, 3)), ema=np.ones((2, 24, 2, 5)), ids=np.zeros((2, 24, 2)))
    arms = {f"carry_{a}_{k}": v.copy() for a in PROBES for k, v in reset.items()}
    verify_arrays(reset, arms, {"clocks": 48})
    with pytest.raises(ValueError):
        verify_arrays(reset, arms, {"clocks": 47})
    arms["carry_day_prob"][0, 0, 1] = 1.1
    with pytest.raises(ValueError):
        verify_arrays(reset, arms, {"clocks": 48})
    del arms["carry_day_prob"]
    with pytest.raises(ValueError):
        verify_arrays(reset, arms, {"clocks": 48})
