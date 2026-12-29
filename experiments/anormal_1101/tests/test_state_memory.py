"""M1 state memory must be person-specific, causal, and comparable across models."""

import numpy as np
import pytest
import torch

from experiments.anormal_1101 import trial
from experiments.anormal_1101.common import HERE, PEOPLE, read_json
from experiments.anormal_1101.network import NEURAL, MultiRate
from experiments.anormal_1101.state_memory import readout, study, views


def example(extra=12):
    rng = np.random.default_rng(41)
    shape = (2, views.PAST + extra, 3)
    return views.Record(
        rng.uniform(0.1, 0.9, shape), rng.normal(size=(*shape, 32)).astype(np.float32)
    )


def test_weekly_offset_remote_reference_alignment_and_boundaries():
    assert views.PAST == 2016
    hours = np.arange(views.PAST + 12)
    x = np.stack([hours, hours + 10000])[:, :, None]
    for k, days in views.LAGS.items():
        assert len(set(days)) == 8
        gap = np.mean(days) * 24
        expected = x[:, -12:] - gap
        np.testing.assert_array_equal(views.past_average(x, days), expected)
        if k in ("weekly", "remote"):
            assert all(d % 7 == 0 for d in days)
    assert views.LAGS["offset"] == tuple(1 + d for d in views.LAGS["weekly"])
    for invalid in [(0,), (-1,), (85,)]:
        with pytest.raises(ValueError):
            views.past_average(x, invalid)


def test_view_has_no_future_or_other_participant_and_keeps_current_at_ablation():
    a = example()
    b = views.Record(a.prob.copy(), a.state.copy())
    for v in b:
        v[0, views.PAST + 1 :] = 0
        v[1] = 0
    ref = readout.anchors(a.prob[:, views.PAST :])
    x = readout.score_history_matrix(a.prob[:, views.PAST :], ref)
    for k, width in views.EXTRA.items():
        values, stats = readout.projection(a, k, x)
        assert values.shape == (24, 27 + width)
        if width:
            new, _ = readout.projection(b, k, x, stats)
            np.testing.assert_array_equal(values[0], new[0])
    for k, drop in views.OMIT.items():
        left = views.details(a, k)
        right = views.details(a, "weekly")
        np.testing.assert_array_equal(left[:, :, :96], right[:, :, :96])
        reduced = np.delete(right[:, :, 96:].reshape(2, 12, 2, 3, 32), drop, axis=3)
        np.testing.assert_array_equal(left[:, :, 96:], reduced.reshape(2, 12, -1))


def test_weekly_change_is_specific_to_the_registered_slot():
    original = example()
    b = views.Record(original.prob.copy(), original.state.copy())
    b.state[0, views.PAST - 168, 0, 0] += 3
    weekly = views.details(b, "weekly") - views.details(original, "weekly")
    assert weekly[0, 0, 96] == pytest.approx(-3 / 8)
    assert np.count_nonzero(weekly) == 2
    for k in ("offset", "remote", "minus_short", "state", "scores"):
        np.testing.assert_array_equal(views.details(original, k), views.details(b, k))


class Bank:
    def input(self, codes):
        rng = np.random.default_rng(303)

        def block(n):
            return rng.normal(size=(len(codes), n, 98)).astype(np.float32)

        return {
            "x": tuple(block(n) for n in (12, 24, 28)),
            "history": np.zeros((len(codes), 2, 40), np.float32),
            "person": np.zeros(len(codes), np.int64),
            "phase": np.zeros((len(codes), 6), np.float32),
            "signals": tuple(
                np.ones((len(codes), n, 48), np.float32) for n in (12, 24, 28)
            ),
        }


@pytest.mark.parametrize("method", NEURAL)
def test_intermediate_states_do_not_change_the_frozen_output(method):
    from types import SimpleNamespace

    cfg, _, _ = trial.materialize_config(read_json(HERE / "recipes/r39.json"), method)
    torch.manual_seed(31)
    model = MultiRate(cfg, np.ones((len(PEOPLE), 2, 3), np.int64)).eval()
    codes = np.arange(12).reshape(3, 4)
    bank = Bank()
    ref = trial.predict(model, bank, "cal", codes=codes)[0]
    actual = views.capture(SimpleNamespace(state=model, statistical=False), bank, codes)
    np.testing.assert_array_equal(actual.prob.reshape(-1, 3), ref["prob"])
    assert actual.state.shape == (3, 4, 3, 32)


def test_statistical_channels_pool_only_observed_values():
    data = np.zeros((2, 4, 48), np.float32)
    data[0, 1:3, 0] = [-5, 2]
    data[0, 1:3, 32] = 1
    state = views.statistical([data] * 3)
    assert state.shape == (2, 3, 32)
    assert np.all(state[0, :, 0] == -1.5) and np.all(state[0, :, 16] == 1.5)
    assert not np.any(state[1])
    assert set(read_json(study.EXPECTED)) == {study.name(k) for k in study.roster()}


def test_all_paired_differences_and_little_endian_alarms():
    from experiments.anormal_1101.state_memory import results

    assert len(views.RULES) == 11
    assert len(set(results.PAIRS)) == 12
    assert ("weekly", "state") == results.CENTER
    assert all(("weekly", k) in results.PAIRS for k in views.RULES if k != "weekly")
    shape = (len(PEOPLE), readout.DEV, 3)
    flags = np.zeros(shape, dtype=bool)
    flags[3, [0, 1, 7, 8, 23, -1], 1] = 1
    packed = np.packbits(flags, axis=1, bitorder="little")
    assert packed[3, 0, 1] == 131
    records = dict.fromkeys(views.RULES, packed)
    outputs = dict(results.unpack(records))
    assert set(outputs) == set(views.RULES)
    for v in outputs.values():
        np.testing.assert_array_equal(v, flags)
    with pytest.raises(ValueError, match="Wrong decision"):
        list(results.unpack({**records, "raw": packed[:, :-1]}))
    with pytest.raises(ValueError, match="treatments"):
        list(results.unpack({"weekly": packed}))
