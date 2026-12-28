"""Checks for the separate frozen-mean diagnostic, without opening any held-out data."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.anormal_1101 import personal_reference as probe
from experiments.anormal_1101 import rhythm
from experiments.anormal_1101.common import DEV_END, PEOPLE
from experiments.anormal_1101.windows import Windows, pooled_views


def inputs():
    rng = np.random.default_rng(71)
    stats = rng.normal(size=(len(PEOPLE), 168, 2, len(rhythm.MEASURES))).astype("f4")
    stats[:, :, 1] = rng.uniform(0.5, 1.5, stats[:, :, 1].shape)
    return stats


def test_training_means_only_no_self_donor_and_no_changed_scale():
    stats = inputs()
    prior = stats.copy()
    views = {r: probe.substitute(stats, r) for r in probe.RULES}
    for i, pattern in enumerate(probe.PATTERNS):
        for r, view in views.items():
            np.testing.assert_array_equal(view[i, :, 1], stats[i, :, 1])
            if r in ("others", "peers"):
                rest = [
                    j
                    for j in range(len(PEOPLE))
                    if j != i and (r == "others" or probe.PATTERNS[j] == pattern)
                ]
                np.testing.assert_array_equal(
                    view[i, :, 0],
                    np.mean(stats[rest, :, 0], axis=0, dtype=float).astype("f4"),
                )
            elif r == "clock":
                for h in [0, 4, 9, 13, 18, 23]:
                    target = stats[i, h::24, 0].mean(0, dtype=float)
                    np.testing.assert_allclose(
                        view[i, h::24, 0], np.tile(target, (7, 1)), rtol=1e-7
                    )
    np.testing.assert_array_equal(prior, stats)
    np.testing.assert_array_equal(views["self"], stats)
    with pytest.raises(ValueError):
        probe.substitute(stats[:-1], "others")
    with pytest.raises(ValueError):
        probe.substitute(stats, "renormalize")


def test_derived_reference_only_changes_measured_innovations():
    stats = inputs()
    n, t, k = len(PEOPLE), probe.PRIOR + 25, len(rhythm.MEASURES)
    rng = np.random.default_rng(324)
    x = rng.normal(size=(n, t, k)).astype("f4")
    x[rng.uniform(size=x.shape) < 0.3] = np.nan
    w = Windows(rhythm=True, pooled=True, anchor_gap=1)
    h = np.stack(
        [rhythm.standardize(x[i], stats[i], DEV_END - probe.PRIOR) for i in range(n)]
    ).astype("f2")
    hour, day = pooled_views(h, w, 25 + 24 * 27)
    bank = SimpleNamespace(
        part="test",
        windows=w,
        history=object(),
        micro=object(),
        rhythm={"micro": object(), "hour": hour, "day": day},
    )
    original = probe.changed_bank(bank, h, x, stats, "self")
    for rule in probe.RULES[1:]:
        view = probe.changed_bank(bank, h, x, stats, rule)
        assert view.history is original.history and view.micro is original.micro
        assert view.rhythm["micro"] is original.rhythm["micro"]
        for field in ("hour", "day"):
            a, b = original.rhythm[field], view.rhythm[field]
            np.testing.assert_array_equal(a, bank.rhythm[field])
            assert np.any(a != b)
            np.testing.assert_array_equal(a[:, :, 2 * k :], b[:, :, 2 * k :])
            np.testing.assert_array_equal(b[:, :, k : 2 * k], abs(b[:, :, :k]))
            assert not b[:, :, :k][b[:, :, 2 * k :] == 0].any()
    with pytest.raises(ValueError, match="Unaligned"):
        probe.changed_bank(bank, h, x[:, 1:], stats, "self")


def test_refuse_early_test_or_late_pilot(tmp_path):
    with pytest.raises(ValueError, match="primary"):
        probe.run(tmp_path, "test")
    with pytest.raises(ValueError, match="Unregistered"):
        probe.run(tmp_path, "replication")
    (tmp_path / "selection.json").touch()
    with pytest.raises(ValueError, match="development"):
        probe.run(tmp_path, "dev")
