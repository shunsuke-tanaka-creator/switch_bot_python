import json

import numpy as np
import pytest

from experiments.anormal_1101.cadence import PLAN, reports
from experiments.anormal_1101.cadence.__main__ import stage
from experiments.anormal_1101.cadence.pipeline import register
from experiments.anormal_1101.common import HERE, PROTOCOL, digest


def test_versioned_copy_leaves_the_original_generator_and_config_intact(tmp_path):
    original = (HERE / "protocol.json").read_bytes()
    child = stage(tmp_path)
    later = json.loads((child / "protocol.json").read_text())
    assert {k for k in later if later[k] != PROTOCOL[k]} == {
        "dataset",
        "simulation_seeds",
    }
    assert later["dataset"] == "1101-k1"
    assert set(later["simulation_seeds"].values()).isdisjoint(
        PROTOCOL["simulation_seeds"].values()
    )
    for name in (
        "generate.py",
        "common.py",
        "features.py",
        "network.py",
        "weekday.py",
        "trial.py",
    ):
        assert digest(HERE / name) == digest(child / name)
    assert (HERE / "protocol.json").read_bytes() == original
    with pytest.raises(ValueError, match="new workspace"):
        register(tmp_path / "unexpected")
    assert not (tmp_path / "unexpected").exists()


def stream():
    n = 288 * 126
    b = np.arange(3, n, 9)
    return {
        "heartbeat": np.where(np.arange(n) % 13 == 1, -1, np.arange(n) % 2).astype(
            np.int8
        ),
        "session_bin": b,
        "end_offset": np.full(len(b), 90),
        "receipt_lag": np.where(b % 7 == 0, 4320, 4),
        "other": np.arange(10),
    }


def test_timely_inclusive_deadline_no_use_of_late_or_nonexistent_session():
    h = np.ones(24, np.int8)
    b = np.array([0, 11, 14, 19])
    offsets = np.array([60, 60, 60, 60])
    lag = np.array([3360, 61, 0, 1261])
    actual = reports.timely(h, b, offsets, lag)
    assert np.flatnonzero(actual >= 0).tolist() == [0, 14]
    # Even if later bins become available, the old decision cannot change.
    head = reports.timely(h[:12], b[:2], offsets[:2], lag[:2])
    np.testing.assert_array_equal(head, actual[:12])
    with pytest.raises(ValueError, match="clock"):
        reports.timely(h, b, offsets, -lag)


def test_activity_only_and_other_transmission_regimes():
    s = stream()
    before = s["heartbeat"].copy()
    seen = {}
    for name in PLAN["regimes"]:
        v, counts = reports.observe(s, "1102", "test", "timely", name)
        assert v["other"] is s["other"]
        assert counts["retained"] <= counts["transmitted"] <= counts["original"]
        seen[name] = v["heartbeat"]
        np.testing.assert_array_equal(s["heartbeat"], before)
        np.testing.assert_array_equal(
            v["heartbeat"][v["heartbeat"] >= 0], before[v["heartbeat"] >= 0]
        )
    for name in ("changing", "active"):
        np.testing.assert_array_equal(seen["all"], seen[name])
    assert np.sum(seen["loss"] >= 0) < np.sum(seen["active"] >= 0)
    original = reports.device(s, "1102", "test", "all")
    active = reports.device(s, "1102", "test", "active")
    np.testing.assert_array_equal(original, before)
    assert np.sum(active >= 0) < np.sum(original >= 0)
    # A change in receipt delay cannot influence the simulator's transmit event.
    changed = dict(s, receipt_lag=s["receipt_lag"] * 0)
    np.testing.assert_array_equal(
        reports.device(changed, "1102", "test", "active"), active
    )


def test_schedule_balance_draws_and_training_evaluation_separation():
    train = reports.rates("1101", "2031", "varied", 112 * 288)
    for block in train.reshape(2, 4, 14 * 288):
        assert sorted(block[:, 0]) == PLAN["rates_train"]
        assert np.all(block == block[:, :1])
    for i in range(4):
        rate = reports.rates(str(1101 + i), "test", "changing", 112 * 288)
        np.testing.assert_allclose(rate[:: 28 * 288], np.roll(PLAN["rates_test"], -i))
    for pid in ("1101", "1112"):
        first = reports.device(stream(), pid, "replication", "loss")
        np.testing.assert_array_equal(
            first, reports.device(stream(), pid, "replication", "loss")
        )
        assert np.any(first != reports.device(stream(), pid, "test", "loss"))
    for period, rule in (("2032", "loss"), ("test", "varied"), ("other", "all")):
        with pytest.raises(ValueError):
            reports.rates("1101", period, rule, 288)


def test_training_roster_is_exactly_the_four_common_methods():
    from collections import Counter

    from experiments.anormal_1101.cadence import training

    jobs = training.tasks()
    assert len({training.name(task) for task in jobs}) == len(jobs) == 22
    assert Counter(task[2] for task in jobs) == {
        "single": 7,
        "shared": 7,
        "independent": 7,
        "weekday": 1,
    }
    assert all(t[1] == "r39" and (t[2] == "weekday") == (t[3] == 0) for t in jobs)


def test_derived_feature_cache_is_optional_and_checked(tmp_path):
    from experiments.anormal_1101.cadence import views

    src = tmp_path / "view"
    arr = src / "features" / "subfolder" / "hour.npy"
    arr.parent.mkdir(parents=True)
    np.save(arr, np.array([1.0, 0.0, -1.0]), allow_pickle=False)
    key = str(arr.relative_to(src))
    files = {key: digest(arr)}
    views._cache(src, tmp_path, files)
    out = tmp_path / "unpacked"
    views._restore(out, tmp_path, files)
    assert (out / key).read_bytes() == arr.read_bytes()
    with pytest.raises(ValueError, match="path"):
        views._restore(out, tmp_path, files)
    with pytest.raises(ValueError, match="inventory"):
        views._restore(tmp_path / "other", tmp_path, {})
    with pytest.raises(ValueError, match="Checksum"):
        views._restore(tmp_path / "changed", tmp_path, {key: "invalid"})


def test_inputs_are_identical_under_all_nonactive_transmission_changes():
    from datetime import date

    from experiments.anormal_1101.features import COL, D, hours_to_features

    # A single active session and a delayed pulse. Other telemetry is absent.
    s = dict(
        heartbeat=np.ones(24, np.int8),
        session_bin=np.array([3]),
        end_offset=np.array([64]),
        receipt_lag=np.array([1]),
        periodic_lag=np.tile([3500, 1, 1], (24, 1)),
        room=np.full(24, -1),
        door=np.full(24, -1),
        key_ptr=np.array([0, 2]),
        interval_ms=np.array([0, 300]),
        text=np.array([""]),
        deletions=np.array([0]),
        metrics=np.full((1, 8), np.nan),
        walk_bin=np.array([3]),
        charging=np.array([-1]),
        schedule_known=np.array([False]),
        calendar=np.full((1, 3, 2), -1),
    )
    values = {}
    for condition in ("all", "active", "changing"):
        observed, _ = reports.observe(s, "1101", "test", "timely", condition)
        values[condition] = hours_to_features(observed, date(2034, 1, 1))
    assert not values["all"][0, :, D + COL["heartbeat_age"]].any()
    assert values["all"][1, :, D + COL["heartbeat_age"]].all()
    np.testing.assert_array_equal(values["all"], values["active"])
    np.testing.assert_array_equal(values["all"], values["changing"])
