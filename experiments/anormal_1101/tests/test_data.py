"""No external service, pretrained weights, DB, production config or final observations."""

from datetime import datetime, timedelta

import numpy as np
import pytest

from experiments.anormal_1101.aggregate import reduce_observations, year_phase
from experiments.anormal_1101.answers import causal_histories
from experiments.anormal_1101.common import corpus
from experiments.anormal_1101.events import expand
from experiments.anormal_1101.features import COL, D, hours_to_features
from experiments.anormal_1101.generate import build, simulate_shard
from experiments.anormal_1101.prepare import apply_stress
from experiments.anormal_1101.scenario import FAMILIES, SLEEP
from research.context_data import annotations
from research.data import BASE, FEATURES, JST
from research.discovery_data import DiscoveryTimeline, answer_history

ZERO = datetime(2031, 1, 1, tzinfo=JST)


@pytest.fixture(scope="module")
def shard():
    return simulate_shard("1104", "2031")


@pytest.fixture(scope="module")
def bins(shard):
    return hours_to_features(shard[0], ZERO.date())


def test_protected_ids_and_lock(tmp_path):
    for name in ("001", "p001", "1002", "../1101", "1101/file"):
        with pytest.raises(ValueError):
            corpus(tmp_path, name, "2031")
    with pytest.raises(FileNotFoundError):
        build(tmp_path, finals=True)
    assert not list(tmp_path.iterdir())


def test_separation_and_ground_truth(shard):
    stream, answers, truth, episodes = shard
    assert {"y", "family", "place", "task", "usual", "factors"}.isdisjoint(stream.keys() | answers.keys())
    labels = np.zeros_like(truth["y"])
    for rec in episodes:
        labels[rec["start"] : rec["stop"], rec["scale"]] = True
    np.testing.assert_array_equal(labels, truth["y"])
    assert not np.any((truth["task"] == SLEEP) & labels[:, 0])
    assert not np.any(truth["uncarried"][stream["session_bin"] // 12])
    assert np.any(truth["uncarried"] & (truth["actual_steps"] > 0) & ~labels.any(1))
    assert np.any(truth["planned"] & ~labels.reshape(-1, 24, 3).any((1, 2)))
    names = [{case[0] for scope in family for case in scope} for family in FAMILIES.values()]
    assert len(set.union(*names)) == sum(map(len, names))


def test_current_feature_contract_and_calendar(shard, bins):
    stream, answers, _, _ = shard
    assert bins.shape == (8760, 12, len(FEATURES)) and len(BASE) == 33
    # Catch int8 overflow for afternoon calendar windows.
    busy = np.flatnonzero(bins[:, :, COL["calendar_busy"]].any(1) & (np.arange(len(bins)) % 24 >= 13))
    assert len(busy)
    lag = np.flatnonzero(stream["receipt_lag"] > stream["end_offset"] + 1200)[0]
    for h in (0, 12, 23, 24, 47, int(busy[0]), int(stream["session_bin"][lag] // 12), 8759):
        rows = expand("1104", "2031", stream, answers, first_hour=max(0, h - 24), hours=25)
        ref = DiscoveryTimeline(rows, answer_history(rows))
        end = ZERO + timedelta(hours=h + 1)
        expected = np.stack(
            [
                ref.features(end - timedelta(minutes=5 * j), end - timedelta(minutes=5 * j - 5), end)
                for j in range(12, 0, -1)
            ]
        )
        np.testing.assert_allclose(bins[h], expected, atol=2e-5, rtol=1e-6)


def test_history_matches_past_received_only(shard):
    stream, q, truth, _ = shard
    hist = causal_histories(q, len(truth["y"]))
    rows = expand("1104", "2031", stream, q, first_hour=0, hours=24 * 29)
    subset = [r for r in rows if r["kind"] in ("narrative", "research_event")]
    answers = answer_history(subset)
    assert {a["axis"] for a in annotations(subset, ZERO + timedelta(days=30))} == {"place", "task"}
    for h in [0, 10, 100, *range(9 * 24, 29 * 24, 11)]:
        end = ZERO + timedelta(hours=h + 1)
        expected = np.stack(
            [answers.baseline(end, scope, answers.activity_at(end)) for scope in ("current", "daily")]
        )
        np.testing.assert_allclose(hist[h], expected, atol=1e-6)


def test_equal_edge_response_is_not_available():
    q = dict(
        kind=np.zeros(4, int),
        shift=np.zeros(4, int),
        hour=np.arange(4),
        received_s=np.array([2, 2, 3600, 0]),
        scores=np.full((4, 5), 4),
        choice=np.full(4, ""),
    )
    h = causal_histories(q, 6)
    assert h[3, 0, 5] == 0
    assert h[3, 0, 0] == 3 and h[4, 0, 0] == 4
    assert not h[:, 1, 5:10].any()


def test_late_session_and_future_mutation(shard, bins):
    stream, _, _, _ = shard
    b = stream["session_bin"]
    receipt = (b + 1) * 300 - stream["end_offset"] + stream["receipt_lag"]
    visible = receipt <= (b // 12 + 1) * 3600
    k = np.flatnonzero((~visible) & (stream["text"] != ""))[0]
    hour, tick = divmod(b[k], 12)
    assert bins[hour, tick, COL["text_chars"] + D] == 0
    changed = dict(stream, metrics=stream["metrics"].copy(), text=stream["text"].copy())
    changed["metrics"][k:] = np.nan
    changed["text"][k:] = "未来の文字列"
    actual = hours_to_features(changed, ZERO.date())
    # The late event may be followed by a visible one in the same hour, so check
    # earlier hours and the bins through the late event itself.
    np.testing.assert_array_equal(actual.reshape(-1, 98)[: b[k] + 1], bins.reshape(-1, 98)[: b[k] + 1])


def test_masked_reductions_and_unchanged_prefix(bins):
    hourly = reduce_observations(bins[:240])
    daily = reduce_observations(hourly, 24)
    mutated = hourly.copy()
    mutated[168:] *= 0.1
    revised = reduce_observations(mutated, 24)
    np.testing.assert_array_equal(daily[:168], revised[:168])
    assert np.all((daily[:, D : 2 * D] >= 0) & (daily[:, D : 2 * D] <= 1))
    assert daily[24, COL["elapsed"]] == 288
    cycle = year_phase(ZERO.date(), 366 * 24)
    np.testing.assert_allclose(cycle[0], cycle[365 * 24 - 1], atol=1e-6)


def test_block_is_applied_before_features(shard):
    original = shard[0]
    copy = {k: v.copy() for k, v in original.items()}
    censored, missing = apply_stress(copy, "1104", "2031", "block")
    assert missing.sum() == 53 * 6
    assert (censored["heartbeat"][missing.repeat(12)] == -1).all()
    assert not missing[censored["session_bin"] // 12].any()
    assert censored["key_ptr"][-1] == len(censored["interval_ms"])
    assert np.any(original["heartbeat"][missing.repeat(12)] == 1)


def test_complete_audit_on_one_prefix_fixture(tmp_path, shard):
    from experiments.anormal_1101.common import digest, source_digest, write_json
    from experiments.anormal_1101.generate import GENERATOR
    from experiments.anormal_1101.quality import inspect_shard

    dest = corpus(tmp_path, "1104", "2031")
    dest.mkdir(parents=True)
    for group, name in zip(shard[:3], ["stream", "answers", "truth"]):
        np.savez_compressed(dest / (name + ".npz"), **group)
    write_json(dest / "episodes.json", shard[3])
    files = {f.name: digest(f) for f in dest.iterdir()}
    write_json(dest / "manifest.json", dict(files=files, source=source_digest(GENERATOR)))
    record, months, preview, _ = inspect_shard(tmp_path, "1104", "2031", np.random.default_rng(124))
    assert len(months) == 12 and len(preview) >= 24
    assert record["reply_pairs"] > 10
    assert record["planned_days"] > 0 and record["events"] > 100
    assert 0 < record["door_missing"] < 0.2


def test_threads_and_wording_are_independent_of_target():
    from experiments.anormal_1101.common import PROFILES
    from experiments.anormal_1101.messages import Messages, read_threads
    from experiments.anormal_1101.scenario import HOME, WALK, WORK

    for person in PROFILES.values():
        assert "work." + person.work in read_threads()
    a = Messages(PROFILES["1103"], "2032")
    b = Messages(PROFILES["1103"], "2032")
    for i in range(20 * 24):
        hour, day = i % 24, i // 24
        assert a(WORK, HOME, hour, 4, day) == b(WORK, HOME, hour, 4, day)
    assert a.pairs == b.pairs and a.pairs
    for hour in (19, 20, 21, 22, 23):
        assert a.topic(WALK, HOME, hour, 8, 25) in ("walk.afterdark", "month.8")

def test_daybook_checks_observation_files_without_opening_truth(shard, tmp_path):
    import json

    from experiments.anormal_1101.common import VERSION, digest, write_json
    from experiments.anormal_1101.daybook import KINDS, SCALES, read_day
    from experiments.anormal_1101.answers import KINDS as original
    from research.data import SCALES as training

    assert tuple(training) == SCALES and original == KINDS
    folder = corpus(tmp_path, "1104", "2031")
    folder.mkdir(parents=True)
    stream, answers, truth, _ = shard
    files = {}
    for key, values in (("stream.npz", stream), ("answers.npz", answers), ("truth.npz", truth)):
        np.savez(folder / key, **values)
        files[key] = digest(folder / key)
    manifest = folder / "manifest.json"
    write_json(manifest, dict(version=VERSION, branch="2031", participant="1104", files=files))
    write_json(folder.parent.parent / "prefix.json", {str(manifest.relative_to(tmp_path)): digest(manifest)})
    day = ZERO.date()
    records = read_day(tmp_path, "1104", day, include_truth=True)
    json.dumps(records, allow_nan=False)
    latent = records["truth.json"]["hours"]
    assert len(latent) == 24 and latent[-1]["end"] == (ZERO + timedelta(days=1)).isoformat()
    assert latent[0]["task_id"] != latent[0]["place_id"]
    obs = records["observations.json"]
    assert len(obs["sensors"]) == 288
    assert len(obs["keyboard"]) == (stream["session_bin"] < 288).sum()
    for i, row in enumerate(obs["keyboard"]):
        start, stop = stream["key_ptr"][i : i + 2]
        assert row["interval_ms"] == stream["interval_ms"][start:stop].tolist()
        assert row["text"] == stream["text"][i]
        assert (row["calendar_hours"] is not None) == stream["schedule_known"][i]
    (folder / "truth.npz").write_bytes(b"not a valid npz")
    assert read_day(tmp_path, "1104", day) == {"observations.json": obs}
    with pytest.raises(ValueError, match="checksum"):
        read_day(tmp_path, "1104", day, include_truth=True)
    (folder / "stream.npz").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum"):
        read_day(tmp_path, "1104", day)
    with pytest.raises(ValueError):
        read_day(tmp_path, "001", day)


def test_daybook_late_receipt_and_null_are_distinct(shard):
    from experiments.anormal_1101.daybook import observations

    stream, answers, _, _ = shard
    s = dict(stream, heartbeat=stream["heartbeat"].copy(), periodic_lag=stream["periodic_lag"].copy())
    s["heartbeat"][286:288] = [-1, 0]
    s["periodic_lag"][287, 0] = 49
    a = dict(answers, received_s=answers["received_s"].copy())
    a["received_s"][0] = 86400
    book = observations(s, a, ZERO.date())
    absent, disabled = book["sensors"][-2:]
    assert absent["heartbeat"] is None and absent["heartbeat_received"] is None
    assert disabled["heartbeat"] == 0
    assert disabled["heartbeat_received"] == "2031-01-02T00:00:13+09:00"
    assert book["answers"][0]["received"].startswith("2031-01-02")


def test_daybook_requires_choice_of_final_scenario():
    from datetime import date

    from experiments.anormal_1101.daybook import branch_for

    assert branch_for(date(2032, 2, 29), None) == "2032"
    for name in ("test", "replication"):
        assert branch_for(date(2034, 1, 1), name) == name
        with pytest.raises(ValueError):
            branch_for(date(2033, 1, 1), name)
    with pytest.raises(ValueError):
        branch_for(date(2034, 1, 1), None)
    with pytest.raises(ValueError):
        branch_for(date(2029, 1, 1), None)
