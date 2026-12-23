"""Synthetic regression tests. No participant data or model downloads."""
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from research.data import BASE, F, dt
from research.discovery_config import CALENDAR, ROLLING, WINDOW_VERSIONS, checkpoint_window_mode
from research.discovery_data import DiscoveryTimeline, answer_history
from research.discovery_learning import examples_for, validation_windows
from research.discovery_model import continuity_starts
from research.train import batch


def key(t, n=1, delay=timedelta()):
    return dict(kind="session", id=t.isoformat(), participant="fixture", at=t.isoformat(),
                payload=dict(started_at=t.isoformat(), ended_at=t.isoformat(),
                             received_at=(t+delay).isoformat(),
                             events=[dict(type="key", time=t.isoformat()) for _ in range(n)]))


def timeline(rows, mode=ROLLING):
    return DiscoveryTimeline(rows, answer_history(rows), window_mode=mode)


def count(sample):
    return np.expm1(sample[..., BASE.index("key_count")])


@pytest.mark.parametrize("before", [
    "2026-01-18T15:58:37+09:00",    # arbitrary minute/second, not a rounded wall-clock hour
    "2026-01-20T00:58:37+09:00",    # 01:00 is not bedtime
    "2026-01-18T23:58:37+09:00",    # Sunday -> Monday (both day + week boundaries)
])
def test_overlapping_bins_move_by_one_step(before):
    at = dt(before)
    rows = [key(at - timedelta(minutes=21)), key(at-timedelta(minutes=61), 2)]
    tl = timeline(rows)
    a, b = (tl.sample(t) for t in (at, at+timedelta(minutes=5)))
    assert a["x"].shape == b["x"].shape == (1, 24, 12, F)
    np.testing.assert_array_equal(a["x"].reshape(288,F)[1:], b["x"].reshape(288,F)[:-1])
    assert count(a["x"][0,-1]).sum() == pytest.approx(1)
    assert count(b["x"][0,-1]).sum() == pytest.approx(1)
    assert count(b["x"]).sum() == pytest.approx(3)
    assert a["history"].shape == b["history"].shape == (27, F)
    # Before the first known event there is no keyboard coverage; absent != measured zero.
    assert not b["x"][0,0,:,len(BASE)+BASE.index("key_count")].any()
    assert b["activity"] == -1
    packed = batch([a,b], "cpu",torch.zeros(F),torch.ones(F))
    _, meso_start = continuity_starts(packed)
    assert (meso_start[:,-1] <= 22).all()  # no fresh reset through these last two units


def test_half_open_horizons_and_late_or_future_data():
    at = dt("2026-02-02T00:02:17+09:00")
    day = timedelta(days=1)
    sec = timedelta(seconds=1)
    rows = [key(at-28*day, 7), key(at-28*day+sec, 1),
            key(at-day, 2), key(at-day+sec, 3), key(at, 4),
            key(at-sec, 5, delay=2*sec), key(at+sec, 6)]
    tl = timeline(rows)
    a = tl.sample(at)
    assert count(a["history"])[0] == pytest.approx(1)  # open start at 28d
    assert count(a["history"])[-1] == pytest.approx(2)  # no overlap with the latest day
    assert count(a["x"])[0,0,0] == pytest.approx(3)
    assert count(a["x"])[0,-1,-1] == pytest.approx(4)
    assert count(tl.sample(at+sec)["x"])[0,-1,-1] == pytest.approx(15)


def test_missing_hour_resets_continuity_but_is_not_a_sleep_label():
    at = dt("2026-01-19T01:04:00+09:00")
    sample = timeline([key(at-timedelta(hours=2))]).sample(at)
    packed = batch([sample], "cpu",torch.zeros(F),torch.ones(F))
    micro, meso = continuity_starts(packed)
    assert micro[0,0,-1].item() == 12 and meso[0,0].item() == 24
    assert sample["activity"] == -1


def test_validation_compares_each_checkpoint_on_its_original_windows():
    start = dt("2026-01-05T09:55:00+09:00")
    rows = [key(start+timedelta(days=d,hours=h)) for d in range(6) for h in range(3)]
    _, examples, _ = examples_for(rows, start+timedelta(days=7))
    va = [e for e in examples if e["split"] == "validation"]
    old = list(validation_windows(va, CALENDAR))
    assert va and [e["at"] for e in va] == [e["at"] for e in old]
    for rolling, fixed in zip(va, old):
        assert rolling["target"] is fixed["target"] and rolling["mask"] is fixed["mask"]
        assert rolling["sample"]["days"] == 1
        assert fixed["sample"]["days"] == rolling["at"].weekday()+1
        assert fixed["sample"]["history"].shape == (28, F)
        np.testing.assert_array_equal(fixed["sample"]["x"],
                                      timeline(rows,CALENDAR).sample(fixed["at"])["x"])


def test_frozen_runtime_dispatches_saved_mode_and_rejects_unknown(tmp_path):
    from research.discovery_service import DiscoveryRuntime
    from research.discovery_model import DiscoveryModel
    from research.discovery_map import DiscoveryMap
    from research.data import FEATURES, SCALES
    at = dt("2026-01-19T00:02:00+09:00")
    rows = [key(at - timedelta(minutes=7)), key(at)]
    directory = tmp_path/"discovery"
    directory.mkdir()
    torch.manual_seed(11)
    model = DiscoveryModel(hidden=4)
    maps = {a: DiscoveryMap(a).to_dict() for a in ("place","behavior")}
    report = dict(experiment_id="example", trained_through=(at-timedelta(days=1)).isoformat(),
                  text_identity="character-ngram-v1", annotation_digest="",
                  support={s:[20]*5 for s in ("current","daily")},
                  validation={s:{k:{"n":4} for k in SCALES} for s in ("current","daily")},
                  validation_axes={a:dict(n=0, accuracy=None) for a in maps})
    state = dict(version=WINDOW_VERSIONS[CALENDAR],features=FEATURES, settings=model.settings,weights=model.state_dict(),
                 maps=maps,report=report,mean=[0.]*F,std=[1.]*F)
    engine = SimpleNamespace(config={"discovery_window_mode":ROLLING}, store=None,
                             sample_participant="sample", directory=lambda *a:tmp_path,
                             rows=lambda *a:rows)
    predictions = []
    for mode in (CALENDAR, ROLLING):
        if mode == ROLLING:
            state.update(version=WINDOW_VERSIONS[ROLLING],window_mode=ROLLING)
            state["report"]["window_mode"] = ROLLING
        torch.save(state,directory/"active.pt")
        runtime = DiscoveryRuntime(engine)
        actual = runtime.infer("example", at, include_comparisons=False)
        assert actual["status"] == "ready" and actual["window_mode"] == mode
        with torch.no_grad():
            expected = model(batch([timeline(rows,mode).sample(at)], "cpu",torch.zeros(F),torch.ones(F)))
        assert actual["current"]["mood"]["value"] == pytest.approx(expected["current"][0,0].item())
        assert runtime.infer("example", at, rows=[],include_comparisons=False)["status"] == "observation_unknown"
        predictions.append(actual["current"]["mood"]["value"])
    assert predictions[0] != predictions[1]
    state["window_mode"] = "unknown"
    torch.save(state,directory/"active.pt")
    assert DiscoveryRuntime(engine).infer("example",at,include_comparisons=False)["status"] == "incompatible_checkpoint"
    with pytest.raises(ValueError):
        checkpoint_window_mode(dict(version=WINDOW_VERSIONS[ROLLING],window_mode=ROLLING, report=dict(window_mode=CALENDAR)))


def test_cli_migrates_only_after_comparison(tmp_path, capsys):
    import json
    from research.discovery_cli import main
    start = dt("2026-01-05T09:55:00+09:00")
    rows = [key(start+timedelta(days=d,hours=h)) for d in range(8) for h in range(4)]
    export = tmp_path/"fixture.json"
    export.write_text(json.dumps(dict(format="lifelog-all-v1", participant="fixture", records=rows)))
    out = tmp_path/"models"
    args = ["--export",str(export),"--output",str(out),"--at",(start+timedelta(days=8)).isoformat(),
            "--device","cpu","--epochs","1","--hidden","4","--data-mode","sample"]
    main([*args,"--window-mode",CALENDAR])
    old_report = json.loads(capsys.readouterr().out)
    assert old_report["status"] == "trained" and old_report["promoted"]
    original = (out/"active.pt").read_bytes()
    main(args)
    report = json.loads(capsys.readouterr().out)
    assert report["window_mode"] == ROLLING and report["compared_window_mode"] == CALENDAR
    assert report["experiment_id"] != old_report["experiment_id"]
    assert report["example_times"] == old_report["example_times"]
    candidate = torch.load(out/"candidate.pt",weights_only=True)
    assert checkpoint_window_mode(candidate) == ROLLING
    assert candidate["version"] != WINDOW_VERSIONS[CALENDAR]  # pre-PR servers must fail closed
    if report["promoted"]:
        assert (out/"previous.pt").read_bytes() == original
    else:
        assert (out/"active.pt").read_bytes() == original
