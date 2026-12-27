"""Replay must neither select again nor try to invent missing vectors."""

import pytest

from experiments.anormal_1101 import reproduce, sweep
from experiments.anormal_1101.common import VERSION, digest, write_json
from experiments.anormal_1101.network import MODES


def test_balanced_launch_and_exact_registered_followups():
    reproduce.check_protocol()
    plan = dict(
        eligible={m: ["r00", "r01"] for m in MODES},
        expected_winners={m: "r00" for m in MODES},
        ablations={
            "input": [dict(method="single", variant="r01"), dict(method="independent", variant="aX")]
        },
    )
    initial = reproduce.development_jobs(plan)
    later = reproduce.extra_jobs(plan, plan["expected_winners"], initial)
    assert len(initial) == 20 and len(later) == 15
    assert sum(job[2] == "weekday" for job in initial + later) == 2
    assert len({job[1:] for job in initial + later}) == 35
    with pytest.raises(ValueError):
        reproduce.extra_jobs(plan, dict(plan["expected_winners"], shared="r01"), initial)
    plan["eligible"]["single"].pop()
    with pytest.raises(ValueError):
        reproduce.development_jobs(plan)


def test_missing_encoder_fails_before_a_download_and_replay_reuses_cache(tmp_path, monkeypatch):
    calls = []

    def record(*args, **kwargs):
        calls.append(args)

    monkeypatch.setattr(reproduce, "run_step", record)
    with pytest.raises(ValueError):
        reproduce.encode(tmp_path, "prefix", None, 3)
    assert not calls
    for label in ["prefix", "final"]:
        write_json(tmp_path / "vectors" / VERSION / (label + ".json"), {})
    monkeypatch.setattr(reproduce, "check_corpus", record)
    reproduce.prefix(tmp_path, 2, None, replay=True)
    assert [args[1] for args in calls] == ["prefix", "encode", "prepare", "rhythm"]
    reproduce.encode(tmp_path, "final", None, 3)
    assert calls[-1][-1] == "--final"


def test_verify_bundle_before_inference(tmp_path):
    doc = "person/manifest.json"
    data = tmp_path / "person" / "obs.npz"
    data.parent.mkdir()
    data.write_bytes(b"synthetic observation")
    write_json(tmp_path / doc, dict(files={"obs.npz": digest(data)}))
    write_json(tmp_path / "corpus" / VERSION / "prefix.json", {doc: digest(tmp_path / doc)})
    reproduce.check_corpus(tmp_path, "prefix")
    data.write_bytes(b"unexpected")
    with pytest.raises((ValueError, RuntimeError)):
        reproduce.check_corpus(tmp_path, "prefix")


def test_duplicate_or_post_lock_training_is_rejected(tmp_path):
    job = ("r00.json", "r00", "independent", 37)
    with pytest.raises(ValueError):
        sweep.launch_jobs(tmp_path, [job, job], 2)
    write_json(tmp_path / "selection.json", {})
    with pytest.raises(ValueError):
        sweep.launch_jobs(tmp_path, [job], 2)
    assert not (tmp_path / "attempts").exists()
