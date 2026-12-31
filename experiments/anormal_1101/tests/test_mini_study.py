"""Exercise trial I/O, checkpoint recovery and the readout on toy noise only."""

from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.anormal_1101 import runtime, trial, windows
from experiments.anormal_1101.common import PEOPLE, corpus, read_json, write_json
from experiments.anormal_1101.network import MODES
from experiments.anormal_1101.prepare import features_dir
from experiments.anormal_1101.runtime import Engine
from experiments.anormal_1101.sweep import collect, grid
from experiments.anormal_1101.windows import WindowBank

FIT, CAL, DEV = 112, 160, 208


@pytest.fixture
def toy(tmp_path, monkeypatch):
    """The only registered inputs are the fake arrays below, never an actual final year."""
    rng = np.random.default_rng(139)
    for module in (runtime, windows):
        for name, n in [("FIT_END", FIT), ("WARMUP", 8), ("CAL_END", CAL)]:
            monkeypatch.setattr(module, name, n)
    monkeypatch.setattr(windows, "RANGES", dict(train=(8, FIT), cal=(FIT, CAL), dev=(CAL, DEV)))
    monkeypatch.setattr(windows, "PREFIX", ("2031", "2032", "2033"))
    for k in ["2031", "2032"]:
        monkeypatch.setitem(windows.HOURS, k, FIT // 2)
    path = features_dir(tmp_path)
    catalog = {
        pid: {axis: {axis + "_a": 5, axis + "_b": 3} for axis in ["place", "task"]} for pid in PEOPLE
    }
    write_json(path / "catalog.json", catalog)
    write_json(path / "manifest.json", dict(source="toy"))
    for key, shape in [
        ("micro", (12, 98)),
        ("hour", (98,)),
        ("day", (98,)),
        ("history", (2, 40)),
        ("visibility", (6,)),
    ]:
        z = rng.normal(size=(len(PEOPLE), DEV, *shape)).astype(np.float32)
        if key == "history":
            z.reshape(-1, 10)[:, :5] = 3
            z.reshape(-1, 10)[:, 5:] = 0
        else:
            z[..., 33:66] = 1
        np.save(path / (key + ".npy"), z)
    np.save(path / "stress.npy", np.zeros((len(PEOPLE), DEV), bool))
    fresh = np.ones((len(PEOPLE), DEV), bool)
    fresh[:, CAL] = False
    np.save(path / "fresh.npy", fresh)
    np.save(path / "phase.npy", rng.random((DEV, 6)).astype(np.float32))
    for pid in PEOPLE:
        for split, n in [("2031", FIT // 2), ("2032", FIT // 2), ("2033", DEV - FIT)]:
            folder = corpus(tmp_path, pid, split)
            folder.mkdir(parents=True)
            np.savez(folder / "truth.npz", y=rng.random((n, 3)) < [0.2, 0.3, 0.4])
            k = np.arange(n) % 6
            choices = np.where(
                k == 2,
                rng.choice(["place_a", "place_b"], n),
                np.where(
                    k == 3,
                    rng.choice(["task_a", "task_b"], n),
                    rng.choice(["happy", "normal", "sad", "angry"], n),
                ),
            )
            np.savez(
                folder / "answers.npz",
                hour=np.arange(n),
                kind=k,
                shift=np.zeros(n, int),
                received_s=np.full(n, 4),
                choice=choices,
                scores=rng.integers(1, 6, (n, 5)),
            )
    return tmp_path


@pytest.mark.parametrize("method", MODES)
def test_fit_and_read_back(toy, method):
    config = {
        "name": "smoke",
        "fit": {"epochs": 1, "batch": 128},
        "windows": {"hours": 8, "days": 3},
        "weekday": {"alpha": 0.1},
    }
    seed = 0 if method == "weekday" else 37
    summary = trial.run(toy, config, method, seed)
    assert 0 <= summary["dev"]["macro"] <= 1
    assert trial.run(toy, config, method, seed)["dev"] == summary["dev"]
    assert collect(toy)[0]["sha256"] == summary["sha256"]
    folder = trial.experiment_folder(toy, config["name"], method, seed)
    engine = Engine(folder)
    bank = WindowBank(toy, engine.windows)
    profile = engine.fit_support(toy, bank)
    assert set(profile) == set(PEOPLE)
    for key in ("place", "behavior"):
        assert profile[PEOPLE[0]]["maps"][key]["axis"] == key
    point, _ = engine.point(bank, PEOPLE[0], CAL)
    assert point["status"] == "observation_unknown"
    point, _ = engine.point(bank, PEOPLE[0], CAL + 1)
    assert point["status"] == "ready" and point["task"] == point["behavior"]
    assert point["weather_mood"]["label"] in ("happy", "normal", "sad", "angry")
    scored, _ = engine.predict(bank, "dev")
    assert np.array_equal(scored["prob"], np.load(folder / "dev.npz")["prob"])
    with pytest.raises((RuntimeError, ValueError)):
        trial.run(toy, dict(config, windows={"hours": 11}), method, seed)


@pytest.mark.parametrize("extra", [{}, {"edge_strength": 2.5, "shorten_days": 0.7}, {"average_from": 1}])
def test_recovery_has_identical_choices_after_interruption(toy, monkeypatch, extra):
    config = {
        "name": "interrupted",
        "fit": {"epochs": 2, "batch": 256, **extra},
        "windows": {"hours": 7, "days": 7},
    }
    base = trial.train_epoch

    def stop(*args):
        if args[-1] == 2:
            raise InterruptedError
        return base(*args)

    with monkeypatch.context() as context:
        context.setattr(trial, "train_epoch", stop)
        with pytest.raises(InterruptedError):
            trial.run(toy, config, "independent", 37)
    assert collect(toy)[0]["status"] == "incomplete"
    a = trial.run(toy, config, "independent", 37)
    b = trial.run(toy, dict(config, name="control"), "independent", 37)
    assert a["epoch"] == b["epoch"] and a["dev"] == b["dev"]
    folder = toy / "runs"
    for name in ["interrupted", "control"]:
        data = torch.load(
            folder / name / "independent/s37/resume.pt", map_location="cpu", weights_only=True
        )
        assert len(data["logs"]) == 2
        if name == "interrupted":
            first = data["weights"]
            averaged = data["averaged"]
        else:
            assert all(torch.equal(first[k], v) for k, v in data["weights"].items())
            if extra.get("average_from"):
                assert data["averaged"]["n_averaged"].item() == 2
                assert all(torch.equal(averaged[k], v) for k, v in data["averaged"].items())
                assert any(not torch.equal(first[k], averaged["module." + k]) for k in first)
                if a["epoch"] == 2:
                    params = Engine(folder / name / "independent/s37").state.state_dict()
                    assert all(torch.equal(v, averaged["module." + k]) for k, v in params.items())


def test_balanced_sweep_uses_statistic_once(tmp_path):
    config = Path(tmp_path) / "job.json"
    write_json(config, dict(name="a"))
    assert read_json(config)["name"] == "a"
    cells = list(grid([config], MODES, [37, 73, 127]))
    assert len(cells) == 10
    assert [v[-1] for v in cells if v[-2] == "weekday"] == [0]


def mock_rhythm(toy, monkeypatch):
    from experiments.anormal_1101 import rhythm
    from experiments.anormal_1101.features import D

    monkeypatch.setattr(rhythm, "FIT_END", FIT)
    monkeypatch.setattr(rhythm, "DEV_END", DEV)
    normalizer = np.zeros((len(PEOPLE), 3, 2, D), np.float32)
    normalizer[:, :, 1] = 1
    np.save(features_dir(toy) / "stats.npy", normalizer)


@pytest.mark.parametrize("method", MODES)
def test_new_derived_signals_train_on_only_the_same_input(toy, monkeypatch, method):
    from experiments.anormal_1101 import rhythm
    from experiments.anormal_1101.features import COL, D

    mock_rhythm(toy, monkeypatch)
    config = {
        "name": "signals",
        "fit": {"epochs": 1, "batch": 128},
        "arch": {"fusion": "gated"},
        "windows": {
            "hours": 7,
            "days": 4,
            "rhythm": True,
            "pooled": True,
            "text": False,
            "history": False,
        },
        "weekday": {"alpha": 0.2},
    }
    seed = 0 if method == "weekday" else 37
    summary = trial.run(toy, config, method, seed)
    assert trial.run(toy, config, method, seed)["sha256"] == summary["sha256"]
    folder = trial.experiment_folder(toy, config["name"], method, seed)
    engine = Engine(folder)
    bank = WindowBank(toy, engine.windows)
    codes = bank.positions("train")[0, :9]
    batch = bank.input(codes)
    assert [v.shape for v in batch["signals"]] == [(9, k, rhythm.DIM) for k in (12, 7, 4)]
    assert not batch["signals"][2][0, 0].any()
    assert all(np.isfinite(x).all() for x in batch["signals"])
    assert all(not x[:, :, 2 * D :].any() for x in batch["x"])
    assert not bank.supervise(codes)[1][:, [COL["commit_chars"], COL["text_chars"]]].any()
    assert not batch["history"].reshape(-1, 10)[:, 5:].any()
    scored, _ = engine.predict(bank, "dev")
    np.testing.assert_array_equal(scored["prob"], np.load(folder / "dev.npz")["prob"])
    rhythm.verify(toy)
    # Changing the normalizer cache after fitting must fail before adjudication.
    with (rhythm.directory(toy) / "micro_stats.npy").open("ab") as f:
        f.write(b"error")
    with pytest.raises(ValueError, match="Corrupt"):
        rhythm.verify(toy)


@pytest.mark.parametrize("method", MODES)
def test_change_weight_is_training_only_and_part_of_identity(toy, method):
    from experiments.anormal_1101.freeze import check_recipe

    config = {
        "name": "edge",
        "fit": {"epochs": 1, "batch": 128, "edge_strength": 2.5},
        "windows": {"hours": 7, "days": 7},
        "weekday": {"alpha": 0.1},
    }
    seed = 0 if method == "weekday" else 73
    trial.run(toy, config, method, seed)
    engine = Engine(trial.experiment_folder(toy, config["name"], method, seed))
    check_recipe(engine, config, method)
    bad = dict(config, fit=dict(config["fit"], edge_strength=0.0))
    with pytest.raises(ValueError):
        check_recipe(engine, bad, method)
    with pytest.raises((RuntimeError, ValueError)):
        trial.run(toy, bad, method, seed)
    bank = WindowBank(toy, engine.windows)
    assert not {"edge", "y"} & bank.input(bank.positions("dev").ravel()[:8]).keys()
    scored, _ = engine.predict(bank, "dev")
    assert np.array_equal(
        scored["prob"],
        np.load(trial.experiment_folder(toy, config["name"], method, seed) / "dev.npz")["prob"],
    )


@pytest.mark.parametrize("method", MODES)
def test_f1_penalty_is_reproducible_including_statistic(toy, method):
    from experiments.anormal_1101.freeze import check_recipe

    cfg = dict(
        name="personal",
        fit=dict(epochs=1, batch=50, person_batches=True, soft_f1=0.4),
        windows=dict(hours=8, days=3),
        weekday=dict(alpha=0.1),
    )
    seed = 0 if method == "weekday" else 37
    result = trial.run(toy, cfg, method, seed)
    assert 0 <= result["dev"]["macro"] <= 1
    engine = Engine(trial.experiment_folder(toy, "personal", method, seed))
    check_recipe(engine, cfg, method)
    with pytest.raises(ValueError):
        check_recipe(engine, dict(cfg, fit=dict(cfg["fit"], soft_f1=0)), method)


def test_auxiliary_day_targets_and_random_truncation(toy):
    config = dict(
        name="path",
        arch=dict(path_loss=0.15, tapered=True),
        fit=dict(epochs=1, batch=128, shorten_days=0.7),
        windows=dict(hours=8, days=7),
    )
    summary = trial.run(toy, config, "independent", 37)
    assert 0 <= summary["dev"]["macro"] <= 1
    folder = trial.experiment_folder(toy, "path", "independent", 37)
    engine = Engine(folder)
    assert engine.state.cfg.path_loss == 0.15
    assert np.isfinite(engine.predict(WindowBank(toy, engine.windows), "dev")[0]["prob"]).all()


def test_temporal_readout_with_auxiliary_and_group_mask(toy, monkeypatch):
    config = dict(
        name="temporal",
        arch=dict(tapered=True, trajectory="context", group_dropout=0.2, path_loss=0.2),
        fit=dict(epochs=1, batch=128),
        windows=dict(hours=8, days=8, rhythm=True, pooled=True, anchor_gap=5),
    )
    mock_rhythm(toy, monkeypatch)
    summary = trial.run(toy, config, "independent", 37)
    assert 0 <= summary["dev"]["macro"] <= 1
    engine = Engine(trial.experiment_folder(toy, "temporal", "independent", 37))
    assert engine.state.cfg.trajectory == "context"
