"""Validate the prospective design without fitting on or opening the final year."""

import copy
import json

import pytest

from experiments.anormal_1101 import planning
from experiments.anormal_1101.common import PROTOCOL, digest, read_json, write_json
from experiments.anormal_1101.freeze import check_cells, official_jobs
from experiments.anormal_1101.network import MODES
from experiments.anormal_1101.prepare import features_dir
from experiments.anormal_1101.reproduce import development_jobs, extra_jobs
from experiments.anormal_1101.trial import experiment_folder


@pytest.fixture(scope="module")
def configs():
    return {key: read_json(planning.DIRECTORY / (key + ".json")) for key in planning.NAMES}


def pretend_winners(variant):
    return dict(single="r35", shared="r38", independent=variant, weekday="r24")


def test_eligibility_and_coverage_for_every_possible_proposal(configs):
    original = copy.deepcopy(configs)
    for variant in planning.NAMES:
        choices = pretend_winners(variant)
        plan, additions = planning.construct(configs, choices)
        assert json.loads(json.dumps(plan)) == plan
        assert all(len(plan["eligible"][m]) == 50 for m in MODES)
        assert len(plan["interactions"]) == 56
        assert len(plan["factorials"]) == 14
        assert all(r["name"] == key and key.startswith("a") for key, r in additions.items())
        roster = official_jobs(choices, plan["ablations"])
        assert len([r for r in roster if "primary" in r["groups"]]) == 22
        assert set(additions) == {r["variant"] for r in roster if r["variant"].startswith("a")}
        check_cells(plan, roster)
        primary = development_jobs(plan)
        additional = extra_jobs(plan, choices, primary)
        runs = [job[1:] for job in primary + additional]
        assert len(primary) == 500 and len(runs) == len(set(runs))
        assert all((r["variant"], r["method"], r["seed"]) in runs for r in roster)
        assert all(r["seed"] == 0 for r in roster if r["method"] == "weekday")
    assert original == configs


def test_reference_interactions_hold_non_reference_settings_fixed(configs):
    plan, _ = planning.construct(configs, pretend_winners("r39"))
    for variant, lag in (("r39", 1), ("r40", 5), ("r41", 49)):
        control = copy.deepcopy(configs[variant])
        control["name"] = "r17"
        assert control["windows"].pop("anchor_gap") == lag
        assert control == configs["r17"]
        contrasts = [r for r in plan["interactions"] if r["augmented"] == variant]
        assert {row["control"] for row in contrasts} == set(PROTOCOL["controls"])
        assert len(contrasts) == 3
        assert all(r["base"] == "r17" and r["seeds"] == PROTOCOL["development_seeds"] for r in contrasts)


def test_no_duplicate_fit_for_an_existing_ablation(configs):
    plan, additions = planning.construct(configs, pretend_winners("r17"))
    assert "a10" not in additions
    durations = [record for record in plan["contrasts"] if record["name"] == "with_duration"]
    assert len(durations) == 1
    assert durations[0]["reduced"] == ["independent", "r10"]
    assert durations[0]["seeds"] == PROTOCOL["development_seeds"]


def test_r35_activation_keeps_same_inputs_and_budget_for_controls(configs):
    choices = pretend_winners("r35")
    plan, additions = planning.construct(configs, choices)
    assert len(plan["contrasts"]) == 115
    assert len(official_jobs(choices, plan["ablations"])) == 378
    assert "a08" not in additions
    assert additions["a09"]["arch"]["paired_initial"]
    assert additions["a09"]["windows"] == configs["r35"]["windows"]
    assert additions["a09"]["fit"] == configs["r35"]["fit"]
    assert additions["a10"]["fit"]["shorten_days"] == 0
    assert additions["a10"]["fit"]["soft_f1"] == 0.25
    assert additions["a12"]["arch"]["bridge"] == "fine_first"


def test_file_conflicts_do_not_overwrite_or_partially_install(tmp_path, monkeypatch, configs):
    monkeypatch.setattr(planning, "HERE", tmp_path)
    monkeypatch.setattr(planning, "DIRECTORY", tmp_path / "recipes")
    plan, additions = planning.construct(configs, pretend_winners("r35"))
    collision = planning.DIRECTORY / "a12.json"
    write_json(collision, {"name": "someone_else"})
    with pytest.raises(ValueError, match="Existing design"):
        planning.save_or_compare(plan, additions, write=True)
    assert read_json(collision) == {"name": "someone_else"}
    assert list(planning.DIRECTORY.iterdir()) == [collision]
    assert not (tmp_path / "plan.json").exists()
    monkeypatch.setattr(planning, "DIRECTORY", tmp_path / "other")
    with pytest.raises(FileNotFoundError):
        planning.save_or_compare(plan, additions, write=False)
    planning.save_or_compare(plan, additions, write=True)
    planning.save_or_compare(plan, additions, write=False)
    planning.save_or_compare(plan, additions, write=True)
    assert read_json(tmp_path / "plan.json") == plan


@pytest.mark.parametrize("method,seed,filename", [("weekday", 0, "statistics.npz"), ("shared", 37, "best.pt")])
def test_inventory_checks_weights_config_and_input_identity(tmp_path, method, seed, filename):
    tasks = [(None, "r00", method, seed), (None, "r01", method, seed)]
    assert planning.inventory(tmp_path, tasks) == tasks
    path = experiment_folder(tmp_path, "r00", method, seed)
    source = features_dir(tmp_path) / "manifest.json"
    write_json(source, {"input": 1})
    write_json(path / "settings.json", {"spec": {"data": digest(source)}})
    model = path / filename
    model.write_bytes(b"weights")
    result = dict(variant="r00", method=method, seed=seed, sha256=digest(model))
    write_json(path / "result.json", result)
    assert planning.inventory(tmp_path, tasks) == tasks[1:]
    write_json(path / "result.json", dict(result, variant="r42"))
    with pytest.raises(ValueError, match="identity"):
        planning.inventory(tmp_path, tasks)
    write_json(path / "result.json", result)
    model.write_bytes(b"changed weights")
    with pytest.raises(ValueError, match="weights"):
        planning.inventory(tmp_path, tasks)
    write_json(source, {"input": 2})
    with pytest.raises(ValueError, match="Input version"):
        planning.inventory(tmp_path, tasks)
