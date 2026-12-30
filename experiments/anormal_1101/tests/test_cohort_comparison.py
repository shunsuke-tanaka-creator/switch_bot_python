"""Test N1 evaluation on hand-constructed outcomes. Never instantiate the study years."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytest

from experiments.anormal_1101 import outcomes
from experiments.anormal_1101.cadence import contrasts as units
from experiments.anormal_1101.cohort import (
    PLAN,
    aggregate,
    contrasts,
    development,
    forecast,
    results,
    selection,
)
from experiments.anormal_1101.cohort import training as tr
from experiments.anormal_1101.common import CLOCK, HOURS, PEOPLE, VERSION
from experiments.anormal_1101.metrics import confusions
from experiments.anormal_1101.network import MODES

WINNERS = {
    "single": ["pooled", "original"],
    "shared": ["clock", "local"],
    "independent": ["clock", "change"],
    "weekday": ["pooled", "strong"],
}


def test_locked_forecast_coverage_and_distinction_from_fixed_arms():
    rosters = [
        forecast.cases({"winners": WINNERS}, *case) for case in forecast.branches()
    ]
    assert [len(r) for r in rosters] == [132, 22, 22, 132]
    assert all(sum(selected for _, selected in r) == 22 for r in rosters)
    expected = development.finalists(WINNERS)
    for r in rosters:
        assert tuple(k for k, yes in r if yes) == expected
    schemes = dict(contrasts.schemes(WINNERS, "observed"))
    assert len(schemes) == 7
    assert schemes["chosen"]["weekday"][-1] == "strong"
    assert schemes["clock-change"]["weekday"][-1] == "default"
    assert list(dict(contrasts.schemes(WINNERS, "drop_context"))) == ["chosen"]
    with pytest.raises(ValueError):
        forecast.cases({"winners": WINNERS}, "replication", "drop_context")


def test_previous_final_files_block_selection_and_unsealed_runs_block_scores(tmp_path):
    (tmp_path / "corpus" / VERSION / "test").mkdir(parents=True)
    with pytest.raises(ValueError, match="before selection"):
        selection.close(tmp_path)
    with pytest.raises(FileNotFoundError):
        results.score(tmp_path)
    assert not (tmp_path / "evaluation").exists()


def test_chosen_configuration_verified_against_every_saved_seed(tmp_path):
    scores = {
        key: (0.72 if list(key[1:3]) == WINNERS[key[0]] else 0.6) for key in tr.roster()
    }
    selected, rows = development.choose(scores)
    assert selected == WINNERS
    items = [
        {
            "method": k[0],
            "view": k[1],
            "objective": k[2],
            "seed": k[3],
            "hours": 52992,
            "macro": value,
        }
        for k, value in scores.items()
    ]
    development.csv_once(tmp_path, "seeds.csv", items)
    development.csv_once(tmp_path, "scores.csv", rows)
    selection.check_choices(tmp_path, WINNERS)
    with pytest.raises(ValueError, match="selection"):
        selection.check_choices(tmp_path, {**WINNERS, "single": ["clock", "local"]})
    with pytest.raises(ValueError, match="deterministic"):
        development.csv_once(tmp_path, "scores.csv", rows[::-1])


def test_complete_hour_graph_keeps_only_observations(tmp_path):
    for area in ("features", "rhythm", "corpus"):
        (tmp_path / area).mkdir()
    (tmp_path / "corpus" / "truth.npz").write_bytes(b"not exposed to bank")
    with forecast.only_inputs(tmp_path, tmp_path) as view:
        assert {x.name for x in view.iterdir()} == {"features", "rhythm"}
        assert not (view / "corpus").exists()
        assert (view / "rhythm").samefile(tmp_path / "rhythm")
    assert not view.exists()
    assert (tmp_path / "corpus" / "truth.npz").is_file()


def hand_data():
    y = np.zeros((len(PEOPLE), HOURS["test"], 3), bool)
    entries = []
    for scale, starts, length in [
        (0, [72, 96], 1),
        (1, [130], 6),
        (2, [1420, 3200, 3900, 5200], 120),
    ]:
        for kind, t in enumerate(starts):
            entries.append(
                {
                    "scale": scale,
                    "kind": kind,
                    "start": t,
                    "stop": t + length,
                    "name": CLOCK[scale],
                }
            )
            y[:, t : t + length, scale] = True
    labels = {
        "y": y,
        "ema": np.ones((*y.shape[:2], 2, 5), np.float32),
        "ids": np.zeros((*y.shape[:2], 2), np.int16),
    }
    side = outcomes.Audit(
        [entries] * len(PEOPLE),
        np.full(len(PEOPLE), 90),
        labels["ids"].copy(),
        np.zeros(y.shape[:2], int),
        {},
    )
    values = {k: labels[k].copy() for k in ("ids", "ema")}
    values.update(
        prob=y.astype(np.float32),
        fresh=np.ones(y.shape[:2], bool),
        candidate=labels["ids"].copy(),
        display=np.full_like(labels["ids"], -1),
        weather=np.zeros(y.shape[:2], int),
    )
    return labels, side, values


def test_perfect_comparison_and_minimum_one_hour_delay(tmp_path):
    labels, audit, values = hand_data()
    truth = aggregate.inputs(labels, audit, "test")
    hit = truth["y"].copy()
    summary, people, tables = aggregate.measure(truth, audit, hit, values, True)
    aggregate.check_mean(summary, truth, values, np.full(3, 0.7, np.float32))
    assert people.shape == (len(PEOPLE), len(units.MEASURES))
    assert (
        summary["macro"]
        == summary["ap"]
        == summary["place"]
        == summary["behavior"]
        == 1
    )
    assert summary["any_fpr"] == summary["mae"] == summary["false_per_720"] == 0
    assert summary["within24"] == summary["new_within24"] == summary["capped_h"] == 1
    assert summary["capped_d"] == 7
    assert all(x["first_h"] == 1 for x in tables["long_events"])
    assert len(tables["identities"]) == 4 and len(tables["states"]) == 10
    assert tables["identities"][0]["display_rate"] == 0
    assert tables["identities"][0]["display_acc"] is None
    path = results.compact(
        tmp_path, "test", "observed", truth["y"], [next(tr.roster())], hit[None]
    )
    with np.load(path, allow_pickle=False) as data:
        assert data["flags"].shape == (1, len(PEOPLE), 1095, 3)
    labels["y"][0, 2, 0] = True
    with pytest.raises(ValueError, match="intervention"):
        aggregate.inputs(labels, audit, "test")


def test_event_already_in_progress_and_censored_cases_do_not_collapse():
    labels, audit, values = hand_data()
    truth = aggregate.inputs(labels, audit, "test")
    hit = np.zeros_like(truth["y"])
    hit[:, 1419:1423, 2] = True  # existing alert
    hit[:, 3223, 2] = True  # exactly hour 24
    hit[:, 3924, 2] = True  # first hit at hour 25
    # Last event is missed.
    summary, _, tables = aggregate.measure(truth, audit, hit, values, False)
    assert summary["found"] == 0.75 and summary["within24"] == 0.5
    assert summary["new_within24"] == summary["already_on"] == 0.25
    assert summary["capped_h"] == (1 + 24 + 25 + 120) / 4
    assert summary["false_onsets"] == len(PEOPLE)
    assert "identities" not in tables and "states" not in tables


def test_resampled_best_is_rechosen_per_draw_not_from_fixed_ranking(monkeypatch):
    monkeypatch.setitem(PLAN, "bootstrap", 127)
    w = contrasts.weights()
    rows = np.zeros((7, 12, len(units.MEASURES)))
    rows[:, :6] = 1
    a = units.summarize(rows, w)[0]
    b = units.summarize(1 - rows, w)[0]
    neutral = units.summarize(np.full_like(rows, 0.5), w)[0]
    data = {"single": a, "shared": b, "weekday": neutral, "independent": neutral}
    gap = dict(contrasts.gaps(data))["independent-best"]
    assert gap.mean[0] == 0
    np.testing.assert_allclose(
        gap.draws[:, 0], -np.abs(a.draws[:, 0] - 0.5), atol=1e-12, rtol=0
    )
    assert np.any(gap.draws[:, 0] < -0.2)
    assert np.all(gap.draws[:, units.MEASURES.index("any_fpr")] >= -1e-12)


def test_factorial_input_change_objective_and_interaction_are_separate(monkeypatch):
    monkeypatch.setitem(PLAN, "bootstrap", 40)
    matrix = {}
    for p, c in forecast.branches():
        arms = {}
        for key, _ in forecast.cases({"winners": WINNERS}, p, c):
            m, v, o, _s = key
            score = (
                0.5
                + 0.02 * (v == "clock")
                + 0.01 * (o == "local")
                + 0.04 * (o == "change" and m == "independent")
            )
            arms[key] = np.full((12, len(units.MEASURES)), score)
        matrix[p, c] = arms
    intervals, gaps, effects = contrasts.comparisons(matrix, WINNERS)
    verdict = contrasts.verdict(intervals, gaps, WINNERS)
    (main,) = [r for r in verdict["comparisons"] if r["primary"]]
    assert main["best"] == "shared"
    assert main["difference"] == pytest.approx(0.03) and not main["five_points"]

    def effect(label, fixed, method):
        (row,) = [
            r
            for r in effects
            if (r["part"], r["metric"], r["contrast"], r["fixed"], r["method"])
            == ("test", "macro", label, fixed, method)
        ]
        return row["estimate"]

    assert effect("change-local", "clock", "independent") == pytest.approx(0.03)
    assert effect("change-local", "clock", "independent-shared") == pytest.approx(0.04)
    assert effect("clock-pooled", "local", "single") == pytest.approx(0.02)
    assert effect("block-observed", "chosen", "independent") == pytest.approx(0)
    del matrix["test", "observed"][next(tr.roster())]
    with pytest.raises(ValueError, match="unexpected"):
        contrasts.comparisons(matrix, WINNERS)


def test_stratum_counts_and_joint_bands_keep_participant_axis(monkeypatch):
    monkeypatch.setitem(PLAN, "bootstrap", 70)
    y = np.ones((12, 16, 3), bool)
    y[:, 2:, :] = False
    y[0, :, 0] = False
    tables = defaultdict(dict)
    for method in MODES:
        for seed in development.seeds(method):
            counts = confusions(y, y)
            tables["visibility", "fresh_session"][method, seed] = counts
            tables["pattern", "student"][method, seed] = counts[:3]
    joint = list(aggregate.simultaneous(tables))
    assert len(joint) == 2 * 4 * 4
    assert all(r["joint_lo"] == r["joint_hi"] == 0 for r in joint)
    assert {r["positive_people"] for r in joint if r["scope"] == "macro"} == {2, 11}
