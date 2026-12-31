"""No contemporaneous keyboard response or future confirmation can enter R1."""

import numpy as np
import pytest

from experiments.anormal_1101.answers import AXES
from experiments.anormal_1101.response_updates import readout
from experiments.anormal_1101.response_updates import receipts as r


def test_receipt_strict_edge_overtaking_and_expiry():
    # Target 1 arrives at 7, after target 2. The newer target wins.
    x = r.remember(
        np.array([0, 1, 2, 8]), np.array([3, 7, 5, 222]), np.array([4, 1, 2, 5]), 180
    )
    assert x.source[:8].tolist() == [-1, -1, -1, 0, 0, 2, 2, 2]
    assert x.age[4] == 1 and x.age[5] == 0 and x.age[172] == 167 and x.age[173] == 168
    assert x.value[172] == 2 and x.value[173] == 0 and x.source[173] == -1
    with pytest.raises(ValueError):
        r.remember(np.array([0]), np.array([0]), np.array([2]), 10)


def records():
    return {
        "hour": np.array([0, 1, 1, 2, 4, 5, 6, 8, 9]),
        "shift": np.zeros(9, int),
        "received_s": np.array([5, 3600, 0, 5, 60, 45, -1, 59, 10]),
        "kind": np.array([0, 1, 2, 3, 2, 0, 1, 2, 3]),
        "choice": np.array(["", "", "x", "y", "new", "", "", "unknown", "moving"]),
        "scores": np.array(
            [
                [5, 2, 0, 0, 0],
                [2, 0, 0, 3, 0],
                [0] * 5,
                [0] * 5,
                [0] * 5,
                [0, 4, 0, 0, 0],
                [5] * 5,
                [0] * 5,
                [0] * 5,
            ]
        ),
    }


def views(q, n=480):
    person, counts = r.for_person(
        q, {AXES[0]: {"x": 2}, AXES[1]: {"a": 7, "y": 3}}, 0, n
    )
    memory = r.Memory(*(a[None] for a in person))
    pred = {
        "prob": np.full((1, n, 3), 0.2),
        "ids": np.zeros((1, n, 2), int),
        "confidence": np.full((1, n, 2), 0.9),
        "margin": np.full((1, n, 2), 0.4),
        "ema": np.full((1, n, 2, 5), 3.0),
    }
    return pred, memory, counts


def test_separate_fields_ids_and_late_response():
    pred, m, counts = views(records())
    assert counts == [1, 2, 0, 0, 0, 1, 0, 0, 1, 0, 2, 1]
    assert m.source[0, :4, 5].tolist() == [-1, -1, -1, 1]
    assert m.source[0, 2, 10] == 1 and m.source[0, 2, 11] == -1
    assert m.source[0, 6, :2].tolist() == [0, 5]
    assert m.value[0, 6, 10:].tolist() == [-2, 1]
    # The activity candidate changes before the answer. Its prior error
    # uses the estimate at the question, while the new match uses this hour.
    pred["ids"][0, 3, 1] = 1
    t, v, e = r.feedback(pred, m)
    assert v[0, 3, -1] == 1 and e[0, 3, -1] == 1
    assert t[0, 1, 0] == 1 and t[0, 25, 0] == 0.5 and t[0, 169, 0] == 0
    assert e[0, 1, [0, 1, 10, 11]].tolist() == [2, -1, 2, 1]
    assert e[0, 5, 20] == 1 and v[0, 5, 10] == 0
    late = m.delayed()
    assert (late.source[:, :168] == -1).all()
    np.testing.assert_array_equal(late.source[:, 168:], m.source[:, :-168])
    assert np.all(sum(x.astype(int) for x in m.strata().values()) == 1)


def test_no_access_to_current_or_later_feedback_or_other_participants():
    q = records()
    pred, mem, _ = views(q)
    before = dict(readout.predictors(pred, mem))
    q["scores"][5, 1] = 1
    pred2, m2, _ = views(q)
    pred2["ema"][0, 6:] = 1
    pred2["prob"][0, 6:] = 0
    after = dict(readout.predictors(pred2, m2))
    for k, n in readout.EXTRA.items():
        if n:
            assert before[k].shape == (1, 480, n)
            np.testing.assert_array_equal(before[k][:, :6], after[k][:, :6])
    assert not np.array_equal(before["both"][:, 6], after["both"][:, 6])
    mix = r.Memory(*(np.concatenate((a, b)) for a, b in zip(mem, m2, strict=True)))
    combined = {k: np.concatenate([pred[k], pred2[k]]) for k in pred}
    x = dict(readout.predictors(combined, mix))
    for k in ("both", "week", "residual", "answer"):
        np.testing.assert_array_equal(x[k][0], before[k][0])
        np.testing.assert_array_equal(x[k][1], after[k][0])
    # Exclude a question from the prior window even if it arrives now.
    z = r.for_person(q, {axis: {} for axis in AXES}, 2, 8)[0]
    assert np.all(z.source[:, 5] == -1)
    m2.source[0, 1, 0] = 1
    with pytest.raises(ValueError):
        r.feedback(pred, m2)


def test_personal_rule_keeps_old_history_and_coefficients():
    from experiments.anormal_1101 import score_history

    rng = np.random.default_rng(45)
    pred, m, _ = views(records(), r.FIRST)
    pred["prob"] = rng.uniform(0.001, 0.99, pred["prob"].shape)
    y = rng.random(pred["prob"].shape) < 0.2
    reference = score_history.fit_quarter(y, pred["prob"])
    current = readout.fit(pred, m, y)
    assert reference["weights"]["personal"] == current["weights"]["personal"]["models"]
    old = dict(score_history.transform(pred["prob"], reference))
    new = dict(readout.scores(pred, m, current))
    np.testing.assert_array_equal(old["personal"], new["personal"])
    for k, n in readout.EXTRA.items():
        assert len(current["weights"][k]["models"][0]["coef"]) == 28 + n
    with pytest.raises(ValueError):
        readout.fit(pred, m, y[:, :-1])


def test_compare_both_panel_rosters_and_never_count_an_extra_seed():
    from experiments.anormal_1101.response_updates import study

    a = study.roster()
    assert len(a) == 29
    for panel, n in (("selected", 22), ("common", 10)):
        assert sum(panel in v for v in a.values()) == n
    assert {k for k, v in a.items() if len(v) == 2} == {
        ("r39", "independent", k) for k in (37, 73, 127)
    }
    with pytest.raises(ValueError):
        r.read(None, "test")
    with pytest.raises(ValueError):
        study.source(None, None, "replication", False)


def test_reapply_thresholds_and_separate_new_alarm_after_the_first_day():
    from experiments.anormal_1101.response_updates import results

    y = np.zeros((1, 72, 3), bool)
    y[0, 4:42, 2] = True
    pred = np.zeros_like(y)
    pred[0, 3:6, 2] = True
    pred[0, 28, 2] = True
    _, row = results.metrics_by_clock(
        y, pred, [[{"scale": 2, "start": 4, "stop": 42, "name": "x"}]]
    )
    assert row["found_24h"] == 1 and row["onset_24h"] == 0
    assert row["capped_h"] == 1 and row["any_fpr"] == pytest.approx(1 / (72 - 38))
    pred[0, 27, 2] = True
    assert (
        results.metrics_by_clock(
            y, pred, [[{"scale": 2, "start": 4, "stop": 42, "name": "x"}]]
        )[1]["onset_24h"]
        == 1
    )


def test_development_grid_reuses_the_same_primary_predictions():
    from experiments.anormal_1101.response_updates import results, study

    totals = {}
    for key in study.roster():
        for rule in readout.RULES:
            totals[key, rule] = np.broadcast_to([1, 0, 1, 8], (12, 1, 3, 4)).copy()
            if key[1] == "independent" and rule == "both":
                totals[key, rule][:] = [2, 0, 0, 8]
    rows = list(results.intervals(totals))
    assert len(rows) == 840
    for panel, seeds in study.PANELS.items():
        estimates = [
            row
            for row in rows
            if row["panel"] == panel
            and row["setting"] == "both-answer"
            and row["scope"] == "macro"
        ]
        assert len(estimates) == 5
        for row in estimates:
            value = (
                1 / 3 if row["contrast"] in ("independent", "independent-shared") else 0
            )
            assert row["estimate"] == pytest.approx(value) and row[
                "lo"
            ] == pytest.approx(value)
            assert row["seeds"] == (1 if row["contrast"] == "weekday" else len(seeds))
