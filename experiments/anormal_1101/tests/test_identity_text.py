"""I1 exact ridge updates, independence of training days, and reply timing."""

import numpy as np
import pytest

from experiments.anormal_1101.common import CAL_END, FIT_END, WARMUP
from experiments.anormal_1101.identity_text import readout, study


def samples():
    t = np.r_[WARMUP + np.arange(8) * 24, FIT_END, FIT_END + 24, CAL_END + np.arange(4)]
    item = np.arange(len(t)) % 2
    return {
        "hour": t,
        "receipt": (t + 1) * 3600 + 2,
        "x": np.eye(32)[item],
        "label": np.asarray([f"task_{k}" for k in item]),
        "ready": np.arange(len(t)) != 12,
        "has": item == 0,
        "text": np.eye(32)[item] * (item == 0)[:, None],
    }


def test_leave_day_out_and_zero_weight_for_a_single_day_id():
    rng = np.random.default_rng(77)
    x = rng.normal(size=(17, 32))
    y = np.array(["a", "b", "c"] * 5 + ["d", "d"])
    days = np.r_[np.arange(15) // 3, 8, 8]
    model, z = readout.PersonalIDs.learn(x, y, days)
    Y = np.eye(32)[[model.keys[k] for k in y]]
    for i in range(len(x)):
        use = days != days[i]
        W = np.linalg.solve(x[use].T @ x[use] + np.eye(32), x[use].T @ Y[use])
        expected = readout.unit(x[i] @ W, Y[use].sum(0))
        np.testing.assert_allclose(z[i], expected, atol=1e-9, rtol=0)
    np.testing.assert_array_equal(z[-2:, 3], 0)
    np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1)
    with pytest.raises(ValueError, match="another day"):
        readout.PersonalIDs.learn(x, y, np.zeros(len(x)))


def test_sequential_updates_including_new_ids_match_relearning_the_system():
    rng = np.random.default_rng(406)
    x = rng.normal(size=(26, 77))
    y = np.array(["a", "b"] * 9 + ["a", "c", "c", "d"] * 2)
    bank, _ = readout.PersonalIDs.learn(x[:18], y[:18], np.arange(18))
    assert "c" not in bank.keys
    for i in range(18, len(x)):
        before, _ = bank.predict(x[i])
        if i == 19:
            assert before[2] == 0
        bank.observe(x[i], y[i])
        reference, _ = readout.PersonalIDs.learn(
            x[: i + 1], y[: i + 1], np.arange(i + 1)
        )
        assert bank.keys == reference.keys
        np.testing.assert_allclose(reference.inverse, bank.inverse, atol=1e-10, rtol=0)
        np.testing.assert_allclose(reference.weights, bank.weights, atol=1e-10, rtol=0)


def test_same_or_future_reply_is_not_credited_to_the_decision():
    row = samples()
    t = row["hour"]
    row["receipt"][-4] = (t[-3] + 1) * 3600
    row["receipt"][-3:] = (t[-1] + 2) * 3600
    base = dict(study.per_axis(row, "behavior"))
    row["label"][-4] = "task_9"
    new = dict(study.per_axis(row, "behavior"))
    assert set(base) == set(readout.RULES)
    for rule in readout.RULES:
        a, parts, trace = base[rule]
        b, _, change = new[rule]
        assert a["added"] == b["added"] == int(rule != "fixed")
        assert a["n"] == 4 == sum(r["n"] for r in parts)
        assert a["shown"] == sum(r["shown"] for r in parts)
        assert not trace[2][3]
        for j in (0, 1):
            assert trace[j][:5] == change[j][:5]
    with pytest.raises(ValueError):
        study.split(row, "place")


def test_content_presence_and_absence_are_different_inputs():
    data = samples()

    def features(key):
        return readout.design(data["hour"], data["x"], data["has"], data["text"], key)

    for k, width in zip(readout.RULES, (33, 44, 45, 77, 77), strict=True):
        assert features(k).shape == (len(data["x"]), width)
    np.testing.assert_array_equal(features("fixed"), features("message"))
    np.testing.assert_array_equal(features("message")[:, :-32], features("presence"))
    np.testing.assert_array_equal(features("message")[~data["has"], -32:], 0)
    data["text"][~data["has"], 2] = 1
    with pytest.raises(ValueError, match="text"):
        features("message")


def test_i1_excluding_participant_counts_never_drops_non_displays():
    from experiments.anormal_1101.identity_text.influence import compare

    rows = [
        {
            "axis": "behavior",
            "method": "a",
            "person": p,
            "seed": s,
            "policy": k,
            "n": n,
            "shown": h,
            "shown_right": c,
        }
        for s in (1, 2)
        for p, k, n, h, c in (
            ("a", "message", 4, 2, 1),
            ("a", "presence", 4, 0, 0),
            ("b", "message", 3, 0, 0),
            ("b", "presence", 3, 0, 0),
            ("c", "message", 2, 2, 2),
            ("c", "presence", 2, 1, 0),
        )
    ]
    a, b, c = compare(rows)
    assert a["gain_right"] == 1 / 4
    assert a["without_person_right"] == 2 / 5
    assert a["without_person_wrong"] == -1 / 5
    assert b["without_person_right"] == 3 / 6
    assert b["without_person_wrong"] == 0
    assert c["without_person_right"] == 1 / 7
    with pytest.raises(ValueError, match="Duplicate"):
        compare([*rows, rows[0]])
    with pytest.raises(ValueError, match="Missing"):
        compare(rows[1:])
    with pytest.raises(ValueError, match="same responses"):
        compare([dict(rows[0], n=6), *rows[1:]])
    with pytest.raises(ValueError, match="Inconsistent"):
        compare(rows[2:])
