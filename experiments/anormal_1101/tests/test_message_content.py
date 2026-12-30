"""J1: chronology, observed text pooling and strict separation of recurrence metadata."""

import numpy as np
import pytest

from experiments.anormal_1101 import aggregate
from experiments.anormal_1101.features import COL, D
from experiments.anormal_1101.message_content import inputs, text


def test_arrivals_at_deadline_no_empty_or_late_messages():
    x = {
        "session_bin": np.array([0, 1, 11, 12, 23]),
        "text": np.array(["お茶", "", "朝ごはん", "頼んだよ", "買ったよ"]),
        "end_offset": np.array([4, 1, 3, 2, 3]),
        "receipt_lag": np.array([5, 4, 3, 7, 4]),
    }
    bins, strings = text.received(x)
    assert list(bins) == [0, 11, 12]
    assert list(strings) == ["お茶", "朝ごはん", "頼んだよ"]
    x["session_bin"][1] = 0
    with pytest.raises(ValueError, match="ordered"):
        text.received(x)


def test_own_history_is_exclusive_counts_multiple_texts_and_expires_in_56_days():
    dt = 56 * 24
    t = np.array([0, 0, 3, 23, 24, 24, 28, dt, dt + 1, dt + 24, 2 * dt + 25])
    v = (
        np.random.default_rng(34)
        .normal(size=(len(t), text.TEXT_DIM))
        .astype(np.float32)
    )
    m, z = text.centers(t, v)
    for j, now in enumerate(t):
        used = (t >= now - dt) & (t < now)
        same = used & (t % 24 == now % 24)
        base = v[used].sum(0, dtype=float) / max(1, used.sum())
        focus = (v[same].sum(0, dtype=float) + 8 * base) / (same.sum() + 8)
        np.testing.assert_allclose(m[j], base, rtol=0, atol=1e-13)
        np.testing.assert_allclose(z[j], focus, rtol=0, atol=1e-13)
    v[t >= 24] = 200
    for original, changed in zip((m, z), text.centers(t, v), strict=True):
        np.testing.assert_array_equal(changed[t <= 24], original[t <= 24])
    assert not np.any(text.departure(v, v))


def test_identity_features_and_residuals_are_causal():
    words = np.array(["行ってきます", "ただいま", "またね", "行ってきます"])
    ids = {w: text.random_id(w) for w in set(words)}
    for w, row in ids.items():
        np.testing.assert_array_equal(row, text.random_id(w))
        np.testing.assert_allclose(np.linalg.norm(row), 1, atol=1e-6)
    assert not np.array_equal(ids[words[0]], ids[words[1]])
    with pytest.raises(ValueError):
        text.random_id("")
    lookup = {w: np.roll(row, 1) for w, row in ids.items()}
    bins = np.array([0, 3, 13, 24 * 12])
    result = dict(text.variants(bins, words, lookup, ids))
    assert len(result) == 4
    for variant in ("clock", "person"):
        np.testing.assert_allclose(
            result[variant][:2], result["sentence"][:2], atol=1e-6
        )
        assert not np.allclose(result[variant][0], result[variant][3])
    np.testing.assert_array_equal(result["identity"][0], result["identity"][3])


def test_text_only_aggregation_matches_the_all_sensor_pipeline_exactly():
    n = 55
    bins = np.array([0, 1, 3, 11, 12, 14, 278, 287, 288, 289, 301, 500])
    x = np.zeros((n, 12, 2 * D + text.TEXT_DIM), dtype=np.float32)
    h, b = divmod(bins, 12)
    x[h, b, COL["text_chars"] + D] = 1
    v = (
        np.random.default_rng(394)
        .normal(size=(len(bins), text.TEXT_DIM))
        .astype(np.float32)
    )
    x[h, b, -text.TEXT_DIM :] = v
    hour = aggregate.reduce_observations(x)
    day = aggregate.reduce_observations(hour, 24)
    for view, source in zip(text.views(bins, v, n), (x, hour, day), strict=True):
        ref = aggregate.transform(source, aggregate.moments(source))
        np.testing.assert_array_equal(view, ref[..., -text.TEXT_DIM :])


def test_recurrence_categories_are_disjoint_and_count_all_messages():
    bins = np.array([0, 12, 25, 29, 37, 38, 39, 61])
    words = np.array(list("abbbacdc"))
    labels, counts = text.groups(bins, words, {"a"}, {"a", "b"}, 6)
    np.testing.assert_array_equal(labels, [1, 2, 2, 4, 0, 3])
    assert counts == {"own": 2, "other": 3, "new": 3}
    with pytest.raises(ValueError, match="excludes"):
        text.groups(bins, words, {"a"}, {"b"}, 6)


def test_substitute_changes_only_text_and_cannot_mutate_source():
    base = np.random.default_rng(75).normal(size=(2, 36, 12, 98)).astype(np.float32)
    before = base.copy()
    index = np.zeros(base.shape[:-1], np.int32)
    index[1, 5, 8] = 1
    values = np.zeros((2, text.TEXT_DIM), np.float32)
    values[1] = 7
    for source in (base, base.view()):
        source.flags.writeable = False
        x = inputs.Substitute(source, values, index)
        test = x[1, 5]
        assert not np.shares_memory(test, source)
        np.testing.assert_array_equal(test[:, :-32], before[1, 5, :, :-32])
        assert (test[8, -32:] == 7).all()
        assert not np.any(test[:8, -32:])
        a = x[np.arange(2), np.array([4, 5])]
        np.testing.assert_array_equal(a[1], test)
        assert not np.any(inputs.Substitute(source)[1, 5][:, -32:])
        np.testing.assert_array_equal(source, before)
    with pytest.raises(IndexError):
        x[0]


def test_j1_roles_and_retraining_budget(tmp_path):
    from experiments.anormal_1101.message_content import study, training

    keys = set(training.roster())
    assert len(keys) == 50
    assert len(set(training.active())) == 40
    assert len(set(study.parents(tmp_path))) == 40
    files = [
        p for key in training.active() for p in study.training_files(tmp_path, key)
    ]
    assert len(set(files)) == 116
    for label in text.TYPES:
        subset = [k for k in keys if k[0] == label]
        assert len(subset) == 10
        assert [k[2] for k in subset if k[1] == "weekday"] == [0]
        assert all(k[0] != "sentence" for k in training.active())
    with pytest.raises(ValueError, match="Unknown"):
        training.folder(tmp_path, ("blank", "weekday", 37))
    with pytest.raises(ValueError, match="Reuse"):
        training.prepare(tmp_path, tmp_path, ("sentence", "single", 37), "prefix")


def test_blank_view_also_obscures_next_step_teacher_and_training_profiles():
    from types import SimpleNamespace

    from experiments.anormal_1101.windows import WindowBank

    base = np.ones((2, 36, 98), dtype=np.float32)
    bank = object.__new__(WindowBank)
    bank.windows = SimpleNamespace(micro_hours=1, residual=False, text=True)
    bank.base = 0
    bank.source = {"hour": base, "day": base}
    bank.micro = np.ones((2, 36, 12, 98), dtype=np.float32)
    inputs.apply(bank, "blank", None)
    future, mask = bank.supervise(np.array([4, 100_006]))
    assert not np.any(future[:, -32:]) and np.all(future[:, :-32])
    assert np.all(mask)
    for k in ("hour", "day"):
        assert not np.any(bank.source[k][0, np.arange(8)][:, -32:])
    assert np.all(base)


def test_partitions_include_empty_groups_and_never_turn_no_recall_into_zero():
    from experiments.anormal_1101.message_content.results import partitions

    labels = np.array([[0, 1, 2, 3], [0, 0, 0, 3]])
    truth = np.zeros((2, 4, 3), bool)
    flag = truth.copy()
    truth[:, 3, 0] = True
    flag[0, 3, 0] = True
    flag[1, 0, 1] = True
    rows = partitions(truth, flag, labels)
    new = next(r for r in rows if r["level"] == "new" and r["horizon"] == "any")
    assert new["tp"] == new["fn"] == 1
    assert new["recall"] == 0.5 and new["precision"] == 1
    for row in rows:
        if row["level"] == "mixed":
            assert row["n"] == 0 and row["f1"] is None
        if row["level"] == "absent":
            assert row["recall"] is None
    with pytest.raises(ValueError, match="Incorrect"):
        partitions(truth, flag, labels + 3)


def test_paired_effect_budget_and_deterministic_control():
    from experiments.anormal_1101.message_content import results, training

    rng = np.random.default_rng(520)
    observed = {key: rng.integers(0, 20, (12, 2, 3, 4)) for key in training.roster()}
    estimates = results.comparisons(observed)
    assert len(estimates) == 260
    center = next(
        r
        for r in estimates
        if r["scope"] == "macro"
        and r["contrast"] == "independent"
        and r["setting"] == "clock-sentence"
    )
    point = {
        r["setting"]: r["estimate"]
        for r in estimates
        if r["scope"] == "macro" and r["contrast"] == "independent"
    }
    assert center["estimate"] == pytest.approx(point["clock"] - point["sentence"])
