import numpy as np
import pytest

from experiments.anormal_1101 import metrics, uncertainty
from experiments.anormal_1101.cadence import PLAN, analysis, contrasts, evaluation
from experiments.anormal_1101.common import PEOPLE


def test_pack_preserves_hour_order_including_last_partial_byte():
    flags = np.random.default_rng(3101).integers(0, 2, (5, 12, 37, 3)).astype(bool)
    flags[3, 7, :8, 1] = [1, 0, 0, 0, 0, 0, 1, 1]
    packed = evaluation.pack(flags)
    assert packed.shape == (5, 12, 5, 3) and packed[3, 7, 0, 1] == 193
    np.testing.assert_array_equal(evaluation.unpack(packed, 37), flags)
    for wrong in (packed[:, :, :-1], packed.astype(np.int32), packed[..., :2]):
        with pytest.raises(ValueError, match="packed"):
            evaluation.unpack(wrong, 37)
    with pytest.raises(ValueError, match="decision"):
        evaluation.pack(flags.astype(int))


def test_only_invariant_follow_up_views_may_reuse_forecasts():
    cases = list(evaluation.cases())
    assert len(cases) == len(set(cases)) == 24
    assert len({evaluation.reference(k) for k in cases}) == 20
    for k in cases:
        ref = evaluation.reference(k)
        assert ref[:2] == k[:2]
        assert (ref != k) == (k[0] == "timely" and k[2] in ("all", "active"))
        assert evaluation.reference(ref) == ref


def test_clock_specific_detection_is_inclusive_and_missed_events_are_capped():
    # Long windows preceded by a negative gap. Alarms at hours 24, 25, never, and already on.
    y = np.zeros((1, 160, 3), bool)
    events = []
    for k, lo in enumerate((4, 44, 84, 124)):
        y[0, lo : lo + 30, 2] = True
        events.append(
            {"kind": k, "name": "episode", "scale": 2, "start": lo, "stop": lo + 30}
        )
    y[0, 0, 0] = y[0, 1, 1] = True
    hit = np.zeros_like(y)
    hit[0, (4 + 23, 44 + 24, 123, 124, 125), 2] = True
    hit[0, 0, 0] = True
    hit[0, 84, 1] = True  # wrong scale and cannot rescue a miss
    eligible = analysis.long_episodes(events, y[0, :, 2])
    matrix, raw, rows = analysis.measure({"y": y, "episodes": [eligible]}, hit)
    row = dict(zip(contrasts.MEASURES, matrix[0], strict=True))
    assert row["found"] == 0.75 and row["within24"] == 0.5
    assert row["already_on"] == 0.25 and row["new_within24"] == 0.25
    assert row["capped_h"] == (24 + 25 + 30 + 1) / 4
    assert row["any_fpr"] == pytest.approx(1 / 38)
    assert row["long_fpr"] == pytest.approx(1 / 40)
    assert rows[-1]["first_h"] == 1 and rows[-1]["onset_h"] is None
    assert raw[0]["any_fp"] == raw[0]["long_fp"] == 1
    assert raw[0]["medium_fp"] == raw[0]["medium_fn"] == 1
    assert row["macro"] == pytest.approx((1 + 0 + 8 / (8 + 1 + 116)) / 3)
    with pytest.raises(ValueError, match="roster"):
        analysis.long_episodes(events[1:], y[0, :, 2])
    with pytest.raises(ValueError, match="Overlapping"):
        analysis.long_episodes([*events[:-1], dict(events[-1], start=90)], y[0, :, 2])


def test_auxiliary_answers_exclude_missing_but_penalize_unseen_ids():
    ema = np.zeros((1, 3, 2, 5))
    ema[0, 1, 0, 0] = 2
    ema[0, 2, 1, 4] = 5
    gold = {"ids": np.array([[[2, -1], [-2, 1], [-1, 0]]]), "ema": ema}
    estimates = {
        "ids": np.array([[[2, -1], [-2, 0], [5, 0]]]),
        "ema": np.full_like(ema, 3),
    }
    row = analysis.auxiliary(gold, estimates)
    assert row["place_n"] == row["behavior_n"] == 2
    assert row["place"] == row["behavior"] == 0.5
    assert row["mae"] == 1.5 and row["mae_daily"] == 2


def test_follow_up_macro_bootstrap_reproduces_primary_implementation():
    rng = np.random.default_rng(1788)
    n = 251
    s, p = 7, len(PEOPLE)
    counts = rng.integers(0, 24, size=(4, s, p, 6, 3, 4))
    counts[-1, :] = counts[-1, :1]
    original = uncertainty.comparisons(
        counts, seed=PLAN["bootstrap_seed"], replicates=n
    )
    expanded = metrics.statistics(counts.sum(3))["f1"]
    w = contrasts.weights(p, s, n)
    results = {}
    for i, method in enumerate(contrasts.METHODS):
        scores = np.zeros((s, p, len(contrasts.MEASURES)))
        scores[:, :, 0] = expanded[i].mean(2)
        scores[:, :, 1:4] = expanded[i]
        samples = scores if method != "weekday" else scores[:1]
        results[method], sd = contrasts.summarize(samples, w)
        assert (sd is None) == (method == "weekday")
    control = contrasts.best([results[k] for k in contrasts.CONTROLS])
    results["independent-best"] = results["independent"] - control
    for name, distribution in results.items():
        for row in list(distribution.rows({}))[:4]:
            reference = next(
                x
                for x in original
                if (x["scope"], x["contrast"]) == (row["metric"], name)
            )
            for field in ("estimate", "lo", "hi"):
                assert row[field] == pytest.approx(reference[field], abs=1e-12)


def test_follow_up_roster_estimates_all_paired_differences(monkeypatch):
    monkeypatch.setattr(contrasts, "PROTOCOL", {"bootstrap": {"replicates": 17}})
    matrix = np.ones((len(PEOPLE), len(contrasts.MEASURES)))
    delta = {"timely": 0.14, "varied": 0.06, "dense": 0}
    boost = {"multi": 0.07, "history": 0.02, "point": 0.03, "duration": 0.01, "raw": 0}
    samples = {}
    for key, method in contrasts.cells():
        value = delta[key[0]] + boost[key[3]] + contrasts.METHODS.index(method) * 0.1
        samples[key, method] = {
            seed: value * matrix
            for seed in ((0,) if method == "weekday" else PLAN["seeds"])
        }
    intervals, comparisons = contrasts.compare(samples)
    assert len(intervals) == 3 * 2 * 4 * 5 * 5 * len(contrasts.MEASURES)
    assert len(comparisons) == (3 * 5 + 4 * 3) * 2 * 4 * 4 * len(contrasts.MEASURES)
    primary = contrasts.primary(intervals)
    assert primary["best_control"] == "weekday"
    assert primary["point_gap_pp"] == pytest.approx(-10)
    assert not primary["five_point_gain"] and not primary["replaces_main_study"]
    for row in comparisons:
        base = delta if row["axis"] == "arm" else boost
        expected = base[row[row["axis"]]] - base[row["reference"]]
        np.testing.assert_allclose(
            [row[k] for k in ("estimate", "lo", "hi")], expected, atol=1e-12
        )
    with pytest.raises(ValueError, match="roster"):
        contrasts.compare({})
    samples[next(iter(samples))].pop(37)
    with pytest.raises(ValueError, match="registered"):
        contrasts.compare(samples)


def test_device_coverage_must_match_across_arms_and_displays_across_all_regimes():
    rows = []
    for arm, part, regime in evaluation.cases():
        for pid in PEOPLE:
            n = 100 if regime == "all" else 6
            rows.append(
                {
                    "arm": arm,
                    "part": part,
                    "regime": regime,
                    "pid": pid,
                    "opportunities": 100,
                    "displayed": 50,
                    "answered": 75,
                    "visible_answers": 40,
                    "bins": 8760 * 12,
                    "original": 100,
                    "transmitted": n,
                    "retained": 3 if arm == "timely" else n,
                }
            )
    analysis.check_coverage(rows)
    for bad in [
        rows[1:],
        rows + rows[-1:],
        [dict(rows[0], displayed=0), *rows[1:]],
        [dict(rows[0], retained=7), *rows[1:]],
        [dict(r, retained=0) if r["arm"] == "varied" else r for r in rows],
        [dict(r, visible_answers=3) if r["regime"] == "loss" else r for r in rows],
    ]:
        with pytest.raises(ValueError):
            analysis.check_coverage(bad)


def test_roster_requires_one_verified_record_for_every_fit(tmp_path, monkeypatch):
    from experiments.anormal_1101.common import digest, write_json

    task = (None, "r39", "single", 37)
    monkeypatch.setattr(evaluation.training, "tasks", lambda: [task])
    key = ("dense", "test", "changing")
    head = {"seal": "example"}
    meta = {"origin": head, "inputs": {"features": "example"}}
    for name in ("coverage.csv", "single-s37.npz", "single-s37.aux.npz"):
        (tmp_path / name).write_text("test")
    trial = {
        "trial": "single-s37",
        "source": dict(head, arrays=meta["inputs"]),
        "files": {p.name: digest(p) for p in tmp_path.glob("*.npz")},
        "prob_sha256": "1" * 64,
        "seconds": {"2": 0, "7": 1, "28": 2},
    }
    write_json(tmp_path / "single-s37.json", trial)
    meta["files"] = {p.name: digest(p) for p in tmp_path.iterdir()}
    evaluation.verify_roster(tmp_path, key, meta)
    with pytest.raises(ValueError, match="inventory"):
        evaluation.verify_roster(tmp_path, key, dict(meta, files={}))
    (tmp_path / "single-s37.npz").write_text("other")
    with pytest.raises(ValueError, match="Checksum"):
        evaluation.verify_roster(tmp_path, key, meta)
    write_json(tmp_path / "single-s37.json", dict(trial, trial="single-s73"))
    with pytest.raises(ValueError, match="metadata"):
        evaluation.verify_roster(tmp_path, key, meta)
