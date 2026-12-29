"""Independent numerical checks on deliberately non-degenerate, tiny artificial inputs."""

from itertools import product

import numpy as np
import pytest

from experiments.anormal_1101.cadence import analysis, contrasts, evaluation, recheck
from experiments.anormal_1101.common import PEOPLE, digest, write_json


def test_bit_order_and_reject_changed_decision_or_origin(tmp_path, monkeypatch):
    monkeypatch.setattr(recheck, "HOURS", 32)
    bits = np.random.default_rng(46).random((5, 12, 32, 3)) < 0.4
    bits[0, 1, :8, 0] = np.arange(8) < 3
    key = "shared-s37"
    packed = tmp_path / f"{key}.npz"
    np.savez_compressed(packed, flags=evaluation.pack(bits))
    record = tmp_path / f"{key}.json"
    entries = {packed.name: digest(packed)}
    write_json(
        record,
        {"trial": key, "source": {"case": 1, "arrays": {"x": "y"}}, "files": entries},
    )
    entries[record.name] = digest(record)
    meta = {"inputs": {"x": "y"}, "origin": {"case": 1}, "files": entries}
    np.testing.assert_array_equal(recheck.read_flags(tmp_path, meta, key), bits)
    with pytest.raises(ValueError, match="inputs"):
        recheck.read_flags(tmp_path, {**meta, "origin": {"case": 2}}, key)
    np.savez_compressed(packed, flags=evaluation.pack(~bits))
    with pytest.raises(ValueError, match="decisions"):
        recheck.read_flags(tmp_path, meta, key)


def test_direct_counts_and_exact_edges_including_censoring():
    rng = np.random.default_rng(310)
    truth = rng.random((12, 171, 3)) < 0.1
    truth[:, :, 2] = False
    spans = [(0, 30), (32, 70), (80, 110), (127, 166)]
    for i, j in spans:
        truth[:, i:j, 2] = True
    flags = rng.random((5, 12, 171, 3)) < 0.09
    flags[0, :, :, 2] = False
    flags[0, :, [23, 31, 32, 104], 2] = True
    flags[1] = False
    # At 24h, ongoing at onset, at 25h and never, respectively.
    expected = recheck.measure(truth, flags, [spans] * 12)
    assert expected[0, 0, -5:].tolist() == [
        0.75,
        0.5,
        (24 + 1 + 25 + 39) / 4,
        0.25,
        0.25,
    ]
    assert expected[1, 0, -5:].tolist() == [0, 0, 34.25, 0, 0]
    episodes = [{"start": i, "stop": j, "scale": 2, "name": "test"} for i, j in spans]
    inputs = {"episodes": [episodes] * 12, "y": truth}
    for r, hit in enumerate(flags):
        measured, _, _ = analysis.measure(inputs, hit)
        np.testing.assert_allclose(expected[r], measured)


def test_independent_reduction_rebuilds_all_effects_and_best_reselections(monkeypatch):
    draws = 31
    rng = np.random.default_rng(711)
    monkeypatch.setattr(contrasts, "PROTOCOL", {"bootstrap": {"replicates": draws}})
    samples = {}
    alternate = {}
    assert tuple(recheck.METRICS) == contrasts.MEASURES
    for case in product(recheck.ARMS, recheck.PATHS, recheck.REGIMES):
        for method in recheck.METHODS:
            seeds = recheck.seed_list(method)
            values = rng.random((len(seeds), 5, len(PEOPLE), len(recheck.METRICS)))
            alternate[case, method] = values
            for j, rule in enumerate(recheck.RULES):
                samples[(*case, rule), method] = dict(
                    zip(seeds, values[:, j], strict=True)
                )
    estimates, changes = contrasts.compare(samples)
    anchor = contrasts.primary(estimates)

    def by_key(rows, *extra):
        fields = (*recheck.FIELDS, *extra, "metric")
        return {tuple(row[k] for k in fields): row for row in rows}

    tables = by_key(estimates), by_key(changes, "axis", "reference")
    result = recheck.verify_intervals(alternate, *tables, repeats=draws)
    assert result["best_control"] == anchor["best_control"]
    assert result["gap_pp"] == pytest.approx(anchor["point_gap_pp"])
    np.testing.assert_allclose(result["interval_pp"], anchor["interval_pp"])
    assert not any(tables)
    estimates[0]["lo"] += 0.001
    with pytest.raises(ValueError, match="lo"):
        recheck.verify_intervals(alternate, by_key(estimates), {}, repeats=draws)


def test_archives_include_registered_files_and_attempts_only(tmp_path):
    from experiments.anormal_1101.cadence import bundles

    base = tmp_path / "models" / "timely"
    attempt = base / "attempts" / "20261229T015022278073Z"
    attempt.mkdir(parents=True)
    assert len(attempt.name) == 22
    trial = base / "runs/r39/single/s37"
    trial.mkdir(parents=True)
    record = trial / "best.pt"
    record.write_bytes(b"sealed")
    (trial / "resume.pt").write_bytes(b"checkpoint")
    (trial / "other.pt").write_bytes(b"anything")
    selected = [
        "grid.json",
        "r39-single-s37.log",
        "r39-single-s37-request.json",
        "r39-weekday-s0.json",
    ]
    for name in [
        *selected,
        "r39-weekday-s37.json",
        "r39-single-s999.log",
        "user-input.json",
    ]:
        (attempt / name).write_text("{}", encoding="utf-8")
    frozen = {record.relative_to(tmp_path).as_posix(): digest(record)}
    files = list(bundles.weight_paths(tmp_path, "timely", frozen))
    assert set(files) == {record, *(attempt / n for n in selected)}
    assert not list(bundles.weight_paths(tmp_path, "dense", frozen))
    record.write_bytes(b"unsealed")
    with pytest.raises(ValueError, match="sealed"):
        list(bundles.weight_paths(tmp_path, "timely", frozen))
    with pytest.raises(ValueError, match="Unknown arm"):
        list(bundles.weight_paths(tmp_path, "other", frozen))


def test_only_manifested_sources_and_separate_truth_enter_the_kit(
    tmp_path, monkeypatch
):
    from experiments.anormal_1101.cadence import PLAN, bundles

    monkeypatch.setattr(recheck, "PEOPLE", ("1101",))
    base = tmp_path / "corpus" / PLAN["version"]
    vectors = tmp_path / "vectors" / PLAN["version"]
    write_json(tmp_path / "registered.json", {"generator": {"source": "abc"}})
    write_json(tmp_path / "selection.json", {"complete": True})
    for label, parts in [
        ("prefix", ("2031", "2032", "2033")),
        ("final", recheck.PATHS),
    ]:
        index = {}
        for part in parts:
            folder = base / part / "1101"
            folder.mkdir(parents=True)
            files = {}
            for name in ("truth.npz", "stream.npz", "answers.npz", "episodes.json"):
                path = folder / name
                path.write_bytes(name.encode())
                files[name] = digest(path)
            (folder / "irrelevant.json").write_bytes(b"unregistered")
            manifest = folder / "manifest.json"
            write_json(
                manifest,
                {
                    "branch": part,
                    "participant": "1101",
                    "version": PLAN["version"],
                    "seed": PLAN["simulation_seeds"][part],
                    "source": {"source": "abc"},
                    "files": files,
                },
            )
            index[manifest.relative_to(tmp_path).as_posix()] = digest(manifest)
        listing = base / (label + ".json")
        write_json(listing, index)
        checks = tmp_path / "checks" / label
        summary = checks / "summary.json"
        write_json(summary, {"status": "passed"})
        write_json(checks / "irrelevant.json", {})
        data, meta = vectors / (label + ".npz"), vectors / (label + ".json")
        vectors.mkdir(parents=True, exist_ok=True)
        data.write_bytes(b"vector")
        write_json(meta, {"data": digest(listing), "sha256": digest(data)})
        write_json(
            checks / "complete.json",
            {
                p.relative_to(tmp_path).as_posix(): digest(p)
                for p in (data, meta, listing, summary)
            },
        )

    everything = list(bundles.source_paths(tmp_path))
    review = list(bundles.source_paths(tmp_path, review=True))
    assert len(everything) == len(set(everything))
    assert set(review) < set(everything)
    assert sum(p.name == "truth.npz" for p in everything) == 5
    assert sum(p.name == "truth.npz" for p in review) == 2
    assert not any(p.name in ("stream.npz", "answers.npz") for p in review)
    assert not any(p.name == "irrelevant.json" for p in everything)
    (base / "test" / "1101" / "truth.npz").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Checksum"):
        list(bundles.source_paths(tmp_path, review=True))


def test_independent_day_sums_and_missing_support_for_adaptation():
    from experiments.anormal_1101 import outcomes
    from experiments.anormal_1101.cadence import recheck as rc

    # All early windows missing, immediate recovery, last possible day, none,
    # no reference period and no monitoring period, respectively.
    step = 60
    y = np.zeros((6, 90 * 24, 3), bool)
    hit = np.zeros_like(y)
    y[0, step * 24 : (step + 7) * 24, 1] = True
    hit[2, step * 24 : (step + 21) * 24, 0] = True
    hit[3, step * 24 :, 2] = True
    y[4, : step * 24, :] = True
    y[5, step * 24 :, :] = True
    rows = outcomes.adaptation(y, hit, [step] * len(y))
    assert [v["recovery_d"] for v in rows] == [8, 7, 28, None, None, None]
    for i, row in enumerate(rows):
        text = {k: "" if v is None else str(v) for k, v in row.items()}
        rc.recovery_detail(text, step, ~y[i].any(-1), hit[i].any(-1))
        with pytest.raises(ValueError):
            rc.recovery_detail(
                {**text, "base_n": "17"}, step, ~y[i].any(-1), hit[i].any(-1)
            )


def test_check_event_ongoing_at_entry_first_rise_and_censoring():
    from experiments.anormal_1101 import outcomes
    from experiments.anormal_1101.cadence import recheck as rc

    h = np.zeros((1, 160, 3), bool)
    h[0, 0:3, 2] = True
    h[0, 24:26, 2] = True
    h[0, 26:30, 2] = True
    h[0, 76:80, 2] = True
    es = [
        [
            {"start": i, "stop": i + 32, "scale": 2, "name": "試験"}
            for i in (0, 25, 52, 91)
        ]
    ]
    for e in outcomes.event_outcomes(es, h):
        e["within24"] = int(0 < (e["first_h"] or 0) <= 24)
        e["new_within24"] = int(0 < (e["onset_h"] or 0) <= 24)
        data = {k: "" if v is None else str(v) for k, v in e.items()}
        i = e["start_h"]
        rc.long_detail(data, i, i + 32, "試験", h[0, :, 2])
        with pytest.raises(ValueError):
            rc.long_detail({**data, "hits": "999"}, i, i + 32, "試験", h[0, :, 2])
