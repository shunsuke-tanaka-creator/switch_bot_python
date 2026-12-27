"""Dry-run post-processing on small artificial arrays. No generator, real model or study root."""

import csv

import numpy as np

from experiments.anormal_1101 import outcomes, windows
from experiments.anormal_1101.carry import PROBES
from experiments.anormal_1101.common import (
    DEV_END,
    FINALS,
    HOURS,
    PEOPLE,
    PROTOCOL,
    corpus,
    read_json,
    write_json,
)
from experiments.anormal_1101.freeze import official_jobs
from experiments.anormal_1101.inference import CASES, cases, prediction_base
from experiments.anormal_1101.network import MODES
from experiments.anormal_1101.prepare import features_dir
from experiments.anormal_1101.scenario import identity
from experiments.anormal_1101.scoring import compute
from experiments.anormal_1101.trial import experiment_folder


def test_end_to_end_reporting_on_unrelated_toy_arrays(tmp_path, monkeypatch):
    people = PEOPLE[:2]
    seeds = [37, 73]
    days = 90
    n = days * 24
    monkeypatch.setattr(outcomes, "PEOPLE", people)
    monkeypatch.setattr(windows, "PEOPLE", people)
    monkeypatch.setitem(PROTOCOL, "locked_seeds", seeds)
    monkeypatch.setitem(PROTOCOL["bootstrap"], "replicates", 50)
    for part in FINALS:
        monkeypatch.setitem(HOURS, part, n)
        monkeypatch.setitem(windows.RANGES, part, (DEV_END, DEV_END + n))
    catalog = {
        pid: {axis: {identity(pid, axis, i): 20} for axis, i in [("place", 0), ("task", 3)]}
        for pid in people
    }
    write_json(features_dir(tmp_path) / "catalog.json", catalog)
    rng = np.random.default_rng(46463)
    truth = np.zeros((len(people), n, 3), bool)
    for person, pid in enumerate(people):
        for period in ("2031", "2032", *FINALS):
            folder = corpus(tmp_path, pid, period)
            folder.mkdir(parents=True, exist_ok=True)
            np.savez(
                folder / "stream.npz",
                session_bin=np.array([5, 12]),
                end_offset=np.array([45, 45]),
                receipt_lag=np.array([18, 8]),
                text=np.array(
                    ["明日の昼について", "発表の準備をします" if period in FINALS else "待ち合わせ場所"]
                ),
            )
        ledger = []
        family = np.full((n, 3), -1)
        for k, (a, b) in enumerate([(0, 2), (10, 18), (120, 480)]):
            ledger.append(dict(start=a, stop=b, scale=k, name="toy"))
            truth[person, a:b, k] = True
            family[a:b, k] = 0
        for part in FINALS:
            folder = corpus(tmp_path, pid, part)
            write_json(folder / "episodes.json", ledger)
            t = np.arange(n)
            d = np.arange(days)
            np.savez(
                folder / "truth.npz",
                y=truth[person],
                family=family,
                place=np.zeros(n, int),
                task=np.full(n, 3),
                change=np.array(60),
                unobserved=t % 25 == 0,
                uncarried=t % 38 == 0,
                outage=t % 9 == 0,
                month=d // 30 + 1,
                weekday=d % 7,
                planned=d % 17 == 2,
                workday=d % 7 <= 4,
                remote=d % 3 == 0,
                occasion=d % 11 == 0,
                settled=np.zeros(days),
            )
            q = np.arange(6, 66)
            choices = ("", "", identity(pid, "place", 0), identity(pid, "task", 3), "study", "happy")
            np.savez(
                folder / "answers.npz",
                hour=q,
                kind=q % 6,
                shift=np.zeros(len(q), int),
                received_s=np.full(len(q), 4),
                scores=rng.integers(1, 6, (len(q), 5)),
                choice=np.array(choices)[q % 6],
            )
    for part, condition in CASES:
        folder = features_dir(tmp_path, part, condition)
        folder.mkdir(parents=True)
        np.save(folder / "fresh.npy", np.ones((len(people), n), bool))
        np.save(folder / "stress.npy", np.zeros((len(people), n), bool))
        np.save(folder / "visibility.npy", np.ones((len(people), n, 6)))
    jobs = official_jobs(
        {m: "toy" for m in MODES},
        {"state_probe": [dict(method=m, variant="toy", seeds=seeds) for m in ("independent", "shared")]},
    )
    for j in jobs:
        method = j["method"]
        fixed = dict(sha256="toy", threshold=[0.5, 0.5, 0.5])
        j.update(fixed)
        meta = experiment_folder(tmp_path, "toy", method, j["seed"])
        write_json(meta / "result.json", dict(**fixed, train_s=0, calibration_s=0, epoch=1, parameters=1))
        for part, condition in cases(j):
            stem = prediction_base(tmp_path, j, part, condition)
            write_json(
                stem.with_suffix(".json"),
                dict(
                    source=dict(weights="toy"), positions=n * len(people), forward_s=0.1, with_maps_s=0.2
                ),
            )
            labels = np.zeros((len(people), n, 2), int)
            prob = truth.astype(float) if method == "independent" else np.zeros(truth.shape)
            arrays = {}
            if (part, condition) == CASES[0] and "state_probe" in j["groups"]:
                for arm in PROBES:
                    prefix = "carry_" + arm + "_"
                    arrays[prefix + "ids"] = labels
                    arrays[prefix + "prob"] = np.zeros_like(prob) if arm == "all" else prob
                    arrays[prefix + "ema"] = np.full((len(people), n, 2, 5), 3.0)
            np.savez(
                stem.with_suffix(".npz"),
                **arrays,
                prob=prob,
                ids=labels,
                candidate=labels,
                display=labels,
                ema=np.full((len(people), n, 2, 5), 3.0),
                fresh=labels[:, :, 0] == 0,
                weather=labels[:, :, 0],
            )
    plan = dict(
        contrasts=[
            dict(name="matched", seeds=seeds, full=["independent", "toy"], reduced=["shared", "toy"])
        ]
    )
    report = tmp_path / "toy_report"
    report.mkdir()
    compute(tmp_path, report, dict(jobs=jobs, plan=plan))
    verdict = read_json(report / "verdict.json")
    assert verdict["difference"] == 1 and verdict["target_lower"]
    with (report / "primary_runs_mean.csv").open() as f:
        table = list(csv.DictReader(f))
    assert len(table) == len(MODES) * len(CASES)
    assert all(float(row["macro"]) == int(row["method"] == "independent") for row in table)
    assert all(int(row["runs"]) == 1 for row in table if row["method"] == "weekday")
    with (report / "contrasts.csv").open() as f:
        assert float(next(csv.DictReader(f))["difference"]) == 1
    with (report / "missing_effects.csv").open() as f:
        assert all(float(row["difference"]) == 0 for row in csv.DictReader(f))
    with (report / "identity_switch_mean.csv").open() as f:
        rows = list(csv.DictReader(f))
        assert len(rows) == len(MODES) * len(CASES) * 2 and all(float(r["switches"]) == 0 for r in rows)
    with (report / "state_effects.csv").open() as f:
        rows = list(csv.DictReader(f))
        assert len(rows) == 2 * len(PROBES)
        for row in rows:
            expected = -1 if row["method"] == "independent" and row["state"] == "all" else 0
            assert float(row["difference"]) == float(row["lo"]) == float(row["hi"]) == expected
    for name, k in (("state_switches_mean", 2), ("state_runs_mean", 1), ("state_latency_mean", 3)):
        with (report / (name + ".csv")).open() as f:
            rows = list(csv.DictReader(f))
            assert len(rows) == 2 * (len(PROBES) + 1) * k
            assert all(float(r["runs"]) == len(seeds) for r in rows)
    from experiments.anormal_1101.recheck import hourly_counts

    for part, condition in CASES:
        archive = report / f"hourly-{part}-{condition}.npz"
        grid = hourly_counts(archive, dict(PROTOCOL, participants=list(people)), n)
        assert grid.shape == (4, 2, 2, 3, 4)
        assert (grid[2, :, :, 0, 0] == 2).all() and (grid[1, :, :, 0, 2] == 2).all()
        with np.load(archive, allow_pickle=False) as z:
            assert z["fired"].shape == (7, 2, n, 3)
            assert z["threshold"].shape == (7, 3)
            assert len(set(z["probability_sha256"])) == 2
