"""Test the offline viewer on small numeric fixtures, without acquiring evaluation inputs."""

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.anormal_1101.cadence import panel
from experiments.anormal_1101.cadence import recheck as rc


def test_interval_precision_and_missing_bounds():
    values = {
        ("x", k): {"estimate": 0.4, "lo": 0.22, "hi": 0.55, "seed_sd": ""}
        for k in rc.METRICS
    }
    assert panel.unit(values.copy(), ("x",)) == [[0.4, 0.22, 0.55, None]] * 11
    assert panel.unit(values.copy(), ("x",), effect=True) == [[0.4, 0.22, 0.55]] * 11
    values["x", "within24"]["hi"] = -1
    with pytest.raises(ValueError):
        panel.unit(values, ("x",))


def test_seeds_averaged_per_person_and_no_subject_lost(monkeypatch):
    monkeypatch.setattr(rc, "PEOPLE", ("1101", "1102"))
    monkeypatch.setattr(rc, "SEEDS", (37, 73))
    rows = {
        ("single", str(seed), pid): {
            "pattern": "regular",
            **dict.fromkeys(rc.METRICS, 0.2 * (s + p)),
        }
        for p, pid in enumerate(rc.PEOPLE)
        for s, seed in enumerate(rc.SEEDS)
    }
    patterns = {}
    agg = [[0.2]] * len(rc.METRICS)
    result = panel.participants(rows.copy(), (), "single", agg, patterns)
    np.testing.assert_allclose(result, [[0.1] * 11, [0.3] * 11])
    assert patterns == {"1101": "regular", "1102": "regular"}
    with pytest.raises(AssertionError):
        panel.participants(rows.copy(), (), "single", [[0.37]] * 11, patterns)
    rows["single", "73", "1101"]["pattern"] = "shift"
    with pytest.raises(ValueError):
        panel.participants(rows, (), "single", agg, patterns)


def test_readouts_share_exact_auxiliary_denominators(monkeypatch):
    monkeypatch.setattr(rc, "SEEDS", (37, 73))
    rows = {
        (m, str(seed)): dict.fromkeys(panel.AUX, "3")
        for m in rc.METHODS
        for seed in rc.seed_list(m)
    }
    assert panel.auxiliary(rows.copy(), ()) == [[3.0] * 7] * 4
    rows["weekday", "0"]["behavior_n"] = "1"
    with pytest.raises(ValueError):
        panel.auxiliary(rows, ())


def test_panel_has_no_remote_dependency_and_json_cannot_escape():
    template = Path(panel.__file__).with_name("panel.html.in")
    data = {"field": "</script><script>test</script>"}
    result = panel.render(data, template)
    assert "https://" not in result and "http://" not in result
    part = result.split('<script id="data" type="application/json">')[1].split(
        "</script>"
    )[0]
    assert json.loads(part) == data
    assert "%%RESULTS%%" not in result
    with pytest.raises(ValueError):
        panel.render({"bad": float("nan")}, template)


def test_table_reduction_does_not_treat_no_support_as_success(monkeypatch, tmp_path):
    import csv

    from experiments.anormal_1101.cadence import publication as pub

    monkeypatch.setattr(rc, "PEOPLE", ("1", "2", "3"))
    monkeypatch.setattr(rc, "SEEDS", (1, 2))
    monkeypatch.setattr(rc, "ARMS", ("a",))
    monkeypatch.setattr(rc, "REGIMES", ("b",))
    monkeypatch.setattr(rc, "RULES", ("c",))
    monkeypatch.setattr(rc, "PATHS", ("d",))
    case = ("a", "d", "b")
    aux = {}
    events = {}
    for m in rc.METHODS:
        for seed in rc.seed_list(m):
            key = (*case, m, str(seed))
            aux[key] = dict.fromkeys(pub.SIDE, "3")
            for j, pid in enumerate(rc.PEOPLE):
                events[(*case, "c", m, str(seed), pid)] = {
                    "assessable": "1" if j < 2 else "0",
                    "recovery_d": "7" if j == 0 else "",
                    "capped_d": ("7", "28", "")[j],
                    "base_fpr": "0.3" if j < 2 else "",
                    "week_one_fpr": "0.1",
                    "week_four_fpr": "",
                }
    tables = {
        "coverage.csv": {
            (*case, pid): dict.fromkeys(pub.COUNTS, "4") for pid in rc.PEOPLE
        },
        "adaptation.csv": events,
        "auxiliary.csv": aux,
    }
    monkeypatch.setattr(rc, "table", lambda root, name, keys: tables[name])
    pub.ancillary(None, tmp_path)
    with (tmp_path / "additional_outputs.csv").open(encoding="utf-8") as f:
        results = list(csv.DictReader(f))
    assert len(results) == 4
    for row in results:
        assert float(row["assessable_people"]) == 2
        assert float(row["recovered_fraction"]) == 0.5
        assert float(row["capped_d"]) == 17.5
        assert row["week_four_fpr"] == ""
    with (tmp_path / "coverage_totals.csv").open(encoding="utf-8") as f:
        assert next(csv.DictReader(f))["displayed"] == "12"
