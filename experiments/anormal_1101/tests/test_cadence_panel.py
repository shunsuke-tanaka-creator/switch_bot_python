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
