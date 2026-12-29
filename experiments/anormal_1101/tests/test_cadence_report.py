"""Check the published cost formula and all K1 point estimates from Git only."""

import csv
from collections import defaultdict
from statistics import mean

import numpy as np
import pytest

from experiments.anormal_1101 import trial
from experiments.anormal_1101.cadence import costs, recheck
from experiments.anormal_1101.common import HERE, PEOPLE, digest, read_json
from experiments.anormal_1101.network import NEURAL, MultiRate

REPORT = HERE / "reports/cadence"


def records(name):
    with (REPORT / (name + ".csv")).open(encoding="utf-8") as f:
        yield from csv.DictReader(f)


@pytest.mark.parametrize("method", NEURAL)
def test_three_window_costs_agree_with_counting_each_encoder(method):
    cfg, win, _ = trial.materialize_config(read_json(HERE / "recipes/r39.json"), method)
    net = MultiRate(cfg, np.ones((len(PEOPLE), 2, 3), np.int64)).eval()
    base = net.describe(win.steps)
    per_window = costs.encoder_cost({**base, "method": method})
    for days in (2, 7, 28):
        rec = net.describe((12, 24, days))
        assert rec["encoder_mac"] == per_window[f"mac_{days}d"]
    rows = [r for r in records("costs") if r["method"] == method]
    assert len(rows) == 21
    for r in rows:
        assert int(r["mac_three"]) == sum(per_window.values())
        assert int(r["mac_28d"]) == base["encoder_mac"]


def test_k1_public_tables_recover_entire_grid():
    receipt = read_json(REPORT / "manifest.json")
    for name, value in receipt["files"].items():
        if name not in {"events.csv", "adaptation.csv", "people.csv"}:
            assert digest(REPORT / name) == value
    primary = read_json(REPORT / "anchor.json")
    grid = defaultdict(lambda: defaultdict(list))
    for row in records("seeds"):
        key = tuple(row[k] for k in ("arm", "part", "regime", "rule"))
        np.testing.assert_allclose(
            float(row["macro"]),
            mean(float(row[f]) for f in ("short", "medium", "long")),
            rtol=0,
            atol=2e-14,
        )
        for name in recheck.METRICS:
            grid[key, name][row["method"]].append(float(row[name]))
    assert len(grid) == 120 * len(recheck.METRICS)
    for row in records("intervals"):
        key = tuple(row[k] for k in ("arm", "part", "regime", "rule"))
        name, method = row["metric"], row["method"]
        means = {m: mean(v) for m, v in grid[key, name].items()}
        if method in means:
            expected = means[method]
        else:
            assert method == "independent-best"
            ind = means.pop("independent")
            smaller = name in {"any_fpr", "long_fpr", "capped_h", "already_on"}
            expected = ind - (min if smaller else max)(means.values())
            if key == ("timely", "test", "changing", "multi") and name == "macro":
                assert 100 * expected == pytest.approx(primary["point_gap_pp"])
        assert float(row["estimate"]) == pytest.approx(expected, abs=1e-12)
