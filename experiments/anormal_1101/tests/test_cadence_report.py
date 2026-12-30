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


def test_k1_manuscript_tables_and_diagnostic_points_match_replay():
    tex = (HERE / "docs/thesis-k1.tex").read_text(encoding="utf-8")
    methods = {
        "single": "単一LSTM",
        "shared": "三階層・共有",
        "independent": "三階層・独立",
        "weekday": "曜日・時刻統計",
    }
    intervals = {
        (r["arm"], r["rule"], r["method"], r["metric"]): r
        for r in records("intervals")
        if r["part"] == "test" and r["regime"] == "changing"
    }
    effects = {
        r["method"]: r
        for r in records("effects")
        if (
            r["arm"],
            r["part"],
            r["regime"],
            r["rule"],
            r["axis"],
            r["reference"],
            r["metric"],
        )
        == ("varied", "test", "changing", "multi", "arm", "dense", "macro")
    }

    def estimate(arm, method, metric="macro", rule="multi"):
        return float(intervals[arm, rule, method, metric]["estimate"])

    for method, name in methods.items():
        r = intervals["timely", "multi", method, "macro"]
        sd = f"{float(r['seed_sd']):.4f}" if r["seed_sd"] else "---"
        parts = [
            name,
            f"{float(r['estimate']):.4f}",
            f"{float(r['lo']):.4f}～{float(r['hi']):.4f}",
            sd,
            *(
                f"{estimate('timely', method, k):.4f}"
                for k in ("short", "medium", "long")
            ),
        ]
        assert tex.count(" & ".join(parts) + r"\\") == 1
        effect = effects[method]
        low, high = (estimate(arm, method) for arm in ("dense", "varied"))
        assert high - low == pytest.approx(float(effect["estimate"]), abs=1e-12)
        parts = [
            name,
            f"{low:.4f}",
            f"{high:.4f}",
            f"$+{(high - low) * 100:.2f}$",
            f"$+{float(effect['lo']) * 100:.2f}$～$+{float(effect['hi']) * 100:.2f}$",
        ]
        assert tex.count(" & ".join(parts) + r"\\") == 1
        assert f"{estimate('timely', method, 'any_fpr') * 100:.2f}\\%" in tex
    for rule in ("raw", "multi"):
        for metric in ("capped_h", "new_within24"):
            value = estimate("timely", "independent", metric, rule)
            assert (
                f"{value:.2f}時間" if metric == "capped_h" else f"{value * 100:.2f}\\%"
            ) in tex
    points = [
        r
        for r in records("diagnostics/switches")
        if (r["part"], r["method"], r["rule"], r["group"])
        == ("test", "independent", "multi", "elapsed")
        and r["arm"] in ("dense", "varied")
        and r["level"] in ("days_1_2", "days_8_28")
    ]
    assert len(points) == 4
    assert all(f"{float(r['changing_any_fpr']) * 100:.2f}\\%" in tex for r in points)
    assert all(
        (HERE / f"reports/cadence/{stem}.png").is_file()
        and f"{{\\anormalkfigroot/{stem}}}" in tex
        for stem in ("k1-frequency", "k1-readout")
    )
