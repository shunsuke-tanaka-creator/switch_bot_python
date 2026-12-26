"""Selection, sampling units and test-year isolation."""

import numpy as np
import pytest

from experiments.anormal_1101.common import PROTOCOL, write_json
from experiments.anormal_1101.freeze import choices, official_jobs, runs_for
from experiments.anormal_1101.inference import CASES, cases
from experiments.anormal_1101.network import MODES
from experiments.anormal_1101.trial import experiment_folder
from experiments.anormal_1101.uncertainty import (
    block_weights,
    bootstrap,
    comparisons,
    draw_weights,
    f1_values,
    paired_effect,
)


def toy_counts():
    rng = np.random.default_rng(2)
    counts = rng.integers(0, 7, (4, 7, 12, 42, 3, 4))
    counts[3] = counts[3, :1]
    return counts


@pytest.mark.parametrize("block", [False, True])
def test_paired_bootstrap_and_maximum_comparator(block):
    counts = toy_counts()
    point, draws = bootstrap(counts, block=block, replicates=383)
    np.testing.assert_allclose(point, f1_values(counts.sum(3)).mean((1, 2)))
    assert draws.shape == (383, 4, 3)
    noise = draws.mean(-1)
    gap = noise[:, 2] - noise[:, [0, 1, 3]].max(-1)
    rows = comparisons(counts, block=block, replicates=383)
    best = next(r for r in rows if r["scope"] == "macro" and r["contrast"] == "independent-best")
    np.testing.assert_allclose([best["lo"], best["hi"]], np.quantile(gap, [0.025, 0.975]))
    assert sum(r["seeds"] == 1 for r in rows) == 4
    identical = np.broadcast_to(counts[3], counts.shape)
    identical_ci = comparisons(identical, block=block, replicates=50)
    assert all(v[k] == 0 for v in identical_ci if "-" in v["contrast"] for k in ("estimate", "lo", "hi"))
    with pytest.raises(ValueError):
        counts[3, 3, 3, 3, 0, 0] += 1
        comparisons(counts, block=block, replicates=10)


def test_block_size_and_seed_units():
    rng = np.random.default_rng(50)
    p = draw_weights(rng, 12, 100)
    np.testing.assert_allclose(p.sum(1), 1)
    weights = block_weights(rng, 365, 100)
    np.testing.assert_array_equal(weights.sum(1), 365)
    assert (weights == 0).any()
    count = toy_counts()
    result = paired_effect(count[1], count[1], replicates=200)
    assert result["difference"] == result["lo"] == result["hi"] == 0


def test_choice_is_per_method_from_development_only(tmp_path):
    grid = {}
    for j, method in enumerate(MODES):
        grid[method] = ["a", "b", "c"]
        for k, name in enumerate(grid[method]):
            for seed in runs_for(method):
                path = experiment_folder(tmp_path, name, method, seed)
                write_json(
                    path / "result.json",
                    dict(
                        method=method,
                        variant=name,
                        seed=seed,
                        dev=dict(macro=float(k == j % 3)),
                        parameters=1000 + j,
                        train_s=3,
                    ),
                )
    winners, table, size = choices(tmp_path, grid)
    assert size < 1.05
    assert list(winners.values()) == ["a", "b", "c", "a"]
    assert all(rows[0]["mean_dev"] == 1 for rows in table.values())
    with pytest.raises(ValueError):
        choices(tmp_path, dict(grid, single=["a"]))
    jobs = official_jobs(
        winners, {"design": [dict(method="single", variant="a"), dict(method="independent", variant="a")]}
    )
    assert len(jobs) == 3 * len(PROTOCOL["locked_seeds"]) + 1 + 3
    assert len([j for j in jobs if j["groups"] == ["primary", "design"]]) == 3
    assert all(len(cases(j)) == (len(CASES) if "primary" in j["groups"] else 1) for j in jobs)
