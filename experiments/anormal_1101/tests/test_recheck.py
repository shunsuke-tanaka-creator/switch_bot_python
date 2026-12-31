import itertools

import numpy as np
import pytest

from experiments.anormal_1101 import recheck
from experiments.anormal_1101.common import PROTOCOL
from experiments.anormal_1101.uncertainty import comparisons


def test_csv_recomputation_and_direct_bootstrap_agree_with_matrix_calculation():
    people, seeds, clocks = PROTOCOL["participants"], PROTOCOL["locked_seeds"], PROTOCOL["horizons"]
    records = []
    rng = np.random.default_rng(728)
    for method in recheck.METHODS:
        for s, p, h in itertools.product([0] if method == "weekday" else seeds, people, clocks):
            pos, neg = 120, 8640
            tp = int(rng.integers(pos))
            fp = int(rng.integers(pos * 3))
            records.append(
                dict(method=method, seed=s, person=p, horizon=h, tp=tp, fp=fp, fn=pos - tp, tn=neg - fp)
            )
    grid = recheck.from_individuals(records, PROTOCOL)
    controls = grid[3]
    assert np.all(controls == controls[:1])
    n = 321
    summary = comparisons(grid[:, :, :, None, :, :], replicates=n)
    protocol = dict(PROTOCOL, bootstrap=dict(PROTOCOL["bootstrap"], replicates=n))
    values = recheck.rates(grid)
    a, b = recheck.resample(values, protocol)
    point, draws = map(recheck.contrasts, (a, b))
    for row in summary:
        if row["scope"] != "macro":
            continue
        key = row["contrast"]
        np.testing.assert_allclose(
            [point[key], *np.percentile(draws[key], [2.5, 97.5])],
            [row["estimate"], row["lo"], row["hi"]],
            atol=1e-13,
            rtol=0,
        )
    assert len(recheck.influence(values, protocol)) == len(seeds) + len(people)
    with pytest.raises(ValueError, match="Missing"):
        recheck.from_individuals(records[1:], protocol)
    with pytest.raises(ValueError, match="Duplicate"):
        recheck.from_individuals([*records, records[-1]], protocol)
    records[0]["tp"] += 1
    records[0]["fp"] -= 1
    with pytest.raises(ValueError):
        recheck.from_individuals(records, protocol)
