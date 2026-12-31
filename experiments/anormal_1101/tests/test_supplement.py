import numpy as np
import pytest

from experiments.anormal_1101.common import PROTOCOL
from experiments.anormal_1101.metrics import summarize
from experiments.anormal_1101.network import MODES
from experiments.anormal_1101.outcomes import stratified
from experiments.anormal_1101.supplement import (
    group_intervals,
    side_components,
    side_intervals,
)
from experiments.anormal_1101.uncertainty import comparisons


def test_side_interval_point_matches_exact_sample_and_subsets_have_own_denominators():
    rng = np.random.default_rng(831)
    seeds = [37, 73, 127]
    n, steps = 5, 96
    y = rng.random((n, steps, 3)) < [0.05, 0.15, 0.22]
    ids = rng.integers(-2, 5, (n, steps, 2))
    ema = rng.integers(0, 6, (n, steps, 2, 5))
    ema[0, :50] = 0
    ema[1, :60, 1] = 0
    true = dict(y=y, ids=ids, ema=ema)
    other, group, answer = {}, {}, {}
    masks = [("total", "all", np.ones((1, steps), bool)), ("pattern", "shift", np.arange(n)[:, None] < 2)]
    for m in MODES:
        for seed in seeds if m != "weekday" else [0]:
            data = dict(
                prob=rng.random(y.shape),
                ids=rng.integers(0, 5, ids.shape),
                ema=rng.random(ema.shape) * 4 + 1,
            )
            flags = data["prob"] >= 0.7
            other[m, seed] = side_components(true, data, flags)
            group[m, seed] = {}
            stratified(y, flags, masks, per_person=group[m, seed])
            answer[m, seed] = summarize(true, data, np.repeat(0.7, 3))
    repeats = 231
    draws = list(side_intervals(other, seeds, repeats))
    for r in draws:
        by_method = {
            m: np.mean([v[r["metric"]] for (method, _), v in answer.items() if method == m]) for m in MODES
        }
        if r["contrast"] in MODES:
            expected = by_method[r["contrast"]]
        else:
            op = min if r["lower_better"] else max
            expected = by_method["independent"] - op(by_method[m] for m in PROTOCOL["controls"])
        assert r["estimate"] == pytest.approx(expected, abs=1e-12)
    intervals = list(group_intervals(group, seeds, repeats))
    raw = np.stack(
        [[group[m, 0 if m == "weekday" else s]["pattern", "shift"][:, :3] for s in seeds] for m in MODES]
    )
    reference = comparisons(raw[:, :, :, None, :, :], replicates=repeats)
    matched = next(r for r in reference if r["scope"] == "macro" and r["contrast"] == "independent-best")
    mark = next(r for r in intervals if r["level"] == "shift" and r["contrast"] == "independent-best")
    assert mark["people"] == 2 and mark["hours"] == 2 * steps
    for k in ("estimate", "lo", "hi"):
        assert mark[k] == pytest.approx(matched[k], abs=1e-12)
    group["independent", 127]["pattern", "shift"][0, 0, 0] += 1
    with pytest.raises(ValueError, match="membership"):
        list(group_intervals(group, seeds, repeats))
