"""Incomplete, omitted and reserved-seed trials cannot pass for a selection."""

import pytest

from experiments.anormal_1101.common import PROTOCOL
from experiments.anormal_1101.ledger import (
    MEASURES,
    audit_selection,
    summarize_development,
)
from experiments.anormal_1101.network import MODES


def _rows():
    return [
        dict(
            name="baseline",
            method=method,
            seed=seed,
            status="done",
            params=123,
            **dict.fromkeys(MEASURES, 0.5),
        )
        for method in MODES
        for seed in ([0] if method == "weekday" else PROTOCOL["development_seeds"])
    ]


def test_only_development_seeds_count_toward_the_selection():
    rows = _rows()
    rows.append(dict(rows[0], seed=211, dev=1.0))
    rows.append(dict(rows[0], name="crash", status="incomplete"))
    table = list(summarize_development(rows))
    assert len(table) == 4 and all(r["dev"] == 0.5 and r["complete"] for r in table)
    stat = next(r for r in table if r["method"] == "weekday")
    assert stat["n"] == 1 and stat["dev_sd"] is None
    with pytest.raises(ValueError, match="Duplicate"):
        list(summarize_development(rows + [rows[0]]))


def test_complete_contenders_cannot_disappear_from_the_ranking():
    plan = {"eligible": {k: ["baseline"] for k in MODES}, "ablations": {}}
    rows = _rows()
    audit_selection(rows, plan, {})
    with pytest.raises(ValueError, match="Missing"):
        audit_selection(rows[1:], plan, {})
    with pytest.raises(ValueError, match="Incomplete"):
        list(summarize_development(rows[1:], plan["eligible"]))
    rows.extend(dict(r, name="removed") for r in rows[:3])
    with pytest.raises(ValueError, match="omitted"):
        audit_selection(rows, plan, {})
    plan["ablations"] = {"leave_out": [dict(variant="removed", method=MODES[0])]}
    audit_selection(rows, plan, {})
    rows.append(dict(rows[0], name="bogus", seed=211))
    with pytest.raises(ValueError, match="losing"):
        audit_selection(rows, plan, {m: "baseline" for m in MODES})


def test_completed_time_is_union_including_neither_gaps_nor_cache():
    from experiments.anormal_1101.ledger import activity

    def row(a, b, status="done"):
        return dict(
            start=f"2030-08-02T{a:02d}:00:00+00:00", end=f"2030-08-02T{b:02d}:00:00+00:00", status=status
        )

    result = activity(
        [
            row(6, 8),
            row(4, 7),
            row(9, 12),
            row(10, 11),
            row(0, 22, "cached"),
            row(8, 9, "failed"),
            dict(status="incomplete"),
        ]
    )
    assert result["done"] == 4 and result["hours"] == 7 and len(result["intervals"]) == 2
    assert activity([row(5, 8), row(8, 10)])["hours"] == 5
    with pytest.raises(ValueError):
        activity([row(6, 4)])
