"""Published descriptive tables must agree with the fixed scoring files."""

import base64
from pathlib import Path

import numpy as np
import pytest

from experiments.anormal_1101.across_people import explorer, identifiers
from experiments.anormal_1101.cohort import summary_tables as s

ROOT = Path(__file__).resolve().parents[1]


def test_recreate_results():
    for label in ["cohort", "sparse_text"]:
        path = ROOT / "reports" / label
        if label == "sparse_text" and not (path / "evaluation").is_dir():
            continue
        version, data = s.load(path / "evaluation")
        assert s.render(version, data) == (path / "TABLES.md").read_text(
            encoding="utf-8"
        )
        intervals = data["intervals"]
        x = next(
            r for r in intervals if r["selected"] == "1" and r["metric"] == "macro"
        )
        x["estimate"] = "0.1"
        with pytest.raises(ValueError, match="over seeds"):
            s.routes(data)


def test_count_all_proposals_for_conditional_accuracy():
    sample = [
        {"n": "120", "shown": "60", "display_acc": ".5", "correct_and_shown": ".25"},
        {"n": "120", "shown": "30", "display_acc": "1", "correct_and_shown": ".25"},
        {"n": "120", "shown": "0", "display_acc": "", "correct_and_shown": "0"},
    ]
    assert s.shown_accuracy(sample) == 2 / 3
    assert s.shown_accuracy(sample[-1:]) is None
    sample[-1]["display_acc"] = "0"
    with pytest.raises(ValueError):
        s.shown_accuracy(sample)
    with pytest.raises(ValueError):
        s.avg([{"x": "42"}, {"x": ""}], "x")


def test_hour_order_profiles_and_html_embedding():
    y = np.zeros((12, 8760, 3), bool)
    y[2, 8739, 1] = True
    y[11, -1, 2] = True
    b = base64.b64decode(explorer.encode(y))
    assert len(b) == 12 * 3 * 1095
    assert b[(2 * 3 + 1) * 1095 + 8739 // 8] == 1 << (8739 % 8)
    assert b[-1] == 128
    assert sum(b) == 128 + (1 << (8739 % 8))
    with pytest.raises(ValueError):
        explorer.encode(y[:1])
    with pytest.raises(ValueError):
        explorer.profile(ROOT / "assets", identifiers("1201-n1"))
    assert len(explorer.profile(ROOT / "cohort", identifiers("1201-n1"))) == 12
    document = explorer.render({"bio": "</script><b>日本語"})
    assert "</script><b>" not in document and "日本語" in document
    assert "@@RECORDS@@" not in document and "default-src 'none'" in document
