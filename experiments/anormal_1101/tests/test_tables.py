from pathlib import Path

import pytest

from experiments.anormal_1101.tables import export, sources


def test_review_table_coverage_keeps_raw_data_out(tmp_path):
    mapping = dict(sources(tmp_path))
    dests = set(mapping.values())
    assert len(dests) == len(mapping)
    assert {p.suffix for p in dests} == {".json", ".csv"}
    assert {p.parent for p in dests} == {Path(k) for k in ("evaluation", "development", "prefix", "final")}
    assert Path("evaluation/person_counts.csv") in dests
    assert Path("evaluation/state_effects.csv") in dests
    assert Path("evaluation/intervals.csv") in dests
    assert Path("evaluation/examples.csv") in dests
    assert Path("evaluation/warm.csv") in dests
    assert Path("development/attempts.csv") in dests
    (tmp_path / "keep.md").write_text("keep")
    with pytest.raises(FileExistsError):
        export(tmp_path / "data", tmp_path)
    assert (tmp_path / "keep.md").read_text() == "keep"
