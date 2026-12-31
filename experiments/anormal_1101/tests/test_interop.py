"""The published keyboard example and both sides of the optional Swift check."""

import csv
import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from experiments.anormal_1101 import client_swift, inspect_input
from experiments.anormal_1101.aggregate import transform
from experiments.anormal_1101.common import HERE, digest, read_json
from experiments.anormal_1101.features import D
from research.data import FEATURES


def test_reproduce_published_vectors_without_subject_answers():
    path = HERE / "reports" / "prefix" / "keyboard" / "inputs.csv"
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * len(FEATURES) == 196
    for i, (clock, cutoff, taps, deletions) in enumerate(
        [("07:00", "08:00", 36, 3), ("20:40", "21:00", 65, 16)]
    ):
        part = rows[i * 98 : (i + 1) * 98]
        assert tuple(r["field"] for r in part) == tuple(FEATURES)
        assert all(
            r["person"] == "1108" and int(r["index"]) == k for k, r in enumerate(part)
        )
        assert {r["start_exclusive"] for r in part} == {f"2033-07-31T{clock}:00+09:00"}
        assert {r["available_at"] for r in part} == {f"2033-07-31T{cutoff}:00+09:00"}
        x = np.array([r["receiver"] for r in part], dtype=np.float32)
        expected = np.array([r["model"] for r in part], dtype=np.float32)
        np.testing.assert_allclose(np.expm1(x[:2]), [taps, deletions], rtol=1e-6)
        np.testing.assert_array_equal(
            [int(r["observed"]) for r in part[:D]], x[D : 2 * D]
        )
        stats = np.array(
            [[r[k] for r in part[:D]] for k in ("center", "scale")], np.float32
        )
        np.testing.assert_allclose(transform(x, stats), expected, rtol=1e-6, atol=1e-5)


def test_inspection_guards_dates_and_times_before_opening_any_input(tmp_path):
    for person, year, minutes in (
        ("1108", 2034, [0]),
        ("1002", 2032, [0]),
        ("001", 2032, [0]),
        ("1101", 2032, []),
        ("1101", 2032, [1]),
        ("1101", 2032, [-5]),
        ("1101", 2033, [1440]),
    ):
        with pytest.raises(ValueError):
            inspect_input.sample(tmp_path, person, date(year, 1, 1), minutes)
    with pytest.raises(ValueError, match="primary"):
        client_swift.run(tmp_path, tmp_path, final=True)


def test_original_swift_sources_and_harness_are_pinned():
    spec = read_json(client_swift.SOURCES)
    files = [str(Path("MozcFlickKeyboard/Shared") / f) for f in client_swift.FILES]
    assert len(set(files)) == 6
    assert all(len(spec["sha256"][f]) == 64 for f in files)
    folder = HERE / "reports" / "prefix" / "keyboard"
    audit, swift = (read_json(folder / name) for name in ("audit.json", "swift.json"))
    assert spec["commit"] == swift["keyboard_commit"] == audit["keyboard_commit"]
    assert swift["harness"] == digest(client_swift.HARNESS)
    assert swift["days"] == audit["audited_days"]
    assert 0 <= swift["typing_scaled_max_error"] <= 1e-5
    assert set(swift["validated"]) == {"session", "research_event", "narrative"}
    assert all(audit["validated_" + key] == n for key, n in swift["validated"].items())


def test_swift_check_recognizes_dropped_packets(tmp_path, monkeypatch):
    counts = {"session": 3, "research_event": 1, "narrative": 1}
    spec = {"commit": "pinned"}
    audit = {"audited_days": 1, **{"validated_" + k: v for k, v in counts.items()}}

    def generate(root, final, file):
        file.write_text("", encoding="utf-8")
        return 1, counts

    monkeypatch.setattr(client_swift, "fixtures", generate)
    reply = {"validated": {**counts, "session": 2}, "typing_scaled_max_error": 1e-6}
    monkeypatch.setattr(
        client_swift.subprocess, "check_output", lambda *a, **kw: json.dumps(reply)
    )
    args = (
        tmp_path,
        False,
        "prefix",
        tmp_path,
        audit,
        spec,
        tmp_path,
        None,
        {},
        "unittest",
    )
    with pytest.raises(ValueError, match="Not all Swift"):
        client_swift._check(*args)
    assert not (tmp_path / "swift.json").exists()
    reply["validated"] = counts
    reply["typing_scaled_max_error"] = 1e-4
    with pytest.raises(ValueError, match="Not all Swift"):
        client_swift._check(*args)
    reply["typing_scaled_max_error"] = 1e-6
    result = client_swift._check(*args)
    assert result == read_json(tmp_path / "swift.json")
