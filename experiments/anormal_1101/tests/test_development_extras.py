import json
from pathlib import Path

import numpy as np
import pytest

from experiments.anormal_1101 import development_extras as pack
from experiments.anormal_1101 import extras_audit as audit
from experiments.anormal_1101.common import digest
from experiments.anormal_1101.confirmation import summary


def test_explicit_roster_is_checked_before_opening(tmp_path):
    path = tmp_path / "file.npz"
    path.write_bytes(b"example")
    proof = {path.name: digest(path)}
    assert pack.checked(tmp_path, proof, [path.name]) == [path]
    with pytest.raises(ValueError, match="missing"):
        pack.checked(tmp_path, {"../unknown": "x"}, [path.name])
    path.write_bytes(b"different")
    with pytest.raises(ValueError, match="Checksum"):
        pack.checked(tmp_path, proof, [path.name])


def test_fresh_replay_must_be_independent_and_exact(tmp_path, monkeypatch):
    original = tmp_path / "orig"
    replay = tmp_path / "new"
    for p in (original, replay):
        p.mkdir()
        (p / "seeds.csv").write_bytes(b"method\n")
    src = original / "seeds.csv"
    monkeypatch.setattr(pack, "inventory", lambda *_: {"h1/seeds.csv": src})
    marker = tmp_path / "verify.json"
    with pytest.raises(ValueError, match="different working"):
        pack.compare(original, original, original, marker)
    pack.compare(original, replay, replay, marker)
    assert json.loads(marker.read_text())["identical_files"]["h1"] == 1
    (replay / "seeds.csv").write_bytes(b"changed")
    with pytest.raises(ArithmeticError, match="Different"):
        pack.compare(original, replay, replay, marker)


def test_resampling_matches_seed_and_participant_units():
    w = audit.weights()
    np.testing.assert_allclose(w.sum(1), 1)
    rng = np.random.default_rng(83771)
    p = summary.draw_weights(rng, 12, 5000)
    s = summary.draw_weights(rng, 7, 5000)
    np.testing.assert_allclose(w[1:].reshape(-1, 7, 12), p[:, None] * s[:, :, None])


def test_new_alert_is_distinct_from_continuing_alarm():
    y = np.zeros((2, 50, 3), bool)
    y[:, 1:40, 2] = True
    hit = np.zeros_like(y)
    hit[0, :30, 2] = True
    hit[1, 25:30, 2] = True
    events = [(0, 1, 40), (1, 1, 40)]
    score, delays = audit.measure(y, hit, events)
    np.testing.assert_allclose(delays, [13, 0.5, 0, 0.5])
    assert score[0, 4] == pytest.approx(1 / 11)
    hit[0, 15, 2] = False
    hit[1] = False
    _, delays = audit.measure(y, hit, events)
    np.testing.assert_allclose(delays, [20, 0.5, 0.5, 0.5])


def test_published_confirmation_counts_and_intervals():
    audit.confirmations(
        Path(audit.__file__).parent / "reports/confirmation", audit.weights()
    )
