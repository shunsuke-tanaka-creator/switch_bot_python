from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.anormal_1101 import client_match as match
from experiments.anormal_1101 import client_profile as profile
from experiments.anormal_1101.common import digest, write_json
from experiments.anormal_1101.windows import RANGES


def test_effect_sign_and_matched_denominator():
    cells = {}
    for stage, tp in zip(match.STAGES, [5, 1, 2, 3, 4], strict=True):
        for method in match.MODES:
            for seed in [0] if method == "weekday" else match.SEEDS:
                counts = np.array([tp, 6 - tp, 6 - tp, 12 + tp])
                cells[stage, method, seed] = np.broadcast_to(counts, (4, 3, 3, 4))
    estimates, effects = match.effects(cells)
    assert len(effects) == 6 * 4
    assert all(
        r["estimate"] == 0 for r in estimates if r["contrast"] == "independent-best"
    )
    assert all(
        r["difference"] == pytest.approx(0.5)
        for r in effects
        if (r["after"], r["before"]) == ("retrain", "switch")
    )
    assert all(
        r["difference"] == pytest.approx(-1 / 6)
        for r in effects
        if (r["after"], r["before"]) == ("retrain", "original")
    )


def test_sparse_training_catalog_is_local_and_axis_specific():
    catalog = {p: {"place": {"4": 8}, "task": {"3": 4, "4": 7}} for p in profile.PEOPLE}
    prior = SimpleNamespace(catalog={}, day_counts=None)
    result = profile.with_catalog(prior, catalog)
    np.testing.assert_array_equal(result.day_counts[0], [[8, 0], [4, 7]])
    np.testing.assert_array_equal(result.counts[0], [1, 2])
    assert not prior.catalog and prior.day_counts is None
    assert profile.PAD == 27 * 24


def test_policy_cannot_be_retrained_on_an_opened_year(tmp_path):
    for key in ("selection.json", "corpus/1101-v1/final.json"):
        root = tmp_path / Path(key).stem
        marker = root / key
        marker.parent.mkdir(parents=True)
        marker.touch()
        with pytest.raises(ValueError, match="unopened"):
            match.freeze(root)
    with pytest.raises(ValueError, match="Complete primary"):
        match.run(tmp_path, "test")
    with pytest.raises(ValueError, match="Unknown"):
        match.run(tmp_path, "replication")
    with pytest.raises(ValueError, match="cutoff"):
        profile.make_views(
            tmp_path, "1101", "test", {"endpoint": RANGES["dev"][0]}, None
        )


def test_replay_model_list_contains_a_verified_template_for_each_pair(
    tmp_path, monkeypatch
):
    files = match.portable(tmp_path)
    assert all(p.is_relative_to(tmp_path) for p in files)
    assert len(files) == len(set(files)) == 3 + 2 * 10 * 3
    for f in files:
        f.parent.mkdir(exist_ok=True, parents=True)
        f.write_bytes(b"synthetic")
    monkeypatch.setattr(match, "source", lambda _: {"example": True})
    policy = {
        "code": match.source_digest(match.SOURCE),
        "origin": match.source(tmp_path),
        "files": {str(p.relative_to(tmp_path)): digest(p) for p in files},
        "threshold": {match.name(j): [0.3, 0.3, 0.3] for j in match.work(tmp_path)},
    }
    write_json(tmp_path / match.POLICY, policy)
    assert match.verify_policy(tmp_path) == policy
    files[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checksum"):
        match.verify_policy(tmp_path)
