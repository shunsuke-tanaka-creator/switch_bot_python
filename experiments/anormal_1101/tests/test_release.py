import zipfile

import pytest

from experiments.anormal_1101 import release
from experiments.anormal_1101.common import digest


def test_only_declared_members_round_trip_and_changed_sources_do_not_replace_data(tmp_path):
    root = tmp_path / "lab"
    (root / "runs").mkdir(parents=True)
    (root / "replay").mkdir()
    source = root / "runs" / "result.json"
    source.write_text('{"status":"合成"}', encoding="utf-8")
    (root / "runs" / ".hidden.json").write_text("{}")
    (root / "replay" / "answers.json").write_text("{}")
    members = {}
    release.attach(members, root, release.tree(root / "runs", {".json"}))
    assert set(members) == {"runs/result.json"}
    dest = tmp_path / "export.zip"
    release.write_zip(dest, members)
    before = digest(dest)
    release.write_zip(dest, members)
    assert digest(dest) == before
    with zipfile.ZipFile(dest) as z:
        assert z.namelist() == ["runs/result.json", "export.SHA256SUMS"]
        assert z.read("runs/result.json") == source.read_bytes()
    source.write_text('{"changed":true}')
    with pytest.raises(ValueError):
        release.write_zip(dest, members)
    assert digest(dest) == before


def test_membership_validation_and_model_digest(tmp_path):
    leaf = tmp_path / "runs" / "r00" / "weekday" / "s0"
    leaf.mkdir(parents=True)
    for key in ("statistics.npz", "settings.json", "result.json", "support.json"):
        (leaf / key).write_bytes(b"example")
    (leaf / "dev.npz").write_bytes(b"omit")
    lock = dict(
        jobs=[dict(variant="r00", method="weekday", seed=0, groups=["primary"])],
        frozen_files={str(f.relative_to(tmp_path)): digest(f) for f in leaf.iterdir()},
    )
    approved = list(release.selected_weights(tmp_path, lock))
    assert "dev.npz" not in [f.name for f in approved]
    assert len(approved) == 5
    (leaf / "statistics.npz").write_bytes(b"changed")
    with pytest.raises(ValueError):
        list(release.selected_weights(tmp_path, lock))
    with pytest.raises(ValueError):
        release.attach({}, leaf, [leaf / "support.json", leaf / "support.json"])
    with pytest.raises(ValueError):
        release.attach({}, leaf, [leaf / "result.json"], "../bad")


def test_minimal_verification_kit_has_disjoint_paths_and_no_model_or_text(tmp_path):
    paths = list(release.review_files(tmp_path))
    assert len(paths) == len(set(paths))
    assert all(p.parent.name in {"benchmarks", release.VERSION} for p in paths)
    assert {p.name for p in paths if p.suffix != ".csv"} == {"verdict.json", "hourly-test-observed.npz"}
    for required in ("person_counts.csv", "intervals.csv", "primary_runs_mean.csv"):
        assert any(p.name == required for p in paths)
