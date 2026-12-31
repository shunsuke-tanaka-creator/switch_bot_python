import json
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


def test_model_bundle_has_a_portable_audit_record_and_checks_it_on_reuse(tmp_path, monkeypatch):
    from experiments.anormal_1101 import replay_audit

    expected = dict(selection="lock", forecasts={"a.npz": "b"}, scores={"f.csv": "c"})
    monkeypatch.setattr(replay_audit, "snapshot", lambda root: expected)
    item = tmp_path / "selection.json"
    item.write_text("{}")
    inputs = {"selection.json": item}
    output = tmp_path / "models.zip"
    assert release.write_models(output, inputs, tmp_path) == 2
    assert list(inputs) == ["selection.json"]
    checksum = digest(output)
    with zipfile.ZipFile(output) as bundle:
        record = json.loads(bundle.read("replay-reference.json"))
        assert record == expected
        assert b"  replay-reference.json\n" in bundle.read("models.SHA256SUMS")
    assert not (tmp_path / "replay-reference.json").exists()
    release.write_models(output, inputs, tmp_path)
    expected["selection"] = "changed"
    with pytest.raises(ValueError):
        release.write_models(output, inputs, tmp_path)
    assert digest(output) == checksum


def test_study_contains_the_graph_referenced_by_the_development_report():
    charts = release.HERE / "reports" / "figures"
    assert charts / "development-39.svg" in release.tree(charts, release.CODE_SUFFIXES)

def test_development_bundle_never_collects_a_final_year_or_local_replay(tmp_path, monkeypatch):
    from experiments.anormal_1101.common import VERSION, corpus, read_json, write_json

    pid = "1101"
    monkeypatch.setattr(release, "PEOPLE", (pid,))
    source = read_json(release.HERE / "docs" / "generator-lock.json")["code"]
    index = {}
    for year in ("2031", "2032", "2033"):
        folder = corpus(tmp_path, pid, year)
        folder.mkdir(parents=True)
        files = {}
        for member in ("stream.npz", "answers.npz", "truth.npz", "episodes.json"):
            dest = folder / member
            dest.write_bytes(b"test")
            files[member] = digest(dest)
        manifest = folder / "manifest.json"
        write_json(manifest, dict(source=source, files=files))
        index[str(manifest.relative_to(tmp_path))] = digest(manifest)
    prefix = tmp_path / "corpus" / VERSION / "prefix.json"
    write_json(prefix, index)
    write_json(tmp_path / "checks/prefix/summary.json", {"status": "passed"})
    write_json(tmp_path / "replay/replies.json", {"no": "export"})
    write_json(tmp_path / "corpus" / VERSION / "final.json", {"test": "excluded"})
    vectors = tmp_path / "vectors" / VERSION / "prefix.npz"
    vectors.parent.mkdir(parents=True)
    vectors.write_bytes(b"sentences")
    write_json(vectors.with_suffix(".json"), dict(data=digest(prefix), sha256=digest(vectors)))
    members = release.data_members(tmp_path, prefix_only=True)
    assert "READ-DATA.md" in members and "reference/daybook.py" in members
    assert sum(k.endswith("/stream.npz") for k in members) == 3
    assert not any("final.json" in f or "replay/" in f for f in members)
    vectors.write_bytes(b"incorrect")
    with pytest.raises(ValueError, match="Vector cache"):
        release.data_members(tmp_path, prefix_only=True)
