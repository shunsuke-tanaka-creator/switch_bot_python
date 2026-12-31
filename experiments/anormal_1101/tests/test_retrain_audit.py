"""Smoke checks for reproducing fits without access to a study's other directories."""

import numpy as np
import pytest

from experiments.anormal_1101.common import PREFIX, VERSION, digest, write_json
from experiments.anormal_1101.retrain_audit import compare_arrays, inputs


def test_only_prefix_files_are_reused_and_every_lock_is_local(tmp_path):
    root, copy = (tmp_path / k for k in ("original", "new"))
    for year in PREFIX:
        (root / "corpus" / VERSION / year).mkdir(parents=True)
    write_json(root / "corpus" / VERSION / "prefix.json", {})
    for name in ("features", "rhythm"):
        d = root / name / VERSION / "prefix" / "observed"
        d.mkdir(parents=True)
        (d / "lock").touch()
        (d / "example").write_text("x")
        write_json(d / "manifest.json", {"files": {"example": digest(d / "example")}})
    for run in range(2):
        inputs(root, copy)
        p = copy / "rhythm" / VERSION / "prefix" / "observed"
        assert (p / "example").read_text() == "x"
        assert not (p / "lock").exists()
        assert not (copy / "runs").exists()
        assert not (copy / "corpus" / VERSION / "test").exists()
    with pytest.raises(ValueError, match="independent"):
        inputs(root, root / "inside")


def test_checks_numeric_values_and_preserves_identity_keys():
    a = {"values": np.array([1.5, 1.75]), "keys": np.array(["aa", "bb"])}
    assert compare_arrays(a, a) == {"equal": True, "max_abs": 0}
    b = {**a, "values": np.array([1.75, 1.5])}
    assert compare_arrays(a, b) == {"equal": False, "max_abs": 0.25}
    b = {**a, "keys": a["keys"][::-1]}
    assert not compare_arrays(a, b)["equal"]
    with pytest.raises(ValueError, match="Nonfinite"):
        compare_arrays(a, {**a, "values": np.array([1.5, np.nan])})
    with pytest.raises(ValueError, match="type"):
        compare_arrays(a, {**a, "values": a["values"].astype("float32")})
