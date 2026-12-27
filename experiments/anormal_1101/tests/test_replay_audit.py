import pytest

from experiments.anormal_1101.replay_audit import compare, table_digest


def test_volatile_fields_do_not_hide_changes_in_outcomes(tmp_path):
    path = tmp_path / "all_runs.csv"
    head = "macro,infer_s,with_maps_s,us_per_hour,train_s\n"
    path.write_text(head + "0.040001,13,14,90,254\n")
    expected = table_digest(path)
    path.write_text(head + "0.040001,11,19,77,254\n")
    assert table_digest(path) == expected
    path.write_text(head + "0.040002,11,19,77,254\n")
    assert table_digest(path) != expected
    path.write_text(head + "0.040001,11,19,77,255\n")
    assert table_digest(path) != expected
    path.write_text(head + "0.040001,11,19,77\n")
    with pytest.raises(ValueError, match="length"):
        table_digest(path)
    path.write_text("infer_s,macro\n12,0.50\n")
    with pytest.raises(ValueError, match="columns"):
        table_digest(path)


def test_all_forecasts_and_examples_must_match():
    sample = dict(
        forecasts={"one.npz": "123"}, scores={"all_runs.csv": "abc"}, selection="lock", examples="234"
    )
    assert compare(sample, sample.copy())["forecast_files"] == 1
    for field, value in (("forecasts", {}), ("scores", {"all_runs.csv": "xxx"}), ("examples", "235")):
        with pytest.raises(ValueError):
            compare(sample, dict(sample, **{field: value}))
