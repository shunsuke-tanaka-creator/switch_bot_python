import csv

import pytest

from experiments.anormal_1101.development_profile import ARCHIVE, assemble, profile, transitions


def archived_rows():
    with ARCHIVE.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_metric_specific_controls_and_lower_is_better():
    cells = assemble(archived_rows(), 25)
    rows = {(r["group"], r["metric"]): r for r in profile(cells)}
    both = rows["tapered_pooled", "long"]
    assert (both["better"], both["total"], both["tied"]) == (11, 11, 0)
    assert both["mean"] == pytest.approx(2.25948818)
    assert rows["tapered_pooled", "any_fpr"]["better"] == 10
    assert rows["tapered_pooled", "behavior"]["better"] == 3
    assert rows["uniform_direct", "long"]["better"] == 4
    assert rows["all", "long"]["mean"] == pytest.approx(0.72657619)
    assert rows["all", "mae"]["unit"] == "scale"
    # For r09 the method with best activity agreement differs from the
    # method with best Macro-F1. The auxiliary gap must reflect that.
    assert rows["tapered_direct", "behavior"]["mean"] == pytest.approx(-0.67658999)


def test_same_method_changes_keep_error_signs_and_do_not_mix_controls():
    cells = assemble(archived_rows(), 25)
    rows = {(r["after"], r["method"]): r for r in transitions(cells)}
    assert len(rows) == 9
    assert rows["r10", "independent"]["any_fpr"] == pytest.approx(-5.647, abs=0.0005)
    assert rows["r17", "shared"]["long"] == pytest.approx(7.268, abs=0.0005)
    assert rows["r17", "independent"]["long"] == pytest.approx(3.676, abs=0.0005)


def test_only_the_predefined_development_rows_enter_the_profile():
    rows = archived_rows()
    expected = assemble([r for r in rows if r["variant"].startswith("r")], 25)
    assert assemble(reversed(rows), 25) == expected


@pytest.mark.parametrize("method", ["single", "shared", "independent"])
def test_reject_cherry_picked_seed_and_incomplete_or_inconsistent_prefix(method):
    # After sealing, the export also includes a00–a12 before r00. Corrupt
    # a specific in-scope trial, regardless of its position in the CSV.
    rows = archived_rows()
    row = next(r for r in rows if r["variant"] == "r00" and r["method"] == method)
    rest = [r for r in rows if r is not row]
    with pytest.raises(ValueError, match="Missing"):
        assemble(rest, 25)
    with pytest.raises(ValueError, match="Unexpected"):
        assemble([*rows, row], 25)
    for change in (dict(n="1", seeds="37"), dict(dev="0.39"), dict(any_fpr="nan")):
        with pytest.raises(ValueError):
            assemble([dict(row, **change), *rest], 25)
