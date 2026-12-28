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


def test_reject_cherry_picked_seed_and_incomplete_or_inconsistent_prefix():
    rows = archived_rows()
    with pytest.raises(ValueError, match="Missing"):
        assemble(rows[1:], 25)
    with pytest.raises(ValueError, match="Unexpected"):
        assemble([*rows, rows[0]], 25)
    for change in (dict(n="1", seeds="37"), dict(dev="0.39"), dict(any_fpr="nan")):
        with pytest.raises(ValueError):
            assemble([dict(rows[0], **change), *rows[1:]], 25)
