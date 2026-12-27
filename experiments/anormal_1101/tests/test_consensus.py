import numpy as np
import pytest

from experiments.anormal_1101.consensus import decompose


def test_five_hour_error_partition():
    y = np.array([[True, True, True, True, False]])
    hits = np.array(
        [
            [[[0, 1, 0, 1, 1]], [[0, 1, 0, 0, 1]]],
            [[[0, 1, 0, 0, 0]], [[0, 1, 0, 0, 0]]],
            [[[0, 1, 1, 0, 0]], [[0, 1, 1, 0, 0]]],
        ],
        bool,
    )
    mask = np.ones_like(y)
    result = decompose(y, hits, mask, True)
    assert result["total"] == 4 and result["all_wrong"] == result["all_right"] == 1
    assert result["unstable_seed"] == 1 and result["stable_split"] == 1
    assert result["independent_unique_right"] == 1 and result["single_unique_right"] == 0
    assert result["fraction_common"] == pytest.approx(6 / 15)
    negative = decompose(y, hits, mask, False)
    assert negative["total"] == 1 and negative["single_unique_wrong"] == 1
    assert negative["fraction_common"] == 0 and negative["unstable_seed"] == 0
    assert decompose(y, hits, ~mask, True)["fraction_common"] is None
    with pytest.raises(ValueError):
        decompose(y, hits[:2], mask, True)
