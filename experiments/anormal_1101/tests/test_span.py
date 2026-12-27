import numpy as np
import pytest

from experiments.anormal_1101.rhythm import MEASURES
from experiments.anormal_1101.span import persistence


def test_signed_persistence_is_causal_and_does_not_mix_people():
    n = len(MEASURES)
    a = np.zeros((2, 5, n * 3))
    a[0, :4, 0] = [2, -2, 2, 2]
    a[0, :4, n] = 2
    a[0, :4, 2 * n] = 1
    result = persistence(a, 2)
    assert result["mean_signed_abs"][0, :, 0].tolist() == [2, 0, 0, 2, 2]
    assert result["mean_abs"][0, :, 0].tolist() == [2, 2, 2, 2, 2]
    assert result["sum_over_root_n"][0, :, 0].tolist() == pytest.approx([2, 0, 0, 4 / 2**0.5, 2])
    assert all(not v[1].any() for v in result.values())
    with pytest.raises(ValueError):
        persistence(a, 0)
