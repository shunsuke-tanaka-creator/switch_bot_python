import numpy as np
import pytest

from experiments.anormal_1101.history import WEEK, WIDTH, compare, periods


@pytest.mark.parametrize("gap", [1, 5, 49])
def test_window_excludes_all_recent_events_and_selects_only_matched_hours(gap):
    latest = 56 * WEEK
    x = np.zeros((6, latest + 1), bool)
    x[0, latest] = True
    x[1, latest - WIDTH + 1] = True
    x[2, latest - 7 * WEEK - gap * WEEK] = True
    x[3, latest - 7 * WEEK - gap * WEEK + 1] = True
    x[4, latest - max(4, gap) * WEEK] = True
    x[5, latest - WIDTH] = True
    with_past, clear = periods(x, 1, gap)
    assert with_past[:, 0].tolist() == [False, False, True, False, True, gap == 1]
    assert clear[:, 0].tolist() == [False, False, False, True, False, gap != 1]
    with pytest.raises(ValueError):
        periods(x[:, -52:], 1, gap)


def test_masks_have_no_future_access_and_match_explicit_hour_indexing():
    rng = np.random.default_rng(35)
    x = np.zeros((12, 12000), bool)
    x[rng.integers(12, size=64), rng.integers(12000, size=64)] = True
    for lag in [1, 5, 49]:
        observed = periods(x, 2400, lag)
        for t in (9600, 9904, 11999):
            past, clean = periods(x[:, : t + 1], 1, lag)
            selected = x[:, t - WEEK * np.arange(lag, lag + 8)].any(1)
            eligible = ~x[:, t - 671 : t + 1].any(1)
            np.testing.assert_array_equal(past[:, 0], selected & eligible)
            np.testing.assert_array_equal(clean[:, 0], ~selected & eligible)
            np.testing.assert_array_equal(observed[0][:, t - 9600], past[:, 0])
            np.testing.assert_array_equal(observed[1][:, t - 9600], clean[:, 0])


def test_matched_contrast_excludes_unsupported_people_and_averages_people_before_pooling():
    present = np.array([[1, 0, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]], bool)
    y = np.array([[[1, 0, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1]]], bool)
    base = np.array([[[0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]]], bool)
    record, people = compare((present, ~present), y, base)
    assert record["people"] == 2
    assert not people[2]["paired"]
    assert record["past_hours"] == record["clear_hours"] == 4
    assert record["rate_past"] == 0.5
    assert record["reference_clear"] == pytest.approx(1 / 6)
    assert record["effect"] == pytest.approx(0.5)
    assert record["lo"] == pytest.approx(-1 / 3)
    assert record["hi"] == pytest.approx(4 / 3)
    assert compare((present, ~present), np.repeat(y, 2, 0), np.repeat(base, 2, 0))[0][
        "effect"
    ] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        compare((present, present), y, base)
    row, _ = compare((present, np.zeros_like(present)), y, base)
    assert row["people"] == 0 and row["effect"] is None and row["hi"] is None
