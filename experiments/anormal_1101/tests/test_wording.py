import numpy as np
import pytest

from experiments.anormal_1101.wording import maximum_overlap, messages


def test_overlap_counts_unknown_characters_and_does_not_compare_queries_to_each_other():
    reference = "次の駅についたよ。"
    longer = "次の駅についたよ。図書館に行こう"
    values = maximum_overlap(
        [reference], [longer, "次の駅についたよ！", "電車が遅れてる", "電車が遅れてるよ"], chunk=2
    )
    assert values["次の駅についたよ！"] == pytest.approx(1)
    assert 0.2 < values[longer] < 0.8
    assert values["電車が遅れてる"] == values["電車が遅れてるよ"] == 0
    assert maximum_overlap(["今"], ["今"])["今"] == 1
    assert maximum_overlap([], ["きたよ"]) == {"きたよ": 0}


def test_late_or_uncommitted_text_is_not_visible():
    stream = {
        "session_bin": np.array([10, 11, 12, 23]),
        "end_offset": np.array([30] * 4),
        "receipt_lag": np.array([45, 31, 7, 30]),
        "text": np.array(["待ってるよ", "次の駅だよ", "", "着いたよ"]),
    }
    times, words = messages(stream)
    assert list(times) == [0, 1] and words == ["待ってるよ", "着いたよ"]
    stream["receipt_lag"][1] = 30
    with pytest.raises(ValueError):
        messages(stream)
