from copy import deepcopy

import numpy as np
import pytest

from experiments.anormal_1101 import client_train as study


def test_visibility_is_based_on_the_question_not_the_response_or_the_year():
    years = []
    for year in ("2031", "2032", "2033"):
        years.append(
            (
                year,
                {
                    "hour": np.array([8, 9, 11, 12, 15, 17, 19]),
                    "shift": np.zeros(7, np.int32),
                    "kind": np.array([0, 0, 0, 3, 5, 2, 0]),
                    "response_s": np.array([-1, 12, 5, 7, 8, 2, 1]),
                },
            )
        )
    alternative = deepcopy(years)
    for _, q in alternative:
        q["response_s"][:] = -1
    for (year, subset), (year2, different) in zip(
        study.reduced(years), study.reduced(alternative), strict=True
    ):
        assert year == year2
        np.testing.assert_array_equal(subset["hour"], [8, 11, 12, 15])
        np.testing.assert_array_equal(different["hour"], subset["hour"])
        assert subset["response_s"][0] == -1


def test_single_recipe_and_no_post_selection_training(tmp_path):
    tasks = list(study.grid([study.recipe_file("r39")], study.MODES, study.SEEDS))
    assert len(tasks) == 10 and sum(row[-2] == "weekday" for row in tasks) == 1
    assert len({row[1:] for row in tasks}) == len(tasks)
    for key in ("selection.json", study.POLICY, "corpus/1101-v1/final.json"):
        case = tmp_path / key.split("/")[0].replace(".json", "-check") / key
        case.parent.mkdir(parents=True)
        case.touch()
        with pytest.raises(ValueError, match="pre-test"):
            study.run(case.parents[key.count("/")], 1)
