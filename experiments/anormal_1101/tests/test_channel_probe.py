import numpy as np
import torch

from experiments.anormal_1101.channel_probe import MEASURES, SUBSETS, baseline, evaluate


def test_only_magnitudes_and_signed_channels_clamped():
    assert sorted(sum((list(v) for k, v in SUBSETS.items() if k != "all"), [])) == sorted(MEASURES)
    n = len(MEASURES)
    original = dict(signals=tuple(torch.ones(3, r, n * 3) for r in [12, 24, 28]), x=object())
    modified = baseline(original, 2, "motion")
    assert (original["signals"][2] == 1).all() and modified["x"] is original["x"]
    assert all(modified["signals"][i] is original["signals"][i] for i in (0, 1))
    day = modified["signals"][2]
    assert (day[:, :, n * 2 :] == 1).all()
    assert (day[:, :, MEASURES.index("steps")] == 0).all()
    assert (day[:, :, MEASURES.index("steps") + n] == 0).all()
    assert int((day == 0).sum()) == 3 * 28 * 2 * len(SUBSETS["motion"])


def test_correct_denominators_and_signs():
    labels = np.zeros((2, 48, 3), bool)
    labels[:, 3:6] = True
    p = np.stack([labels, labels]).astype(float)
    p[1, 0, :, 2] = 0.0
    steps = list(evaluate(labels, p, np.array([0.5] * 3), [(None, "none"), (2, "motion")]))
    assert len(steps) == 6 and steps[-1]["f1_loss"] == 0.5
    assert steps[-1]["change_on_positives"] == -0.5
    assert all(row["f1_loss"] == 0 for row in steps[:-1])
