"""Local gradients are sampled on the same clocks and lags for all estimators."""

from types import SimpleNamespace

import numpy as np
import torch

from experiments.anormal_1101.common import CAL_END, DEV_END, PEOPLE
from experiments.anormal_1101.memory import lags, quantile, trace, uniform_sample
from experiments.anormal_1101.windows import Windows


def test_sample_and_uneven_lags():
    arr = uniform_sample(192)
    assert arr.shape == (len(PEOPLE), 192)
    np.testing.assert_array_equal(arr // 100000, np.tile(np.arange(len(PEOPLE))[:, None], (1, 192)))
    assert (np.diff(arr, axis=1) > 0).all()
    assert (arr % 100000 >= CAL_END).all() and (arr % 100000 < DEV_END).all()
    m, h, d = lags(Windows(annual=True))
    assert m[0] == 55 / 60 and h[0] == 23 and d[0] == 378 * 24
    assert quantile(d, np.zeros(len(d)), 0.5) is None
    assert quantile(d, np.eye(len(d))[2], 0.9) == 364 * 24


def test_gradient_mass_includes_derived_observations_and_is_never_mix_of_people():
    class Direct(torch.nn.Module):
        def forward(self, data):
            output = torch.stack(
                [3 * x[:, -1, 0] + 4 * y[:, -1, 0] for x, y in zip(data["x"], data["signals"])], 1
            )
            return {"logits": output}

    def obs(ids):
        data = tuple(np.zeros((len(ids), t, 1), np.float32) for t in (12, 8, 6))
        return dict(x=data, signals=tuple(a.copy() for a in data))

    bank = SimpleNamespace(windows=Windows(hours=8, days=6), input=obs)
    results = trace(Direct(), bank, np.arange(17), 6)
    np.testing.assert_allclose(np.stack([v[:, -1] for v in results]), np.eye(3) * 5)
    assert all(np.all(v[:, :-1] == 0) for v in results)
