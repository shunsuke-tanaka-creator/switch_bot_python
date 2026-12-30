"""Use the registered N1 readout with the original offline keyboard and EMA contracts."""

from __future__ import annotations

import numpy as np

from .. import runtime, trial
from ..common import FINALS, VERSION, digest, load_npz, read_json
from ..windows import Windows
from . import PLAN, inputs, model
from . import training as tr


class Engine(runtime.Engine):
    """The extra supervision heads are never loaded by an inference engine."""

    def __init__(self, root, key, stamp):
        if VERSION != PLAN["version"] or digest(root / "training.json") != stamp:
            raise ValueError("N1 training manifest mismatch")
        trial.seed_all(0)
        self.folder = tr.dest(root, key)
        self.result = read_json(self.folder / "result.json")
        self.spec = self.result["spec"]
        self.method = key[0]
        self.statistical = self.method == "weekday"
        weights = self.folder / tr.filename(self.method)
        if (
            self.spec != tr.specification(key, stamp)
            or digest(weights) != self.result["sha256"]
        ):
            raise ValueError("Unregistered N1 weights or specification")
        if self.statistical:
            self.state = load_npz(weights)
            self.windows = Windows(**self.spec["windows"])
            self.cut = self.state["cut"]
        else:
            self.state, self.windows, self.cut = model.load(weights)
        if (
            self.windows != Windows(**self.spec["windows"])
            or self.cut.shape != (3,)
            or not np.array_equal(
                self.cut, np.asarray(self.result["threshold"], np.float32)
            )
        ):
            raise ValueError("Threshold or window mismatch")

    def observations(self, banks):
        return banks.get(self.spec["input"], self.method)

    def predict(self, bank, part=None, *, codes=None, embeddings=False):
        if (
            (bank.calendar is not None) != (self.spec["input"] == "clock")
            or bank.statistical != self.statistical
            or (part is not None and bank.scope != part)
        ):
            raise ValueError("N1 view mismatch")
        return super().predict(bank, part, codes=codes, embeddings=embeddings)

    def fit_support(self, root, bank=None):
        if bank is None:
            bank = self.observations(inputs.Banks(root, self.windows, "cal"))
        if bank.scope != "cal":
            raise ValueError("Use past confirmed responses only")
        return super().fit_support(root, bank)

    def estimates(self, bank, part):
        if part not in FINALS:
            raise ValueError("Full-year screen estimates require an evaluation view")
        return super().estimates(bank, part)
