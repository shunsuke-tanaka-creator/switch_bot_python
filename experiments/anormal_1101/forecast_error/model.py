"""Two reads of the same recurrent weights, one for prediction and one for detection."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..network import Architecture, MultiRate
from ..windows import Windows
from . import intervals as iv

FORMAT = "1101-v1-E1"
FORECAST_WEIGHT = 0.15


def prediction_loss(expected, eligible):
    """Use training-only weights. Do not concatenate the weights with any input."""
    z, m, mu, logits = expected
    if eligible.shape != z.shape[:2]:
        raise ValueError("Need one label eligibility mask per series and example")

    def mean(values, mask):
        w = mask.expand_as(values)
        return (values * w).sum((0, 2)) / w.sum((0, 2)).clamp_min(1)

    keep = eligible[..., None]
    amount = F.smooth_l1_loss(mu, z, reduction="none")
    coverage = F.binary_cross_entropy_with_logits(logits, m, reduction="none")
    return (mean(amount, keep & (m > 0)) + mean(coverage, keep)).mean()


class ForecastModel(MultiRate):
    def __init__(self, cfg, counts, rule):
        if (
            rule not in iv.RULES[1:]
            or not cfg.tapered
            or not cfg.rhythm
            or not cfg.carry
            or cfg.bridge != "none"
            or cfg.trajectory != "last"
            or cfg.omit >= 0
            or cfg.fusion != "concat"
            or cfg.daily_update != "none"
        ):
            raise ValueError("E1 requires the r39 architecture")
        super().__init__(cfg, counts)
        self.rule = rule
        # Initialising these layers must not change masks and dropout upstream.
        with torch.random.fork_rng(devices=[]):
            self.predictors = nn.ModuleList()
            if rule != "direct":
                self.predictors.extend(
                    nn.Linear(cfg.readout, 2 * iv.N) for _ in range(3)
                )
            self.transform = nn.ModuleList(
                nn.Linear(iv.width(rule), cfg.readout, bias=False) for _ in range(3)
            )
            for layer in self.transform:
                nn.init.zeros_(layer.weight)

    def read(self, projected):
        return torch.stack(
            [
                torch.tanh(layer(seq[:, -1]))
                for layer, seq in zip(
                    self.projections, self.trajectories(projected), strict=True
                )
            ],
            dim=1,
        )

    def anticipate(self, projected):
        # Truncate *before* any recurrent use. In particular, the single
        # architecture cannot pass a complete day into a partial hour.
        prefix = self.read(iv.before(projected))
        raw = torch.stack(
            [head(prefix[:, i]) for i, head in enumerate(self.predictors)], dim=1
        )
        score, logits = raw.chunk(2, dim=-1)
        return 5 * torch.tanh(score / 5), logits

    def forward(self, batch):
        source = batch["signals"]
        projected = self.projected(batch["x"], batch["person"], batch["phase"], source)
        z, m = iv.summary(source)
        expected = None
        if self.rule == "direct":
            added = iv.additional(self.rule, z, m)
        else:
            mu, logits = self.anticipate(projected)
            expected = (z, m, mu, logits)
            added = iv.additional(
                self.rule, z, m, mu.detach(), torch.sigmoid(logits.detach())
            )
        adjustment = torch.stack(
            [layer(added[:, i]) for i, layer in enumerate(self.transform)], dim=1
        )
        taps = self.read(projected) + 0.5 * torch.tanh(adjustment)
        out = self.heads(batch, taps)
        if expected is not None:
            out["expected"] = expected
        return out

    def describe(self, strides):
        info = super().describe(strides)
        # The same projected inputs serve both passes, including their masks.
        extra = sum(p.numel() for p in self.transform.parameters())
        if self.predictors:
            extra += sum(p.numel() for p in self.predictors.parameters() if p.ndim == 2)
            for length, omitted, h in zip(
                strides, iv.STEPS, self.cfg.widths, strict=True
            ):
                extra += 4 * h * (self.cfg.projection + h) * (length - omitted)
                extra += h * self.cfg.readout
        return {**info, "encoder_mac": info["encoder_mac"] + extra, "added_mac": extra}


def load(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["format"] != FORMAT or saved["spec"]["arch"] != saved["arch"]:
        raise ValueError("Not an E1 checkpoint")
    arch = Architecture(**saved["arch"])
    model = ForecastModel(arch, saved["weights"]["day_counts"], saved["spec"]["rule"])
    if asdict(model.cfg) != saved["arch"]:
        raise ValueError("Wrong E1 configuration")
    model.load_state_dict(saved["weights"], strict=True)
    return model.eval(), Windows(**saved["windows"]), np.array(saved["cut"], np.float32)
