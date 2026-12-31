"""N1. Additional training-only time-local labels. Inference uses the unchanged r39 readout."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..clock_shape import shape
from ..network import Architecture, MultiRate
from ..windows import Windows
from . import PLAN

FORMAT = "1201-n1-detector-1"


def build(architecture, counts, view):
    model = MultiRate(architecture, counts)
    if view == "clock":
        shape.augment(model, view)
    elif view != "pooled":
        raise ValueError("Unsupported daily series")
    return model


def describe(model, steps, view):
    return shape.describe(model, steps) if view == "clock" else model.describe(steps)


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["format"] != FORMAT:
        raise ValueError("N1 weights required")
    spec = state["spec"]
    model = build(
        Architecture(**spec["arch"]), state["weights"]["day_counts"], spec["input"]
    )
    model.load_state_dict(state["weights"], strict=True)
    return (
        model.eval(),
        Windows(**spec["windows"]),
        np.asarray(state["cut"], dtype=np.float32),
    )


def transitions(labels):
    """No look-ahead, wrap-around between subjects, or padding with artificial negatives."""
    labels = np.asarray(labels)
    if labels.ndim != 3 or labels.shape[-1] != 3 or not np.isin(labels, (0, 1)).all():
        raise ValueError("Expected binary training labels by person, time and horizon")
    y = labels.astype(bool)
    values = np.zeros((*y.shape, 3), np.float32)
    valid = np.zeros_like(values, dtype=bool)
    valid[..., 0] = True
    values[..., 0] = y
    for i, d in enumerate(PLAN["distances"]):
        past, now = y[:, :-d, i], y[:, d:, i]
        valid[:, d:, i, 1:] = True
        values[:, d:, i, 1] = now & ~past
        values[:, d:, i, 2] = past & ~now
    return values, valid


def target_set(y, objective, power):
    if objective not in PLAN["neural"]:
        raise ValueError("Unknown loss")
    if objective == "original":
        return {}, None
    values, valid = transitions(y)
    n = 1 if objective == "local" else 3
    values = values[..., :n].copy()
    valid = valid[..., :n].copy()
    mass = valid.sum((0, 1))
    pos = values.sum((0, 1), dtype=np.float64)
    if (pos <= 0).any() or (pos >= mass).any():
        raise ValueError(
            "Every auxiliary target needs positive and negative training examples"
        )
    weight = torch.as_tensor(((mass - pos) / pos) ** power, dtype=torch.float32)
    return {"local_target": values, "local_valid": valid}, weight


class LocalHeads(nn.Module):
    """Separate coefficients for each clock. The outputs never enter the detector."""

    def __init__(self, objective, width):
        super().__init__()
        if objective not in ("local", "change"):
            raise ValueError("Expected a local objective")
        mix = PLAN["target_weights"] if objective == "change" else [1.0]
        self.weight = nn.Parameter(torch.zeros(3, width, len(mix)))
        self.bias = nn.Parameter(torch.zeros(3, len(mix)))
        self.register_buffer("mix", torch.tensor(mix, dtype=torch.float32))

    def forward(self, taps):
        return torch.bmm(taps.transpose(0, 1), self.weight).transpose(0, 1) + self.bias

    def loss(self, taps, batch, weights):
        logits = self(taps)
        valid = batch["local_valid"]
        point = F.binary_cross_entropy_with_logits(
            logits, batch["local_target"], pos_weight=weights, reduction="none"
        )
        by_scale = (point * valid).sum(0) / valid.sum(0).clamp_min(1)
        return (by_scale * self.mix).sum(-1).mean()


def train_forward(net, batch):
    taps = net.encode(batch["x"], batch["person"], batch["phase"], batch["signals"])
    return net.heads(batch, taps), taps
