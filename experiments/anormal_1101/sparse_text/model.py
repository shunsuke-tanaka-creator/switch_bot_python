"""U1: matched within-clock vs cross-clock queries to histories of LSTM states."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..clock_shape import shape
from ..network import Architecture, MultiRate
from ..windows import Windows
from . import PLAN

FORMAT = "1301-u1-detector-1"


class Pool(nn.Module):
    """Additive attention with relative age, applied to one completed sequence only."""

    def __init__(self, width, size):
        super().__init__()
        self.key = nn.Linear(width, size)
        self.query = nn.Linear(width, size, bias=False)
        self.age = nn.Parameter(torch.zeros(size))
        self.energy = nn.Linear(size, 1, bias=False)
        self.adjust = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.adjust.weight)

    def coefficients(self, history, query):
        n = history.size(1)
        lag = torch.arange(
            n - 1, -1, -1, device=history.device, dtype=history.dtype
        ) / max(1, n - 1)
        x = (
            self.key(history)
            + self.query(query).unsqueeze(1)
            + lag[None, :, None] * self.age
        )
        return torch.softmax(self.energy(x.tanh()).squeeze(-1), dim=1)

    def forward(self, history, query):
        a = self.coefficients(history, query)
        context = torch.bmm(a[:, None], history).squeeze(1)
        return self.adjust(context - history[:, -1])


class Reader(MultiRate):
    """Use the same projections and output heads for all three recurrent comparisons."""

    def __init__(self, architecture, counts, kind):
        super().__init__(architecture, counts)
        if (
            kind not in ("within", "cross")
            or not architecture.tapered
            or architecture.trajectory != "last"
            or architecture.bridge != "none"
            or architecture.daily_update != "none"
            or not architecture.carry
            or architecture.path_loss
        ):
            raise ValueError("Expected U1 trajectories without another reader")
        self.kind = kind
        # Preserve the random state used by the common regularization and batches.
        with torch.random.fork_rng(devices=[]):
            self.attention = nn.ModuleList(
                Pool(architecture.readout, PLAN["attention_width"]) for _ in range(3)
            )

    def histories(self, sequences):
        # Use the same endpoint arithmetic as the reference at initialization.
        end = torch.tanh(
            torch.stack(
                [
                    layer(z[:, -1])
                    for layer, z in zip(self.projections, sequences, strict=True)
                ],
                dim=1,
            )
        )
        past = []
        for k, (layer, z) in enumerate(zip(self.projections, sequences, strict=True)):
            early = torch.tanh(layer(z[:, :-1]))
            v = torch.cat((early, end[:, k : k + 1]), dim=1)
            past.append(v * 0 if k == self.cfg.omit else v)
        return past

    def read(self, history, *, weights=False):
        end = [seq[:, -1] for seq in history]
        results = []
        for k, pool in enumerate(self.attention):
            q = (
                end[k]
                if self.kind == "within"
                else (end[(k + 1) % 3] + end[(k + 2) % 3]) * 0.5
            )
            if weights:
                results.append(pool.coefficients(history[k], q))
            else:
                results.append(end[k] + pool(history[k], q))
        return results if weights else torch.stack(results, dim=1)

    def encode(self, x, person, phase, signals=None, *, trace_day=False):
        if trace_day:
            raise ValueError("The U1 study does not train a daily path head")
        projected = self.projected(x, person, phase, signals)
        return self.read(self.histories(self.trajectories(projected)))

    def describe(self, strides):
        info = super().describe(strides)
        width = self.cfg.readout
        size = PLAN["attention_width"]
        # Additional matrix products per example: earlier projections, keys,
        # query, scalar energy, weighted average, and final correction.
        mac = sum(
            (n - 1) * h * width
            + n * width * size
            + width * size
            + n * size
            + n * width
            + width * width
            for n, h in zip(strides, self.cfg.widths, strict=True)
        )
        info["attention_parameters"] = sum(
            p.numel() for p in self.attention.parameters()
        )
        info["attention_mac"] = mac
        info["encoder_mac"] += mac
        return info


def build(architecture, counts, view, objective):
    if objective not in PLAN["neural"]:
        raise ValueError("Unexpected U1 readout")
    model = (
        MultiRate(architecture, counts)
        if objective == "original"
        else Reader(architecture, counts, objective)
    )
    if view == "clock":
        shape.augment(model, view)
    elif view != "pooled":
        raise ValueError("Unknown daily observations")
    return model


def describe(model, steps, view):
    return shape.describe(model, steps) if view == "clock" else model.describe(steps)


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["format"] != FORMAT:
        raise ValueError("U1 weights required")
    spec = state["spec"]
    model = build(
        Architecture(**spec["arch"]),
        state["weights"]["day_counts"],
        spec["input"],
        spec["objective"],
    )
    model.load_state_dict(state["weights"], strict=True)
    return (
        model.eval(),
        Windows(**spec["windows"]),
        np.asarray(state["cut"], dtype=np.float32),
    )


def train_forward(net, batch):
    taps = net.encode(batch["x"], batch["person"], batch["phase"], batch["signals"])
    return net.heads(batch, taps), taps
