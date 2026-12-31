"""Read the last two additive writes made by an intact daily LSTM.

No second sequence is run. The input, forget and output gates are those of
the original trajectory. Consequently recent writes retain indirect context
through h_(t-1), even after dropping direct carry of the old cell contents.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

UPDATE_MODES = ("none", "fixed", "within", "cross")


def recent_writes(cell, projected, states):
    """Form o_t * tanh(i_t*g_t + f_t*i_(t-1)*g_(t-1)) using PyTorch gate order."""
    if (
        not cell.batch_first
        or cell.num_layers != 1
        or cell.bidirectional
        or cell.proj_size
        or projected.ndim != 3
        or states.ndim != 3
        or states.shape[:2] != projected.shape[:2]
        or projected.shape[1] == 0
        or projected.shape[2] != cell.input_size
        or states.shape[2] != cell.hidden_size
    ):
        raise ValueError("Requires a single forward LSTM and aligned daily inputs and states")
    # The daily sequence starts from zero in all methods, including the single
    # LSTM, which consumes it before the hourly and five-minute tokens.
    if states.shape[1] <= 2:
        return states[:, -1]
    x = F.linear(projected[:, -2:], cell.weight_ih_l0, cell.bias_ih_l0)
    h = F.linear(states[:, -3:-1], cell.weight_hh_l0, cell.bias_hh_l0)
    i, f, g, o = (x + h).chunk(4, -1)
    write = i.sigmoid() * g.tanh()
    recent = write[:, 1] + f[:, 1].sigmoid() * write[:, 0]
    return o[:, 1].sigmoid() * recent.tanh()


class UpdateGate(nn.Module):
    """Compare a terminal readout with a readout of recent writes in the same basis.

    One learned weight per readout component, optionally conditioned on the two
    faster resolutions. Fixed and learned versions start at exactly one quarter.
    """

    def __init__(self, kind, width, rank=6):
        super().__init__()
        if kind not in UPDATE_MODES[1:]:
            raise ValueError("Unknown daily write readout")
        self.kind = kind
        if kind != "fixed":
            # Keep the random stream used for observation masking / dropout
            # aligned across variants. This study is run with CPU-only weights.
            with torch.random.fork_rng(devices=[]):
                self.link = nn.Sequential(
                    nn.Linear(4 * width, rank, bias=False),
                    nn.Tanh(),
                    nn.Linear(rank, width),
                )
                nn.init.zeros_(self.link[-1].weight)
                nn.init.zeros_(self.link[-1].bias)

    def coefficient(self, taps, delta):
        if self.kind == "fixed":
            return torch.full_like(delta, 0.25)
        # Keep dimensions, initialization and parameter count fixed for the
        # control that sees the daily inputs but no faster-level information.
        fast = taps[:, :2].flatten(1)
        if self.kind == "within":
            fast = fast * 0
        args = torch.cat([fast, taps[:, 2], delta], dim=1)
        return torch.sigmoid(self.link(args) - math.log(3.0))

    def forward(self, taps, recent):
        delta = recent - taps[:, 2]
        corrected = taps[:, 2] + self.coefficient(taps, delta) * delta
        return torch.cat([taps[:, :2], corrected[:, None]], dim=1)
