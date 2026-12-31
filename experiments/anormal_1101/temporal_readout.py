"""Read recent changes from each LSTM trajectory, with optional coarser context.

The reference uses only hidden states already available within the current
window. It never depends on a later endpoint or on a simulated event type.
"""

from __future__ import annotations

import torch
from torch import nn

READOUTS = ("last", "fixed", "local", "context")


def summarize_states(z, level):
    """Last state, recent mean and within-window reference in the same latent space.

    The day reference samples the same weekday at weekly lags. The fast and
    hourly references exclude the recent interval. If no reference is available
    the difference must vanish even after the learned projection.
    """
    if z.ndim != 3 or z.shape[1] < 1 or level not in (0, 1, 2):
        raise ValueError("Expect an ordered batch of nonempty states at one level")
    newest = z[:, -1]
    steps = (2, 3, 3)[level]
    recent = z[:, -steps:].mean(1)
    if level == 2:
        # Visit positions t-7d, t-14d, ... without reversing the state array.
        length = z.shape[1]
        past = z[:, (length - 1) % 7 : length - 1 : 7]
    else:
        past = z[:, : -(3, 6)[level]]
    reference = past.mean(1) if past.shape[1] else recent
    return torch.stack([newest, recent, reference], 1)


class TemporalReadout(nn.Module):
    """Compare states using the same projection for the present and the past."""

    def __init__(self, kind, width):
        super().__init__()
        if kind not in READOUTS[1:]:
            raise ValueError("No trajectory readout requested")
        self.kind = kind
        self.links = nn.ModuleList()
        if kind != "fixed":
            self.bias = nn.Parameter(torch.zeros(3, width))
            self.response = nn.Parameter(torch.zeros(3, width))
        if kind == "context":
            for _ in range(2):
                link = nn.Sequential(
                    nn.Linear(2 * width, 4, bias=False), nn.Tanh(), nn.Linear(4, width, bias=False)
                )
                nn.init.zeros_(link[-1].weight)
                self.links.append(link)

    def forward(self, sequences, projections, omit):
        # The time dimension here consists of three summaries, in order:
        # endpoint, recent and past. Compare after applying the same readout.
        v = torch.stack(
            [layer(summarize_states(z, k)) for k, (layer, z) in enumerate(zip(projections, sequences))], 1
        ).tanh()
        if omit >= 0:
            v = v * (torch.arange(3, device=v.device) != omit)[None, :, None, None]
        latest, near, reference = v.unbind(2)
        delta = near - reference
        if self.kind == "fixed":
            return latest + 0.5 * delta
        logits = self.bias + self.response * delta.abs()
        if self.kind == "context":
            state = torch.cat([latest, delta], -1)
            adjustments = [f(state[:, k + 1]) for k, f in enumerate(self.links)]
            logits = logits + torch.stack([*adjustments, torch.zeros_like(logits[:, 2])], 1)
        return latest + torch.sigmoid(logits) * delta
