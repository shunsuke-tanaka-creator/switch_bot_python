"""Bottom-up recurrent transfer with an exact same-weight, same-input control."""

from __future__ import annotations

import torch

from ..network import MultiRate

RULES = ("recent", "extended", "aligned")


class Aligned(MultiRate):
    """Only change where the previously trained link is used."""

    def __init__(self, config, counts, rule):
        if (
            rule not in RULES
            or config.bridge != "latest"
            or not config.tapered
            or not config.carry
            or config.omit >= 0
        ):
            raise ValueError("Expected r48 and an aligned-link comparison")
        super().__init__(config, counts)
        self.rule = rule

    def fine_first(self, projected):
        micro, hour, day = projected
        if [v.shape[1] for v in projected[:2]] != [
            12 if self.rule == "recent" else 288,
            24,
        ]:
            raise ValueError("Misaligned measurement clocks")
        if self.rule != "aligned":
            return super().fine_first(projected)

        single = self.cfg.method == "single"
        cell = lambda k: self.streams[k if self.cfg.method == "independent" else 0]

        # One state snapshot per *finished* hour, oldest to newest. The prefix
        # of each short trajectory cannot see later input, even during training.
        x, state = cell(0)(micro)
        fast = torch.tanh(self.projections[0](x[:, 11::12]))
        hour = hour + 0.5 * torch.tanh(self.links[0](fast))
        y, state = cell(1)(hour, state if single else None)
        middle = torch.tanh(self.projections[1](y[:, -1]))
        latest = day[:, -1] + 0.5 * torch.tanh(self.links[1](middle))
        day = torch.cat([day[:, :-1], latest[:, None]], dim=1)
        z, _ = cell(2)(day, state if single else None)
        slow = torch.tanh(self.projections[2](z[:, -1]))
        return torch.stack([fast[:, -1], middle, slow], dim=1)

    def describe(self, strides):
        result = super().describe(strides)
        if self.rule == "aligned":
            per_link = self.projections[0].weight.numel() + sum(
                p.numel() for p in self.links[0].parameters() if p.ndim == 2
            )
            result["encoder_mac"] += 23 * per_link
        return result
