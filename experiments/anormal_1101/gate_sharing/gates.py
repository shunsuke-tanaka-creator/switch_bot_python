"""Tie any subset of the i, f, g, o rows of the LSTM gates across all three clocks.

Training uses a single source for each tied parameter. torch.where routes
the gradient of every use to that source before clipping and AdamW.
Evaluation uses ordinary MultiRate weights with those rows copied out.
"""

from itertools import combinations

import torch
from torch import nn

from ..network import MultiRate

GATES = "ifgo"
BLOCKS = ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0")
MASKS = tuple("".join(c) or "none" for k in range(5) for c in combinations(GATES, k))


def flags(mask):
    if mask not in MASKS:
        raise ValueError("Invalid G1 row set")
    return tuple(ch in mask if mask != "none" else False for ch in GATES)


def check_tied(state, mask):
    """Check a materialized checkpoint, counting distinct trainable coordinates."""
    independent = flags(mask)
    extra = 0
    for field in BLOCKS:
        ref = state["streams.0." + field]
        if ref.shape[0] % 4:
            raise ValueError("Invalid gate rows")
        for branch in (1, 2):
            part = state[f"streams.{branch}.{field}"]
            if part.shape != ref.shape:
                raise ValueError("Unequal state width")
            for x, y, free in zip(
                ref.chunk(4), part.chunk(4), independent, strict=True
            ):
                if not free:
                    if not torch.equal(x, y):
                        raise ValueError(f"Untied G1 rows in {field}")
                    extra += x.numel()
    return extra


class GateSharing(nn.Module):
    """The input mask names rows that are independent; the others are tied."""

    def __init__(self, core: MultiRate, mask: str):
        super().__init__()
        self.cfg = core.cfg
        if (
            self.cfg.method != "independent"
            or not self.cfg.paired_initial
            or len(core.streams) != 3
        ):
            raise ValueError("G1 requires three same-width, equally initialized LSTMs")
        check_tied(core.state_dict(), "none")
        self.core = core
        self.mask = mask
        rows = torch.tensor(flags(mask), dtype=torch.bool).repeat_interleave(
            self.cfg.width
        )
        self.register_buffer("free", rows, persistent=False)

    def bound(self):
        parameters = dict(self.core.named_parameters())
        result = {}
        for branch in (1, 2):
            for field in BLOCKS:
                key = f"streams.{branch}.{field}"
                free = self.free[:, None] if parameters[key].ndim == 2 else self.free
                result[key] = torch.where(
                    free, parameters[key], parameters["streams.0." + field]
                )
        return result

    def forward(self, batch):
        return torch.func.functional_call(self.core, self.bound(), (batch,))

    @torch.no_grad()
    def expand(self):
        weights = self.core.state_dict()
        weights.update(self.bound())
        check_tied(weights, self.mask)
        return weights
