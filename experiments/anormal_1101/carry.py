"""Inference-only state inheritance with different native update clocks.

For a network trained with midnight-aligned daily windows, compare the fitted
reset rule with continuous 5-minute/hourly/daily LSTM states. Keep coefficients
and calibration thresholds fixed. The program never reads a scoring target.
"""

from __future__ import annotations

from copy import copy
from time import perf_counter

import numpy as np
import torch

from .common import PEOPLE
from .network import decisions, torch_batch
from .windows import RANGES, WindowBank

PROBES = {"micro": (0,), "hour": (1,), "day": (2,), "all": (0, 1, 2)}


def check_supported(cfg, windows):
    if (
        cfg.method not in ("shared", "independent")
        or cfg.omit != -1
        or not cfg.carry
        or cfg.bridge != "none"
        or cfg.trajectory != "last"
        or cfg.daily_update != "none"
        or windows.phase_enabled
        or windows.annual
        or windows.micro_hours != 1
        or not windows.fixed_day
        or windows.residual
    ):
        raise ValueError("Continuous replay needs three uncoupled state pairs and fixed daily bins")


def latest(bank):
    """Select one hourly and one fixed daily token. Keep the original carry-in padding."""
    one = copy(bank)
    one.offset_h = np.zeros(1, np.int32)
    one.offset_d = np.zeros(1, np.int32)
    return one


@torch.inference_mode()
def advance(net, batch, people, hours, state):
    """Carry both h and c between whole-day chunks; return taps for every clock."""
    if net.training or hours < 24 or hours % 24 or len(batch["person"]) != people * hours:
        raise ValueError("Need a frozen model and one or more complete days per person")
    proj = net.projected(batch["x"], batch["person"], batch["phase"], batch.get("signals"))
    if [x.shape[1] for x in proj] != [12, 1, 1]:
        raise ValueError("Each hour must contain a single bundle of new inputs")
    micro, hour, day = [x.reshape(people, -1, net.cfg.projection) for x in proj]
    if state is None:
        state = [None] * 3
    taps, future = [], []
    for i, x in enumerate((micro, hour, day[:, 23::24])):
        stream = net.streams[i if net.cfg.method == "independent" else 0]
        seq, updated = stream(x, state[i])
        future.append(updated)
        if i == 0:
            seq = seq[:, 11::12]
        elif i == 2:
            # State at the *preceding* midnight remains valid through 23:00.
            previous = (
                state[2][0].transpose(0, 1) if state[2] is not None else torch.zeros_like(seq[:, :1])
            )
            released = (torch.arange(hours, device=seq.device) + 1) // 24
            seq = torch.cat([previous, seq], dim=1)[:, released]
        layer = net.projections[i] if net.cfg.tapered else net.tap
        taps.append(torch.tanh(layer(seq)))
    return torch.stack(taps, 2).reshape(people * hours, 3, -1), future


def blocks(bank, start, end, chunk_days):
    if start % 24 or end % 24 or end <= start or chunk_days < 1:
        raise ValueError("Expected ordered whole days")
    one = latest(bank)
    for offset in range(start, end, chunk_days * 24):
        stop = min(end, offset + chunk_days * 24)
        codes = 100_000 * np.arange(len(PEOPLE))[:, None] + np.arange(offset, stop)[None, :]
        yield codes, torch_batch(one.input(codes.ravel()))


def mix(continuous, reset, chosen):
    return torch.stack([continuous[:, j] if j in chosen else reset[:, j] for j in range(3)], 1)


@torch.inference_mode()
def replay(net, bank, part, chunk_days=5):
    """Rebuild a prefix independently for each model and branch, using observations only."""
    check_supported(net.cfg, bank.windows)
    start, end = RANGES[part]
    n = len(PEOPLE)
    net.eval()
    warm = bank if not bank.base else WindowBank(bank.root, bank.windows)
    states = None
    before = perf_counter()
    for codes, data in blocks(warm, 0, start, chunk_days):
        _, states = advance(net, data, n, codes.shape[1], states)
    preparation = perf_counter() - before
    del warm
    values = {}
    incremental = 0.0
    clocks = 0
    for codes, data in blocks(bank, start, end, chunk_days):
        raw = codes.ravel()
        before = perf_counter()
        continuous, states = advance(net, data, n, codes.shape[1], states)
        every = net.heads(data, continuous)
        incremental += perf_counter() - before
        # Match the original window-based readouts at precisely the same times.
        obs = torch_batch(bank.input(raw))
        reset = net.encode(obs["x"], obs["person"], obs["phase"], obs.get("signals"))
        for name, changed in PROBES.items():
            head = every if name == "all" else net.heads(data, mix(continuous, reset, changed))
            for key, tensor in (
                ("prob", head["logits"].sigmoid()),
                ("ema", head["ema"]),
                ("ids", decisions(head["similarity"])[0].to(torch.int16)),
            ):
                out = tensor.numpy()
                values.setdefault("carry_" + name + "_" + key, []).append(
                    out.reshape(n, -1, *out.shape[1:])
                )
        clocks += len(raw)
    if clocks != (end - start) * n:
        raise ArithmeticError("Replay did not cover every scored clock")
    return {k: np.concatenate(v, 1) for k, v in values.items()}, dict(
        prefix_s=preparation, forward_s=incremental, clocks=clocks
    )


def verify_arrays(reset, arrays, timing):
    expected = {
        "carry_" + name + "_" + key: reset[key].shape for name in PROBES for key in ("prob", "ema", "ids")
    }
    if set(expected) != set(arrays) or any(arrays[key].shape != shape for key, shape in expected.items()):
        raise ValueError("State probe arrays must cover all arms at the original hours")
    if timing["clocks"] != int(np.prod(reset["prob"].shape[:2])):
        raise ValueError("State timing record is incomplete")
    for field, values in arrays.items():
        if not np.all(np.isfinite(values)) or (
            field.endswith("_prob") and not np.all((0 <= values) & (values <= 1))
        ):
            raise ValueError("Invalid state-probe forecast")
