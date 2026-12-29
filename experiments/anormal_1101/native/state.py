"""Update each recurrent state on its native clock. No targets, labels or windows here."""

from __future__ import annotations

import torch

DAYS = 28
HOURS = 24
MICRO = 12
PER_DAY = HOURS * (MICRO + 1) + 1


def unroll(cell, sequence, state, limit):
    """Keep h and c numerically. At each boundary, break both gradient paths.

    split() creates one autograd operation. Slicing a large tensor separately
    for every hour would copy a full gradient buffer on every backward pass.
    """
    out = []
    pieces = sequence.split(limit, dim=1) if torch.is_grad_enabled() else (sequence,)
    for part in pieces:
        values, state = cell(part, state)
        out.append(values)
        state = tuple(v.detach() for v in state)
    return torch.cat(out, dim=1) if len(out) > 1 else out[0], state


def last_day(seq, state, hours):
    """The 23:00–00:00 observation can update the daily state at 00:00 only."""
    previous = (
        state[0].transpose(0, 1) if state is not None else torch.zeros_like(seq[:, :1])
    )
    released = (torch.arange(hours, device=seq.device) + 1) // HOURS
    return torch.cat((previous, seq), dim=1)[:, released]


def serial(cell, micro, hourly, daily, entry):
    """One LSTM, one state. Interleave the *same* arriving tokens in event time.

    At tied timestamps consume 5-minute, hourly and then daily measurements.
    Three taps, but no separate daily recurrence: the midnight tap is just
    the last state of the joint sequence when that day finished.
    """
    n, hours, width = hourly.shape
    bundle = torch.cat(
        (micro.reshape(n, hours, MICRO, width), hourly.unsqueeze(2)), dim=2
    )
    days = torch.cat(
        (bundle.reshape(n, -1, PER_DAY - 1, width), daily.unsqueeze(2)), dim=2
    )
    seq, state = unroll(cell, days.flatten(1, 2), entry, PER_DAY)
    daily_values = seq.reshape(n, -1, PER_DAY, seq.shape[-1])
    held = last_day(daily_values[:, :, -1], entry, hours)
    clock = daily_values[:, :, :-1].reshape(n, hours, MICRO + 1, -1)
    return (clock[:, :, -2], clock[:, :, -1], held), (state,)


def advance(net, batch, people, hours, states=None):
    """One or more whole days. Split training batches on the 28-day boundary.

    The returned states are ephemeral and participant-specific. They are
    detached even when the last piece was shorter than the truncation length.
    """
    if (
        people < 1
        or not 0 < hours <= DAYS * HOURS
        or hours % HOURS
        or len(batch["person"]) != people * hours
        or [x.shape[1] for x in batch["x"]] != [MICRO, 1, 1]
        or not net.cfg.tapered
    ):
        raise ValueError("Expected up to 28 whole days on the three native clocks")
    n = 1 if net.cfg.method == "single" else 3
    if states is None:
        states = (None,) * n
    if len(states) != n:
        raise ValueError("State count must match the number of independent clocks")
    tokens = net.projected(
        batch["x"], batch["person"], batch["phase"], batch["signals"]
    )
    micro, hour, day = [v.reshape(people, -1, net.cfg.projection) for v in tokens]
    daily = day[:, HOURS - 1 :: HOURS]
    if n == 1:
        taps, after = serial(net.streams[0], micro, hour, daily, states[0])
    else:
        tied = net.cfg.method == "shared"
        m, m_next = unroll(net.streams[0], micro, states[0], MICRO)
        h, h_next = unroll(net.streams[0 if tied else 1], hour, states[1], HOURS)
        d, d_next = unroll(net.streams[0 if tied else 2], daily, states[2], DAYS)
        taps = (m[:, MICRO - 1 :: MICRO], h, last_day(d, states[2], hours))
        after = (m_next, h_next, d_next)
    encoded = [
        torch.tanh(layer(v)) for layer, v in zip(net.projections, taps, strict=True)
    ]
    return torch.stack(encoded, 2).reshape(people * hours, 3, -1), after
