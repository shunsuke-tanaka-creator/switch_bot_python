"""Time-scale sharing is the experimental factor. Output spaces are shared across tasks, not IDs."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from research.data import TEXT_DIM
from research.data import F as OBS

from .common import PEOPLE
from .daily_update import UPDATE_MODES, UpdateGate, recent_writes
from .features import COL, D
from .objectives import mask_deviations, soft_f1_loss
from .rhythm import DIM as RHYTHM_DIM
from .temporal_readout import READOUTS, TemporalReadout

NEURAL = ("single", "shared", "independent")
MODES = (*NEURAL, "weekday")


@dataclass(frozen=True)
class Architecture:
    method: str
    width: int = 32
    projection: int = 40
    readout: int = 32
    fusion: str = "concat"
    dropout: float = 0.11
    forget: float = 1.0
    omit: int = -1
    carry: bool = True
    rhythm: bool = False
    locked_dropout: float = 0.0
    day_dropout: float | None = None
    tapered: bool = False
    raw_day_weight: float = 1.0
    separate_gradients: bool = False
    bridge: str = "none"
    path_loss: float = 0.0
    group_dropout: float = 0.0
    trajectory: str = "last"
    paired_initial: bool = False
    daily_update: str = "none"

    @property
    def hidden(self):
        # Match recurrent + tap weights. The rest of the model has identical dimensions.
        if self.method == "independent" or self.paired_initial:
            return self.width

        def size(hidden, n):
            return n * 4 * hidden * (hidden + self.projection + 2) + hidden * self.readout

        target = size(self.width, 3)
        count = 3 if self.tapered else 1
        return min(
            range(8, 8 * self.width + 1, 4),
            key=lambda h: abs(target - size(h, 1) - (count - 1) * h * self.readout),
        )

    @property
    def widths(self):
        if self.tapered and self.method == "independent":
            return tuple(max(4, round(self.width * r)) for r in (1.25, 1.125, 0.375))
        return (self.hidden,) * 3


class MultiRate(nn.Module):
    def __init__(self, cfg: Architecture, day_counts):
        super().__init__()
        if cfg.method not in NEURAL or cfg.fusion not in {"concat", "gated", "local", "modulated"}:
            raise ValueError("Invalid architecture")
        if cfg.paired_initial and cfg.tapered:
            raise ValueError("Paired initialization requires the same state width at each resolution")
        if not 0 <= cfg.locked_dropout < 1:
            raise ValueError("The locked dropout probability must be in [0, 1)")
        if cfg.day_dropout is not None and not 0 <= cfg.day_dropout < 1:
            raise ValueError("The daily dropout probability must be in [0, 1)")
        if not 0 <= cfg.group_dropout < 1 or (cfg.group_dropout and not cfg.rhythm):
            raise ValueError("Daily group masking requires personal deviations")
        if not 0 < cfg.raw_day_weight <= 1 or (cfg.raw_day_weight != 1 and not cfg.rhythm):
            raise ValueError("Day reweighting needs both original and derived signals")
        if cfg.bridge == "fine_first" and cfg.method != "single":
            raise ValueError("Order-only control is needed only with one continuous state")
        if cfg.bridge not in {"none", "state", "bias", "latest", "fine_first"}:
            raise ValueError("Invalid recurrent bridge")
        if cfg.separate_gradients and cfg.bridge != "none":
            raise ValueError("A bridge creates an indirect path to the slower stream")
        if cfg.separate_gradients and cfg.fusion in {"gated", "local"}:
            raise ValueError("A direct tap shortcut would bypass gradient separation")
        if not 0 <= cfg.path_loss <= 2 or (cfg.path_loss and (not cfg.carry or cfg.bridge != "none")):
            raise ValueError("Daily path supervision requires an uninterrupted daily encoder")
        if cfg.trajectory not in READOUTS or (
            cfg.trajectory != "last" and (cfg.bridge != "none" or cfg.separate_gradients)
        ):
            raise ValueError("Trajectory study uses the common coupled loss and no recurrent bridge")
        if cfg.daily_update not in UPDATE_MODES or (
            cfg.daily_update != "none"
            and (
                cfg.bridge != "none"
                or cfg.trajectory != "last"
                or cfg.separate_gradients
                or cfg.fusion != "concat"
                or cfg.path_loss
            )
        ):
            raise ValueError("Daily update comparison requires the unmodified temporal trajectories")
        if cfg.method == "single" and cfg.omit >= 0:
            raise ValueError("The single state cannot be ablated by dropping a readout")
        self.cfg = cfg
        counts = torch.as_tensor(day_counts, dtype=torch.int64)
        self.register_buffer("day_counts", counts)
        width, hidden, readout = cfg.projection, cfg.hidden, cfg.readout
        self.project = nn.Linear(OBS, width)
        self.person = nn.Embedding(len(PEOPLE), width)
        self.phase = nn.Linear(6, width, bias=False)
        self.resolution = nn.Parameter(torch.empty(3, width))
        nn.init.normal_(self.resolution, std=0.1)
        nn.init.normal_(self.person.weight, std=0.1)
        sizes = cfg.widths if cfg.method == "independent" else (hidden,)
        if cfg.paired_initial:
            # Matched-width ablation only. Consume the same random draws for
            # all downstream weights. Copies start equal but do not share storage.
            one = nn.LSTM(width, cfg.width, batch_first=True)
            self.streams = nn.ModuleList([one] + [deepcopy(one) for _ in sizes[1:]])
        else:
            self.streams = nn.ModuleList([nn.LSTM(width, n, batch_first=True) for n in sizes])
        for cell in self.streams:
            n = cell.hidden_size
            with torch.no_grad():
                cell.bias_ih_l0[n : 2 * n].fill_(cfg.forget)
                cell.bias_hh_l0[n : 2 * n].zero_()
        if cfg.tapered:
            # A distinct post-recurrent projection for each resolution is also
            # available to the single and the recurrent-weight-sharing controls.
            self.projections = nn.ModuleList([nn.Linear(n, readout) for n in cfg.widths])
        else:
            self.tap = nn.Linear(hidden, readout)
        self.mix = nn.Sequential(nn.Linear(readout * 3, 64), nn.SiLU(), nn.Dropout(cfg.dropout))
        if cfg.fusion in {"gated", "local"}:
            self.gates = nn.Linear(readout * 3, 9)
            with torch.no_grad():
                self.gates.bias.copy_(torch.eye(3).flatten() * 1.5)
            self.specialists = nn.Parameter(torch.randn(3, readout) * 0.15)
        self.detect = nn.Linear(64, 3)
        self.place, self.behavior = nn.Linear(64, 32), nn.Linear(64, 32)
        # Proxies exist only for IDs discovered in training answers. Place and Task
        # have no shared prototype or common numbering even at the same location.
        self.proxies = nn.Parameter(torch.randn(len(PEOPLE), 2, counts.size(-1), 32) * 0.1)
        self.condition = nn.Linear(40, 64, bias=False)
        self.current = nn.Linear(64, 5)
        self.daily = nn.Linear(64, 5)
        self.reconstruct = nn.Linear(64, OBS)
        self.forecast = nn.Linear(64, OBS)

        if cfg.rhythm:
            self.signal_projection = nn.Linear(RHYTHM_DIM, cfg.projection, bias=False)
        if cfg.fusion == "modulated":
            # Coarse history determines a bounded shift and gain for each of the
            # two faster streams. Zero initialization starts at concatenation.
            self.modulator = nn.Sequential(
                nn.Linear(readout, 8, bias=False), nn.SiLU(), nn.Linear(8, 4 * readout, bias=False)
            )
            nn.init.zeros_(self.modulator[-1].weight)

        if cfg.bridge == "latest":
            # Input only at the endpoint of the next coarser window. Keep
            # all upstream random masks paired with the unconnected model.
            with torch.random.fork_rng(devices=[]):
                self.links = nn.ModuleList()
                for _ in range(2):
                    adapter = nn.Sequential(
                        nn.Linear(readout, 6, bias=False), nn.Tanh(), nn.Linear(6, width, bias=False)
                    )
                    nn.init.zeros_(adapter[-1].weight)
                    self.links.append(adapter)
        if cfg.bridge in {"state", "bias"}:
            # Index by destination: hour to micro, day to hour.
            self.links = nn.ModuleList()
            for n in cfg.widths[:2]:
                output = 2 * n if cfg.bridge == "state" else width
                adapter = nn.Sequential(
                    nn.Linear(readout, 6, bias=False), nn.Tanh(), nn.Linear(6, output, bias=False)
                )
                nn.init.zeros_(adapter[-1].weight)
                self.links.append(adapter)

        if cfg.path_loss:
            # This training-only head decodes a long-scale label at each DAY
            # position directly from the state available at that position.
            self.path_head = nn.Linear(cfg.widths[2], 1)

        if cfg.trajectory != "last":
            self.temporal = TemporalReadout(cfg.trajectory, readout)
        if cfg.daily_update != "none":
            self.update_gate = UpdateGate(cfg.daily_update, readout)

    def _mask_series(self, series, level=0):
        # One mask per example and stream, shared over time. Per-step
        # resampling can manufacture an apparent short-lived change.
        p = self.cfg.locked_dropout
        if level == 2 and self.cfg.day_dropout is not None:
            p = self.cfg.day_dropout
        if self.training and p:
            mask = F.dropout(torch.ones_like(series[:, :1]), p, training=True)
            return series * mask
        return series

    def routes(self, flat):
        weight = torch.softmax(self.gates(flat).view(-1, 3, 3), -1)
        if self.cfg.fusion == "local":
            # At least 75% of each readout belongs to its own scale.
            weight = 0.25 * weight + 0.75 * torch.eye(3, device=flat.device, dtype=flat.dtype)
        return weight

    def projected(self, x, person, phase, signals=None):
        context = self.person(person) + self.phase(phase)
        projected = [
            self.project(series) + (context + self.resolution[k]).unsqueeze(1)
            for k, series in enumerate(x)
        ]
        if self.cfg.rhythm:
            if signals is None or len(signals) != 3:
                raise ValueError("Expected signals from all three observation windows")
            if self.cfg.raw_day_weight != 1.0:
                projected[2] = projected[2] * self.cfg.raw_day_weight
            if self.training and self.cfg.group_dropout:
                signals = (*signals[:2], mask_deviations(signals[2], self.cfg.group_dropout))
            projected = [z + self.signal_projection(values) for z, values in zip(projected, signals)]
        if self.cfg.locked_dropout or self.cfg.day_dropout:
            projected = [self._mask_series(series, k) for k, series in enumerate(projected)]
        return projected

    def encode(self, x, person, phase, signals=None, *, trace_day=False):
        if trace_day and not self.cfg.path_loss:
            raise ValueError("Path requested without an auxiliary head")
        projected = self.projected(x, person, phase, signals)
        if self.cfg.bridge in {"latest", "fine_first"}:
            return self.fine_first(projected)
        if self.cfg.bridge != "none":
            return self.linked(projected)
        if self.cfg.daily_update != "none":
            return self.daily_writes(projected)
        if self.cfg.trajectory != "last":
            sequences = self.trajectories(projected)
            layers = self.projections if self.cfg.tapered else [self.tap] * 3
            taps = self.temporal(sequences, layers, self.cfg.omit)
            if trace_day:
                return taps, self.path_head(sequences[2]).squeeze(-1)
            return taps
        if self.cfg.method == "single":
            # Chronologically within each scale, coarse to fine. One state is propagated
            # across boundaries. All three boundary readouts remain available to fusion.
            series = torch.cat(projected[::-1], dim=1)
            z = self.streams[0](series)[0]
            lengths = [part.shape[1] for part in projected]
            values = [z[:, -1], z[:, -lengths[0] - 1], z[:, lengths[2] - 1]]
            if trace_day:
                daily_path = z[:, : lengths[2]]
        elif trace_day:
            layers = self.streams if self.cfg.method == "independent" else [self.streams[0]] * 3
            values = [self._last(layers[k], projected[k]) for k in (0, 1)]
            daily_path = layers[2](projected[2])[0]
            values.append(daily_path[:, -1])
        elif self.cfg.method == "shared":
            # Three zero-initialized state pairs. Only the recurrent parameters are tied.
            values = [self._last(self.streams[0], seq) for seq in projected]
        else:
            values = [self._last(module, seq) for module, seq in zip(self.streams, projected)]
        if self.cfg.tapered:
            taps = torch.tanh(torch.stack([f(z) for f, z in zip(self.projections, values)], 1))
        else:
            taps = torch.tanh(self.tap(torch.stack(values, 1)))
        if self.cfg.omit >= 0:
            if self.cfg.method == "single":
                raise ValueError("The single state cannot be ablated by dropping a readout")
            active = torch.arange(3, device=taps.device) != self.cfg.omit
            taps = taps * active[None, :, None]
        if trace_day:
            return taps, self.path_head(daily_path).squeeze(-1)
        return taps

    def daily_writes(self, projected):
        sequences = self.trajectories(projected)
        layers = self.projections if self.cfg.tapered else [self.tap] * 3
        taps = torch.tanh(torch.stack([p(z[:, -1]) for p, z in zip(layers, sequences)], dim=1))
        days = sequences[2].size(1)
        # For one- and two-day windows recent_writes is the identity.
        if days > 2:
            cell = self.streams[-1]
            z = recent_writes(cell, projected[2], sequences[2])
            recent = torch.tanh(layers[2](z))
        else:
            recent = taps[:, 2]
        # Block each omitted path before the faster states can affect the gate.
        if self.cfg.omit >= 0:
            active = torch.arange(3, device=taps.device) != self.cfg.omit
            taps = taps * active[None, :, None]
            recent = recent * active[2]
        return self.update_gate(taps, recent)

    def trajectories(self, projected):
        if self.cfg.method == "single":
            order = projected[::-1]
            sequence = self.streams[0](torch.cat(order, dim=1))[0]
            return sequence.split([x.size(1) for x in order], dim=1)[::-1]
        layers = self.streams if self.cfg.method == "independent" else [self.streams[0]] * 3
        return tuple(layer(x if self.cfg.carry else x[:, -1:])[0] for layer, x in zip(layers, projected))

    def fine_first(self, projected):
        """Process micro, hourly, daily in turn. Add the latest known fine-scale
        summary only to the aligned last coarse input. No previous clock is revised.
        The single LSTM carries unbroken state across the changes in resolution.
        """
        previous, summaries = None, []
        for k, x in enumerate(projected):
            stream = self.streams[k if self.cfg.method == "independent" else 0]
            if not self.cfg.carry and self.cfg.method != "single":
                x = x[:, -1:]
            if k and self.cfg.bridge == "latest":
                correction = 0.5 * torch.tanh(self.links[k - 1](summaries[-1]))
                x = torch.cat((x[:, :-1], x[:, -1:] + correction[:, None]), 1)
            z, previous = stream(x, previous if self.cfg.method == "single" else None)
            project = self.projections[k] if self.cfg.tapered else self.tap
            tap = torch.tanh(project(z[:, -1]))
            summaries.append(tap * 0.0 if self.cfg.omit == k else tap)
        return torch.stack(summaries, 1)

    def linked(self, projected):
        """Condition the next-finer recurrence using the slower terminal representation.

        All three windows end by the same decision clock. Fine-scale states are
        recomputed for this clock only, never used as predictions at earlier times.
        A single-cell model keeps its state across the two boundaries. Both
        hierarchical models start from zero, plus any learned state correction.
        """
        if self.cfg.omit >= 0 and self.cfg.method == "single":
            raise ValueError("The single state cannot be ablated by dropping a readout")
        outputs = []
        previous = None
        for i in (2, 1, 0):
            stream = self.streams[i if self.cfg.method == "independent" else 0]
            sequence = projected[i]
            state = previous if self.cfg.method == "single" else None
            if not self.cfg.carry and self.cfg.method != "single":
                sequence = sequence[:, -1:]
            if i < 2:
                value = torch.tanh(self.links[i](outputs[-1]))
                if self.cfg.bridge == "state":
                    h, c = value.unsqueeze(0).chunk(2, -1)
                    delta = (0.5 * h.contiguous(), c.contiguous())
                    state = delta if state is None else (state[0] + delta[0], state[1] + delta[1])
                else:
                    sequence = sequence + 0.5 * value[:, None, :]
            encoded, previous = stream(sequence, state)
            layer = self.projections[i] if self.cfg.tapered else self.tap
            tap = torch.tanh(layer(encoded[:, -1]))
            # Multiplying here (and using bias-free links) removes both paths.
            outputs.append(tap * 0.0 if self.cfg.omit == i else tap)
        return torch.stack(outputs[::-1], 1)

    def _last(self, stream, seq):
        if not self.cfg.carry:
            seq = seq[:, -1:]
        return stream(seq)[0][:, -1]

    def _join(self, taps):
        if self.cfg.fusion != "modulated":
            return taps.flatten(1)
        shape = (-1, 2, 2, self.cfg.readout)
        shift, gain = torch.tanh(self.modulator(taps[:, 2])).view(*shape).unbind(1)
        adjusted = (taps[:, :2] - 0.5 * shift) * (1 + 0.5 * gain)
        if self.cfg.omit in (0, 1):
            adjusted = adjusted.clone()
            adjusted[:, self.cfg.omit] = 0
        return torch.cat([adjusted.flatten(1), taps[:, 2]], dim=1)

    def representations(self, taps):
        flat = self._join(taps)
        if not (self.training and self.cfg.separate_gradients):
            z = self.mix(flat)
            return flat, z, z, z
        # All tasks have access to the same information, even during fitting.
        # Only the backward flow to the taps changes. Reuse one dropout mask
        # so that the three routes have identical forward values.
        mask = self.mix[2](flat.new_ones((len(flat), self.mix[0].out_features)))

        def project(x):
            return self.mix[1](self.mix[0](x)) * mask

        fast, slow = taps[:, :2], taps[:, 2:]
        focus_fast = self._join(torch.cat([fast, slow.detach()], 1))
        focus_slow = self._join(torch.cat([fast.detach(), slow], 1))
        return flat, project(flat), project(focus_fast), project(focus_slow)

    def forward(self, batch):
        args = (batch["x"], batch["person"], batch["phase"], batch.get("signals"))
        if self.cfg.path_loss and self.training and self.cfg.omit != 2:
            taps, path = self.encode(*args, trace_day=True)
            return dict(self.heads(batch, taps), daily_path=path)
        return self.heads(batch, self.encode(*args))

    def heads(self, batch, taps):
        flat, z, fast, slow = self.representations(taps)
        groups = batch["history"].reshape(-1, 2, 4, 10)
        known = groups[..., 5:]
        centered = torch.cat([(groups[..., :5] - 3) * known, known], -1).flatten(2)
        context = self.condition(centered)
        if self.training and self.cfg.separate_gradients:
            current = self.detect(fast + context.mean(1))
            habitual = self.detect(slow + context.mean(1))
            logits = torch.cat([current[:, :2], habitual[:, 2:]], 1)
        elif self.cfg.fusion == "local":
            # The common nonlinear path still supports all auxiliary tasks.
            # Do not allow it to bypass the routing constraint for the alarms.
            logits = self.detect(context.mean(1))
            local = F.dropout(taps, self.cfg.dropout, self.training)
            logits = logits + ((self.routes(flat) @ local) * self.specialists).sum(-1)
        else:
            logits = self.detect(z + context.mean(1))
            if self.cfg.fusion == "gated":
                logits = logits + ((self.routes(flat) @ taps) * self.specialists).sum(-1)
        place = F.normalize(torch.tanh(self.place(z)), dim=1)
        behavior = F.normalize(torch.tanh(self.behavior(z)), dim=1)
        units = torch.stack([place, behavior], 1)
        person = batch["person"]
        prototypes = F.normalize(self.proxies, dim=-1)
        sims = (prototypes[person] * units[:, :, None]).sum(-1)
        sims = sims.masked_fill(self.day_counts[person] < 1, -2.0)
        h = z[:, None] + context
        residual = torch.stack([self.current(h[:, 0]), self.daily(h[:, 1])], 1)
        mean = groups[:, :, 0, :5].clamp(1.1, 4.9)
        ema = 1 + 4 * torch.sigmoid(residual + torch.logit((mean - 1) / 4))
        return dict(
            place=place,
            behavior=behavior,
            current=ema[:, 0],
            daily=ema[:, 1],
            next=self.forecast(units.flatten(1)),
            reconstruction=self.reconstruct(z),
            logits=logits,
            similarity=sims,
            ema=ema,
            representation=z,
        )

    def describe(self, strides):
        cfg = self.cfg
        hidden = cfg.hidden
        steps = sum(strides)
        # Matrix multiplications in the encoder, excluding bias and elementwise ops.
        macs = steps * cfg.projection * OBS + 6 * cfg.projection
        if cfg.rhythm:
            macs += steps * cfg.projection * RHYTHM_DIM
        if hasattr(self, "links"):
            macs += sum(p.numel() for p in self.links.parameters())
        if cfg.trajectory != "last":
            macs += 2 * sum(cfg.widths) * cfg.readout + sum(
                p.numel() for p in self.temporal.links.parameters()
            )
        if cfg.daily_update != "none":
            days = strides[2] if cfg.carry or cfg.method == "single" else 1
            n = cfg.widths[2]
            if days > 2:
                macs += 8 * n * (cfg.projection + n) + n * cfg.readout
            macs += sum(p.numel() for p in self.update_gate.parameters() if p.ndim == 2)
        for n, length in zip(cfg.widths, strides):
            count = length if cfg.carry or cfg.method == "single" else 1
            macs += 4 * n * (cfg.projection + n) * count + n * cfg.readout
        return dict(
            parameters=sum(p.numel() for p in self.parameters() if p.requires_grad),
            recurrent=sum(p.numel() for p in self.streams.parameters()),
            encoder_mac=macs,
            steps=strides,
            settings=asdict(cfg),
            hidden=hidden if len(set(cfg.widths)) == 1 else list(cfg.widths),
        )


def torch_batch(values):
    return {
        key: tuple(map(torch.from_numpy, x)) if isinstance(x, tuple) else torch.from_numpy(x)
        for key, x in values.items()
    }


def mask_current(batch, prob):
    """Mask measurements, their presence flags and text jointly. Return original target and mask."""
    micro = batch["x"][0]
    last = micro[:, -1].clone()
    choose = torch.rand(len(last), D, device=last.device) < prob
    ignore = [
        COL[name]
        for name in (
            "hour_sin",
            "hour_cos",
            "weekday_sin",
            "weekday_cos",
            "elapsed",
            "heartbeat_age",
            "collection_enabled",
        )
    ]
    choose[:, ignore] = False
    choose &= last[:, D : 2 * D].bool()
    text = choose[:, COL["text_chars"], None].expand(-1, TEXT_DIM)
    mask = torch.cat([choose, torch.zeros_like(choose), text], 1)
    micro[:, -1].masked_fill_(torch.cat([choose, choose, text], 1), 0)
    return last, mask


def masked_average(value, mask):
    return (value * mask).sum() / mask.sum().clamp_min(1)


def losses(
    output,
    y,
    weights,
    *,
    focal=0.0,
    aux=0.15,
    ssl=0.025,
    reconstruction=None,
    soft_f1=0.0,
    path_loss=0.0,
    keep_short_bce=False,
):
    logits = output["logits"]
    truth = y["y"].float()
    point = F.binary_cross_entropy_with_logits(logits, truth, reduction="none", pos_weight=weights)
    if focal > 0:
        focused = point * (truth - logits.sigmoid()).abs().pow(focal)
        point = torch.cat([point[:, :1], focused[:, 1:]], 1) if keep_short_bce else focused
    if "edge" in y:
        point = point * y["edge"]
    alert = point.mean()
    if soft_f1:
        alert = alert + soft_f1 * soft_f1_loss(logits, truth)
    if path_loss:
        history = F.binary_cross_entropy_with_logits(
            output["daily_path"], y["path_target"].float(), reduction="none", pos_weight=weights[2]
        )
        alert = alert + path_loss * masked_average(history, y["path_valid"])
    mask = y["ema"] > 0
    ema = masked_average(F.smooth_l1_loss(output["ema"], y["ema"], reduction="none"), mask)
    labels = y["ids"].long()
    sims = output["similarity"].flatten(0, 1)
    pair = F.cross_entropy(10 * sims, labels.clamp_min(0).flatten(), reduction="none")
    identity = masked_average(pair, (labels >= 0).flatten())
    value = alert + aux * (ema + 0.32 * identity)
    extra = alert.new_zeros(())
    if ssl and reconstruction is not None:
        target, selected = reconstruction
        values = y["future_mask"]
        next_mask = torch.cat(
            [values, torch.zeros_like(values), values[:, COL["text_chars"], None].expand(-1, TEXT_DIM)], 1
        )
        extra = masked_average((output["next"] - y["future"]).square(), next_mask) + masked_average(
            (output["reconstruction"] - target).square(), selected
        )
        value = value + ssl * extra
    return value, torch.stack([alert, ema, identity, extra]).detach()


def decisions(sims):
    """Closed-set candidate for evaluation; display gates are evaluated separately."""
    top, pos = torch.topk(sims, 2, dim=-1)
    return pos[..., 0], top[..., 0], top[..., 0] - top[..., 1]
