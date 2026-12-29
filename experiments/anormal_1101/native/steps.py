"""Same participants, hours, loss reduction and optimizer steps under both update rules."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch

from .. import carry
from ..common import FIT_END, PEOPLE, WARMUP
from ..network import decisions, losses, mask_current, torch_batch
from ..trial import predict
from ..windows import RANGES, batch_targets
from .state import DAYS, HOURS, advance

N = len(PEOPLE)


def forward(net, data, states):
    taps, states = advance(net, data, N, len(data["person"]) // N, states)
    return net.heads(data, taps), states


@torch.no_grad()
def warm(net, bank, stop):
    net.eval()
    state = None
    for codes, data in carry.blocks(bank, 0, stop, DAYS):
        _, state = advance(net, data, N, codes.shape[1], state)
    return state


@torch.inference_mode()
def forecast(net, bank, part, *, stream, scores_only=False):
    """A replay starts at the same time for every fit and never consumes a training state."""
    if (
        bank.part != "prefix"
        or not bank.windows.fixed_day
        or part not in ("cal", "dev")
    ):
        raise ValueError("Development with midnight-aligned features only")
    if not stream:
        fields, elapsed = predict(net, bank, part, scores_only=scores_only)
        return fields, {"warm_s": 0.0, "infer_s": elapsed}
    lo, hi = RANGES[part]
    before = perf_counter()
    state = warm(net, bank, lo)
    warmed = perf_counter()
    values = {}
    for codes, data in carry.blocks(bank, lo, hi, DAYS):
        output, state = forward(net, data, state)
        emit = {"prob": output["logits"].sigmoid()}
        if not scores_only:
            ids, confidence, margin = decisions(output["similarity"])
            emit.update(
                ids=ids.short(), confidence=confidence, margin=margin, ema=output["ema"]
            )
        for k, tensor in emit.items():
            values.setdefault(k, []).append(
                tensor.reshape(N, codes.shape[1], *tensor.shape[1:]).numpy()
            )
    result = {k: np.concatenate(v, 1) for k, v in values.items()}
    if result["prob"].shape != (N, hi - lo, 3):
        raise ArithmeticError("Lost a prediction clock")
    return result, {"warm_s": warmed - before, "infer_s": perf_counter() - warmed}


def gather(obs, truth, codes):
    values = batch_targets(truth, codes)
    values["future"], values["future_mask"] = obs.supervise(codes)
    return torch_batch(values)


def loss(output, labels, reconstruction, weights, fit):
    return losses(
        output,
        labels,
        weights,
        aux=fit.auxiliary,
        ssl=fit.ssl,
        reconstruction=reconstruction,
    )


def calendar_days(codes):
    """Each loss is reduced over one complete day and all participants."""
    return codes.reshape(N, -1, HOURS).transpose(1, 0, 2).reshape(-1, N * HOURS)


def stream_gradient(net, obs, truth, codes, data, state, weights, fit):
    labels = gather(obs, truth, codes.ravel())
    reconstruction = mask_current(data, fit.masking)
    output, state = forward(net, data, state)
    indices = calendar_days(np.arange(codes.size))
    parts = []
    for day in indices:
        targets = {k: a[day] for k, a in labels.items()}
        pred = {k: a[day] for k, a in output.items()}
        masks = tuple(a[day] for a in reconstruction)
        parts.append(loss(pred, targets, masks, weights, fit)[0])
    cost = torch.stack(parts).mean()
    cost.backward()
    return state, cost.detach().item()


def window_gradient(net, obs, truth, codes, weights, fit):
    # A day at a time bounds memory. Dividing by the *actual* number of
    # days also gives the final three-day chunk its correct reduction.
    rows = calendar_days(codes)
    subtotal = 0.0
    for day in rows:
        data = torch_batch(obs.input(day))
        labels = gather(obs, truth, day)
        reconstruction = mask_current(data, fit.masking)
        cost, _ = loss(net(data), labels, reconstruction, weights, fit)
        (cost / len(rows)).backward()
        subtotal += cost.detach().item()
    return subtotal / len(rows)


def epoch(net, optimizer, bank, truth, weights, fit, *, stream):
    if bank.part != "prefix" or not bank.windows.fixed_day or not fit.ssl:
        raise ValueError("Use the fixed r25 development recipe")
    start = perf_counter()
    state = warm(net, bank, WARMUP) if stream else None
    net.train()
    total = count = steps = 0
    positions = bank.positions("train")
    if not np.array_equal(
        positions % 100_000, np.tile(np.arange(WARMUP, FIT_END), (N, 1))
    ):
        raise ValueError("Incorrect training clocks")
    if stream:
        batches = carry.blocks(bank, WARMUP, FIT_END, DAYS)
    else:
        batches = (
            (positions[:, i : i + DAYS * HOURS], None)
            for i in range(0, positions.shape[1], DAYS * HOURS)
        )
    for codes, data in batches:
        optimizer.zero_grad(set_to_none=True)
        if stream:
            state, value = stream_gradient(
                net, bank, truth, codes, data, state, weights, fit
            )
        else:
            value = window_gradient(net, bank, truth, codes, weights, fit)
        torch.nn.utils.clip_grad_norm_(
            net.parameters(), fit.clip, error_if_nonfinite=True
        )
        optimizer.step()
        total += value * codes.size
        count += codes.size
        steps += 1
    if count != (FIT_END - WARMUP) * N:
        raise ArithmeticError("Incomplete training pass")
    return {
        "loss": total / count,
        "steps": steps,
        "hours": count,
        "train_s": perf_counter() - start,
    }
