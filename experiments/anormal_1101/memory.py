"""Local temporal sensitivity on balanced development hours, before model selection.

This is a diagnostic of the fitted map at its input, not a causal intervention or
a replacement for retrained ablations. Daily bins themselves span 24 h, so the
index is a lag at the *end* of an integration period.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .common import CLOCK, PEOPLE
from .network import NEURAL, torch_batch
from .runtime import Engine
from .scoring import save_rows
from .trial import experiment_folder
from .windows import WindowBank, ids_for

SCALES = ("5min", "hour", "day")


def uniform_sample(n):
    rng = np.random.default_rng(828771)
    return np.stack([np.sort(rng.choice(seq, size=n, replace=False)) for seq in ids_for("dev")])


def lags(windows):
    h, d = windows.offsets()
    return np.arange(windows.steps[0] - 1, -1, -1) * 5 / 60, h, d


def quantile(lag, mass, probability):
    if mass.sum() == 0:
        return None
    order = np.argsort(lag)
    idx = np.searchsorted(np.cumsum(mass[order]), probability * mass.sum(), side="left")
    return float(lag[order[min(idx, len(order) - 1)]])


def trace(network, bank, codes, batch_size):
    """L2 norm per observation token, averaged over equal numbers of hours per person."""
    network.eval()
    points = codes.ravel()
    steps = bank.windows.steps
    totals = [np.zeros((3, length), np.float64) for length in steps]
    for start in range(0, len(points), batch_size):
        active = points[start : start + batch_size]
        batch = torch_batch(bank.input(active))
        inputs = batch["x"] + batch.get("signals", ())
        for tensor in inputs:
            tensor.requires_grad_(True)
        with torch.enable_grad():
            logits = network(batch)["logits"]
            for k in range(3):
                grad = torch.autograd.grad(
                    logits[:, k].sum(), inputs, allow_unused=True, retain_graph=k < 2
                )
                for s in range(3):
                    vectors = [v for v in grad[s::3] if v is not None]
                    if vectors:
                        norm = torch.linalg.vector_norm(torch.cat(vectors, -1), dim=-1)
                        totals[s][k] += norm.double().sum(0).cpu().numpy()
    return [total / len(points) for total in totals]


def profile(root, name, method, seed, codes):
    dest = experiment_folder(root, name, method, seed)
    if not (dest / "result.json").exists():
        return [], []
    engine = Engine(dest)
    bank = WindowBank(root, engine.windows)
    values = trace(engine.state, bank, codes, min(128, codes.shape[-1]))
    gross = np.stack([v.sum(1) for v in values]).sum(0)
    details, curves = [], []
    for k, horizon in enumerate(CLOCK):
        for s, lag in enumerate(lags(engine.windows)):
            w = values[s][k]
            peak = w.sum()
            idx = dict(
                variant=name,
                method=method,
                seed=seed,
                samples=codes.size,
                horizon=horizon,
                scale=SCALES[s],
            )
            details.append(
                dict(
                    idx,
                    magnitude=peak,
                    share=peak / max(gross[k], 1e-20),
                    median_hours=quantile(lag, w, 0.5),
                    p90_hours=quantile(lag, w, 0.9),
                    last=w[-1] / max(peak, 1e-20),
                    week_or_older=w[lag >= 24 * 7].sum() / max(peak, 1e-20),
                    beyond_28days=w[lag >= 24 * 28].sum() / max(peak, 1e-20),
                    prior_year=w[lag >= 24 * 350].sum() / max(peak, 1e-20),
                )
            )
            curves.extend(dict(idx, hours_ago=dt, sensitivity=value) for dt, value in zip(lag, w))
    fifth = details[-1]
    print(
        name,
        method,
        seed,
        "long/day",
        *(f"{fifth[m]:.4g}" for m in ("share", "p90_hours", "week_or_older", "prior_year")),
        flush=True,
    )
    return details, curves


def run(root, names, methods, seeds, n):
    codes = uniform_sample(n)
    if codes.shape != (len(PEOPLE), n):
        raise ValueError("Unbalanced sample")
    for name in names:
        for method in methods:
            for seed in seeds:
                dest = root / "diagnostics" / name / "memory" / method / str(seed)
                if (dest / "summary.csv").exists():
                    continue
                rows, curves = profile(root, name, method, seed, codes)
                if rows:
                    dest.mkdir(exist_ok=True, parents=True)
                    save_rows(dest / "lags.csv", curves)
                    save_rows(dest / "summary.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--methods", nargs="+", choices=NEURAL, default=NEURAL)
    p.add_argument("--seeds", nargs="+", type=int, default=[37])
    p.add_argument("--n", type=int, default=192)
    args = p.parse_args()
    run(args.root, args.names, args.methods, args.seeds, args.n)
