"""Development-only intervention on the three additive readout terms.

Recurrent trajectories, trained gates and all terminal hidden states are fixed.
Only the addition of each change to that stream's readout is toggled. When the
gates depend on another level, their original contextual inputs are retained.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import torch

from .channel_probe import STREAMS
from .common import CLOCK, PROTOCOL, load_npz, read_json
from .metrics import confusions, statistics
from .network import NEURAL, torch_batch
from .prepare import features_dir
from .runtime import Engine
from .scoring import save_rows
from .transitions import intervals, profile
from .trial import experiment_folder
from .windows import WindowBank, targets

# Bit j specifies inclusion of stream j. Row 0 has no change term, row 7 is the original.
SUBSETS = np.array([[bool(i & (1 << j)) for j in range(3)] for i in range(8)])


def switched_taps(net, batch):
    if net.training or net.cfg.trajectory == "last" or net.cfg.omit != -1:
        raise ValueError("Requires a fitted trajectory readout with all streams")
    projected = net.projected(batch["x"], batch["person"], batch["phase"], batch.get("signals"))
    trajectories = net.trajectories(projected)
    layers = net.projections if net.cfg.tapered else [net.tap] * 3
    full = net.temporal(trajectories, layers, -1)
    last = torch.stack([layer(z[:, -1]) for z, layer in zip(trajectories, layers)], 1).tanh()
    flags = torch.as_tensor(SUBSETS, device=full.device)[:, None, :, None]
    return torch.where(flags, full[None], last[None])


def increments(values):
    """Equal-weight mean marginal contributions, over all orders of the three terms."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) != len(SUBSETS):
        raise ValueError("Require every readout combination")
    out = np.zeros((3, *values.shape[1:]))
    for order in itertools.permutations(range(3)):
        previous = 0
        for level in order:
            current = previous | (1 << level)
            out[level] += (values[current] - values[previous]) / 6
            previous = current
    np.testing.assert_allclose(out.sum(0), values[7] - values[0], rtol=0, atol=1e-10)
    return out


@torch.inference_mode()
def predictions(engine, bank, observed):
    if bank.part != "prefix" or engine.statistical:
        raise ValueError("Requires a neural development run")
    net = engine.state.eval()
    codes = bank.positions("dev")
    out = np.empty((len(SUBSETS), codes.size, len(CLOCK)), dtype=np.float32)
    for start in range(0, codes.size, 512):
        part = slice(start, start + 512)
        batch = torch_batch(bank.input(codes.ravel()[part]))
        for index, taps in enumerate(switched_taps(net, batch)):
            out[index, part] = torch.sigmoid(net.heads(batch, taps)["logits"]).numpy()
    values = out.reshape(len(SUBSETS), *codes.shape, len(CLOCK))
    np.testing.assert_array_equal(values[7], observed)
    return values


def evaluate(truth, flags, masks):
    metrics = statistics(confusions(truth[None], flags, axis=2))
    totals = {key: metrics[key].mean(axis=1) for key in ("f1", "recall", "fpr")}
    for side in ("after_start", "after_end"):
        subset = [entry for entry in masks if entry[1] == side and entry[2] == 1]
        totals[side] = np.array([[entry["alert_rate"] for entry in profile(subset, arm)] for arm in flags])
    for metric, values in totals.items():
        for k, horizon in enumerate(CLOCK):
            col = values[:, k]
            effects = increments(col)
            yield dict(
                horizon=horizon,
                metric=metric,
                **{f"subset_{i}": v for i, v in enumerate(col)},
                **dict(zip(STREAMS, effects)),
            )


def run(root, name):
    path = root / "diagnostics" / name / "trajectory.csv"
    if path.exists():
        return path
    truth = targets(root, "dev", read_json(features_dir(root) / "catalog.json"))["y"].astype(bool)
    masks = list(intervals(truth))
    bank = None
    records = []
    for method in NEURAL:
        for seed in PROTOCOL["development_seeds"]:
            source = experiment_folder(root, name, method, seed)
            engine = Engine(source)
            if bank is None or bank.windows != engine.windows:
                bank = WindowBank(root, engine.windows)
            observed = load_npz(source / "dev.npz")["prob"]
            estimates = predictions(engine, bank, observed)
            records.extend(
                dict(variant=name, method=method, seed=seed, **r)
                for r in evaluate(truth, estimates >= engine.cut, masks)
            )
            print(name, method, seed, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    save_rows(partial, records)
    partial.replace(path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    for variant in args.names:
        print(run(args.root, variant))
