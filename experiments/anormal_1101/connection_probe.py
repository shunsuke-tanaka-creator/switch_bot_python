"""Development-only diagnostic of the use of learned cross-scale links.

A fixed-weight intervention measures reliance of an already fitted model. A separate
retrained baseline is required to measure the gain from adding a link during fitting.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from .channel_probe import evaluate
from .common import CLOCK, PROTOCOL, load_npz, read_json
from .network import NEURAL
from .prepare import features_dir
from .runtime import Engine
from .scoring import save_rows
from .trial import experiment_folder, predict
from .windows import WindowBank, targets


@contextmanager
def disable(net):
    """Zero only the learned corrections. Restore the modules even on failure."""
    if net.training:
        raise ValueError("Never disable links while fitting")
    links = list(getattr(net, "links", ()))
    if hasattr(net, "temporal"):
        links.extend(net.temporal.links)
    if hasattr(net, "update_gate") and hasattr(net.update_gate, "link"):
        links.append(net.update_gate.link)
    if hasattr(net, "modulator"):
        links.append(net.modulator)
    if not links:
        raise ValueError("No cross-scale correction to disable")
    handles = []
    try:
        for link in links:
            handles.append(link.register_forward_hook(lambda mod, args, out: torch.zeros_like(out)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def run(root, name):
    dest = root / "diagnostics" / name / "connection.csv"
    if dest.exists():
        return dest
    truth = targets(root, "dev", read_json(features_dir(root) / "catalog.json"))["y"].astype(bool)
    bank = None
    results = []
    for method in NEURAL:
        for seed in PROTOCOL["development_seeds"]:
            source = experiment_folder(root, name, method, seed)
            engine = Engine(source)
            if bank is None or bank.windows != engine.windows:
                bank = WindowBank(root, engine.windows)
            observed = load_npz(source / "dev.npz")["prob"]
            with disable(engine.state):
                p, _ = predict(engine.state, bank, "dev", scores_only=True)
            scores = np.stack([observed, p["prob"]])
            changed = np.mean((observed >= engine.cut) != (p["prob"] >= engine.cut), axis=(0, 1))
            for row in evaluate(truth, scores, engine.cut, [(None, "on"), (None, "off")]):
                if row.pop("subset") == "off":
                    row.pop("stream")
                    results.append(
                        dict(
                            variant=name,
                            method=method,
                            seed=seed,
                            changed=changed[CLOCK.index(row["horizon"])],
                            **row,
                        )
                    )
            print(name, method, seed, np.round(changed, 4), flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_rows(dest, results)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    for name in args.names:
        print(run(args.root, name))
