"""Check for local interference of horizon losses on recurrent parameters in development.

This is a post-fit probe with frozen weights, dropout off and a common class-weighted
binary log loss. The gradients are never fed to an optimizer. No 2034 targets or inputs.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import CAL_END, CLOCK, PROTOCOL
from .memory import uniform_sample
from .network import NEURAL, torch_batch
from .runtime import Engine
from .scoring import save_rows
from .trial import experiment_folder
from .windows import WindowBank, targets, unpack


def balanced_groups(size=16, groups=24):
    """Each group contains the same number of distinct evaluated times per subject."""
    sampled = uniform_sample(size * groups)
    rng = np.random.default_rng(79283)
    permuted = np.stack([rng.permutation(x) for x in sampled])
    return permuted.reshape(len(permuted), groups, size).transpose(1, 0, 2).reshape(groups, -1)


def gradients(net, batch, target, weights):
    logits = net(batch)["logits"]
    loss = F.binary_cross_entropy_with_logits(logits, target.float(), pos_weight=weights, reduction="none")
    # Include both LSTM kernel matrices but exclude biases, projection and readout.
    parameter = tuple(v for k, v in net.streams.named_parameters() if "weight" in k)
    result = []
    for j in range(len(CLOCK)):
        tensors = torch.autograd.grad(loss[:, j].mean(), parameter, retain_graph=j + 1 < len(CLOCK))
        result.append(torch.cat([g.flatten() for g in tensors]))
    return torch.stack(result).detach().double().cpu().numpy()


def cosines(g):
    """Dot-product diagnostic in the native parameterization of one method."""
    for a, b in combinations(range(len(CLOCK)), 2):
        na, nb = np.linalg.norm(g[a]), np.linalg.norm(g[b])
        if not (na > 0 and nb > 0):
            continue
        cosine = (g[a] @ g[b]) / (na * nb)
        yield dict(
            first=CLOCK[a], second=CLOCK[b], norm_a=na, norm_b=nb, cosine=cosine, negative=int(cosine < 0)
        )


def run(root, variants):
    panels = balanced_groups()
    for variant in variants:
        rows = []
        for method in NEURAL:
            for seed in PROTOCOL["development_seeds"]:
                dest = experiment_folder(root, variant, method, seed)
                engine = Engine(dest)
                net = engine.state.eval()
                bank = WindowBank(root, engine.windows)
                truth = targets(root, "dev", bank.catalog)["y"]
                weights = torch.tensor(engine.result["pos_weight"], dtype=torch.float32)
                for i, codes in enumerate(panels):
                    p, hour = unpack(codes)
                    data = torch_batch(bank.input(codes))
                    target = torch.from_numpy(truth[p, hour - CAL_END])
                    g = gradients(net, data, target, weights)
                    for row in cosines(g):
                        rows.append(
                            dict(
                                variant=variant, method=method, seed=seed, group=i, size=len(codes), **row
                            )
                        )
                del bank, engine, net
        target = root / "diagnostics" / variant
        target.mkdir(exist_ok=True, parents=True)
        save_rows(target / "gradient.csv", rows)
        print(variant, len(rows), flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("root", type=Path)
    arg.add_argument("variants", nargs="+")
    args = arg.parse_args()
    run(args.root, args.variants)
