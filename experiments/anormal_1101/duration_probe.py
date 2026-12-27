"""Development only. How much daily history does a fitted detector actually use?

Keep all weights and calibrated thresholds fixed. Replace only the visible daily
suffix, exactly as in random length training. Inspect onset, sustained change,
recovery and false alarms separately. No 2034 input or selection by these probes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .common import CLOCK, PROTOCOL, load_npz
from .metrics import confusions, statistics
from .network import NEURAL, torch_batch
from .runtime import Engine
from .scoring import save_rows
from .transitions import elapsed
from .trial import experiment_folder
from .windows import WindowBank, targets

DAYS = (2, 4, 7, 14, 28)


def visible(batch, days):
    """Slice daily channels together. Keep fast streams and metadata intact."""
    if days <= 0 or days > batch["x"][2].shape[1]:
        raise ValueError("Invalid daily suffix")
    out = dict(batch)
    for key in ("x", "signals"):
        if key not in batch:
            continue
        a, b, c = batch[key]
        if c.shape[1] != batch["x"][2].shape[1]:
            raise ValueError("Signals must use the same timestamps")
        out[key] = a, b, c[:, -days:]
    return out


@torch.inference_mode()
def suffixes(net, bank):
    if net.training or bank.part != "prefix" or bank.windows.annual or bank.windows.days != DAYS[-1]:
        raise ValueError("Use the fitted detector and 28 consecutive daily observations in development")
    codes = bank.positions("dev")
    out = np.empty((len(DAYS) - 1, codes.size, 3), np.float32)
    for i in range(0, codes.size, 512):
        batch = torch_batch(bank.input(codes.ravel()[i : i + 512]))
        for j, d in enumerate(DAYS[:-1]):
            out[j, i : i + 512] = net(visible(batch, d))["logits"].sigmoid().numpy()
    return out.reshape(len(DAYS) - 1, *codes.shape, 3)


def periods(y):
    """Exclude only left-censored ages from the age-specific rows."""
    age = elapsed(y)[:, :, 2]
    state = y[:, :, 2].astype(bool)
    for side, valid in (("start", state), ("end", ~state)):
        for a, b in ((1, 1), (2, 3), (4, 7), (8, 14), (15, None)):
            mask = valid & (age > (a - 1) * 24)
            if b is not None:
                mask &= age <= b * 24
            yield side, a, b, mask


def rows(y, masks, p, base, cut):
    flag, original = (values >= cut for values in (p, base))
    scores = statistics(confusions(y, flag))
    macro = scores["f1"].mean()
    for k, horizon in enumerate(CLOCK):
        yield dict(
            horizon=horizon,
            phase="overall",
            first_day=None,
            last_day=None,
            n=y[:, :, k].size,
            people=len(y),
            alert_rate=flag[:, :, k].mean(),
            change_rate=(flag[:, :, k] != original[:, :, k]).mean(),
            macro=macro,
            f1=scores["f1"][:, k].mean(),
            recall=scores["recall"][:, k].mean(),
            fpr=scores["fpr"][:, k].mean(),
        )
    for side, a, b, mask in masks:
        support = mask.sum(1)
        valid = support > 0

        def rate(values):
            hit = (mask & values).sum(1)
            return (hit[valid] / support[valid]).mean() if valid.any() else None

        yield dict(
            horizon="long",
            phase=side,
            first_day=a,
            last_day=b,
            n=mask.sum(),
            people=valid.sum(),
            alert_rate=rate(flag[:, :, 2]),
            change_rate=rate(flag[:, :, 2] != original[:, :, 2]),
            macro=None,
            f1=None,
            recall=None,
            fpr=None,
        )


def run(root, name):
    dest = root / "diagnostics" / name / "duration.csv"
    if dest.exists():
        return dest
    records, bank = [], None
    for method in NEURAL:
        for seed in PROTOCOL["development_seeds"]:
            path = experiment_folder(root, name, method, seed)
            engine = Engine(path)
            if bank is None:
                bank = WindowBank(root, engine.windows)
                y = targets(root, "dev", bank.catalog)["y"]
                masks = list(periods(y))
            if bank.windows != engine.windows:
                raise ValueError("All variants must use the same input")
            base = load_npz(path / "dev.npz")["prob"]
            estimates = suffixes(engine.state, bank)
            for d, p in zip(DAYS, (*estimates, base), strict=True):
                for row in rows(y, masks, p, base, engine.cut):
                    records.append(dict(variant=name, method=method, seed=seed, days=d, **row))
            print(name, method, seed, flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_rows(dest, records)
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("variants", nargs="+")
    args = p.parse_args()
    for name in args.variants:
        print(run(args.root, name))
