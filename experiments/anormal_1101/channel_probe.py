"""Development-only sensitivity to deviations in specific input channels.

Set signed deviations and their magnitudes to zero at observed positions. This
moves the derived inputs to the person's baseline; observation flags and the
original 98 features remain available. This is an off-distribution stress test,
not a causal interpretation, feature attribution, or a retrained ablation.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .common import CLOCK, PROTOCOL, load_npz, read_json
from .metrics import confusions, statistics
from .network import NEURAL, torch_batch
from .prepare import features_dir
from .rhythm import MEASURES
from .runtime import Engine
from .scoring import save_rows
from .trial import experiment_folder
from .windows import WindowBank, targets

SUBSETS = {
    "typing": (
        "typing_pace",
        "edit_share",
        "pause_share",
        "length",
        "frequency",
        "session_sin",
        "session_cos",
    ),
    "motion": ("walk_rate", "steps", "stride", "speed"),
    "doors": ("outer_door", "inner_door", "door_sin", "door_cos"),
    "charging": ("charging",),
    "all": MEASURES,
}
STREAMS = ("5min", "hour", "day")


def baseline(batch, level, subset):
    values = list(batch["signals"])
    z = values[level].clone()
    n = len(MEASURES)
    if z.shape[-1] != n * 3:
        raise ValueError("Wrong signed, absolute or observation flags")
    fields = [offset + MEASURES.index(name) for name in SUBSETS[subset] for offset in (0, n)]
    z[..., fields] = 0
    values[level] = z
    return dict(batch, signals=tuple(values))


@torch.inference_mode()
def predictions(engine, bank, probes, observed):
    if not engine.windows.rhythm or engine.statistical or bank.part != "prefix":
        raise ValueError("Requires development observations and a neural model using personal deviations")
    net = engine.state.eval()
    codes = bank.positions("dev")
    results = np.empty((len(probes), codes.size, len(CLOCK)), np.float32)
    for start in range(0, codes.size, 512):
        part = slice(start, start + 512)
        batch = torch_batch(bank.input(codes.ravel()[part]))
        for i, (level, group) in enumerate(probes):
            view = batch if level is None else baseline(batch, level, group)
            results[i, part] = torch.sigmoid(net(view)["logits"]).numpy()
    result = results.reshape(len(probes), *codes.shape, len(CLOCK))
    np.testing.assert_allclose(result[0], observed, rtol=1e-5, atol=1e-6)
    return result


def evaluate(truth, values, cut, probes):
    metrics = statistics(confusions(truth[None], values >= cut, axis=2))
    for i, (level, group) in enumerate(probes):
        for k, horizon in enumerate(CLOCK):
            delta = values[i, :, :, k] - values[0, :, :, k]
            yield dict(
                stream=STREAMS[level] if level is not None else "reference",
                subset=group,
                horizon=horizon,
                f1=float(metrics["f1"][i, :, k].mean()),
                f1_loss=float((metrics["f1"][0, :, k] - metrics["f1"][i, :, k]).mean()),
                fpr=float(metrics["fpr"][i, :, k].mean()),
                recall=float(metrics["recall"][i, :, k].mean()),
                change_on_positives=float(delta[truth[:, :, k]].mean()) if truth[:, :, k].any() else None,
                mean_abs_change=float(np.abs(delta).mean()),
            )


def run(root, name):
    catalog = read_json(features_dir(root) / "catalog.json")
    truth = targets(root, "dev", catalog)["y"].astype(bool)
    directory = root / "diagnostics" / name / "channel_probe"
    directory.mkdir(parents=True, exist_ok=True)
    probes = [(None, "none")] + [(level, k) for level in range(3) for k in SUBSETS]
    for seed in PROTOCOL["development_seeds"]:
        for method in NEURAL:
            dest = directory / f"{method}-{seed}.csv"
            if dest.exists():
                with dest.open(encoding="utf8") as f:
                    if len(list(csv.DictReader(f))) != len(probes) * len(CLOCK):
                        raise ValueError("Incomplete sensitivity file")
                continue
            source = experiment_folder(root, name, method, seed)
            engine = Engine(source)
            bank = WindowBank(root, engine.windows)
            observed = load_npz(source / "dev.npz")["prob"]
            values = predictions(engine, bank, probes, observed)
            output = [
                dict(variant=name, method=method, seed=seed, **row)
                for row in evaluate(truth, values, engine.cut, probes)
            ]
            temp = dest.with_suffix(".partial")
            save_rows(temp, output)
            temp.replace(dest)
            print(dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("variant")
    args = parser.parse_args()
    run(args.root, args.variant)
