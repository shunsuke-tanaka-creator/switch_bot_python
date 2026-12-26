"""Descriptive, single-signal diagnostics on the historical years, never on 2034."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from .common import CLOCK, read_json
from .prepare import features_dir
from .rhythm import MEASURES, build
from .scoring import save_rows
from .windows import RANGES, targets


def preceding(x, width):
    total = np.zeros((len(x), x.shape[1] + 1, x.shape[2]), np.float64)
    x.cumsum(axis=1, dtype=np.float64, out=total[:, 1:])
    end = np.arange(1, x.shape[1] + 1)
    return total[:, end] - total[:, np.maximum(0, end - width)]


def diagnose(root):
    directory = build(root)
    x = np.load(directory / "hour.npy", mmap_mode="r", allow_pickle=False)
    catalog = read_json(features_dir(root) / "catalog.json")
    labels = {s: targets(root, s, catalog)["y"] for s in ("train", "cal", "dev")}
    rows = []
    # Compare signal distributions for each scale, not a tuned detector. Include
    # unevaluable hours in AP with score zero; report coverage separately.
    for j, width in enumerate((1, 6, 168)):
        n = len(MEASURES)
        total, valid = preceding(x[..., :n], width), preceding(x[..., 2 * n :], width)
        strength = np.abs(total) / np.maximum(valid, 1)
        for part, truth in labels.items():
            start, stop = RANGES[part]
            y = truth[:, :, j]
            for k, name in enumerate(MEASURES):
                z = strength[:, start:stop, k]
                known = valid[:, start:stop, k] > 0
                ap = [average_precision_score(t, a) for t, a in zip(y, z) if t.any()]
                inside, outside = z[known & y], z[known & ~y]
                rows.append(
                    dict(
                        part=part,
                        scale=CLOCK[j],
                        hours=width,
                        name=name,
                        positive=int(y.sum()),
                        hours_evaluated=int(y.size),
                        observed_positive=known[y].mean(),
                        observed_normal=known[~y].mean(),
                        mean_positive=inside.mean() if inside.size else None,
                        mean_normal=outside.mean() if outside.size else None,
                        ap_including_missing=np.mean(ap),
                        people=len(ap),
                    )
                )
            top = sorted(rows[-n:], key=lambda r: -r["ap_including_missing"])[:4]
            print(part, CLOCK[j], [(r["name"], round(r["ap_including_missing"], 4)) for r in top])
    out = root / "diagnostics"
    out.mkdir(exist_ok=True)
    save_rows(out / "signals.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    diagnose(parser.parse_args().root)
