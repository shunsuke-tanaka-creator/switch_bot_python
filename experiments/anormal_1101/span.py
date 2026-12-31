"""Historical diagnostic. Identify when deviations appear in a single observation channel.

No models, fitted weights, thresholds, scenario identities, or 2034 observations are used.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from .common import CLOCK, read_json
from .prepare import features_dir
from .rhythm import MEASURES, build
from .scoring import save_rows
from .signals import preceding
from .windows import RANGES, targets

SPANS = {
    "short": (1, 2, 3, 6, 12),
    "medium": (1, 3, 6, 9, 12, 24),
    "long": tuple(24 * d for d in (1, 2, 3, 4, 7, 10, 14, 21, 28)),
}
PARTS = ("train", "cal", "dev")


def persistence(x, width):
    """A large signed sum supports a persistent change in the same direction.

    Compares averaging before and after taking an absolute value. An isolated
    excursion has less influence in the signed sum. Use zero with no readings.
    """
    dim = len(MEASURES)
    if width < 1 or x.ndim != 3 or x.shape[-1] != 3 * dim:
        raise ValueError("Expected a positive span and a full hourly rhythm array")
    total = preceding(x, width)
    signed, strength, observed = np.split(total, 3, axis=-1)
    scale = observed.clip(min=1)
    return {
        "mean_signed_abs": np.abs(signed) / scale,
        "sum_over_root_n": np.abs(signed) / np.sqrt(scale),
        "mean_abs": strength / scale,
    }


def describe(root):
    path = build(root)
    x = np.load(path / "hour.npy", mmap_mode="r", allow_pickle=False)
    catalog = read_json(features_dir(root) / "catalog.json")
    labels = {s: targets(root, s, catalog)["y"] for s in PARTS}
    rows = []
    for k, horizon in enumerate(CLOCK):
        for width in SPANS[horizon]:
            views = persistence(x, width)
            for part in PARTS:
                start, stop = RANGES[part]
                truth = labels[part][:, :, k]
                for metric, view in views.items():
                    for i, measure in enumerate(MEASURES):
                        score = view[:, start:stop, i]
                        ap = [average_precision_score(y, z) for y, z in zip(truth, score) if y.any()]
                        rows.append(
                            dict(
                                horizon=horizon,
                                hours=width,
                                part=part,
                                formula=metric,
                                measure=measure,
                                n=truth.size,
                                positives=int(truth.sum()),
                                participants=len(ap),
                                mean_ap=float(np.mean(ap)) if ap else None,
                            )
                        )
            del views, view, score
            print(horizon, width, flush=True)
    destination = root / "diagnostics"
    destination.mkdir(parents=True, exist_ok=True)
    save_rows(destination / "span.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    describe(p.parse_args().root)
