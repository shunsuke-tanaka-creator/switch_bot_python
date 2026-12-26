"""Training/calibration/development discrepancy at the selected epoch. No refits."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .common import CLOCK, load_npz
from .metrics import confusions, statistics
from .network import MODES
from .outcomes import ranking_metrics
from .runtime import Engine
from .scoring import save_rows
from .trial import experiment_folder
from .windows import WindowBank, targets


def inspect(root, variant, method, seed):
    root = Path(root)
    folder = experiment_folder(root, variant, method, seed)
    log = root / "diagnostics" / variant
    log.mkdir(parents=True, exist_ok=True)
    dest = log / f"gap-{method}-{seed}.csv"
    if dest.exists():
        print(dest.read_text().strip())
        return
    engine = Engine(folder)
    bank = WindowBank(root, engine.windows)
    rows = []
    for part in ("train", "cal", "dev"):
        labels = targets(root, part, bank.catalog)["y"]
        if part == "train":
            predicted = engine.predict(bank, part)[0]
        else:
            predicted = load_npz(folder / (part + ".npz"))
        prob = predicted["prob"]
        flags = prob >= engine.cut
        result = statistics(confusions(labels, flags))
        ap = ranking_metrics(labels, prob)
        for j, horizon in enumerate(CLOCK):
            pos = labels[:, :, j].astype(bool)
            val = prob[:, :, j]
            rows.append(
                dict(
                    part=part,
                    horizon=horizon,
                    rate=float(pos.mean()),
                    predicted=float(flags[:, :, j].mean()),
                    threshold=float(engine.cut[j]),
                    f1=float(result["f1"][:, j].mean()),
                    ap=ap["ap_" + horizon],
                    always_on=float((2 * pos.sum(1) / (pos.shape[1] + pos.sum(1))).mean()),
                    mean_positive=float(val[pos].mean()),
                    mean_negative=float(val[~pos].mean()),
                    median=float(np.median(val)),
                    p99=float(np.quantile(val, 0.99)),
                )
            )
    save_rows(dest, rows)
    for row in rows:
        print(
            method,
            seed,
            row["part"],
            row["horizon"],
            *[round(row[k], 4) for k in ("f1", "ap", "always_on", "predicted", "threshold")],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("variant")
    parser.add_argument("method", choices=MODES)
    parser.add_argument("seed", type=int)
    p = parser.parse_args()
    inspect(p.root, p.variant, p.method, p.seed)
