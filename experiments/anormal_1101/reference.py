"""Sensitivity to updating a person's reference at the same hour of the week."""

from __future__ import annotations

import numpy as np

WEEK = 168
SPAN = 8


def recenter(signals, first_week):
    """Use up to eight past weeks and four neutral pseudo-observations per measure.

    Only signed deviations from the training baseline enter the local mean.
    Center each item at its *own* time. No observations of another person
    or future hours are used. Missing observations contribute to neither sum.
    """
    if first_week not in (1, 5, 49) or signals.ndim != 3 or signals.shape[-1] % 3:
        raise ValueError("Use a supported start lag and three aligned channels")
    out = np.empty_like(signals)
    for idx, x in enumerate(signals):
        z, _, observed = np.split(x, 3, axis=-1)
        weighted = np.where(observed > 0, z, 0)
        total = np.zeros_like(weighted, dtype=np.float32)
        den = np.full_like(total, 4)
        for w in range(first_week, first_week + SPAN):
            h = w * WEEK
            total[h:] += weighted[:-h]
            den[h:] += observed[:-h] > 0
        adjusted = np.where(observed > 0, z - total / den, 0).clip(-5, 5)
        out[idx] = np.concatenate([adjusted, np.abs(adjusted), observed], -1)
    return out


def describe(root, gaps=(0, 1, 5, 49), name="references.csv"):
    """Compare single-measure average precision on development and calibration only."""
    from sklearn.metrics import average_precision_score

    from .common import CLOCK, read_json
    from .prepare import features_dir
    from .rhythm import MEASURES, build
    from .scoring import save_rows
    from .span import persistence
    from .windows import RANGES, targets

    path = build(root)
    source = np.load(path / "hour.npy", mmap_mode="r", allow_pickle=False)
    catalog = read_json(features_dir(root) / "catalog.json")
    truth = {s: targets(root, s, catalog)["y"] for s in ("cal", "dev")}
    rows = []
    for gap in gaps:
        x = recenter(source, gap) if gap else source
        for k, width in enumerate((1, 6, 168)):
            view = persistence(x, width)["sum_over_root_n"]
            for part, y in truth.items():
                lo, hi = RANGES[part]
                for j, field in enumerate(MEASURES):
                    ap = [
                        average_precision_score(t, z)
                        for t, z in zip(y[:, :, k], view[:, lo:hi, j])
                        if t.any()
                    ]
                    rows.append(
                        dict(
                            gap=gap,
                            horizon=CLOCK[k],
                            hours=width,
                            part=part,
                            measure=field,
                            participants=len(ap),
                            ap=np.mean(ap) if ap else None,
                        )
                    )
    dest = root / "diagnostics" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_rows(dest, rows)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    describe(parser.parse_args().root)
