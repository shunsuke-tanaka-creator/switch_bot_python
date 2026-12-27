"""Compare a fixed sample of cached inputs against the unmodified Discovery implementation."""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import numpy as np

from research.data import TEXT_DIM
from research.discovery_data import DiscoveryTimeline, answer_history

from .aggregate import transform
from .common import PEOPLE, corpus, load_npz, write_json
from .encode import text_map
from .events import expand
from .features import COL, hours_to_features
from .prepare import features_dir
from .runtime import SCOPES, START, timestamp


class FrozenLookup:
    def __init__(self, vectors):
        self.vectors = vectors

    def encode(self, text):
        return self.vectors[text] if text else np.zeros(TEXT_DIM, np.float32)


def run(root):
    bank = features_dir(root)
    micro = np.load(bank / "micro.npy", mmap_mode="r")
    history = np.load(bank / "history.npy", mmap_mode="r")
    stats = np.load(bank / "stats.npy", mmap_mode="r")
    frozen = FrozenLookup(text_map(root))
    report = []
    rng = np.random.default_rng(3346)
    for i, pid in enumerate(PEOPLE):
        path = corpus(root, pid, "2031")
        s, a = [load_npz(path / (k + ".npz")) for k in ("stream", "answers")]
        raw = hours_to_features(s, START.date(), frozen.vectors)
        afternoon = np.flatnonzero(
            raw[:, :, COL["calendar_busy"]].any(1) & (np.arange(len(raw)) % 24 > 12)
        )
        b = s["session_bin"]
        late = b[(b + 1) * 300 - s["end_offset"] + s["receipt_lag"] > (b // 12 + 1) * 3600] // 12
        sample = np.unique(
            np.r_[
                [0, 23, 24, 8759],
                rng.choice(afternoon, 5),
                rng.choice(late, 5),
                rng.integers(24, 8760, size=12),
            ]
        )
        errors = np.zeros(3)
        for h in sample:
            end = timestamp(h)
            rows = expand(pid, "2031", s, a, first_hour=max(0, int(h) - 48), hours=49)
            baseline = DiscoveryTimeline(rows, answer_history(rows))
            baseline.encoder = frozen
            y = np.stack(
                [
                    baseline.features(
                        end - timedelta(minutes=5 * j), end - timedelta(minutes=5 * (j - 1)), end
                    )
                    for j in range(12, 0, -1)
                ]
            )
            errors[0] = max(errors[0], float(np.abs(y - raw[h]).max()))
            expected = transform(y, stats[i, 0])
            errors[1] = max(errors[1], float(np.abs(expected - micro[i, h]).max()))
            np.testing.assert_allclose(y, raw[h], atol=1e-5, rtol=1e-6)
            np.testing.assert_allclose(expected, micro[i, h], atol=1e-4, rtol=1e-5)
        rows = expand(pid, "2031", s, a, hours=24 * 45)
        hist = answer_history([row for row in rows if row["kind"] in ("research_event", "narrative")])
        for h in range(24 * 45):
            at = timestamp(h)
            expected = np.stack([hist.baseline(at, scope, hist.activity_at(at)) for scope in SCOPES])
            errors[2] = max(errors[2], float(np.abs(expected - history[i, h]).max()))
        if errors[2] > 1.0e-6:
            raise ValueError("History does not match Discovery")
        report.append(
            dict(
                pid=pid,
                hours=len(sample),
                bins=12 * len(sample),
                history_hours=24 * 45,
                raw_error=errors[0],
                normalized_error=errors[1],
                history_error=errors[2],
            )
        )
    summary = dict(
        hours=sum(r["hours"] for r in report),
        bins=sum(r["bins"] for r in report),
        history_hours=sum(r["history_hours"] for r in report),
        people=report,
        **{k: max(r[k] for r in report) for k in ("raw_error", "normalized_error", "history_error")},
    )
    write_json(Path(root) / "checks" / "prefix" / "contract.json", summary)
    print({k: v for k, v in summary.items() if k != "people"})


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("root", type=Path)
    run(args.parse_args().root)
