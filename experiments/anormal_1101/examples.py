"""Illustrate four prespecified timelines after scoring. No model is used to pick an example."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from .common import (
    CLOCK,
    PEOPLE,
    PROFILES,
    PROTOCOL,
    VERSION,
    corpus,
    digest,
    load_npz,
    read_json,
    verify_files,
)
from .network import MODES
from .prepare import features_dir
from .scoring import save_rows

# The lowest ID in each lifestyle group, in the same order as in the design.
CASES = (("1101", 0), ("1104", 1), ("1107", 2), ("1110", None))


def select(truth, planned, episodes, scale):
    """First matching complete event after week 1. Plan-only example uses a normal calendar day."""
    n = len(truth)
    if scale is None:
        for d in np.flatnonzero(planned):
            a, b = int(d) * 24, int(d + 1) * 24
            if a >= 168 and b <= n and not truth[a:b].any():
                return a, b, 0, "予定変更のみ"
        raise ValueError("No planned normal example")
    margin = (3, 6, 5 * 24)[scale]
    for r in sorted(episodes, key=lambda v: v["start"]):
        a, b = r["start"], r["stop"]
        if r["scale"] == scale and a >= 168 and a >= margin and b + margin <= n:
            if not (a < b and truth[a:b, scale].all()):
                raise ValueError("Incorrect episode boundaries")
            return a, b, margin, r["name"]
    raise ValueError("No complete example available")


def timeline(y, fresh, decisions, scale, begin, end, margin):
    """Average hourly binary decisions over seeds, and over hours for daily display only."""
    stride = 24 if scale == 2 else 1
    lo, hi = begin - margin, end + margin
    if (hi - lo) % stride or lo < 0 or hi > len(y):
        raise ValueError("Incorrect timeline extents")

    def alarm(x):
        return x.any(-1) if scale is None else x[..., scale]

    for i in range(lo, hi, stride):
        part = slice(i, i + stride)
        yield dict(
            offset=(i - begin) // stride,
            step_h=stride,
            target=float(alarm(y[part]).mean()),
            session=float(fresh[part].mean()),
            **{m: float(alarm(panel[:, part]).mean()) for m, panel in decisions.items()},
        )


def run(root):
    folder = root / "evaluation" / VERSION
    manifest = read_json(folder / "manifest.json")
    if digest(root / "selection.json") != manifest["source"]["selection"]:
        raise ValueError("Different model selection")
    verify_files(folder, manifest["files"])
    data = load_npz(folder / "hourly-test-observed.npz")
    if tuple(data["participants"]) != PEOPLE or tuple(data["horizons"]) != CLOCK:
        raise ValueError("Unexpected axes")
    for m in MODES:
        seeds = sorted(data["seed"][data["method"] == m].tolist())
        if seeds != ([0] if m == "weekday" else sorted(PROTOCOL["locked_seeds"])):
            raise ValueError("Unexpected model positions")
    fresh = np.load(features_dir(root, "test", "observed") / "fresh.npy", allow_pickle=False)
    rows = []
    for pid, k in CASES:
        i = PEOPLE.index(pid)
        d = corpus(root, pid, "test")
        truth = load_npz(d / "truth.npz")
        np.testing.assert_array_equal(data["truth"][i], truth["y"])
        a, b, margin, kind = select(truth["y"], truth["planned"], read_json(d / "episodes.json"), k)
        decisions = {m: data["fired"][data["method"] == m, i] for m in MODES}
        key = dict(
            person=pid,
            pattern=PROFILES[pid].pattern,
            horizon=CLOCK[k] if k is not None else "any",
            event=kind,
            start=(datetime(2034, 1, 1) + timedelta(hours=a)).isoformat(timespec="hours"),
            duration_h=b - a,
        )
        for r in timeline(truth["y"], fresh[i], decisions, k, a, b, margin):
            rows.append(dict(key, **r))
    dest = root / "diagnostics" / "examples.csv"
    dest.parent.mkdir(exist_ok=True, parents=True)
    save_rows(dest, rows)
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(run(p.parse_args().root))
