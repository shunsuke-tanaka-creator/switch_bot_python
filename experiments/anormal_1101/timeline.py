"""Make a self-contained viewer from hourly decisions, without training or using a server.

python review/timeline.py review/evaluation/1101-v1 timeline.html
"""

from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path

import numpy as np

if __package__:
    from . import recheck
else:  # Also included as a standalone script in the review archive.
    import recheck

HERE = Path(__file__).resolve().parent


def packed(x):
    """Order each bit stream by person, horizon, hour. Bit zero is the first hour."""
    values = np.asarray(x)
    if values.dtype != bool or values.ndim != 3 or values.shape[1] % 24:
        raise ValueError("Expected binary flags in full days")
    data = np.packbits(values.transpose(0, 2, 1), bitorder="little")
    return base64.b64encode(data.tobytes()).decode("ascii")


def panel(path, protocol, *, development=False):
    """Order seeds by the registration, even if fitting or file order changes."""
    days = 184 if development else 365
    hours = days * 24
    seeds = protocol["locked_seeds"]
    if protocol["horizons"] != ["short", "medium", "long"] or not seeds:
        raise ValueError("Unexpected clocks or seeds")
    counts = recheck.hourly_counts(path, protocol, hours=hours)
    series = []
    variants = []
    with np.load(path, allow_pickle=False) as z:
        truth, flags = z["truth"], z["fired"]
        method, seed, variant = z["method"], z["seed"], z["variant"]
        if len(variant) != len(method) or seed.dtype.kind not in "ui":
            raise ValueError("Unexpected metadata")
        for name in recheck.METHODS:
            versions = set(variant[method == name])
            if len(versions) != 1 or not re.fullmatch(
                r"r[0-9]{2}", str(next(iter(versions)))
            ):
                raise ValueError("Expected one registered condition per method")
            variants.append(str(versions.pop()))
            rows = []
            for s in [0] if name == "weekday" else seeds:
                (index,) = np.flatnonzero((method == name) & (seed == s))
                rows.append(packed(flags[index]))
            series.append(rows)
    return {
        "people": protocol["participants"],
        "days": days,
        "start": "2033-07-01" if development else "2034-01-01",
        "scope": "開発期間" if development else "主評価",
        "seeds": seeds,
        "versions": variants,
        "macro": recheck.rates(counts).mean(axis=(1, 2, 3)).tolist(),
        "truth": packed(truth),
        "flags": series,
    }


def render(payload):
    template = (HERE / "timeline.html.in").read_text(encoding="utf-8")
    if template.count("@@PANEL@@") != 1:
        raise ValueError("Missing or duplicated panel placeholder")
    text = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return template.replace("@@PANEL@@", text.replace("<", r"\u003c"))


def final_view(folder):
    recheck.verify(folder)
    return render(
        panel(folder / "hourly-test-observed.npz", recheck.read(HERE / "protocol.json"))
    )


def pilot(root):
    """Public rehearsal on all development hours at the original r17 reference."""
    import tempfile

    from .common import PROTOCOL, read_json
    from .decision import labels, probabilities

    seeds = PROTOCOL["development_seeds"]
    names, models, predictions = [], [], []
    for method in recheck.METHODS:
        for seed in [0] if method == "weekday" else seeds:
            folder = root / "runs" / "r17" / method / f"s{seed}"
            r = read_json(folder / "result.json")
            if (r["variant"], r["method"], r["seed"]) != ("r17", method, seed):
                raise ValueError("Development model identity mismatch")
            names.append(method)
            models.append(seed)
            predictions.append(
                probabilities(folder / "dev.npz")
                >= np.asarray(r["threshold"], np.float32)
            )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "development.npz"
        np.savez(
            path,
            truth=labels(root, "dev"),
            fired=np.stack(predictions),
            participants=PROTOCOL["participants"],
            horizons=PROTOCOL["horizons"],
            method=names,
            seed=models,
            variant=["r17"] * len(names),
        )
        return render(panel(path, dict(PROTOCOL, locked_seeds=seeds), development=True))


def save(path, html):
    if path.exists():
        if path.read_text(encoding="utf-8") != html:
            raise FileExistsError(path)
        return
    with path.open("x", encoding="utf-8", newline="\n") as output:
        output.write(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    if __package__:
        parser.add_argument(
            "--pilot",
            action="store_true",
            help="Input is the lab with r17 development results",
        )
    args = parser.parse_args()
    data = (
        pilot(args.folder) if getattr(args, "pilot", False) else final_view(args.folder)
    )
    save(args.output, data)
    print(args.output, args.output.stat().st_size)
