"""Define the U1 simulation before any observation or model is available."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import PLAN


def families(reference):
    """Retain all effect coefficients; use new, disjoint settings in the final year."""
    path = Path(__file__).with_name("families.json")
    new = json.loads(path.read_text(encoding="utf-8"))
    if set(new) != {"test", "replication"} or set(reference) != set(new) | {"prefix"}:
        raise ValueError("Two final routes and the common history are required")
    output = {"prefix": reference["prefix"]}
    seen = {k[0] for group in reference.values() for scale in group for k in scale}
    for part, group in new.items():
        if len(group) != 3 or any(len(scale) != 4 for scale in group):
            raise ValueError("Expected four distinct situations per scale")
        rows = []
        for names, previous in zip(group, reference[part], strict=True):
            translated = []
            for name, coefficients in zip(names, previous, strict=True):
                if name in seen or not name.strip():
                    raise ValueError("Repeated or missing situation")
                seen.add(name)
                translated.append((name, *coefficients[1:]))
            rows.append(tuple(translated))
        output[part] = tuple(rows)
    return output


def modulate(interventions, episodes, split):
    """Vary only the three latent effects, retaining support, sign, and time average."""
    if split not in ("test", "replication"):
        return
    direction = 1 if split == "test" else -1
    amplitude = direction * PLAN["final_modulation"]
    for episode in episodes:
        start, end, scale = episode.start, episode.stop, episode.scale
        x = interventions[start:end, scale]
        n = len(x)
        if not n or np.any(x != x[:1]):
            raise ValueError("Overlapping or empty same-scale episode")
        weights = 1 + amplitude * ((2 * np.arange(n) + 1 - n) / n)
        original = x[0].astype(np.float64)
        x *= weights[:, None]
        if not np.allclose(x.mean(0, dtype=np.float64), original, rtol=1e-6, atol=1e-8):
            raise ArithmeticError("Unexpected change to episode magnitude")
