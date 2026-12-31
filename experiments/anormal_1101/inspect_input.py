"""Export one 5-minute vector at both the receiver and the normalized model boundary.

Prefix-only, no target file, no subject answers. The end of the containing
hour is the availability cut. Later arrivals cannot revise this example.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np

from research.data import FEATURES, JST
from research.discovery_data import DiscoveryTimeline, answer_history

from .aggregate import transform
from .client_audit import validate
from .client_inputs import read_array
from .client_view import frames
from .common import PEOPLE, PREFIX, corpus, load_npz
from .contract import FrozenLookup
from .encode import text_map
from .events import expand
from .features import D
from .prepare import features_dir
from .scoring import save_rows


def sample(root, person, selected, minutes):
    part = str(selected.year)
    if part not in PREFIX or person not in PEOPLE or not minutes:
        raise ValueError(
            "Expected a synthetic prefix day and at least one 5-minute interval"
        )
    if not all(0 <= m < 1440 and m % 5 == 0 for m in minutes):
        raise ValueError("Minutes must be 0, 5, ..., 1435")
    day0 = datetime.combine(selected, time(), tzinfo=JST)
    records = []
    cached = None
    # Include prior days for context age, any delayed sessions, and the last received status.
    for lag in range(3, -1, -1):
        d = selected - timedelta(days=lag)
        if str(d.year) not in PREFIX:
            continue
        split = str(d.year)
        if split != cached:
            stream = load_npz(corpus(root, person, split) / "stream.npz")
            cached = split
        day = (d - date(d.year, 1, 1)).days
        rows = expand(person, split, stream, first_hour=day * 24, hours=24)
        records.extend(validate(frames(rows)))
        records.extend(r for r in rows if r["kind"] == "switchbot_observation")
    timeline = DiscoveryTimeline(records, answer_history(records))
    timeline.encoder = FrozenLookup(text_map(root))
    data = features_dir(root)
    i = PEOPLE.index(person)
    stats = read_array(data, "stats")[i, 0]
    stored = read_array(data, "micro")
    result = []
    for minute in minutes:
        start = day0 + timedelta(minutes=minute)
        end = start + timedelta(minutes=5)
        at = day0 + timedelta(hours=minute // 60 + 1)
        hour = (selected - date(2031, 1, 1)).days * 24 + minute // 60
        b = (minute % 60) // 5
        raw = timeline.features(start, end, at)
        model = stored[i, hour, b]
        np.testing.assert_allclose(transform(raw, stats), model, atol=1e-5, rtol=1e-6)
        for k, name in enumerate(FEATURES):
            result.append(
                {
                    "person": person,
                    "start_exclusive": start.isoformat(),
                    "end_inclusive": end.isoformat(),
                    "available_at": at.isoformat(),
                    "index": k,
                    "field": name,
                    "receiver": float(raw[k]),
                    "observed": int(raw[D + k]) if k < D else "",
                    "center": float(stats[0, k]) if k < D else "",
                    "scale": float(stats[1, k]) if k < D else "",
                    "model": float(model[k]),
                }
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--person", choices=PEOPLE, default="1108")
    p.add_argument("--day", type=date.fromisoformat, default=date(2033, 7, 31))
    p.add_argument("--minutes", type=int, nargs="+", default=[420, 1240])
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose an unused output name")
    save_rows(args.output, sample(args.root, args.person, args.day, args.minutes))
