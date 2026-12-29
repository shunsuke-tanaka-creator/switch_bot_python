"""Offline K1 results explorer from a verified, extracted review archive. No model loading."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from . import recheck as rc
else:
    import recheck as rc

GAP = "independent-best"
AUX = ("place_n", "behavior_n", "place", "behavior", "mae", "mae_now", "mae_daily")
PATTERNS = ("regular", "hybrid", "study", "shift")


def unit(rows, key, *, effect=False):
    values = []
    for metric in rc.METRICS:
        r = rows.pop((*key, metric))
        triple = [float(r[k]) for k in ("estimate", "lo", "hi")]
        if not np.isfinite(triple).all() or triple[1] > triple[2]:
            raise ValueError("Nonfinite estimate or reversed bounds")
        if not effect:
            triple.append(float(r["seed_sd"]) if r["seed_sd"] else None)
        values.append(triple)
    return values


def participants(rows, key, method, aggregate, patterns):
    seeds = (0,) if method == "weekday" else rc.SEEDS
    result = []
    for pid in rc.PEOPLE:
        group = [rows.pop((*key, method, str(s), pid)) for s in seeds]
        for r in group:
            if r["pattern"] not in PATTERNS or r["pattern"] != patterns.setdefault(
                pid, r["pattern"]
            ):
                raise ValueError("Changed profile or label")
        result.append(
            np.mean([[float(r[k]) for k in rc.METRICS] for r in group], axis=0).tolist()
        )
    np.testing.assert_allclose(
        np.mean(result, axis=0), [x[0] for x in aggregate], rtol=0, atol=2e-10
    )
    return result


def auxiliary(rows, key):
    out = []
    for m in rc.METHODS:
        group = [
            rows.pop((*key, m, str(s))) for s in ((0,) if m == "weekday" else rc.SEEDS)
        ]
        out.append(
            np.mean([[float(r[k]) for k in AUX] for r in group], axis=0).tolist()
        )
    if not np.all(np.isfinite(out)) or len({tuple(v[:2]) for v in out}) != 1:
        raise ValueError("Different auxiliary-task denominators")
    return out


def pack(root, checked):
    fields = rc.FIELDS
    ints = rc.table(root, "intervals.csv", (*fields, "metric"))
    people = rc.table(root, "people.csv", (*fields, "seed", "pid"))
    effects = rc.table(root, "effects.csv", (*fields, "axis", "reference", "metric"))
    aux = rc.table(root, "auxiliary.csv", (*fields[:3], "method", "seed"))
    cells, persons, patterns, extra, pairs = {}, {}, {}, {}, {}
    for case in product(rc.ARMS, rc.PATHS, rc.REGIMES):
        extra["/".join(case)] = auxiliary(aux, case)
        for rule in rc.RULES:
            key = (*case, rule)
            label = "/".join(key)
            scores = [unit(ints, (*key, m)) for m in (*rc.METHODS, GAP)]
            cells[label] = scores
            persons[label] = [
                participants(people, key, m, scores[i], patterns)
                for i, m in enumerate(rc.METHODS)
            ]
            for axis, index in (("arm", 0), ("rule", 3)):
                for high, low in rc.PAIRS[axis]:
                    if key[index] == high:
                        pairs["/".join((*key, axis, low))] = [
                            unit(effects, (*key, m, axis, low), effect=True)
                            for m in rc.METHODS
                        ]
    if any((people, ints, effects, aux)):
        raise ValueError("Panel did not cover the exact set of registered conditions")
    if checked["status"] != "passed" or checked["version"] != rc.STUDY:
        raise ValueError("Unverified study")
    main = cells["/".join(rc.ANCHOR)]
    rc.close(main[-1][0][0] * 100, checked["gap_pp"], "initial contrast")
    for i, m in enumerate(rc.METHODS):
        rc.close(main[i][0][0], checked["scores"][m], "initial method")
    return {
        "study": rc.STUDY,
        "sha": checked["selection"],
        "anchor": rc.ANCHOR,
        "arms": rc.ARMS,
        "parts": rc.PATHS,
        "regimes": rc.REGIMES,
        "rules": rc.RULES,
        "metrics": rc.METRICS,
        "methods": rc.METHODS,
        "pairs": rc.PAIRS,
        "aux": AUX,
        "pids": rc.PEOPLE,
        "patterns": patterns,
        "values": cells,
        "effects": pairs,
        "people": persons,
        "extra": extra,
    }


def render(data, template):
    text = template.read_text(encoding="utf-8")
    if text.count("%%RESULTS%%") != 1:
        raise ValueError("Invalid panel template")
    content = json.dumps(
        data, separators=(",", ":"), allow_nan=False, ensure_ascii=True
    )
    return text.replace("%%RESULTS%%", content.replace("<", r"\u003c"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root, path = args.review.resolve(), args.output.resolve()
    if path.suffix != ".html" or path.is_relative_to(root):
        parser.error("Save to a separate HTML file")
    checked = rc.check(root)
    data = pack(root, checked)
    contents = render(data, Path(__file__).with_name("panel.html.in"))
    if path.exists() and path.read_text(encoding="utf-8") != contents:
        raise FileExistsError("Choose a new output path")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("x", encoding="utf-8") as f:
            f.write(contents)
    print(
        len(data["values"]),
        "conditions",
        len(data["effects"]),
        "pairs",
        rc.digest(path),
    )


if __name__ == "__main__":
    main()
