"""Build a local, self-contained comparison of all 36 fictional people and both routes."""

from __future__ import annotations

import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np

from . import HERE, PLAN
from .analysis import METRICS, digest, f1, unpack

PATTERNS = {
    "regular": "出勤中心",
    "hybrid": "在宅併用",
    "study": "学生",
    "shift": "交替勤務",
}


def profile(folder, people):
    with (folder / "people.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if [r["pid"] for r in rows] != people:
        raise ValueError("Different study participants")
    return [
        {
            "id": r["pid"],
            "pattern": PATTERNS[r["pattern"]],
            "role": r["role"],
            "bio": r["biography"],
        }
        for r in rows
    ]


def encode(mask):
    """One stream per model. Hour is the least significant axis and the earliest bit first."""
    if mask.shape != (12, 8760, 3) or mask.dtype != bool:
        raise ValueError("Unexpected annual grid")
    packed = np.packbits(mask.transpose(0, 2, 1), bitorder="little")
    return base64.b64encode(packed).decode("ascii")


def route(panel, reported, version, part):
    people, rows, truth, flags = panel
    marks = {}
    layouts = {}
    for design, seeds in PLAN["seeds"].items():
        methods = []
        for method in PLAN["methods"]:
            expected = seeds if method != "weekday" else [0]
            chosen = [
                (r, a)
                for r, a in zip(rows, flags, strict=True)
                if r["method"] == method and r["design"] == design
            ]
            if [r["seed"] for r, _ in chosen] != expected:
                raise ValueError("Unpaired seed roster")
            variants = set()
            names = []
            scores = []
            for row, a in chosen:
                key = row["key"]
                variants.add("-".join(key.split("-")[1:-1]))
                names.append(key)
                data = encode(a)
                if marks.setdefault(key, data) != data:
                    raise ValueError("Same model, different predictions")
                tp = (a & truth).sum(1)
                f = f1(truth.sum(1), tp, a.sum(1) - tp)
                scores.append(np.r_[f.mean(), f.mean(0)])
            (variant,) = variants
            totals = np.mean(scores, axis=0)
            for m, score in zip(METRICS, totals, strict=True):
                ref = reported[version, part, design, method, m]
                np.testing.assert_allclose(score, ref, rtol=0, atol=1e-12)
            methods.append(
                {"version": variant, "keys": names, "metrics": totals.tolist()}
            )
        layouts[design] = methods
    return {
        "people": people,
        "truth": encode(truth),
        "flags": marks,
        "designs": layouts,
    }


def source_data(folder, report):
    proof = json.loads((report / "proof.json").read_text(encoding="utf-8"))
    path = report / "estimates.csv"
    if digest(path) != proof["files"][path.name] or proof["plan"] != digest(
        HERE / "plan.json"
    ):
        raise ValueError("Expected the registered estimates")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ref = {
        (r["groups"], r["part"], r["design"], r["method"], r["metric"]): float(
            r["mean"]
        )
        for r in rows
    }
    if len(rows) != 448 or len(ref) != len(rows):
        raise ValueError("Incomplete comparison grid")
    for name, want in proof["sources"].items():
        if Path(name).name != name or digest(folder / name) != want:
            raise ValueError("Different hourly panels")
    figures = {}
    for version, area in zip(
        PLAN["cohorts"], ["assets", "cohort", "sparse_text"], strict=True
    ):
        paths = {}
        for part in PLAN["parts"]:
            panel = unpack(folder, version, part)
            paths[part] = route(panel, ref, version, part)
        if paths["test"]["people"] != paths["replication"]["people"]:
            raise ValueError("Routes do not have the same people")
        people = profile(HERE.parent / area, paths["test"]["people"])
        figures[version] = {"profiles": people, "routes": paths}
    return {
        "sources": figures,
        "seeds": PLAN["seeds"],
        "methods": PLAN["methods"],
        "first": PLAN["first_hours"],
        "proof": digest(report / "proof.json"),
    }


def render(data):
    template = (HERE / "explorer.html.in").read_text(encoding="utf-8")
    if template.count("@@RECORDS@@") != 1:
        raise ValueError("Missing or duplicate data slot")
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return template.replace("@@RECORDS@@", raw.replace("<", r"\u003c"))


def build(folder, report, file):
    if file.suffix != ".html":
        raise ValueError("Use a new HTML file")
    values = render(source_data(folder, report)).encode("utf-8")
    if file.exists():
        if file.read_bytes() != values:
            raise ValueError("A different result already exists")
    else:
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("xb") as f:
            f.write(values)
    print(digest(file), file.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    build(a.inputs, a.results, a.destination)
