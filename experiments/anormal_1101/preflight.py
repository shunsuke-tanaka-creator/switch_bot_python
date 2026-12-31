"""Recheck calibration, stored development scores and reloaded outputs before selection."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .common import CAL_END, digest, load_npz, read_json
from .freeze import check_recipe
from .memory import uniform_sample
from .metrics import choose_thresholds, summarize
from .prepare import features_dir
from .runtime import Engine
from .scoring import save_rows
from .sweep import recipe_file
from .windows import WindowBank, targets, unpack


def check_saved(truth, prediction, cut, report, *, calibration=False):
    if calibration:
        recovered, _ = choose_thresholds(truth["y"], prediction["prob"])
        np.testing.assert_array_equal(recovered, cut)
    checked = summarize(truth, prediction, cut)
    for k in ("macro", "counts", "mae", "place", "behavior", "any_fpr", "both_f1", "f1_any", "horizon"):
        np.testing.assert_allclose(checked[k], report[k], rtol=0, atol=1e-10, err_msg=k)


def check_outputs(saved, reloaded):
    errors = {}
    for k in ("prob", "ema", "ids", "confidence", "margin"):
        a, b = saved[k], reloaded[k]
        if k == "ids":
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5, err_msg=k)
        errors[k] = float(np.abs(a.astype(np.float64) - b).max())
    return errors


def preflight(root, names=None):
    base = features_dir(root)
    catalog = read_json(base / "catalog.json")
    signature = digest(base / "manifest.json")
    truth = {part: targets(root, part, catalog) for part in ("cal", "dev")}
    probes = uniform_sample(32).ravel()
    pid, t = unpack(probes)
    rows = []
    bank = None
    for report in sorted((root / "runs").glob("*/*/s*/result.json")):
        trial = report.parent
        name, method, key = trial.parts[-3:]
        if names and name not in names:
            continue
        engine = Engine(trial)
        if (
            engine.spec["data"] != signature
            or engine.method != method
            or key != f"s{engine.result['seed']}"
            or engine.result["variant"] != name
        ):
            raise ValueError("Unexpected model or input origin")
        check_recipe(engine, read_json(recipe_file(name)), method)
        if bank is None or bank.windows != engine.windows:
            bank = WindowBank(root, engine.windows)
        for part in ("cal", "dev"):
            saved = load_npz(trial / (part + ".npz"))
            check_saved(truth[part], saved, engine.cut, engine.result[part], calibration=part == "cal")
        batch = {k: v[pid, t - CAL_END] for k, v in saved.items()}
        observed, _ = engine.predict(bank, codes=probes)
        delta = check_outputs(batch, observed)
        rows.append(
            dict(
                variant=name,
                method=method,
                seed=engine.result["seed"],
                probes=len(probes),
                sha256=engine.result["sha256"],
                **delta,
            )
        )
    if not rows:
        raise ValueError("No completed fits")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--variants", nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    records = preflight(args.root, args.variants)
    dest = args.output or args.root / "diagnostics" / "model_replay.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_rows(dest, records)
    print(
        "checked",
        len(records),
        "runs. Largest absolute differences",
        {k: max(r[k] for r in records) for k in ("prob", "ema", "ids", "confidence", "margin")},
    )
