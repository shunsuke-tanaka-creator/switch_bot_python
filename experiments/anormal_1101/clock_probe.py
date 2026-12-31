"""Cross daily update clocks at prediction time with the fitted clock rule held fixed.

Use only 2033 development data. At a midnight decision both variants must
receive the very same daily tokens. The diagnostic doesn't refit thresholds.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .common import CLOCK, PROTOCOL, load_npz
from .metrics import confusions, statistics
from .network import MODES
from .runtime import Engine
from .scoring import save_rows
from .trial import experiment_folder, predict
from .weekday import weekday_predict
from .windows import WindowBank, targets


def compare(y, baseline, toggled, cut, codes):
    """Report by elapsed hours since the last complete daily release."""
    age = (codes % 100000 + 1) % 24
    np.testing.assert_allclose(baseline[age == 0], toggled[age == 0], atol=2e-6, rtol=0)
    for lo, hi in [(0, 23), (0, 0), (1, 6), (7, 12), (13, 18), (19, 23)]:
        eligible = (age >= lo) & (age <= hi)
        for change, score in enumerate((baseline, toggled)):
            flags = score >= cut
            metrics = statistics(confusions(y, flags, eligible[..., None]))
            for k, h in enumerate(CLOCK):
                yield dict(
                    start=lo,
                    stop=hi,
                    horizon=h,
                    switched=change,
                    n=int(eligible.sum()),
                    macro=metrics["f1"].mean(),
                    f1=metrics["f1"][:, k].mean(),
                    recall=metrics["recall"][:, k].mean(),
                    fpr=metrics["fpr"][:, k].mean(),
                    delta=np.abs((score - baseline)[eligible, k]).mean(),
                    changed=(flags != (baseline >= cut))[eligible, k].mean(),
                )


def run(root):
    dest = root / "diagnostics" / "clock-probe.csv"
    if dest.is_file():
        return dest
    rows = []
    for name in ("r10", "r25"):
        bank = None
        for method in MODES:
            for seed in [0] if method == "weekday" else PROTOCOL["development_seeds"]:
                path = experiment_folder(root, name, method, seed)
                eng = Engine(path)
                fixed = eng.windows.fixed_day
                other = replace(eng.windows, fixed_day=not fixed)
                if bank is None:
                    bank = WindowBank(root, other)
                    truth = targets(root, "dev", bank.catalog)["y"]
                if bank.windows != other:
                    raise ValueError("Need common settings for the counterfactual clock")
                if eng.statistical:
                    p, _ = weekday_predict(eng.state, bank, "dev", eng.spec["settings"])
                else:
                    p, _ = predict(eng.state, bank, "dev", scores_only=True)
                base = load_npz(path / "dev.npz")["prob"]
                for row in compare(truth, base, p["prob"], eng.cut, bank.positions("dev")):
                    rows.append(
                        dict(
                            variant=name,
                            method=method,
                            seed=seed,
                            train_midnight=int(fixed),
                            predict_midnight=int(fixed) ^ row["switched"],
                            **row,
                        )
                    )
                print(name, method, seed, flush=True)
    dest.parent.mkdir(exist_ok=True, parents=True)
    save_rows(dest, rows)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(run(parser.parse_args().root))
