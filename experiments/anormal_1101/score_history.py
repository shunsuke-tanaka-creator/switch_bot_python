"""Prospective calibration with causal score histories, separate from primary selection.

The scores come from the existing predictors. Only the first calendar quarter of
2033 is used for logistic fits. All new thresholds use the second quarter. The
fitted rules are portable, so an inference replay needs no calibration labels.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from . import decision
from .common import (
    FINALS,
    PROTOCOL,
    VERSION,
    digest,
    read_json,
    source_digest,
    verify_files,
    write_json,
)
from .inference import CASES, _verify_archive
from .metrics import choose_thresholds
from .network import MODES
from .scoring import save_rows
from .trial import experiment_folder
from .uncertainty import percentile

WINDOWS = (1, 6, 24, 72, 168, 672)
LEARNED = ("point", "own", "mixed", "personal")
RULES = ("raw", "recent", *LEARNED)
DIM = (1, 1 + len(WINDOWS), 3 * (1 + len(WINDOWS)), 3 * (3 + len(WINDOWS)))
FIRST = 90 * 24
POLICY = "score-history.json"
OUTPUT = "score-history"
SOURCE = (
    "score_history.py",
    "docs/score-history.md",
    "decision.py",
    "uncertainty.py",
    "metrics.py",
    "outcomes.py",
    "protocol.json",
)


def logits(p):
    p = np.asarray(p, np.float64)
    if (
        p.ndim != 3
        or p.shape[2] != 3
        or min(p.shape) == 0
        or not np.all((p >= 0) & (p <= 1))
    ):
        raise ValueError("Expected probabilities in person, hour, horizon order")
    return logit(np.clip(p, expit(-8), expit(8)))


def history(x):
    """Current logits and exclusively past summaries, separately for each participant."""
    n, steps, clocks = x.shape
    result = np.empty((n, steps, 3 + len(WINDOWS), clocks), dtype=np.float64)
    result[:, :, 0] = x
    end = np.arange(steps)
    prefix = np.zeros_like(x, dtype=np.float64)
    np.cumsum(x[:, :-1], axis=1, out=prefix[:, 1:])
    for i, width in enumerate(WINDOWS, 1):
        begin = np.maximum(end - width, 0)
        result[:, :, i] = (prefix - prefix[:, begin]) / np.maximum(1, end - begin)[
            :, None
        ]
    for i, (stride, count) in enumerate(((24, 7), (168, 8)), 1 + len(WINDOWS)):
        phase = result[:, :, i]
        phase.fill(0)
        for lag in range(stride, stride * count + 1, stride):
            if lag >= steps:
                break
            phase[:, lag:] += x[:, :-lag]
        phase /= (4 + np.minimum(end // stride, count))[:, None]
    return result


def matrices(features, mode):
    """One matrix per target clock. The last two models use the same inputs across clocks."""
    n, t, width, channels = features.shape
    if (width, channels) != (3 + len(WINDOWS), 3) or mode not in LEARNED:
        raise ValueError("Invalid feature shape or rule")
    k = DIM[LEARNED.index(mode)]
    if mode in ("mixed", "personal"):
        x = np.ascontiguousarray(features.reshape(n * t, -1)[:, :k])
        return (x,) * 3
    return tuple(
        np.ascontiguousarray(features[:, :, :k, i].reshape(n * t, k)) for i in range(3)
    )


def logistic(x, y):
    """Average Bernoulli log loss plus .001 times squared slope norm."""
    if y.shape != (len(x),) or y.dtype != bool or not (y.any() and (~y).any()):
        raise ValueError("Each target must include both classes")
    label = y.astype(np.float64)

    def objective(theta):
        slope = theta[:-1]
        z = x @ slope + theta[-1]
        loss = np.mean(np.logaddexp(0, z) - z * label) + 0.001 * (slope @ slope)
        error = (expit(z) - label) / len(z)
        gradient = np.r_[x.T @ error + 0.002 * slope, error.sum()]
        return loss, gradient

    init = np.r_[np.zeros(x.shape[1]), logit(label.mean())]
    fit = minimize(
        objective,
        init,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 400, "ftol": 1e-12, "gtol": 1e-8},
    )
    residual = float(np.max(np.abs(fit.jac)))
    if not fit.success or not np.all(np.isfinite(fit.x)) or not residual <= 2e-5:
        raise RuntimeError(
            f"Check convergence: {fit.message}, maximum gradient {residual}"
        )
    return {"coef": fit.x.tolist(), "iterations": int(fit.nit), "gradient": residual}


def scores(rule, features, weights):
    n, t = features.shape[:2]
    cols = []
    for x, entry in zip(matrices(features, rule), weights, strict=True):
        theta = np.asarray(entry["coef"], dtype=np.float64)
        if theta.shape != (x.shape[1] + 1,) or not np.isfinite(theta).all():
            raise ValueError("Invalid regression coefficients")
        cols.append(expit(x @ theta[:-1] + theta[-1]).reshape(n, t))
    return np.stack(cols, axis=-1).astype(np.float32)


def fit_quarter(truth, p):
    z = logits(p)
    center = z.mean(axis=(0, 1))
    scale = np.maximum(0.01, z.std(axis=(0, 1)))
    features = history((z - center) / scale)
    if truth.shape != z.shape:
        raise ValueError("Mismatched labels")
    rules = {}
    for rule in LEARNED:
        rules[rule] = [
            logistic(x, truth[:, :, j].ravel())
            for j, x in enumerate(matrices(features, rule))
        ]
    return {"center": center.tolist(), "scale": scale.tolist(), "weights": rules}


def transform(p, learned):
    features = history((logits(p) - learned["center"]) / learned["scale"])
    for rule in LEARNED:
        yield rule, scores(rule, features, learned["weights"][rule])


def calibrate(truth, p, raw_cut):
    if truth.shape != p.shape or p.shape[1] != 181 * 24:
        raise ValueError("Use the calibration half-year")
    np.testing.assert_array_equal(
        choose_thresholds(truth, p)[0], np.asarray(raw_cut, np.float32)
    )
    learned = fit_quarter(truth[:, :FIRST], p[:, :FIRST])
    y, recent = truth[:, FIRST:], p[:, FIRST:]
    cuts = {"raw": raw_cut, "recent": choose_thresholds(y, recent)[0].tolist()}
    for rule, values in transform(recent, learned):
        cuts[rule] = choose_thresholds(y, values)[0].tolist()
    return dict(**learned, cuts=cuts)


def decisions(p, model):
    for name in ("raw", "recent"):
        yield name, p >= np.asarray(model["cuts"][name], np.float32)
    for name, values in transform(p, model):
        yield name, values >= np.asarray(model["cuts"][name], np.float32)


def development_models(root):
    models = {}
    for m in MODES:
        models[m] = []
        for seed in [0] if m == "weekday" else PROTOCOL["development_seeds"]:
            directory = experiment_folder(root, "r39", m, seed)
            info = read_json(directory / "result.json")
            if (info["variant"], info["method"], info["seed"]) != ("r39", m, seed):
                raise ValueError("Wrong development pilot")
            models[m].append(
                {
                    "method": m,
                    "variant": "r39",
                    "seed": seed,
                    "threshold": info["threshold"],
                    "weights": info["sha256"],
                    "calibration": digest(directory / "cal.npz"),
                    "development": digest(directory / "dev.npz"),
                }
            )
    return models


def identity(root, pilot):
    if pilot:
        ref = {"development": development_models(root)}
    else:
        decision.verify_policy(root)
        ref = {
            "selection": digest(root / "selection.json"),
            "decision": digest(root / decision.POLICY),
        }
    return dict(version=VERSION, source=source_digest(SOURCE), **ref)


def by_model(root, models, stage, condition="observed"):
    for method in MODES:
        for row in models[method]:
            if stage == "cal":
                path = (
                    experiment_folder(root, row["variant"], method, row["seed"])
                    / "cal.npz"
                )
                if digest(path) != row["calibration"]:
                    raise ValueError("Changed calibration forecasts")
            key, p = next(decision.rows_for(root, [row], stage, condition))
            yield method, f"{method}-{key}", row, p


def build(root, pilot):
    if (root / "corpus" / VERSION / "final.json").exists() or any(
        (root / "corpus" / VERSION / part).exists() for part in FINALS
    ):
        raise RuntimeError("Never fit a new calibration after final generation")
    ident = identity(root, pilot)
    models = ident["development"] if pilot else decision.verify_policy(root)["models"]
    truth = decision.labels(root, "cal")
    rules = {}
    for method, name, row, p in by_model(root, models, "cal"):
        rules[name] = calibrate(truth, p, row["threshold"])
        print("calibrated", name, flush=True)
    return {"origin": ident, "rules": rules}


def policy_file(root, pilot):
    return root / OUTPUT / "pilot.json" if pilot else root / POLICY


def load(root, pilot):
    policy = read_json(policy_file(root, pilot))
    if policy["origin"] != identity(root, pilot):
        raise ValueError("Calibration belongs to another study or implementation")
    models = (
        policy["origin"]["development"]
        if pilot
        else decision.verify_policy(root)["models"]
    )
    expected = {f"{m}-{r['seed']}": r for m in MODES for r in models[m]}
    if set(policy["rules"]) != set(expected):
        raise ValueError("Incomplete model roster")
    for key, model in policy["rules"].items():
        if (
            set(model["cuts"]) != set(RULES)
            or model["cuts"]["raw"] != expected[key]["threshold"]
        ):
            raise ValueError("Unexpected thresholds")
        if set(model["weights"]) != set(LEARNED):
            raise ValueError("Missing history calibrator")
    return policy, models


def lock(root, pilot):
    path = policy_file(root, pilot)
    if not path.exists():
        write_json(path, build(root, pilot), exclusive=True)
    load(root, pilot)
    print(path.name, digest(path), flush=True)


def report(root, models, rules, part, condition):
    truth = decision.labels(root, part)
    events = decision.ledger(root, part, truth.shape[1])
    counts = {m: {rule: [] for rule in RULES} for m in MODES}
    runs = []
    header = {"part": part, "condition": condition, "pool": "individual"}
    for method, name, row, p in by_model(root, models, part, condition):
        for rule, fired in decisions(p, rules[name]):
            total, measures = decision.per_run(truth, fired, events)
            counts[method][rule].append(total)
            runs.extend(
                dict(
                    **header,
                    method=method,
                    seed=row["seed"],
                    variant=row["variant"],
                    rule=rule,
                    **record,
                )
                for record in measures
            )
    estimated = []
    comparisons = {k: decision.describe(counts, k) for k in RULES}
    for j, rule in enumerate(RULES):
        previous = RULES[max(0, j - 1)]
        for key, (point, samples) in comparisons[rule].items():
            entry = dict(
                **header,
                rule=rule,
                scope=key[0],
                contrast=key[1],
                estimate=point,
                **percentile(samples),
                previous=previous,
            )
            for label, other in (("change", "raw"), ("step", previous)):
                before, draws = comparisons[other][key]
                diff = percentile(samples - draws)
                entry.update(
                    {
                        label: point - before,
                        f"{label}_lo": diff["lo"],
                        f"{label}_hi": diff["hi"],
                    }
                )
            estimated.append(entry)
    return estimated, runs


def records(root, pilot):
    return root / OUTPUT / ("dev" if pilot else "test")


def provenance(root, pilot):
    signature = {"policy": digest(policy_file(root, pilot))}
    if not pilot:
        primary = root / "evaluation" / VERSION
        signature["primary"] = digest(primary / "intervals.csv")
    return signature


def verify(root, pilot=False):
    load(root, pilot)
    output = records(root, pilot)
    spec = read_json(output / "manifest.json")
    if spec["source"] != provenance(root, pilot) or set(spec["files"]) != {
        "intervals.csv",
        "performance.csv",
    }:
        raise ValueError("Different score history supplement")
    verify_files(output, spec["files"])


def evaluate(root, pilot):
    policy, models = load(root, pilot)
    output = records(root, pilot)
    if not pilot:
        _verify_archive(root)
        primary = root / "evaluation" / VERSION
        verify_files(primary, read_json(primary / "manifest.json")["files"])
    if output.exists():
        verify(root, pilot)
        return
    output.parent.mkdir(exist_ok=True, parents=True)
    estimates, performance = [], []
    for part, condition in (("dev", "observed"),) if pilot else CASES:
        intervals, runs = report(root, models, policy["rules"], part, condition)
        estimates.extend(intervals)
        performance.extend(runs)
        for r in intervals:
            if r["scope"] == "macro" and r["contrast"] == "independent":
                print(part, condition, r["rule"], f"{r['estimate']:.6f}", flush=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "files"
        folder.mkdir()
        save_rows(folder / "intervals.csv", estimates)
        save_rows(folder / "performance.csv", performance)
        if not pilot:
            decision.check_raw(folder, primary)
        write_json(
            folder / "manifest.json",
            {
                "source": provenance(root, pilot),
                "files": {f.name: digest(f) for f in folder.iterdir()},
            },
        )
        folder.rename(output)
    verify(root, pilot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("pilot", "lock", "score"))
    args = parser.parse_args()
    pilot = args.stage == "pilot"
    base = args.root.resolve()
    if args.stage in ("pilot", "lock"):
        lock(base, pilot)
    if args.stage != "lock":
        evaluate(base, pilot)
