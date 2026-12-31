"""A statistical control, strengthened with supervised regularized deviation scores.

Fit person x weekday x hour conditional moments, with shrinkage to the same
hour on other days. Use the same three windows and answer histories. No RNN.
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax

from .common import (
    VERSION,
    digest,
    load_npz,
    read_json,
    source_digest,
    utc,
    write_json,
)
from .features import COL, D
from .metrics import choose_thresholds, rows_to_fields, summarize
from .objectives import logistic_penalty
from .prepare import features_dir
from .temporal_fit import change_weight
from .trial import (
    TRAINER_FILES,
    bind_signals,
    compatible,
    environment,
    materialize_config,
    save_predictions,
    seed_all,
)
from .windows import WindowBank, targets, unpack

# Include context, timing, coverage and text. Keep identity axes separate.
MEASURES = [
    COL[x]
    for x in (
        "key_count",
        "delete_count",
        "commit_chars",
        "pause_count",
        "mean_interval",
        "max_interval",
        "observed_session",
        "observation_age",
        "door_open",
        "room_open",
        "steps",
        "distance",
        "flights",
        "energy",
        "speed",
        "stride",
        "asymmetry",
        "calendar_busy",
        "calendar_count",
        "battery",
        "charging",
        "text_chars",
    )
]


def slot(hour):
    # The offset is constant for every user. Wednesday is the first day, index 2.
    return (hour + 1 + 48) % 168


def group_sum(clock, y):
    out = np.zeros((168, *y.shape[1:]), np.float64)
    np.add.at(out, clock, y)
    return out


def smooth(counts, sums, shrink, default):
    counts = np.asarray(counts, float)
    sums = np.asarray(sums, float)

    def same_hour(x):
        return np.tile(x.reshape(7, 24, *x.shape[1:]).sum(0), (7,) + (1,) * (x.ndim - 1))

    base = (same_hour(sums) + default * 3) / (same_hour(counts) + 3)
    return ((sums + shrink * base) / (counts + shrink)).astype(np.float32)


def fit_profile(bank, labels, shrink):
    state = defaultdict(list)
    for i, codes in enumerate(bank.positions("train")):
        t = unpack(codes)[1]
        clock = slot(t)
        count = np.bincount(clock, minlength=168)[:, None]
        current = bank.source["hour"][i, t]
        day = bank.source["day"][i, bank.windows.day_end(t)]
        for key, x in (("hour", current), ("day", day)):
            mu = smooth(count, group_sum(clock, x), shrink, 0.0)
            msq = smooth(count, group_sum(clock, x * x), shrink, 1.0)
            state[key + "_mean"].append(mu)
            state[key + "_sd"].append(np.sqrt(np.maximum(0.12, msq - mu**2)))
        alerts = labels["y"][i].astype(float)
        prevalence = alerts.mean(0)
        risk = smooth(count, group_sum(clock, alerts), shrink, prevalence)
        state["log_odds"].append(logit(risk.clip(0.0005, 0.9995)) - logit(prevalence))
        ema = labels["ema"][i]
        observed = ema > 0
        state["ema_table"].append(smooth(group_sum(clock, observed), group_sum(clock, ema), shrink, 3.0))
        state["ema_count"].append(group_sum(clock, observed))
        ids = labels["ids"][i]
        for k in (0, 1):
            known = ids[:, k] >= 0
            n = bank.day_counts.shape[-1]
            one = np.eye(n)[ids[known, k]]
            mass = group_sum(clock[known], one)
            total = one.sum(0)
            prior = smooth(mass.sum(1, keepdims=True), mass, shrink, (total + 1) / (total.sum() + n))
            state[f"prior{k}"].append(prior)
            centroid = one.T @ current[known] / np.maximum(1, total[:, None])
            state[f"centroid{k}"].append(centroid.astype(np.float32))
    return {key: np.stack(arr).astype(np.float32) for key, arr in state.items()}


def statistics_input(obs, profile, group, detail):
    person = obs["person"]
    short, hour, day = obs["x"]
    h = hour[:, -1]
    d = day[:, -1]
    # Signed + two-sided departures from personal weekday/hour values.
    rh = (h - profile["hour_mean"][person, group]) / profile["hour_sd"][person, group]
    rd = (d - profile["day_mean"][person, group]) / profile["day_sd"][person, group]
    parts = [
        h,
        d,
        rh[:, : 2 * D],
        rd[:, : 2 * D],
        np.abs(rh[:, MEASURES]),
        np.abs(rd[:, MEASURES]),
        short[:, :, MEASURES].std(1),
        obs["phase"],
        obs["history"].reshape(len(h), -1),
    ]
    if detail > 0:
        m = hour[:, :, MEASURES]
        a = day[:, :, MEASURES]
        past = [m[:, -4:].mean(1), m[:, -10:].mean(1), a[:, -5:].mean(1), a[:, -15:].mean(1)]
        for v in past:
            parts.extend((v, np.abs(v)))
        parts.extend([np.abs(m[:, -1] - m[:, -6:].mean(1)), a.std(1), m.std(1)])
        if a.shape[1] > 32:
            parts.extend([np.abs(a[:, -1] - a[:, :4].mean(1)), a[:, :4].mean(1)])
    if detail > 1:
        for q, n in [(m, 7), (a, 12)]:
            u = q[:, -n:]
            parts.extend((np.abs(u).mean(1), np.abs(u).max(1), np.abs(u[:, -1] - u[:, 0])))
    if short.shape[1] > 12:
        parts.extend([short[:, -12:, MEASURES].std(1), short[:, :-12, MEASURES].mean(1)])
    if "signals" in obs:
        b, m, a = obs["signals"]
        n = m.shape[-1] // 3
        parts.append(m[:, -1])
        # Mask-aware departures pooled over the same observational inputs.
        windows = [(b, 12), (m, 6), (m, 24), (a, 7), (a, 14)]
        if b.shape[1] > 12:
            windows.append((b, b.shape[1]))
        for sequence, length in windows:
            v = sequence[:, -length:]
            mass = v[..., -n:].sum(1)
            z = v[..., :n].sum(1) / np.maximum(1, mass)
            parts.extend((z, np.abs(z), mass / len(v[0])))
            if detail > 1:
                parts.append(v[..., n : 2 * n].max(1))
    return np.concatenate(parts, 1).astype(np.float32, copy=False)


def fit_logistic(x, y, alpha, power, max_iter, *, edge=None, soft_f1=0.0, people=1):
    """Joint L-BFGS for three independent regularized binomial regressions."""
    mu = x.mean(0, dtype=np.float64).astype(np.float32)
    sd = np.maximum(x.std(0, dtype=np.float64).astype(np.float32), 0.08)
    x -= mu
    x /= sd
    np.clip(x, -8, 8, out=x)
    y = y.astype(np.float32)
    prevalence = y.mean(0)
    w = 1 + y * (((1 - prevalence) / prevalence) ** power - 1)
    if edge is not None:
        w *= edge
    p = x.shape[1]
    start = np.zeros((p + 1, 3))
    start[p] = logit(prevalence) * (1 - power)

    def objective(vector):
        beta = vector.reshape(p + 1, 3).astype(np.float32)
        output = x @ beta[:-1] + beta[-1]
        cost = ((np.logaddexp(0.0, output) - y * output) * w).sum(dtype=np.float64) / len(y)
        prob = expit(output)
        delta = w * (prob - y) / len(y)
        if soft_f1:
            penalty, derivative = logistic_penalty(prob, y, people)
            cost += soft_f1 * penalty
            delta += soft_f1 * derivative
        grad = np.vstack([x.T @ delta + alpha * beta[:-1], delta.sum(0)])
        return float(cost + 0.5 * alpha * (beta[:-1] ** 2).sum()), grad.astype(float).ravel()

    result = minimize(
        objective,
        start.ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter, "ftol": 3e-7, "gtol": 2e-5},
    )
    if not result.success:
        warnings.warn(str(result.message), stacklevel=2)
    return dict(
        mu=mu,
        sd=sd,
        beta=result.x.reshape(p + 1, 3).astype(np.float32),
        iterations=np.array(result.nit),
        converged=np.array(result.success),
    )


def weekday_predict(state, bank, part, settings, *, codes=None, embeddings=False):
    rows = defaultdict(list)
    positions = bank.positions(part) if codes is None else np.asarray(codes).reshape(-1)
    start = perf_counter()
    for i in range(0, positions.size, 1024):
        ids = positions.ravel()[i : i + 1024]
        person, t = unpack(ids)
        group = slot(t)
        obs = bank.input(ids)
        z = statistics_input(obs, state, group, settings["detail"])
        z = np.clip((z - state["mu"]) / state["sd"], -8, 8)
        score = z @ state["beta"][:-1] + state["beta"][-1]
        score += settings["prior"] * state["log_odds"][person, group]
        rows["prob"].append(expit(score))
        if embeddings:
            rows["representation"].append(z[:, :64])
        table = state["ema_table"][person, group]
        counts = state["ema_count"][person, group]
        history = obs["history"].reshape(len(person), 2, 4, 10)
        average = history[..., :5]
        valid = history[..., 5:]
        age = (valid * average).sum(2) / np.maximum(1, valid.sum(2))
        age = np.where(valid.sum(2) > 0, age, 3.0)
        rows["ema"].append(((counts + 1) * table + 5 * age) / (counts + 6))
        best, confidence, gaps = [], [], []
        for axis in (0, 1):
            centroid = state[f"centroid{axis}"][person]
            prior = state[f"prior{axis}"][person, group]
            distance = ((obs["x"][1][:, -1, None, :] - centroid) ** 2).sum(-1)
            logits = np.log(np.maximum(1e-6, prior)) - settings["distance"] * distance
            logits[bank.day_counts[person, axis] < 1] = -1e9
            similarity = softmax(logits, axis=1)
            if embeddings:
                # Hellinger coordinates for the categorical weekday model. No cross-axis IDs.
                units = np.pad(np.sqrt(similarity), ((0, 0), (0, 32 - similarity.shape[1])))
                rows[("place", "behavior")[axis]].append(units.astype(np.float32))
            order = np.argsort(similarity, axis=1)
            values = np.take_along_axis(similarity, order[:, -2:], axis=1)
            best.append(order[:, -1])
            confidence.append(values[:, -1])
            gaps.append(values[:, -1] - values[:, -2])
        rows["ids"].append(np.stack(best, -1).astype(np.int16))
        rows["confidence"].append(np.stack(confidence, -1))
        rows["margin"].append(np.stack(gaps, -1))
    return rows_to_fields(rows, positions.shape), perf_counter() - start


def options(config):
    settings = dict(shrink=6.0, detail=1, prior=0.14, alpha=0.002, distance=0.065, max_iter=160)
    settings.update(config.get("weekday", {}))
    soft_f1 = materialize_config(config, "weekday")[2].soft_f1
    if soft_f1:
        settings["soft_f1"] = soft_f1
    return settings


def run_weekday(root, config, dest):
    seed_all(0)
    _, windows, fit = materialize_config(config, "weekday")
    settings = options(config)
    spec = dict(
        variant=config["name"],
        settings=settings,
        windows=vars(windows),
        seed=0,
        data=digest(features_dir(root) / "manifest.json"),
        version=VERSION,
        pos_power=fit.pos_power,
    )
    if fit.edge_strength:
        spec["edge_strength"] = fit.edge_strength
    bind_signals(root, spec, windows)
    result, model = dest / "result.json", dest / "statistics.npz"
    if result.exists():
        cached = read_json(result)
        if (
            digest(model) != cached["sha256"]
            or compatible(read_json(dest / "settings.json")["spec"]) != spec
        ):
            raise ValueError("Conflicting completed statistical run")
        return cached
    info = dict(
        spec=spec,
        environment=environment(),
        start=utc(),
        code=source_digest(("weekday.py", *TRAINER_FILES)),
    )
    if (dest / "settings.json").exists():
        prev = read_json(dest / "settings.json")
        if prev["spec"] != spec or prev["code"] != info["code"]:
            raise ValueError("Conflicting incomplete statistical run")
    else:
        write_json(dest / "settings.json", info, exclusive=True)
    bank = WindowBank(root, windows)
    train = targets(root, "train", bank.catalog)
    tick = perf_counter()
    profile = fit_profile(bank, train, settings["shrink"])
    codes = bank.positions("train").ravel()
    for i in range(0, len(codes), 1024):
        batch = codes[i : i + 1024]
        mat = statistics_input(bank.input(batch), profile, slot(unpack(batch)[1]), settings["detail"])
        if i == 0:
            data = np.empty((len(codes), mat.shape[1]), np.float32)
        data[i : i + len(batch)] = mat
    edge = change_weight(train["y"], fit.edge_strength).reshape(-1, 3) if fit.edge_strength else None
    logreg = fit_logistic(
        data,
        train["y"].reshape(-1, 3),
        settings["alpha"],
        fit.pos_power,
        settings["max_iter"],
        edge=edge,
        soft_f1=fit.soft_f1,
        people=len(train["y"]),
    )
    elapsed = perf_counter() - tick
    state = dict(**logreg, **profile)
    cal, timer = weekday_predict(state, bank, "cal", settings)
    expected = targets(root, "cal", bank.catalog)
    cut, _ = choose_thresholds(expected["y"], cal["prob"])
    save_predictions(model, dict(**state, cut=cut))
    cal = weekday_predict(load_npz(model), bank, "cal", settings)[0]
    dev, duration = weekday_predict(state, bank, "dev", settings)
    save_predictions(dest / "cal.npz", cal)
    save_predictions(dest / "dev.npz", dev)
    final = dict(
        method="weekday",
        variant=config["name"],
        seed=0,
        threshold=cut.tolist(),
        epoch=int(logreg["iterations"]),
        converged=bool(logreg["converged"]),
        parameters=int(state["beta"].size),
        table_cells=sum(a.size for a in profile.values()),
        train_s=elapsed,
        calibration_s=timer,
        infer_s=duration,
        completed=utc(),
        sha256=digest(model),
        cal=summarize(expected, cal, cut),
        dev=summarize(targets(root, "dev", bank.catalog), dev, cut),
    )
    write_json(result, final, exclusive=True)
    return final
