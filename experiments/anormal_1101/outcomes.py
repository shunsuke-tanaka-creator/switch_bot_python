"""Secondary outcomes from held-back truth and sealed binary forecasts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score

from research.data import SCALES
from research.weather_mood import CLASSES

from .common import CLOCK, FINALS, HOURS, PEOPLE, PROFILES, corpus, load_npz, read_json
from .metrics import confusions, statistics
from .prepare import features_dir
from .scenario import BEHAVIORS, MOVING, PLACES, SLEEP, identity
from .wording import NAMES
from .wording import labels as wording_labels


def fraction(a, b):
    return float(a / b) if b else None


def avg(values):
    numbers = [v for v in values if v is not None]
    return float(np.mean(numbers)) if numbers else None


def mid(values):
    numbers = [v for v in values if v is not None]
    return float(np.median(numbers)) if numbers else None


def daily_counts(truth, flags):
    if truth.shape != flags.shape or truth.ndim != 3 or truth.shape[-1] != 3 or truth.shape[1] % 24:
        raise ValueError("Whole days, three clocks")
    n = truth.shape[0]
    return confusions(truth.reshape(n, -1, 24, 3), flags.reshape(n, -1, 24, 3), axis=2).astype(np.int16)


def event_outcomes(episodes, flags):
    """A detected episode may start while an alert is already on. Record that explicitly."""
    events = []
    for person, ledger in enumerate(episodes):
        for rec in ledger:
            i, j, k = rec["start"], rec["stop"], rec["scale"]
            col = flags[person, :, k]
            if not 0 <= i < j <= len(col):
                raise ValueError("Event crosses a scoring boundary")
            hits = np.flatnonzero(col[i:j])
            onsets = np.flatnonzero(col[i:j] & ~np.r_[col[i - 1] if i else False, col[i : j - 1]])
            events.append(
                dict(
                    person=PEOPLE[person],
                    horizon=CLOCK[k],
                    family=rec["name"],
                    start_h=i,
                    duration_h=j - i,
                    detected=int(len(hits) > 0),
                    first_h=int(hits[0] + 1) if len(hits) else None,
                    capped_h=int(hits[0] + 1) if len(hits) else j - i,
                    already_on=int(i > 0 and col[i - 1]),
                    onset_h=int(onsets[0] + 1) if len(onsets) else None,
                    hits=len(hits),
                )
            )
    return events


def delay_summary(events):
    result = {}
    for clock in CLOCK:
        current = [v for v in events if v["horizon"] == clock]
        result[clock] = dict(
            events=len(current),
            found=sum(v["detected"] for v in current),
            detection_rate=avg(e["detected"] for e in current),
            onset_rate=avg(int(e["onset_h"] is not None) for e in current),
            already_on=avg(v["already_on"] for v in current),
            first_mean_h=avg(v["first_h"] for v in current),
            first_median_h=mid(v["first_h"] for v in current),
            capped_mean_h=avg(v["capped_h"] for v in current),
        )
    return result


def adaptation(truth, flags, change):
    """Use only normal hours. Report lack of support separately from failed recovery.

    Compare the same person's 7-day rolling false-positive fraction to their
    28-day stable period. Use any-alert FPR where all three truths are negative.
    """
    people = []
    for i, day in enumerate(change):
        start = int(day)
        if start < 56 or start + 28 > truth.shape[1] // 24:
            raise ValueError("Insufficient span around the registered habit change")
        positive = flags[i].any(-1)
        normal = ~truth[i].any(-1)

        def window(lo, hi):
            span = slice((start + lo) * 24, (start + hi) * 24)
            neg = normal[span]
            return fraction((positive[span] & neg).sum(), neg.sum()), int(neg.sum())

        base, support = window(-56, -28)
        rolling = [(d, *window(d - 7, d)) for d in range(7, 29)]
        observed = [(d, v) for d, v, n in rolling if n]
        recovered = [d for d, v in observed if base is not None and v <= base + 0.02]
        valid = bool(support and observed)
        duration = recovered[0] if recovered else None
        people.append(
            dict(
                person=PEOPLE[i],
                completed_day=start + 1,
                base_n=support,
                base_fpr=base,
                week_one_fpr=rolling[0][1],
                week_four_fpr=rolling[-1][1],
                windows=len(observed),
                assessable=int(valid),
                recovery_d=duration,
                capped_d=duration if duration is not None else (28 if valid else None),
                censored=int(not recovered) if valid else None,
            )
        )
    return people


def adaptation_summary(rows):
    return dict(
        change_n=len(rows),
        assessable=sum(v["assessable"] for v in rows),
        censored=sum(v["censored"] or 0 for v in rows),
        recovered=sum(v["recovery_d"] is not None for v in rows),
        recovery_d=avg(v["recovery_d"] for v in rows),
        capped_d=avg(v["capped_d"] for v in rows),
        base_fpr=avg(v["base_fpr"] for v in rows),
        first_week_fpr=avg(v["week_one_fpr"] for v in rows),
        last_week_fpr=avg(v["week_four_fpr"] for v in rows),
    )


@dataclass
class Audit:
    episodes: list
    change: np.ndarray
    latent: np.ndarray
    weather: np.ndarray
    meta: dict


def side_information(root, part, catalog):
    """The caller must first verify the forecast index. Never used in estimation."""
    if part not in FINALS:
        raise ValueError("End-of-study scoring only")
    keys = ("task", "place", "uncarried", "unobserved", "outage", "family")
    dates = ("month", "weekday", "planned", "workday", "remote", "occasion", "settled")
    meta = {k: [] for k in keys + dates}
    latent = np.full((len(PEOPLE), HOURS[part], 2), -1, np.int16)
    weather = np.full(latent.shape[:2], -1, np.int8)
    episodes, change = [], []
    for i, pid in enumerate(PEOPLE):
        folder = corpus(root, pid, part)
        truth = load_npz(folder / "truth.npz")
        episodes.append(read_json(folder / "episodes.json"))
        change.append(int(truth["change"]))
        for key in keys:
            meta[key].append(truth[key])
        for key in dates:
            meta[key].append(np.repeat(truth[key], 24))
        for j, (wire, table) in enumerate((("place", PLACES), ("task", BEHAVIORS))):
            ids = {label: u for u, label in enumerate(catalog[pid][wire])}
            lookup = [ids.get(identity(pid, wire, k), -2) for k in range(len(table))]
            latent[i, :, j] = np.asarray(lookup)[truth[wire]]
        latent[i, truth["place"] == MOVING, 0] = -1
        latent[i, truth["task"] == SLEEP, 1] = -1
        q = load_npz(folder / "answers.npz")
        for n in np.flatnonzero((q["kind"] == 5) & (q["received_s"] >= 0)):
            weather[i, q["hour"][n]] = CLASSES.index(q["choice"][n])
    meta["wording"] = wording_labels(root, part, PEOPLE)
    return Audit(
        episodes, np.array(change), latent, weather, {key: np.stack(obs) for key, obs in meta.items()}
    )


def groups(root, part, condition, audit):
    meta = audit.meta
    n = HOURS[part]
    time = np.arange(n)[None, :]
    hour = time % 24
    day = time // 24
    patterns = np.array([PROFILES[pid].pattern for pid in PEOPLE])[:, None]
    yield "total", "all", np.ones((len(PEOPLE), n), bool)
    for i, pid in enumerate(PEOPLE):
        yield "person", pid, np.arange(len(PEOPLE))[:, None] == i
    for pattern in sorted(set(patterns.ravel())):
        yield "pattern", str(pattern), patterns == pattern
    for month in range(1, 13):
        yield "month", str(month), meta["month"] == month
    for period, months in [
        ("winter", (12, 1, 2)),
        ("spring", (3, 4, 5)),
        ("summer", (6, 7, 8)),
        ("autumn", (9, 10, 11)),
    ]:
        yield "season", period, np.isin(meta["month"], months)
    for start, stop in [(0, 6), (6, 11), (11, 15), (15, 20), (20, 24)]:
        yield "hour", f"{start:02d}-{stop - 1:02d}", (hour >= start) & (hour < stop)
    for dow in range(7):
        yield "weekday", str(dow), meta["weekday"] == dow
    for k, act in enumerate(BEHAVIORS):
        yield "behavior", act, meta["task"] == k
    for k, site in enumerate(PLACES):
        yield "place", site, meta["place"] == k
    yield "calendar", "planned", meta["planned"]
    yield "calendar", "routine", ~meta["planned"]
    yield "calendar", "unseen_commitment", meta["occasion"] != 0
    yield "schedule", "remote", meta["remote"]
    yield "schedule", "onsite", meta["workday"] & ~meta["remote"]
    yield "schedule", "day_off", ~meta["workday"]
    offset = day - audit.change[:, None]
    for label, mask in (
        ("before", offset < -21),
        ("transition", (offset >= -21) & (offset < 0)),
        ("settled_weeks_1_4", (offset >= 0) & (offset < 28)),
        ("settled_later", offset >= 28),
    ):
        yield "habit", label, mask
    path = features_dir(root, part, condition)
    coverage = np.load(path / "visibility.npy", mmap_mode="r", allow_pickle=False)
    fresh = np.load(path / "fresh.npy", mmap_mode="r", allow_pickle=False)
    stress = np.load(path / "stress.npy", mmap_mode="r", allow_pickle=False)
    for name, mask in [
        ("fully_unobserved_phone", meta["unobserved"]),
        ("left_phone", meta["uncarried"]),
        ("partial_or_full_outage", meta["outage"] > 0),
        ("fresh_session", fresh),
        ("no_fresh_session", ~fresh),
        ("no_coverage", coverage[:, :, 0] == 0),
        ("steps_unknown", coverage[:, :, 1] == 0),
        ("door_incomplete", coverage[:, :, 2] < 0.9),
        ("battery_unknown", coverage[:, :, 4] == 0),
        ("calendar_unknown", coverage[:, :, 5] == 0),
        ("all_channels_available", np.min(coverage, axis=-1) > 0),
    ]:
        yield "visibility", name, mask
    if condition == "observed":
        for k, label in enumerate(NAMES):
            yield "wording", label, meta["wording"] == k
    if condition != "observed":
        yield "stress", "directly_targeted", stress
        yield "stress", "other_hours", ~stress
    for k, clock in enumerate(CLOCK):
        for kind in range(4):
            # All horizon-negative hours are retained for each one-vs-normal family comparison.
            f = meta["family"][:, :, k]
            yield "family_" + clock, str(kind), (f == -1) | (f == kind)


def stratified(truth, flags, masks, *, per_person=None):
    """Positive F1 is a mean over represented persons. FPR/recall omit zero denominators."""
    counts = []
    y = np.concatenate([truth, truth.any(-1, keepdims=True)], -1)
    hit = np.concatenate([flags, flags.any(-1, keepdims=True)], -1)
    for feature, level, selected in masks:
        valid = np.broadcast_to(selected, truth.shape[:2])
        present = valid.any(1)
        if not present.any():
            continue
        reduced = confusions(y, hit, valid[:, :, None])[present]
        if per_person is not None:
            per_person[feature, level] = reduced
        scores = statistics(reduced)
        total = reduced.sum(0)
        for i, key in enumerate((*CLOCK, "any")):
            if feature.startswith("family_") and feature != "family_" + key:
                continue
            tp, fp, fn, tn = map(int, total[i])
            avail = (reduced[:, i, 0] + reduced[:, i, 2]) > 0
            neg = (reduced[:, i, 1] + reduced[:, i, 3]) > 0
            used = (reduced[:, i, 0] + reduced[:, i, 1]) > 0
            counts.append(
                dict(
                    group=feature,
                    level=level,
                    horizon=key,
                    n=tp + fp + fn + tn,
                    people=int(present.sum()),
                    positive_people=int(avail.sum()),
                    tp=tp,
                    fp=fp,
                    fn=fn,
                    tn=tn,
                    prevalence=(tp + fn) / (tp + fp + fn + tn),
                    f1=float(scores["f1"][:, i].mean()),
                    precision=avg(scores["precision"][used, i]),
                    recall=avg(scores["recall"][avail, i]),
                    fpr=avg(scores["fpr"][neg, i]),
                    pooled_fpr=fraction(fp, fp + tn),
                )
            )
    return counts


def identity_outcomes(confirmed, latent, pred):
    output = []
    for support, target in (("confirmed", confirmed), ("latent", latent)):
        for i, axis in enumerate(("place", "behavior")):
            y = target[:, :, i]
            ok = y != -1
            known = y >= 0
            n = int(ok.sum())
            forced = pred["ids"][:, :, i]
            candidate = pred["candidate"][:, :, i]
            display = pred["display"][:, :, i]
            shown = ok & (display >= 0)
            proposed = ok & (candidate >= 0)
            accurate = known & (forced == y)
            output.append(
                dict(
                    axis=axis,
                    truth=support,
                    n=n,
                    unseen=int((y == -2).sum()),
                    forced=fraction(accurate.sum(), n),
                    known_only=fraction(accurate.sum(), known.sum()),
                    candidate_rate=fraction(proposed.sum(), n),
                    candidate_acc=fraction((proposed & (candidate == y)).sum(), proposed.sum()),
                    display_rate=fraction(shown.sum(), n),
                    shown=int(shown.sum()),
                    display_acc=fraction((shown & (display == y)).sum(), shown.sum()),
                    correct_and_shown=fraction((shown & (display == y)).sum(), n),
                )
            )
    return output


def answer_outcomes(expected, prediction, weather):
    rows = []
    for i, scope in enumerate(("current", "daily")):
        for j, scale in enumerate(SCALES):
            x = expected[:, :, i, j]
            available = x > 0
            visible = available & prediction["fresh"]
            difference = np.abs(x - prediction["ema"][:, :, i, j])
            rows.append(
                dict(
                    scope=scope,
                    scale=scale,
                    n=int(available.sum()),
                    visible=int(visible.sum()),
                    mae=avg(difference[available]),
                    visible_mae=avg(difference[visible]),
                )
            )
    answered = weather >= 0
    displayed = (prediction["weather"] >= 0) & answered
    match = weather == prediction["weather"]
    report = dict(
        weather_n=int(answered.sum()),
        weather_shown=int(displayed.sum()),
        weather_accuracy=fraction((match & displayed).sum(), displayed.sum()),
    )
    return rows, report


def ranking_metrics(truth, prob):
    """Person-mean precision-recall areas, secondary to the prespecified thresholded score."""
    values = []
    for i, clock in enumerate(CLOCK):
        entries = [
            average_precision_score(y, score) for y, score in zip(truth[:, :, i], prob[:, :, i]) if y.any()
        ]
        values.append(avg(entries))
    return dict(zip(("ap_" + k for k in CLOCK), values), ap=avg(values))
