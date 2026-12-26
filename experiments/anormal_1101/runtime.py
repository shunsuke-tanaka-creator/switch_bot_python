"""Offline Discovery-compatible readout and fitting of personal, confirmed ID maps.

Use synthetic checkpoints only. This module never opens a service, DB, deployment
directory or active model. The detector is fixed before fitting the personal readout.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from research import weather_mood
from research.data import JST, SCALES
from research.discovery_map import DiscoveryMap

from .common import (
    CAL_END,
    CLOCK,
    FIT_END,
    PEOPLE,
    PREFIX,
    VERSION,
    WARMUP,
    corpus,
    digest,
    load_npz,
    read_json,
    write_json,
)
from .prepare import join_questions
from .trial import load_model, predict, seed_all
from .weekday import weekday_predict
from .windows import WindowBank, Windows

START = datetime(2031, 1, 1, tzinfo=JST)
WIRE = {"place": "place", "behavior": "task"}
SCOPES = ("current", "daily")
PROFILE_VERSION = "confirmed-keyboard-1"


def timestamp(hour):
    return START + timedelta(hours=int(hour) + 1)


def accepted(node, margin, validation):
    return (
        bool(node.get("confirmed"))
        and len(node.get("confirmed_days", [])) >= 2
        and validation["n"] >= 2
        and (validation["accuracy"] or 0) >= 0.5
        and margin is not None
        and margin >= 0.08
    )


def map_predictions(mapping, values, validation, catalog):
    """Use the same similarity, margin, confirmed-day and validation gates as the service.

    Codes are indices in the training catalog. -1 means suppressed. -2 is a new ID.
    """
    ids = sorted(mapping.nodes)
    shape = values.shape[:-1]
    empty = np.full(shape, -1, np.int16)
    if not ids:
        return empty, empty.copy()
    matrix = np.asarray([mapping.nodes[key]["vector"] for key in ids])
    x = values.astype(float)
    x /= np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1.0e-8)
    similarity = np.clip(x @ matrix.T, -1.0, 1.0)
    order = np.argsort(-similarity, axis=-1, kind="stable")
    top = order[..., 0]
    best = np.take_along_axis(similarity, order[..., :1], axis=-1)[..., 0]
    labels = {k: n for n, k in enumerate(catalog)}
    convert = np.array([labels.get(k, -2) for k in ids], dtype=np.int16)
    candidate = np.where(best >= mapping.threshold, convert[top], empty)
    if len(ids) < 2:
        return candidate, empty
    runner_up = np.take_along_axis(similarity, order[..., 1:2], axis=-1)[..., 0]
    support = np.array([accepted(mapping.nodes[key], 1.0, validation) for key in ids])
    display = np.where(support[top] & (best - runner_up >= 0.08), candidate, empty)
    return candidate, display


def _examples(root, pid):
    rows = join_questions([(s, load_npz(corpus(root, pid, s) / "answers.npz")) for s in PREFIX])
    hours = rows["hour"]
    receipt = (hours + 1) * 3600 + rows["shift"] + rows["received_s"]
    limit = np.where(hours < FIT_END, FIT_END, CAL_END)
    valid = (hours >= WARMUP) & (hours < CAL_END) & (rows["received_s"] >= 0) & (receipt < limit * 3600)
    valid &= rows["kind"] != 4
    return {k: v[valid] for k, v in rows.items()}


def _validation(q, prediction):
    support, quality = {}, {}
    for k, scope in enumerate(SCOPES):
        train = (q["kind"] == k) & (q["hour"] < FIT_END)
        cal = (q["kind"] == k) & (q["hour"] >= FIT_END)
        support[scope] = (q["scores"][train] > 0).sum(0).tolist()
        quality[scope] = {}
        for j, name in enumerate(SCALES):
            select = cal & (q["scores"][:, j] > 0)
            error = np.abs(q["scores"][select, j] - prediction["ema"][select, k, j])
            quality[scope][name] = dict(n=len(error), mae=float(np.mean(error)) if len(error) else None)
    return support, quality


def _fit_person(q, prediction):
    maps, validations = {}, {}
    support, quality = _validation(q, prediction)
    for kind, axis in enumerate(WIRE, 2):
        mapping = DiscoveryMap(axis)
        n, correct, unknown = 0, 0, 0
        for index in np.flatnonzero(q["kind"] == kind):
            choice = str(q["choice"][index])
            if choice in ("", "unknown", "moving"):
                continue
            hour = q["hour"][index]
            unit = prediction[axis][index]
            if hour < FIT_END:
                mapping.observe(unit, timestamp(hour).isoformat(), choice)
            else:
                predicted = mapping.predict(unit)["candidate_id"]
                n += 1
                correct += int(choice == predicted)
                unknown += int(predicted is None)
        validations[axis] = dict(
            n=n, correct=correct, unknown=unknown, accuracy=correct / n if n else None
        )
        maps[axis] = mapping.to_dict()
    train, cal = [], []
    for i in np.flatnonzero(q["kind"] == 5):
        pair = (prediction["representation"][i], weather_mood.CLASSES.index(q["choice"][i]))
        (train if q["hour"][i] < FIT_END else cal).append(pair)
    head, report = weather_mood.fit(train, cal)
    return dict(
        maps=maps,
        validation_axes=validations,
        support=support,
        validation=quality,
        weather_mood=head,
        weather_validation=report,
    )


class Engine:
    """Load the neural or statistical result produced in one experiment directory."""

    def __init__(self, folder):
        seed_all(0)
        self.folder = Path(folder)
        self.spec = read_json(self.folder / "settings.json")["spec"]
        self.result = read_json(self.folder / "result.json")
        self.method = self.result["method"]
        self.statistical = self.method == "weekday"
        file = self.folder / ("statistics.npz" if self.statistical else "best.pt")
        if self.spec["version"] != VERSION or digest(file) != self.result["sha256"]:
            raise ValueError("Unknown version or damaged checkpoint")
        if self.statistical:
            self.state = load_npz(file)
            self.windows = Windows(**self.spec["windows"])
            self.cut = self.state["cut"]
        else:
            self.state, self.windows, self.cut = load_model(file)
        if not np.array_equal(self.cut, np.asarray(self.result["threshold"], np.float32)):
            raise ValueError("The calibration threshold does not match the checkpoint")

    def predict(self, bank, part=None, *, codes=None, embeddings=False):
        if bank.windows != self.windows:
            raise ValueError("Feature settings differ from the fitted model")
        if self.statistical:
            return weekday_predict(
                self.state, bank, part, self.spec["settings"], codes=codes, embeddings=embeddings
            )
        return predict(self.state, bank, part, embeddings=embeddings, codes=codes)

    def fit_support(self, root, bank=None):
        dest = self.folder / "support.json"
        if dest.exists():
            return self.support()
        if bank is None:
            bank = WindowBank(root, self.windows)
        if bank.part != "prefix" or bank.condition != "observed":
            raise ValueError("The personal map requires the original training years")
        profiles = {}
        for i, pid in enumerate(PEOPLE):
            q = _examples(root, pid)
            codes = q["hour"].astype(np.int64) + i * 100_000
            data = self.predict(bank, codes=codes, embeddings=True)[0]
            profiles[pid] = _fit_person(q, data)
        write_json(
            dest,
            dict(
                version=PROFILE_VERSION,
                sha256=self.result["sha256"],
                through=timestamp(CAL_END - 1).isoformat(),
                people=profiles,
            ),
            exclusive=True,
        )
        return profiles

    def support(self):
        saved = read_json(self.folder / "support.json")
        if saved["version"] != PROFILE_VERSION or saved["sha256"] != self.result["sha256"]:
            raise RuntimeError("Refit the maps from source anchors under the matching model")
        return saved["people"]

    def estimates(self, bank, part):
        data, elapsed = self.predict(bank, part, embeddings=True)
        profiles = self.support()
        cand = np.full_like(data["ids"], -1)
        gated = cand.copy()
        weather = np.full(cand.shape[:2], -1, np.int8)
        for i, pid in enumerate(PEOPLE):
            profile = profiles[pid]
            for j, (axis, wire) in enumerate(WIRE.items()):
                current = map_predictions(
                    DiscoveryMap.from_dict(profile["maps"][axis]),
                    data[axis][i],
                    profile["validation_axes"][axis],
                    bank.catalog[pid][wire],
                )
                cand[i, :, j], gated[i, :, j] = current
            head = profile["weather_mood"]
            if head:
                x = (data["representation"][i] - head["mean"]) / head["scale"]
                v = np.column_stack((x, np.ones(len(x)))) @ head["weights"]
                weather[i] = np.argmax(v, 1)
        # Retain the research detector on *all* clocks. Mask UI outputs without a fresh session.
        data.update(
            candidate=cand,
            display=np.where(bank.fresh[..., None], gated, -1),
            fresh=np.asarray(bank.fresh),
            weather=np.where(bank.fresh, weather, -1),
        )
        for key in ("place", "behavior", "representation"):
            del data[key]
        return data, elapsed

    def point(self, bank, pid, hour, *, personal=None):
        i = PEOPLE.index(pid)
        values = self.predict(bank, codes=np.array([i * 100_000 + hour]), embeddings=True)[0]
        if personal is None:
            personal = self.support()[pid]
        ready = bool(bank.fresh[i, hour - bank.base])
        result = dict(
            at=timestamp(hour).isoformat(),
            available_at=timestamp(hour).isoformat(),
            status="ready" if ready else "observation_unknown",
            architecture="discovery",
            version=VERSION,
            source="model",
            model_id=self.result["sha256"],
            gps_used=False,
            data_mode="sample",
            contains_sample=True,
            mode="review",
            comparisons={},
            activity=None,
            activity_role="history_group_and_annotation",
            current=None,
            daily=None,
            place=None,
            task=None,
            behavior=None,
            weather_mood=None,
            anormal={
                k: dict(
                    score=float(p), threshold=float(c), alert=bool(p >= c), calibrated_probability=False
                )
                for k, p, c in zip(CLOCK, values["prob"][0], self.cut)
            },
        )
        if ready:
            result["weather_mood"] = weather_mood.predict(
                personal["weather_mood"], values["representation"][0]
            )
            for axis in WIRE:
                mapping = DiscoveryMap.from_dict(personal["maps"][axis])
                output = mapping.predict(values[axis][0])
                candidate = output["candidate_id"]
                node = mapping.nodes.get(candidate, {})
                if accepted(node, output["margin"], personal["validation_axes"][axis]):
                    output.update(id=candidate, status="estimated")
                output.update(
                    source="model",
                    model_id=result["model_id"],
                    name=None,
                    note="similarity is not a probability",
                )
                result[axis] = output
            result["task"] = result["behavior"].copy()
            for scope_idx, scope in enumerate(SCOPES):
                result[scope] = {}
                for j, name in enumerate(SCALES):
                    val = personal["validation"][scope][name]
                    enough = personal["support"][scope][j] >= 10 and val["n"] >= 3
                    result[scope][name] = dict(
                        value=float(values["ema"][0, scope_idx, j]) if enough else None,
                        status="estimated" if enough else "insufficient_labels",
                        validation=val,
                        source="discovery",
                        provisional=False,
                        baseline_method=None,
                    )
        return result, {a: values[a][0] for a in WIRE}
