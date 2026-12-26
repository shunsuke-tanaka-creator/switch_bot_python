"""Local interactive replay using the same keyboard question renderer and wire IDs.

Example: python -m experiments.anormal_1101.keyboard ROOT RUN --person 1101 --axis place
Feedback is append-only, excluded from the registered experiment and portable
across restarts. The map is rebuilt from the original observations, not saved vectors.
"""

from __future__ import annotations

import argparse
import copy
import json
from datetime import timedelta
from pathlib import Path

import numpy as np

from research.data import dt
from research.discovery_map import DiscoveryMap
from research.questions import render_context_check

from .answers import AXES
from .common import CAL_END, DEV_END, FIT_END, PEOPLE, read_json, write_json
from .ema_replay import SCOPES, ask_scores, replay_history, score_row
from .runtime import WIRE, Engine, _examples, timestamp
from .windows import WindowBank


def label_row(pid, axis, choice, hour, delay=12):
    if pid not in PEOPLE or axis not in AXES or delay <= 0:
        raise ValueError("Only replies by registered synthetic people can be replayed")
    if not (
        choice.startswith(axis + "_") or choice == "unknown" or (axis == "place" and choice == "moving")
    ):
        raise ValueError("The selected ID does not belong to this axis")
    at = timestamp(hour)
    received = (at + timedelta(seconds=int(delay))).isoformat()
    body = dict(
        axis=axis, class_id=choice, start=(at - timedelta(minutes=5)).isoformat(), end=at.isoformat()
    )
    return dict(
        kind="research_event",
        id=f"keyboard-{pid}-{axis}-{hour}",
        participant=pid,
        at=received,
        payload=dict(kind="context_label", action="keyboard", received_at=received, payload=body),
    )


def training_rows(root, pid):
    q = _examples(root, pid)
    rows = []
    for i in np.flatnonzero((q["hour"] < FIT_END) & np.isin(q["kind"], [2, 3])):
        axis = AXES[int(q["kind"][i]) - 2]
        rows.append(label_row(pid, axis, str(q["choice"][i]), int(q["hour"][i]), int(q["received_s"][i])))
    return rows


def replay(profile, records, at, embed):
    """A confirmed answer updates just this person's map, after receipt and in event order."""
    updated = copy.deepcopy(profile)
    keys = {wire: axis for axis, wire in WIRE.items()}
    maps = {axis: DiscoveryMap.from_dict(state) for axis, state in profile["maps"].items()}
    for item in sorted(records, key=lambda x: x["hour"]):
        row = item["row"]
        if row["kind"] == "narrative":
            continue
        arrival = max(dt(row["at"]), dt(row["payload"]["received_at"]))
        body = row["payload"]["payload"]
        if arrival >= at or dt(body["end"]) >= at:
            continue
        hour = int(item["hour"])
        if timestamp(hour) != dt(body["end"]) or not CAL_END <= hour < DEV_END:
            raise ValueError("Only frozen development-hour replay is allowed")
        if body["class_id"] in ("unknown", "moving"):
            continue
        axis = keys[body["axis"]]
        maps[axis].observe(embed(hour)[axis], body["end"], body["class_id"])
    updated["maps"] = {k: m.to_dict() for k, m in maps.items()}
    return updated


def prompt(rows, at, axis, read=input):
    question = render_context_check(rows, at, axis)
    print(question["kind"], question["prompt"])
    for index, option in enumerate(question["options"], 1):
        print(index, option["label"])
    choice = read("番号を入力してください。空のまま送信すると見送ります。").strip()
    if not choice:
        return None
    if not choice.isdigit() or not 1 <= int(choice) <= len(question["options"]):
        raise ValueError("表示された選択肢の番号を入力してください。")
    return question["options"][int(choice) - 1]["value"]


def demonstration(root, folder, pid, axis, *, hour=None, read=input):
    engine = Engine(folder)
    bank = WindowBank(root, engine.windows)
    start = engine.fit_support(root, bank)[pid]
    directory = Path(root) / "replay" / engine.result["sha256"] / pid
    records = [read_json(f) for f in sorted(directory.glob("*.json"))]
    if any(item["row"]["participant"] != pid for item in records):
        raise ValueError("Feedback is isolated by person")
    bank = replay_history(root, pid, records, bank)
    first = max([CAL_END] + [v["hour"] + 1 for v in records])
    if hour is None:
        visible = np.flatnonzero(bank.fresh[PEOPLE.index(pid), first:DEV_END])
        if axis == "daily":
            visible = visible[(visible + first + 1) % 24 >= 22]
        if not len(visible):
            raise ValueError("No more development sessions")
        hour = int(visible[0]) + first
    if not first <= hour < DEV_END or not bank.fresh[PEOPLE.index(pid), hour]:
        raise ValueError("Please select a later development hour with a fresh session")
    at = timestamp(hour)
    if axis == "daily" and at.hour < 22:
        raise ValueError("Nightly reflection is available from 22:00 JST")

    def embed(h):
        return engine.point(bank, pid, h, personal=start)[1]

    personal = replay(start, records, at, embed)
    result, _ = engine.point(bank, pid, hour, personal=personal)
    # Do not reveal a model suggestion before the neutral question.
    rows = training_rows(root, pid) + [rec["row"] for rec in records]
    print(pid, at.isoformat())
    ema = axis in SCOPES
    choice = ask_scores(axis, read) if ema else prompt(rows, at, axis, read)
    if choice:
        row = score_row(pid, axis, choice, hour) if ema else label_row(pid, axis, choice, hour)
        event = dict(hour=hour, row=row)
        write_json(directory / f"{hour:06d}.json", event, exclusive=True)
        records.append(event)
        if ema:
            print("回答を保存しました。受信後の推定から本人の回答履歴に反映します。")
        else:
            after = replay(start, records, at + timedelta(hours=1), embed)
            target = "place" if axis == "place" else "behavior"
            print(
                "更新後の確認回数",
                next(
                    (node["count"] for node in after["maps"][target]["nodes"] if node["id"] == choice), 0
                ),
            )
    print("回答を受け取る前の推定結果")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--person", choices=PEOPLE, default=PEOPLE[0])
    parser.add_argument("--axis", choices=(*AXES, *SCOPES), default="place")
    parser.add_argument("--hour", type=int)
    args = parser.parse_args()
    demonstration(args.root, args.folder, args.person, args.axis, hour=args.hour)
