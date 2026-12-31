"""Interactive, offline replay of *unanswered* keyboard prompts in July–December 2033."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from .. import ema_replay, keyboard
from ..answers import AXES
from ..common import (
    CAL_END,
    DEV_END,
    FIT_END,
    PEOPLE,
    corpus,
    digest,
    load_npz,
    read_json,
    write_json,
)
from ..runtime import timestamp
from . import PLAN, data, inputs, selection, study
from .engine import Engine

AXIS_KINDS = (*ema_replay.SCOPES, *AXES)


def offered(q, axis, fresh):
    """Never add a new presentation to a day, or duplicate an existing reply."""
    t = q["hour"].astype(np.int64) + FIT_END
    use = (
        (q["kind"] == AXIS_KINDS.index(axis))
        & (q["shift"] == 0)
        & (q["response_s"] < 0)
        & (q["received_s"] < 0)
        & (t >= CAL_END)
        & (t < DEV_END)
    )
    values = t[use]
    if not np.all(fresh[values]) or np.any(np.diff(values) <= 0):
        raise ValueError("Unexpected history or duplicate keyboard question")
    return list(map(int, values))


def records(folder, pid, opportunities):
    log = []
    last = CAL_END - 1
    for path in sorted(folder.glob("*.json")):
        record = read_json(path)
        t = record["hour"]
        row = record["row"]
        axis = record["axis"]
        if (
            path.name != f"{t:06d}.json"
            or t <= last
            or record["pid"] != pid
            or axis not in opportunities
            or t not in opportunities[axis]
        ):
            raise ValueError(
                "Keyboard histories must be chronological, personal and from shown prompts"
            )
        if row is not None:
            if row["participant"] != pid or row["id"] != f"keyboard-{pid}-{axis}-{t}":
                raise ValueError("Another person's reply or prompt")
            if axis in AXES:
                if (
                    row["kind"] != "research_event"
                    or row["payload"]["payload"]["axis"] != axis
                ):
                    raise ValueError("Wrong ID axis")
            elif row["kind"] != "narrative":
                raise ValueError("Invalid subjective response")
        log.append(record)
        last = t
    return log


class Session:
    def __init__(self, root, method, seed, pid):
        if pid not in PEOPLE:
            raise ValueError("Use an N1 participant")
        lock = selection.verify(root, arrays=False)
        if (method == "weekday" and seed != 0) or (
            method != "weekday" and seed not in PLAN["seeds"]
        ):
            raise ValueError("Unknown fitted seed")
        key = (method, *lock["winners"][method], seed)
        self.pid = pid
        self.root = root
        self.engine = Engine(root, key, digest(root / "training.json"))
        self.initial = self.engine.support()[pid]
        self.bank = self.engine.observations(
            inputs.Banks(root, self.engine.windows, "dev")
        )
        q = load_npz(corpus(root, pid, "2033") / "answers.npz")
        self.times = {
            axis: offered(q, axis, self.bank.fresh[PEOPLE.index(pid)])
            for axis in AXIS_KINDS
        }
        self.model_id = self.engine.result["sha256"]

    def with_history(self, log, hour):
        rows = [item for item in log if item["row"] is not None]
        view = ema_replay.replay_history(self.root, self.pid, rows, self.bank)

        def embed(h):
            return self.engine.point(view, self.pid, h, personal=self.initial)[1]

        current = keyboard.replay(self.initial, rows, timestamp(hour), embed)
        return view, current

    def before(self, log, hour):
        view, personal = self.with_history(log, hour)
        return self.engine.point(view, self.pid, hour, personal=personal)[0]

    def ask(self, folder, axis, read=input):
        log = records(folder, self.pid, self.times)
        latest = log[-1]["hour"] if log else CAL_END - 1
        hour = next((t for t in self.times[axis] if t > latest), None)
        if hour is None:
            raise ValueError("この期間に、これから回答できる未回答の質問はありません。")
        print("合成データ上の確認", self.pid, timestamp(hour).isoformat())
        output = self.before(log, hour)
        if axis in AXES:
            rows = keyboard.training_rows(self.root, self.pid) + [
                r["row"] for r in log if r["row"]
            ]
            choice = keyboard.prompt(rows, timestamp(hour), axis, read)
            row = keyboard.label_row(self.pid, axis, choice, hour) if choice else None
        else:
            scores = ema_replay.ask_scores(axis, read)
            row = ema_replay.score_row(self.pid, axis, scores, hour) if scores else None
        record = {"pid": self.pid, "axis": axis, "hour": hour, "row": row}
        write_json(folder / f"{hour:06d}.json", record, exclusive=True)
        return record, output


def interactive(root, method, seed, pid, axis):
    session = Session(root, method, seed, pid)
    folder = root / "feedback" / session.model_id / pid
    with study.named_lock(folder / "session.lock"):
        record, output = session.ask(folder, axis)
    print(
        "次の判定から回答を使います。"
        if record["row"]
        else "今回は回答を見送りました。"
    )
    print("回答前の推定結果")
    print(json.dumps(output, ensure_ascii=False, indent=2))


def exercise(root):
    """Replay known choices without changing the registered data or the user's own overlay."""
    pid = PEOPLE[0]
    session = Session(root, "independent", PLAN["seeds"][0], pid)
    report = []
    with tempfile.TemporaryDirectory(dir=root) as directory:
        folder = Path(directory)
        for axis in ("place", "task", "current", "daily"):
            log = records(folder, pid, session.times)
            values = iter(["1"] if axis in AXES else ["5", "1", "5", "1", "5"])
            event, previous = session.ask(
                folder, axis, lambda _, answers=values: next(answers)
            )
            hour = event["hour"]
            replayed = records(folder, pid, session.times)
            if (
                previous != session.before(replayed, hour)
                or previous["status"] != "ready"
            ):
                raise ArithmeticError(
                    "A reply affected the prediction that prompted it"
                )
            view, prior = session.with_history(log, hour + 1)
            changed, after = session.with_history(replayed, hour + 1)
            status = {
                "axis": axis,
                "hour": hour,
                "same_at_prompt": True,
                "output_fields": sorted(previous),
            }
            if axis in AXES:
                wire = "place" if axis == "place" else "behavior"
                other = "behavior" if wire == "place" else "place"
                choice = event["row"]["payload"]["payload"]["class_id"]

                def count(profile, k=wire, target=choice):
                    return sum(
                        n["count"]
                        for n in profile["maps"][k]["nodes"]
                        if n["id"] == target
                    )

                if (
                    count(after) != count(prior) + 1
                    or prior["maps"][other] != after["maps"][other]
                ):
                    raise ArithmeticError("ID confirmation affected the wrong map")
                status.update(
                    before=count(prior), after=count(after), other_axis_unchanged=True
                )
            else:
                i = PEOPLE.index(pid)
                codes = np.asarray([i * 100000 + h for h in (hour, hour + 1)])
                baseline = view.input(codes)["history"]
                updated = changed.input(codes)["history"]
                np.testing.assert_array_equal(baseline[0], updated[0])
                delta = np.abs(baseline[1] - updated[1]).reshape(2, 40)
                scope = ema_replay.SCOPES.index(axis)
                if (
                    np.any(delta[1 - scope])
                    or not np.any(delta[scope])
                    or prior["maps"] != after["maps"]
                ):
                    raise ArithmeticError("EMA arrival affected the wrong scope or map")
                status.update(later_history_changed=True, other_scope_unchanged=True)
            report.append(status)
        if len(records(folder, pid, session.times)) != 4:
            raise ValueError("Unexpected number of replies")
    data.save(
        root / "feedback-proof.json",
        {
            "participant": pid,
            "sha256": session.model_id,
            "registered_selection": digest(root / "selection.json"),
            "checks": report,
        },
    )
    print("四つの回答と受信後の更新を確認しました。", flush=True)
