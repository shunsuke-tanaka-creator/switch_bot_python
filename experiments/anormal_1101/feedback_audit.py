"""Check four scripted answers through the interactive interface on a temporary copy."""

from __future__ import annotations

import argparse
import io
import shutil
import tempfile
from contextlib import redirect_stdout
from datetime import timedelta
from pathlib import Path

import numpy as np

from .common import PEOPLE, digest, read_json, write_json
from .ema_replay import replay_history
from .keyboard import demonstration, replay
from .runtime import Engine, timestamp
from .windows import WindowBank

PID = "1101"
SCRIPT = (
    ("place", ("1",)),
    ("task", ("1",)),
    ("current", ("4", "3", "", "4", "2")),
    ("daily", ("3", "4", "2", "3", "3")),
)


def count(profile, axis, label):
    return next(node["count"] for node in profile["maps"][axis]["nodes"] if node["id"] == label)


def check_feedback(root, folder):
    engine = Engine(folder)
    bank = WindowBank(root, engine.windows)
    initial = engine.support()[PID]
    entries = Path(root) / "replay" / engine.result["sha256"] / PID
    events = [read_json(f) for f in sorted(entries.glob("*.json"))]
    if len(events) != len(SCRIPT):
        raise ValueError("Expected one confirmation per displayed question")
    rows = []
    for i, (axis, answers) in enumerate(SCRIPT):
        h = events[i]["hour"]
        if i and events[i - 1]["hour"] >= h:
            raise ValueError("Replies out of order")
        at = timestamp(h)
        data = {"question": axis, "at": at.isoformat(), "inputs": answers}
        prior = events[:i]
        through = events[: i + 1]
        if axis in ("place", "task"):
            target, other = ("place", "behavior") if axis == "place" else ("behavior", "place")
            body = events[i]["row"]["payload"]["payload"]
            label = body["class_id"]
            if body["axis"] != axis or not label.startswith(axis + "_"):
                raise ValueError("Wrong keyboard ID type")

            def embed(hour):
                return engine.point(bank, PID, hour, personal=initial)[1]

            base = replay(initial, prior, at, embed)
            during = replay(initial, through, at + timedelta(seconds=12), embed)
            after = replay(initial, through, at + timedelta(hours=1), embed)
            if base != during or base["maps"][other] != after["maps"][other]:
                raise ValueError("A confirmation affected an earlier time or another map")
            old, new = count(base, target, label), count(after, target, label)
            if new != old + 1:
                raise ValueError("Confirmed ID did not receive exactly one update")
            data.update(class_id=label, before=old, after=new, other_map_unchanged=True)
        else:
            earlier = replay_history(root, PID, prior, bank)
            updated = replay_history(root, PID, through, bank)
            codes = np.array([h, h + 1]) + PEOPLE.index(PID) * 100_000
            diff = updated.input(codes)["history"] - earlier.input(codes)["history"]
            j = int(axis == "daily")
            if diff[0].any() or diff[1, 1 - j].any() or not diff[1, j].any():
                raise ValueError("Expected a change only in the next history for this scope")
            if axis == "current" and diff[1, j].reshape(4, 10)[:, [2, 7]].any():
                raise ValueError("A skipped answer affected the history")
            prev = engine.predict(earlier, codes=codes)[0]
            new = engine.predict(updated, codes=codes)[0]
            for key in ("ema", "prob"):
                delta = np.abs(new[key] - prev[key]).reshape(2, -1).max(axis=1)
                if delta[0] != 0:
                    raise ValueError("Answers changed predictions from before their receipt")
                data[key + "_max_abs_change"] = delta.tolist()
            data.update(changed_history_features=int(np.count_nonzero(diff[1, j])))
        rows.append(data)
    return {"participant": PID, "model": engine.result["sha256"], "answers": rows}


def run(root):
    run_folder = root / "runs" / "r39" / "independent" / "s37"
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        for name in ("features", "rhythm", "corpus"):
            (work / name).symlink_to((root / name).resolve(strict=True), target_is_directory=True)
        folder = work / "model"
        folder.mkdir()
        for name in ("result.json", "settings.json", "best.pt"):
            shutil.copyfile(run_folder / name, folder / name)
        for axis, responses in SCRIPT:
            stream = io.StringIO()
            it = iter(responses)

            def read(_, stream=stream, it=it):
                if "回答を受け取る前の推定結果" in stream.getvalue():
                    raise ValueError("Model suggestion shown before question")
                return next(it)

            with redirect_stdout(stream):
                result = demonstration(work, folder, PID, axis, read=read)
            if list(it) or result["task"] != result["behavior"] or result["status"] != "ready":
                raise ValueError("Question or output contract changed")
        audit = check_feedback(work, folder)
        if audit["model"] != digest(run_folder / "best.pt"):
            raise ValueError("Unexpected change in registered checkpoint")
        return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("record", type=Path)
    args = p.parse_args()
    write_json(args.record, run(args.root), exclusive=True)
