from __future__ import annotations

import csv
import itertools
from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from experiments.anormal_1101.cohort import PLAN, data
from experiments.anormal_1101.cohort.__main__ import protocol, stage
from experiments.anormal_1101.cohort.dialogues import (
    Conversation,
    Sequence,
    correspondence,
    first_month,
)
from experiments.anormal_1101.common import (
    HERE,
    PEOPLE,
    PROTOCOL,
    SPLITS,
    Person,
    digest,
    read_json,
)
from experiments.anormal_1101.messages import compatible
from experiments.anormal_1101.quality import FORBIDDEN
from experiments.anormal_1101.scenario import HOBBY, HOME, MEAL, WORK


def profiles():
    with (HERE / "cohort/people.csv").open() as f:
        return {row["pid"]: row for row in csv.DictReader(f)}


def test_isolation(tmp_path):
    config = protocol()
    assert set(config["participants"]).isdisjoint({"001", "1002", *PEOPLE})
    assert config["dataset"] == "1201-n1"
    for key in [
        "years",
        "horizons",
        "controls",
        "primary",
        "target_absolute",
        "locked_seeds",
        "threshold_grid",
    ]:
        assert config[key] == PROTOCOL[key]
    current = {
        k: digest(HERE / k)
        for k in ("assets/people.csv", "protocol.json", "sensors.py", "generate.py")
    }
    target = stage(tmp_path)
    assert read_json(target / "protocol.json") == config
    assert digest(target / "assets/people.csv") == digest(HERE / "cohort/people.csv")
    assert digest(target / "scenario.py") == digest(HERE / "scenario.py")
    assert "Conversation as Messages" in (target / "sensors.py").read_text()
    assert all(digest(HERE / k) == v for k, v in current.items())
    with pytest.raises(ValueError, match="N1 launcher"):
        data.register(tmp_path)


def test_balanced_people_and_random_streams():
    p = profiles()
    assert tuple(p) == tuple(PLAN["participants"])
    assert Counter(r["pattern"] for r in p.values()) == {
        "regular": 3,
        "hybrid": 3,
        "study": 3,
        "shift": 3,
    }
    assert sorted(Counter(r["voice"] for r in p.values()).values()) == [4] * 3
    assert sorted(Counter(r["hobby"] for r in p.values()).values()) == [2] * 6
    with (HERE / "assets/people.csv").open() as f:
        prior = {(r["work"], r["hobby"]) for r in csv.DictReader(f)}
    assert not prior.intersection((r["work"], r["hobby"]) for r in p.values())
    assert not set(PLAN["simulation_seeds"].values()).intersection(
        read_json(HERE / "cadence/plan.json")["simulation_seeds"].values()
    )


def test_series_are_new_and_compatible():
    p = profiles()
    all_text = []
    months = Counter()
    for (pid, period, kind), messages in correspondence().items():
        context = kind + "." + p[pid][kind]
        m = first_month(pid, period, kind)
        months[period, kind, m] += 1
        assert len(messages) == 4
        for line in messages:
            all_text.append(line)
            assert FORBIDDEN.search(line) is None
            for h, b, home in itertools.product((3, 9, 21), (m, m + 1), (True, False)):
                assert compatible(line, context, h, b, home)
    assert len(all_text) == len(set(all_text)) == 480
    assert len(months) == len(SPLITS) * 2 * 6
    assert set(months.values()) == {2}


def test_nonmatching_or_unobserved_days_do_not_create_turns():
    pid = "1201"
    seq = Sequence(pid, "2031")
    a, b, c, d = correspondence()[pid, "2031", "work"]
    assert seq.next_turn(MEAL, 0, 1) is None
    assert seq.next_turn(HOBBY, 1, 1) is None
    assert seq.next_turn(WORK, 1, 1) == a
    assert seq.next_turn(WORK, 1, 1) is None
    assert seq.next_turn(WORK, 19, 1) == b
    assert seq.next_turn(WORK, 31, 2) == c
    assert seq.next_turn(WORK, 56, 2) == d
    assert seq.next_turn(WORK, 57, 2) is None
    assert seq.next_turn(WORK, 200, 7) is None
    assert seq.next_turn(HOBBY, 200, 7) == correspondence()[pid, "2031", "hobby"][0]


def test_turn_check_detects_swapped_messages():
    pid = "1201"
    generator = Conversation(Person(**profiles()[pid]), "2031")
    texts = [generator(WORK, HOME, 9, 1, j) for j in range(4)]
    truth = {"month": np.ones(4, int), "task": np.full(96, WORK)}
    records = {"text": np.array(texts), "session_bin": 12 * (9 + np.arange(4) * 24)}
    entries, counts = data.turn_audit(pid, "2031", records, truth)
    assert counts == {"work_turns": 4, "hobby_turns": 0}
    assert [e["turn"] for e in entries] == [1, 2, 3, 4]
    assert generator.message_number == 4
    damaged = deepcopy(records)
    damaged["text"][:2] = [texts[1], texts[0]]
    with pytest.raises(ValueError, match="reordered"):
        data.turn_audit(pid, "2031", damaged, truth)


def test_display_uses_only_the_hour_and_kind(monkeypatch):
    rows = [
        (8, 2, 0),
        (9, 0, 0),
        (10, 0, 0),
        (13, 0, 0),
        (15, 5, 0),
        (18, 0, 0),
        (21, 1, 0),
    ]
    monkeypatch.setattr(data, "pending", lambda *args: rows)
    s = {"session_bin": None, "end_offset": None, "receipt_lag": None}
    shown = {
        "hour": np.array([8, 9, 13, 15]),
        "kind": np.array([2, 0, 0, 5]),
        "shift": np.zeros(4, int),
        "response_s": np.array([-1, 1, 5, 4]),
    }
    out = data.display_audit("1201", "2031", s, shown)
    assert out == {
        "candidates": 7,
        "displayed": 4,
        "hidden": 3,
        "answered": 3,
        "daily_max": 4,
    }
    shown["response_s"][:] = -1
    assert data.display_audit("1201", "2031", s, shown)["displayed"] == 4
    shown["hour"][2] = 10
    with pytest.raises(AssertionError):
        data.display_audit("1201", "2031", s, shown)
