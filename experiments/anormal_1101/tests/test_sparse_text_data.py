"""U1 data checks with artificial streams. No final trajectory is generated here."""

import calendar
import csv
import itertools
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.anormal_1101 import common, scenario
from experiments.anormal_1101.cohort import PLAN as PREVIOUS
from experiments.anormal_1101.quality import FORBIDDEN
from experiments.anormal_1101.sparse_text import PLAN, dialogues, intensity
from experiments.anormal_1101.sparse_text.__main__ import SOURCE, protocol, stage


def test_isolated_design(tmp_path):
    people = PLAN["participants"]
    cfg = protocol()
    assert cfg["dataset"] == "1301-u1"
    assert not set(people).intersection(
        [*common.PEOPLE, *PREVIOUS["participants"], "001", "1002"]
    )
    with (SOURCE / "people.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [row["pid"] for row in rows] == people
    assert Counter(row["pattern"] for row in rows) == {
        "regular": 3,
        "hybrid": 3,
        "study": 3,
        "shift": 3,
    }
    assert (
        len({row["role"] for row in rows}) == len({row["hobby"] for row in rows}) == 12
    )
    src = common.read_json(SOURCE / "parent.json")
    out = stage(tmp_path)
    assert common.source_digest(src) == src
    assert common.read_json(out / "protocol.json") == cfg
    assert (out / "assets/people.csv").read_bytes() == (
        SOURCE / "people.csv"
    ).read_bytes()
    for name in ("dialogues", "model", "intensity"):
        assert common.digest(out / f"cohort/{name}.py") == common.digest(
            SOURCE / f"{name}.py"
        )
    assert "cohort/intensity.py" in (out / "generate.py").read_text()
    assert (
        "modulate(interventions, episodes, split)" in (out / "scenario.py").read_text()
    )
    assert "1301-u1" in (out / "cohort/recheck.py").read_text()


def test_assignments_and_text_uniqueness():
    bank = dialogues.correspondence()
    assert len(bank) == 720
    lines = [line for story in bank.values() for line in story]
    assert len({dialogues.normalized(line) for line in lines}) == 2880
    assert not any(FORBIDDEN.search(line) for line in lines)
    for pid, period in itertools.product(PLAN["participants"], common.SPLITS):
        assert Counter(
            dialogues.topic(pid, period, m) for m in range(1, 13)
        ) == dict.fromkeys(dialogues.KINDS, 4)
        assert np.all(
            (0 <= dialogues.offsets(pid, period))
            & (dialogues.offsets(pid, period) < 36)
        )


def test_no_skipped_turn_after_empty_slot_and_reset_next_month(monkeypatch):
    monkeypatch.setattr(dialogues, "offsets", lambda *_: np.full((12, 4), 25))
    pid = "1301"
    conv = dialogues.Conversation(SimpleNamespace(pid=pid), "2031")
    messages = dialogues.correspondence()

    def try_send(day, hour, task=scenario.WORK):
        return conv(task, scenario.HOME, hour, np.int8(1 + (day >= 31)), day)

    assert try_send(1, 0) == ""  # too early
    assert try_send(1, 1, scenario.HOBBY) == ""  # wrong activity
    assert try_send(7, 23) == ""
    assert try_send(8, 1, scenario.MEET) == messages[pid, "2031", 1][0]
    assert try_send(8, 2) == ""
    assert try_send(30, 23) == messages[pid, "2031", 1][1]
    assert try_send(32, 1, scenario.HOBBY) == messages[pid, "2031", 2][0]
    with pytest.raises(ValueError, match="chronological"):
        try_send(32, 1)
    with pytest.raises(ValueError, match="chronological"):
        try_send(1, 0)


def test_audit_recovers_slots_and_detects_swaps():
    pid, period = "1303", "2032"
    n = 366 * 24
    month = np.repeat(
        np.arange(1, 13, dtype=np.int8),
        [calendar.monthrange(2032, m)[1] for m in range(1, 13)],
    )
    # Several launches can occur in the same hour. Use no launches in the
    # first interval of Feb and none in May, independent of month length.
    hours = np.repeat(np.arange(n), 2)
    hours = hours[~((hours >= 31 * 24) & (hours < 38 * 24)) & (month[hours // 24] != 5)]
    task = np.tile(
        [
            scenario.MEET,
            scenario.WORK,
            scenario.CHAT,
            scenario.HOBBY,
            scenario.REST,
            scenario.TRAVEL,
        ],
        n // 6,
    )
    row = task[hours]
    coins = np.random.default_rng([PLAN["simulation_seeds"][period], 2, 20]).random(
        12 * n + len(hours)
    )[12 * n :]
    offered = coins < 0.37 + 0.06 * (row == scenario.WORK) + 0.09 * (
        row == scenario.CHAT
    )
    conv = dialogues.Conversation(SimpleNamespace(pid=pid), period)
    words = []
    for i, h in enumerate(hours):
        if offered[i] and (not i or hours[i - 1] != h or not offered[i - 1]):
            words.append(
                conv(row[i], scenario.HOME, int(h % 24), month[h // 24], int(h // 24))
            )
        else:
            words.append("")
    stream = {
        "session_bin": hours * 12 + np.arange(len(hours)) % 2,
        "text": np.array(words),
    }
    truth = {"month": month, "task": task}
    rows, summary = dialogues.turn_audit(pid, period, stream, truth)
    assert summary["m02_turns"] == 3 and summary["m05_turns"] == 0
    assert len(rows) == 43
    assert [r["turn"] for r in rows if r["month"] == 2] == [1, 2, 3]
    a, b = rows[1]["session"], rows[2]["session"]
    stream["text"][[a, b]] = stream["text"][[b, a]]
    with pytest.raises(ValueError, match="order"):
        dialogues.turn_audit(pid, period, stream, truth)


def test_nonoverlapping_names_retain_prescribed_signs():
    old = scenario.FAMILIES
    groups = intensity.families(old)
    names = {row[0] for group in old.values() for scale in group for row in scale}
    assert groups["prefix"] == old["prefix"]
    for part in common.FINALS:
        for i, scale in enumerate(groups[part]):
            for j, row in enumerate(scale):
                assert row[0] not in names
                assert row[1:] == old[part][i][j][1:]
                names.add(row[0])


@pytest.mark.parametrize("n", [1, 3, 12, 360, 624])
def test_modulation_never_changes_duration_or_mean(n):
    raw = np.zeros((n + 2, 3, 3), np.float32)
    raw[1:-1, 1] = [0.64, -0.81, 0.11]
    event = SimpleNamespace(start=1, stop=n + 1, scale=1)
    for period, sign in zip(("2033", "test", "replication"), (0, 1, -1), strict=True):
        z = raw.copy()
        intensity.modulate(z, [event], period)
        w = 1 + sign * 0.25 * (2 * np.arange(n) + 1 - n) / n
        np.testing.assert_array_equal(np.sign(z), np.sign(raw))
        np.testing.assert_allclose(z[1:-1, 1], raw[1:-1, 1] * w[:, None], atol=1e-7)
        np.testing.assert_allclose(
            z.mean(0, dtype=float), raw.mean(0, dtype=float), rtol=1e-6
        )
        if period == "2033" or n == 1:
            np.testing.assert_array_equal(z, raw)


def test_nearest_ignores_self_and_keeps_short_and_duplicate_observations():
    from experiments.anormal_1101.sparse_text import language

    lines = ["本。", "木", "ＡＢＣ。", "abc", "abcd", "千代紙"]
    scores = language.nearest_other(lines)
    np.testing.assert_allclose(scores, [0, 0, 1, 1, 1 / np.sqrt(2), 0])
    stats = language.material(lines)
    assert stats["messages"] == 6 and stats["unique"] == 6
    assert stats["normalized_unique"] == 5 and stats["overlap_at_least_080"] == 2
    with pytest.raises(ValueError, match="At least"):
        language.material(["一つ"])


def test_no_diagnostics_of_an_unsealed_final_partition(tmp_path):
    from experiments.anormal_1101.sparse_text import language

    common.write_json(
        tmp_path / "registered.json", {"plan": PLAN, "version": PLAN["version"]}
    )
    with pytest.raises(FileNotFoundError):
        language.inventory(tmp_path, "final")
    common.write_json(
        tmp_path / "selection.json", {"version": PLAN["version"], "complete": False}
    )
    with pytest.raises(ValueError, match="Unsealed"):
        language.inventory(tmp_path, "final")
    with pytest.raises(ValueError):
        language.report(tmp_path, tmp_path / "checks", "prefix")
