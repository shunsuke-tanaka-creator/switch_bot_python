"""Do not allow communication-keyboard assumptions to modify primary labels or training."""

import numpy as np
import pytest

from experiments.anormal_1101 import client_inputs as ci
from experiments.anormal_1101 import client_sensitivity as cs
from experiments.anormal_1101.answers import causal_histories
from experiments.anormal_1101.common import PROTOCOL


def test_pulse_mask_does_not_use_lag_and_preserves_prior_sensors():
    s = {
        "heartbeat": np.array([1, -1, 0, 0, -1, 1, 1], np.int8),
        "session_bin": np.array([0, 3, 4, 6]),
        "end_offset": np.array([35, 40, 37, 42]),
        "receipt_lag": np.array([2500, 0, 9000, 40000]),
        "door": np.arange(7),
    }
    result = ci.restrict_pulses(s, 2)
    np.testing.assert_array_equal(result["heartbeat"], [1, -1, -1, 0, -1, -1, 1])
    assert result["door"] is s["door"] and result["receipt_lag"] is s["receipt_lag"]
    np.testing.assert_array_equal(s["heartbeat"], [1, -1, 0, 0, -1, 1, 1])
    s["receipt_lag"][:] = 0
    np.testing.assert_array_equal(
        ci.restrict_pulses(s, 2)["heartbeat"], result["heartbeat"]
    )
    s["end_offset"][0] = 2
    with pytest.raises(ValueError):
        ci.restrict_pulses(s, 2)


def test_display_rules_leave_prior_history_intact_and_respect_late_answers():
    # Three earlier replies. Four new opportunities, of which 26 is too close to 25.
    # The first accepted reply arrives exactly at the end of hour 27.
    hour = np.array([3, 4, 5, 25, 26, 28, 31])
    values = np.array([2, 2, 2, 4, 5, 1, 5])
    q = {
        "hour": hour,
        "shift": np.zeros(len(hour), int),
        "kind": np.zeros(len(hour), int),
        "response_s": np.ones(len(hour), int),
        "received_s": np.array([1, 1, 1, 7200, 1, 1, 1]),
        "scores": np.repeat(values[:, None], 5, 1),
        "choice": np.full(len(hour), ""),
    }
    original = causal_histories(q, 36)
    history, counts = ci.restrict_history(q, 24, 36)
    assert counts["displayed"] == 3 and counts["opportunities"] == 4
    assert counts["retained_currentState"] == 3
    assert history[3, 0, 0] == 2
    assert history[4, 0, 0] == 2.5
    assert history[-1, 0, 0] == pytest.approx(16 / 6)
    assert history[-1, 0, 0] != original[-1, 0, 0]
    np.testing.assert_array_equal(original, causal_histories(q, 36))
    q["scores"][4] = 1
    np.testing.assert_array_equal(history, ci.restrict_history(q, 24, 36)[0])
    q["scores"][-1] = 1
    np.testing.assert_array_equal(history[:8], ci.restrict_history(q, 24, 36)[0][:8])


def test_paired_change_sign_and_controls_are_reselected():
    cells = {}
    seeds = PROTOCOL["development_seeds"]
    for c in ci.FACTORS:
        for method in cs.MODES:
            for s in [0] if method == "weekday" else seeds:
                tp = 3 if method == "independent" else 2
                if c == "pulse" and method == "independent":
                    tp = 1
                constant = np.array([tp, 4 - tp, 4 - tp, 16 + tp])
                cells[c, method, s] = np.broadcast_to(constant, (4, 3, 3, 4))
    estimates, effects = cs.intervals(cells, seeds)
    pair = next(
        r for r in effects if r["condition"] == "pulse" and r["method"] == "independent"
    )
    assert pair["difference"] == pair["lo"] == pair["hi"] == -0.5
    assert pair["observed"] == 0.75 and pair["changed"] == 0.25
    gap = {
        r["condition"]: r["estimate"]
        for r in estimates
        if r["contrast"] == "independent-best" and r["scope"] == "macro"
    }
    assert gap["pulse"] == -0.25 and gap["prompts"] == 0.25


def test_only_registered_cells_and_no_early_access_to_test(tmp_path):
    work = cs.jobs(tmp_path, "dev")
    assert len(work) == 10 and len({cs.name(j) for j in work}) == len(work)
    assert {j["variant"] for j in work} == {"r39"}
    assert all(cs.baseline(tmp_path, j, "dev").name == "dev.npz" for j in work)
    with pytest.raises(ValueError, match="primary"):
        cs.jobs(tmp_path, "test")
    with pytest.raises(ValueError):
        cs.jobs(tmp_path, "replication")
