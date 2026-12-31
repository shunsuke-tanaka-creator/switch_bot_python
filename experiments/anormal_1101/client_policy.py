"""Recorded display settings, applied to synthetic opportunities only.

This analysis does not attempt to infer a phone's actual background use or
snoozes. It never reads answer contents, detection targets or probabilities.
"""

from __future__ import annotations

import numpy as np

LIMIT = 4
GAP_S = 60 * 60
CURRENT_GAP_S = 3 * 60 * 60


def visible_questions(questions):
    """Apply daily display cap, same-day gap and currentState cooldown in JST.

    Treat every eligible presentation as a new server question. Even ignored
    questions consume a display. Missed opportunities are never rescheduled.
    """
    times = (questions["hour"].astype(np.int64) + 1) * 3600 + questions["shift"]
    kinds = questions["kind"]
    if (
        times.ndim != 1
        or kinds.shape != times.shape
        or (times < 0).any()
        or (np.diff(times) < 0).any()
    ):
        raise ValueError("Expected ordered, local question slots")
    use = np.zeros(len(times), dtype=bool)
    previous, last_current = -86400, -86400
    count = 0
    for i, (at, kind) in enumerate(zip(times, kinds, strict=True)):
        if at // 86400 != previous // 86400:
            count = 0
        elif count == LIMIT or at - previous < GAP_S:
            continue
        if kind == 0:
            if at - last_current < CURRENT_GAP_S:
                continue
            last_current = at
        use[i] = True
        count += 1
        previous = at
    return use
