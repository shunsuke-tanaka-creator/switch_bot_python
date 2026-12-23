"""Discoveryの観測区間と、尺度推定時に利用できる本人回答。"""
from datetime import timedelta

import numpy as np

from .discovery_config import CALENDAR, ROLLING, check_window_mode
from .context_data import observations
from .data import Timeline, dt


# 追加: 活動回答・訂正は尺度の集計にだけ使い、観測の区間境界に入れない。
def answer_history(rows):
    return Timeline([r for r in rows if r["kind"] in ("narrative", "correction")])


class DiscoveryTimeline(Timeline):
    def __init__(self, rows, answers, text_model=None, *, window_mode=ROLLING):
        self.window_mode = check_window_mode(window_mode)
        super().__init__(observations(rows), text_model=text_model)
        self.answers = answers

    def sample(self, at, scope="current", max_units=48):
        at = dt(at)
        if self.window_mode == CALENDAR:
            sample = super().sample(at, scope, max_units)
        else:
            sample = self._rolling(at)
        activity = self.answers.activity_at(at)
        # 追加: 現在と日次を別々に集計し、学習・検証・推論に同じ40次元を渡す。
        sample["personal"] = self.answers.baseline(at, "current", activity)
        sample["personal_daily"] = self.answers.baseline(at, "daily", activity)
        return sample

    def _rolling(self, at):
        """One 24h Meso sequence and 27 preceding 24h summaries, anchored at `at`."""
        step = timedelta(minutes=5)
        day = timedelta(days=1)
        begin = at - day
        # features uses (start, end] and gates by reception time, not just event time.
        bins = [self.features(begin + i*step, begin + (i+1)*step, at) for i in range(24*12)]
        history = [self.features(at - (i+1)*day, at - i*day, at) for i in range(27, 0, -1)]
        return dict(x=np.stack(bins).reshape(1, 24, 12, -1),
                    lengths=np.full((1, 24), 12, dtype=np.int64),
                    units=np.array([24], dtype=np.int64), days=np.int64(1),
                    history=np.stack(history), activity=np.int64(-1))
