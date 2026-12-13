"""Discoveryの観測区間と、尺度推定時に利用できる本人回答。"""
from .context_data import observations
from .data import Timeline, dt


# 追加: 活動回答・訂正は尺度の集計にだけ使い、観測の区間境界に入れない。
def answer_history(rows):
    return Timeline([r for r in rows if r["kind"] in ("narrative", "correction")])


class DiscoveryTimeline(Timeline):
    def __init__(self, rows, answers, text_model=None):
        super().__init__(observations(rows), text_model=text_model)
        self.answers = answers

    def sample(self, at, scope="current", max_units=48):
        at = dt(at)
        sample = super().sample(at, scope, max_units)
        activity = self.answers.activity_at(at)
        # 追加: 現在と日次を別々に集計し、学習・検証・推論に同じ40次元を渡す。
        sample["personal"] = self.answers.baseline(at, "current", activity)
        sample["personal_daily"] = self.answers.baseline(at, "daily", activity)
        return sample
