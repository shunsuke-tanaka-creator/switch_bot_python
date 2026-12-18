"""A weekly check-in is a question about today's plan, never a missing-activity label."""
from collections import defaultdict
from datetime import timedelta
from statistics import median

from .context_data import annotations, catalog, _label_endpoints, resolve
from .data import ACTIVITY_LABELS, dt
from .task_categories import categories

KIND = "weeklyRoutineCheck"
OPTIONS = {
    "routine_done": "もうやった", "routine_later_today": "これからやる",
    "routine_not_today": "今日はしない", "routine_skip": "回答しない",
}


def candidate(rows, at, *, expected_id=None):
    """Return a scoped candidate and whether the daily context slot should be held.

    A conservative 3-of-last-4-calendar-weeks rule (not a population or LSTM
    prediction). A fresh, comparable window of typing AND a different identified
    task are needed to ask. A possible target match is enough to suppress.
    Rows are already participant-scoped by the queue. Refuse mixed previews.
    """
    at = dt(at)
    if not 8 <= at.hour < 22 or len({r["participant"] for r in rows}) != 1:
        return None, False
    today = at.date()
    annotation_rows = [r for r in rows if r["kind"] == "research_event"
                       and r["payload"].get("kind") in ("context_label", "context_name", "context_merge")]
    labels = annotations(annotation_rows, at)
    nodes, aliases = catalog(annotation_rows, at)
    times = defaultdict(dict)
    seen, identified = set(), []
    # Work from effective, corrected intervals rather than raw label clicks.
    for key, end in _label_endpoints(labels, "task"):
        if not key.startswith("task_") or end > at:
            continue
        day = end.date()
        if day == today:
            seen.add(key)
            identified.append((end, key))
        elif 0 < (today - day).days <= 28 and day.weekday() == today.weekday():
            minute = end.hour * 60 + end.minute
            times[key][day] = min(times[key].get(day, minute), minute)
    if not times:
        return None, False
    typed = set()
    for r in rows:
        when = dt(r["at"])
        if when.date() != today or when > at:
            continue
        p = r["payload"]
        if dt(p.get("received_at", r["at"])) > at:
            continue
        if r["kind"] == "context_inference":
            pred = p.get("task") or {}
            for key in (pred.get("id"), pred.get("candidate_id")):
                if key:
                    seen.add(resolve(aliases["task"], key))
            if str(pred.get("id") or "").startswith("task_"):
                identified.append((when, resolve(aliases["task"], pred["id"])))
        elif r["kind"] == "session":
            # An open keyboard, a heartbeat, and assessment-only typing are
            # not observation coverage. Use timestamped physical input.
            for e in p.get("events", []):
                data = e.get("data") or {}
                if e.get("type") not in ("kana", "text_insert", "delete", "key", "commit"):
                    continue
                if data.get("purpose") == "assessment" or data.get("synthetic"):
                    continue
                t = dt(e["time"])
                if t.date() == today and t <= at:
                    typed.add(t.hour * 60 + t.minute)
    now = at.hour * 60 + at.minute
    stable = []
    for key, days in times.items():
        if expected_id is not None and key != expected_id:
            continue
        if key in seen or len(days) < 3:
            continue
        mins = list(days.values())
        lo, hi = min(mins), max(mins)
        # Don't claim a usual time for all-day or highly variable work.
        if hi - lo > 90 or not 8 * 60 <= lo <= hi < 21 * 60:
            continue
        center = int(median(mins))
        due = hi + 30
        if now > due + 150:
            continue
        stable.append((key, days, center, due))
    stable.sort(key=lambda x: (-len(x[1]), abs(now-x[3]), x[0]))
    hold = False
    for key, days, center, due in stable:
        # Keep a single daytime slot for a likely routine; other scheduled
        # assessments can still run. Release it if today's evidence doesn't arrive.
        hold = True
        if now < due:
            continue
        before = any(center-60 <= t <= center for t in typed)
        after = any(center+10 <= t <= min(now, center+120) for t in typed)
        fresh = any(0 <= now-t <= 60 for t in typed)
        different = any(other != key and abs(t.hour*60+t.minute-center) <= 60
                        for t, other in identified)
        if not (before and after and fresh and different):
            continue
        last = max(days)
        last_time = days[last]
        name = nodes["task"].get(key, {}).get("name")
        weekday = "月火水木金土日"[today.weekday()]
        if name:
            prompt = f"{weekday}曜日によく記録している「{name}」は、今日はどうですか？"
        else:
            code = categories(rows, at, profiles={key: {"confirmed_count": len(days)}}).get(key)
            what = f"「{ACTIVITY_LABELS[code]}」の作業" if code else "作業"
            prompt = (f"{weekday}曜日によく記録している{what}について教えてください。"
                      f"前回は{last.month}月{last.day}日{last_time//60}:{last_time%60:02d}に確認しました。今日はどうですか？")
        return dict(task_id=key, weeks=len(days), usual_minute=center, prompt=prompt), True
    return None, hold
