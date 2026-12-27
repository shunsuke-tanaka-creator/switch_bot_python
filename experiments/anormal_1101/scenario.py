"""Sample intentions and disruptions first, then realise a life. Never reads observations.

The counterfactual is the same person's plan with the same season, spontaneous
outings and normal drift, before the temporary interventions. Time is JST.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, replace
from datetime import date, timedelta

import numpy as np

from .common import BRANCH_YEAR, CLOCK, HOURS, Person, rng_for

PLACES = ("home", "base", "hub", "cafe", "shop", "outdoors", "moving")
BEHAVIORS = (
    "sleep",
    "prepare",
    "commute",
    "work",
    "discuss",
    "eat",
    "errand",
    "walk",
    "hobby",
    "chat",
    "relax",
    "chores",
)
HOME, BASE, HUB, CAFE, SHOP, OUTSIDE, MOVING = range(len(PLACES))
SLEEP, PREP, TRAVEL, WORK, MEET, MEAL, ERRAND, WALK, HOBBY, CHAT, REST, CHORE = range(len(BEHAVIORS))
ACTIVITY = (
    "sleep_prep",
    "dressing",
    "commute",
    "desk_work",
    "meeting",
    "meal",
    "shopping",
    "walk",
    "reading",
    "friends",
    "relax",
    "cleaning",
)


def identity(pid, axis, index):
    """Separate, opaque person-specific identifiers. Never feed these to the encoders."""
    table = {"place": PLACES, "task": BEHAVIORS}[axis]
    name = table[index]
    if name == "moving":
        return "moving"
    return axis + "_" + hashlib.sha256(f"{pid}/{axis}/{name}".encode()).hexdigest()[:16]


# Disjoint narratives. Values are causal interventions, not sensor thresholds.
# (scenario, effect on tempo, effect on engagement, effect on movement, phase in hours)
FAMILIES = {
    "prefix": (
        (
            ("書き直しに手間取る", -1.12, 0.13, 0, 0),
            ("考えがまとまり筆が進む", 1.15, 0.22, 0, 0),
            ("細かい中断が続く", -0.95, -0.15, 0.03, 0),
            ("短い作業が次々片付く", 1.02, 0.16, 0.04, 0),
        ),
        (
            ("外の用事が延びる", -0.22, -0.68, 0.55, 0),
            ("急に家での作業に切り替える", 0.20, 0.75, -0.65, 0),
            ("まとまった作業時間が生まれる", 0.30, 0.66, -0.39, 0),
            ("頼まれて外回りをする", -0.15, -0.47, 0.70, 0),
        ),
        (
            ("歩く用事がしばらく増える", 0.05, -0.14, 0.47, 0),
            ("移動の機会が減る", -0.07, 0.17, -0.55, 0),
            ("作業の山が続く", -0.24, 0.32, -0.17, 1),
            ("朝型の期間が続く", 0.23, -0.17, 0.19, -1),
        ),
    ),
    "test": (
        (
            ("片手で連絡を返す", -1.04, 0.03, 0.02, 0),
            ("説明のこつをつかむ", 1.03, 0.25, -0.02, 0),
            ("通知で何度も思考が途切れる", -0.91, 0.22, 0, 0),
            ("会話が弾み即答が続く", 1.19, 0.35, 0, 0),
        ),
        (
            ("代理で荷物の受け取りに出る", -0.08, -0.60, 0.46, 0),
            ("設備点検で外出を取りやめる", 0.06, 0.68, -0.52, 0),
            ("急な応援の連絡を自宅でさばく", -0.17, 0.91, -0.33, 0),
            ("交通の乱れで遠回りする", -0.26, -0.36, 0.73, 0),
        ),
        (
            ("仮事務所への迂回が続く", -0.09, -0.12, 0.43, -1),
            ("工事で近所の運動場所が使えない", 0.12, 0.15, -0.51, 0),
            ("夕方の問い合わせ対応が続く", -0.21, 0.38, -0.14, 1),
            ("臨時の朝当番を引き受ける", 0.16, -0.24, 0.28, -1),
        ),
    ),
    "replication": (
        (
            ("持ち慣れない端末を一時的に使う", -1.18, -0.10, 0.02, 0),
            ("思いつきを一気に書き留める", 1.09, 0.28, 0, 0),
            ("呼びかけに応じながら入力する", -0.97, 0.06, 0.01, 0),
            ("下書きが頭の中で決まっている", 0.96, 0.10, -0.01, 0),
        ),
        (
            ("なくし物を探して歩き回る", -0.24, -0.49, 0.63, 0),
            ("雨で外の用事を翌日に回す", 0.11, 0.60, -0.77, 0),
            ("待機しながら連絡を取りまとめる", -0.12, 0.79, -0.42, 0),
            ("乗り継ぎ先が変わり方角を確かめる", 0.19, -0.30, 0.52, 0),
        ),
        (
            ("親族の買い出しに通う", -0.06, -0.24, 0.52, 0),
            ("送迎を受ける期間が続く", -0.08, 0.11, -0.58, 1),
            ("資料の再整理で夜に作業する", -0.25, 0.26, -0.23, 1),
            ("共同作業の開始が早まる", 0.24, -0.12, 0.16, -1),
        ),
    ),
}


@dataclass(frozen=True)
class Episode:
    scale: int
    start: int
    stop: int
    kind: int
    name: str
    magnitude: float


def sample_events(person, split, days):
    rng = rng_for(person.pid, split, 1)
    families = FAMILIES.get(split, FAMILIES["prefix"])
    records = []
    reserved = np.zeros(days, bool)
    # Enforce spacing but do not align occurrences to calendar boundaries.
    for k in rng.permutation(4):
        span = int(rng.integers(15, 27))
        legal = np.flatnonzero(np.convolve(reserved, np.ones(span), mode="valid") == 0)
        legal = legal[(legal > 4) & (legal < days - span - 4)]
        start = int(rng.choice(legal))
        reserved[max(0, start - 12) : start + span + 12] = True
        records.append(
            Episode(
                2, start * 24, (start + span) * 24, int(k), families[2][k][0], float(rng.uniform(0.8, 1.2))
            )
        )
    for d in range(days):
        for scale, prob in enumerate((0.41, 0.135)):
            if rng.random() >= prob:
                continue
            k = int(rng.integers(4))
            span = int(rng.integers(1, 4) if scale == 0 else rng.integers(4, 13))
            early = max(7, person.wake + 1)
            start = d * 24 + int(rng.integers(early, max(early + 1, 23 - span)))
            records.append(
                Episode(
                    scale, start, start + span, k, families[scale][k][0], float(rng.uniform(0.78, 1.22))
                )
            )
    return sorted(records, key=lambda x: x.start)


def _plan(person: Person, split, dates, rng, settled):
    """The person's prior schedule. No sensor or alert determines this plan."""
    n = len(dates)
    hour = np.arange(24)[None, :]
    weekday = np.array([day.weekday() for day in dates])
    month = np.array([day.month for day in dates])
    idx = int(person.pid) - 1101
    season = np.cos((month - (4 + idx % 4)) * np.pi / 6)
    school_break = np.isin(month, [2, 3, 8, 9]) & (person.pattern == "study")
    holiday = np.array(
        [
            (dt.month, dt.day) in {(1, 1), (1, 2), (1, 3), (5, 3), (5, 4), (5, 5), (12, 30), (12, 31)}
            for dt in dates
        ]
    )
    usual = np.array([str(w) in person.days for w in weekday])
    if person.pattern == "shift":
        usual = np.array(
            [
                str((w + (dt.isocalendar().week // 3) % 3) % 7) in person.days
                for dt, w in zip(dates, weekday)
            ]
        )
    on = usual & ~holiday & (rng.random(n) > np.where(school_break, 0.36, 0.055))
    on |= ~usual & ~holiday & (rng.random(n) < 0.035)
    remote = on & (
        rng.random(n)
        < np.clip(
            person.remote + 0.18 * school_break + 0.10 * ((weekday == 2) & (person.pattern == "hybrid")),
            0,
            1,
        )
    )
    # Family events, a trip, or personal errands. The intent predates the resulting behaviour.
    planned = rng.random(n) < 0.108
    booked = planned & (rng.random(n) < 0.79)
    stay = planned & (rng.random(n) < 0.42)
    jitter = rng.choice([-1, 0, 1], n, p=[0.12, 0.73, 0.15])
    if person.pattern == "shift":
        jitter += rng.choice([-1, 0, 1], n, p=[0.17, 0.61, 0.22])
    offset = np.rint(settled).astype(int)
    wake = np.clip(person.wake + jitter + offset + (~on & (rng.random(n) < 0.68)), 4, 10)
    start = np.clip(np.maximum(wake + 1, person.start + jitter + offset), 6, 14)
    finish = np.clip(
        start + person.finish - person.start + rng.choice([-1, 0, 1], n, p=[0.14, 0.7, 0.16]), 13, 21
    )
    last = np.clip(wake + rng.choice([15, 16, 17], n, p=[0.20, 0.58, 0.22]), 20, 24)
    last = np.where(on, np.maximum(last, finish + 2), last)
    lunch = np.clip(start + 3, 11, 14)
    walks = rng.random(n) < np.clip(
        0.48 + 0.18 * season + 0.13 * settled + (0.1 if person.hobby == "run" else 0), 0.15, 0.9
    )
    talk_at = np.clip(start + rng.integers(0, 4, n), 8, 17)
    talk = on & (rng.random(n) < (0.30 + 0.09 * (weekday == 1)))
    cal = np.full((n, 4, 2), -1, np.int8)
    occasion = np.zeros(n, np.int8)
    actions = np.full((n, 24), REST, np.int8)
    places = np.full_like(actions, HOME)
    for i in range(n):
        a, p = actions[i], places[i]
        w, u, v = wake[i], start[i], finish[i]
        a[:w], a[last[i] :] = SLEEP, SLEEP
        a[w] = PREP
        a[w + 1 : last[i]] = rng.choice(
            [REST, HOBBY, CHORE, CHAT], last[i] - w - 1, p=[0.32, 0.31, 0.25, 0.12]
        )
        if on[i]:
            p[u:v] = HOME if remote[i] else BASE
            a[u:v] = WORK
            if not remote[i]:
                a[u - 1], p[u - 1] = TRAVEL, MOVING
                a[v], p[v] = TRAVEL, MOVING
            if talk[i]:
                a[talk_at[i]] = MEET
                cal[i, 0] = talk_at[i], talk_at[i] + 1
            if rng.random() < 0.36:
                cal[i, 1] = u, v
        elif rng.random() < 0.72:
            begin = min(w + 2, 11) + int(rng.integers(0, 3))
            end = begin + int(rng.integers(2, 6))
            a[begin:end] = rng.choice([ERRAND, CHAT, HOBBY])
            p[begin:end] = {ERRAND: SHOP, CHAT: CAFE, HOBBY: HUB}[a[begin]]
        dinner = min(22, max(18, v + 1 if on[i] else 19))
        if walks[i]:
            when = (
                u - 2
                if on[i] and u - w > 1 and rng.random() < 0.60
                else (min(21, v + 1) if on[i] else int(rng.integers(10, 18)))
            )
            if when == dinner or when == lunch[i]:
                when += 1
            if when < last[i] and a[when] != TRAVEL:
                a[when], p[when] = WALK, OUTSIDE
        if planned[i]:
            begin, end = int(rng.integers(8, 13)), int(rng.integers(16, 20))
            a[begin:end] = HOBBY if stay[i] else CHAT
            p[begin:end] = HOME if stay[i] else CAFE
            if booked[i]:
                cal[i, 2] = begin, end
        # Different benign commitments in the two locked calendars. They are
        # independent of the three intervention schedules and may overlap them.
        if split == "test" and not on[i] and not usual[i] and dates[i].day <= 10:
            # A recurring neighbourhood workshop at a shared venue.
            a[10:14], p[10:14] = [TRAVEL, HOBBY, CHAT, HOBBY], [MOVING, HUB, HUB, HUB]
            cal[i, 3] = 11, 14
            planned[i], occasion[i] = True, 1
        elif split == "replication" and (i + 3 * idx) % 17 in (0, 1):
            # Two days of shared errands every few weeks, sometimes not on the calendar.
            k = min(19, max(15, v if on[i] else 15))
            a[k : k + 3], p[k : k + 3] = [ERRAND, CHAT, CHORE], [SHOP, CAFE, HOME]
            if i % 2 == 0:
                cal[i, 3] = k, k + 2
            planned[i], occasion[i] = True, 2
        for when in (lunch[i], dinner):
            if a[when] not in (TRAVEL, SLEEP):
                a[when] = MEAL
                if p[when] in (OUTSIDE, SHOP):
                    p[when] = CAFE
    return dict(
        behavior=actions,
        place=places,
        on=on,
        planned=planned,
        occasion=occasion,
        cal=cal,
        month=month,
        weekday=weekday,
        season=season,
        remote=remote,
        wake=wake,
        hour=np.broadcast_to(hour, (n, 24)),
    )


def simulate(person: Person, split, *, days=None):
    """Return simulator-private hourly truth and causal drives for the sensor simulator."""
    n = days or HOURS[split] // 24
    if not 300 <= n <= HOURS[split] // 24:
        raise ValueError("A complete seasonal run is required")
    first = date(BRANCH_YEAR[split], 1, 1)
    dates = [first + timedelta(days=d) for d in range(n)]
    episodes = sample_events(person, split, n)
    rng = rng_for(person.pid, split, 2)
    # The hour drift and mobility preference become part of normal life over three weeks.
    change = int(rng.integers(78, n - 64))
    adaptation = np.clip((np.arange(n) - change + 21) / 21, 0, 1)
    sign = 1 if int(person.pid) % 2 else -1
    if first.year % 2 == 0:
        adaptation = 1 - adaptation
    settled = sign * adaptation
    plan = _plan(person, split, dates, rng, settled)
    task = plan["behavior"].copy()
    place = plan["place"].copy()
    target = np.zeros((n * 24, 3), bool)
    family = np.full((n * 24, 3), -1, dtype=np.int8)
    interventions = np.zeros((n * 24, 3, 3), np.float32)
    for e in episodes:
        target[e.start : e.stop, e.scale] = True
        family[e.start : e.stop, e.scale] = e.kind
        _, tempo, use, motion, phase = FAMILIES.get(split, FAMILIES["prefix"])[e.scale][e.kind]
        interventions[e.start : e.stop, e.scale] = e.magnitude * np.array([tempo, use, motion])
        if e.scale == 2 and phase:
            idx = slice(e.start // 24, e.stop // 24)
            # Shift an ordinary daytime schedule without wrapping future hours into the morning.
            source = np.clip(np.arange(24) - phase, 0, 23)
            for arr in (task, place):
                arr[idx] = arr[idx][:, source]

    # Execute an unscheduled detour or a change in the use of an afternoon.
    for e in episodes:
        if e.scale != 1:
            continue
        hrs = slice(e.start, e.stop)
        if e.kind in (0, 3):
            routes = {
                "test": [HUB, SHOP, HUB, OUTSIDE, SHOP, CAFE],
                "replication": [SHOP, OUTSIDE, HUB, OUTSIDE, CAFE],
            }
            if split in routes:
                route = routes[split]
                path = np.roll(route, rng.integers(len(route)))
                visits = np.tile(path, (e.stop - e.start + len(path) - 1) // len(path))
                dwell = rng.integers(1, 4, len(visits))
                place.ravel()[hrs] = np.repeat(visits, dwell)[: e.stop - e.start]
            else:
                place.ravel()[hrs] = rng.choice(
                    [SHOP, OUTSIDE, HUB], e.stop - e.start, p=[0.35, 0.35, 0.30]
                )
            task.ravel()[hrs] = np.select(
                [place.ravel()[hrs] == SHOP, place.ravel()[hrs] == OUTSIDE], [ERRAND, WALK], default=CHAT
            )
        else:
            place.ravel()[hrs] = HOME
            options = (
                [WORK, CHORE, CHAT, HOBBY] if person.pattern != "shift" else [CHAT, CHORE, REST, HOBBY]
            )
            task.ravel()[hrs] = rng.choice(options, e.stop - e.start, p=[0.48, 0.16, 0.20, 0.16])
    # Typing/attention shocks require an awake person, including on late shifts.
    # Keep the sampled duration and day. No observations or labels from a model are involved.
    for j, e in enumerate(episodes):
        if e.scale != 0 or SLEEP not in task.ravel()[e.start : e.stop]:
            continue
        day, hour = divmod(e.start, 24)
        length = e.stop - e.start
        choices = np.flatnonzero(np.convolve(task[day] == SLEEP, np.ones(length), mode="valid") == 0)
        start = day * 24 + int(choices[np.argmin(abs(choices - hour))])
        span = slice(start, start + length)
        impact = interventions[e.start, 0].copy()
        target[e.start : e.stop, 0] = False
        family[e.start : e.stop, 0] = -1
        interventions[e.start : e.stop, 0] = 0
        target[span, 0], family[span, 0], interventions[span, 0] = True, e.kind, impact
        episodes[j] = replace(e, start=start, stop=start + length)
    episodes.sort(key=lambda e: e.start)
    # Ordinary day-to-day variation, with both scattered events and correlated periods.
    clock = np.arange(n * 24)
    hour = clock % 24
    weekly = np.sin(2 * np.pi * (clock // 24 + int(person.pid)) / 7)
    day_noise = rng.normal(size=(n, 3))
    for i in range(1, n):
        day_noise[i] = 0.55 * day_noise[i - 1] + 0.835 * day_noise[i]
    drives = day_noise[clock // 24] * [0.11, 0.19, 0.18] + rng.normal(size=(n * 24, 3)) * [
        0.11,
        0.18,
        0.16,
    ]
    drives[:, 0] += 0.06 * weekly + 0.09 * settled[clock // 24] - 0.12 * (hour >= 21)
    drives[:, 1] += 0.11 * weekly + 0.06 * plan["season"][clock // 24]
    drives[:, 2] += 0.14 * plan["season"][clock // 24] + 0.19 * settled[clock // 24]
    # Benign changes in similar directions make single absolute cut-offs unreliable.
    drives[plan["planned"][clock // 24]] += [0.05, -0.14, 0.08]
    actual = drives + interventions.sum(axis=1)
    truth = dict(
        y=target,
        family=family,
        place=place.ravel(),
        task=task.ravel(),
        plan_place=plan["place"].ravel(),
        plan_task=plan["behavior"].ravel(),
        planned=plan["planned"],
        occasion=plan["occasion"],
        workday=plan["on"],
        remote=plan["remote"],
        month=plan["month"].astype(np.int8),
        weekday=plan["weekday"].astype(np.int8),
        change=np.array(change),
        settled=settled.astype(np.float32),
        usual=drives.astype(np.float32),
        factors=actual.astype(np.float32),
    )
    return truth, plan["cal"], [dict(**asdict(e), horizon=CLOCK[e.scale]) for e in episodes]
