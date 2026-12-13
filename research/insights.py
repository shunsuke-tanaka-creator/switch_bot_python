"""Personal change detectors and automatic topology alongside the three LSTMs."""

from datetime import timedelta
import math
import numpy as np
from .data import dt
from .baseline import conditional, weekday_trends
from .topology import VERSION as TOPOLOGY_VERSION
from .topology import available_rows, typing_windows, behavior_map
from .api_cache import content_fingerprint


# 追加: Compendium系の一般的なMETs参照値。医療的な処方値ではない。
EXERCISE_METS = (
    ("walking", "歩行", 3.0),
    ("brisk_walking", "速歩", 4.3),
    ("stair_climbing", "階段上り", 8.0),
    ("cycling", "自転車", 6.8),
    ("jogging", "ジョギング", 7.0),
    ("stretching", "ストレッチ", 2.3),
    ("radio_calisthenics", "ラジオ体操", 4.0),
)


# 追加: 不足歩数を100歩/分の歩行相当にし、活動別METs比で5分単位へ切り上げる。
def exercise_candidates(shortage_steps, limit=4):
    walking_minutes = shortage_steps / 100
    return [
        dict(
            action=action,
            label=label,
            mets=mets,
            minutes=max(5, math.ceil(walking_minutes * (3.0 / mets) / 5) * 5),
        )
        for action, label, mets in EXERCISE_METS[:max(0, min(limit, 4))]
    ]


# 日累積値は計測日の値のまま保存し、欠測区間の歩数へ変換しない。
def _step_context(payload):
    context = payload.get("context")
    context = context if isinstance(context, dict) else {}
    updated = context.get("measurement_updated_at")
    updated = updated if isinstance(updated, dict) else {}
    return context, updated.get("step_count")


def persist_step_snapshot(store, participant, session_id, payload, fresh_seconds=900):
    context, measured_at = _step_context(payload)
    steps = context.get("step_count")
    if measured_at is None or type(steps) not in (int, float) or not math.isfinite(steps):
        return False
    # 追加: 任意Contextの不正な時刻で、保存済みセッションのAPI応答を失敗させない。
    try:
        measured_at = dt(measured_at)
        ended_at = dt(payload["ended_at"])
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        return False
    if steps < 0 or measured_at.date() != ended_at.date() or not timedelta(0) <= ended_at - measured_at <= timedelta(
        seconds=fresh_seconds
    ):
        return False
    place = context.get("place")
    place_id = (
        context.get("place_id")
        or context.get("context_place_id")
        or (place.get("id") if isinstance(place, dict) else None)
    )
    return store.save(
        "step_snapshot",
        session_id,
        participant,
        measured_at,
        dict(
            step_count=float(steps),
            measurement_at=measured_at.isoformat(),
            session_at=ended_at.isoformat(),
            source_session_id=session_id,
            place_id=place_id,
            device_id=payload.get("device_id"),
            received_at=payload.get("received_at", ended_at.isoformat()),
        ),
    )


# 保存済みの同時期・同端末の状態観測にだけ結合する。遅延同期でも
# 計測とセッションの鮮度を検証し、サーバー受信からの経過時間では捨てない。
def persist_state_step_snapshots(store, participant, at, fresh_seconds=900, *, windows=None):
    at = dt(at)
    rows = available_rows(store.rows(participant), at)
    saved = {
        r["id"] for r in rows if r["kind"] == "state_step_snapshot"
    }
    valid_sources = {
        value["source_id"]
        for value in step_observations(
            (row for row in rows if row["kind"] == "step_snapshot"),
            at,
            fresh_seconds,
        )
    }
    snapshots = [r for r in rows if r["kind"] == "step_snapshot"
                 and r["id"] not in saved
                 and r["payload"].get("source_session_id") in valid_sources]
    if not snapshots:
        return 0
    windows = typing_windows(rows, at) if windows is None else windows
    patterns = behavior_map(windows, at, rows=rows)
    devices = {window["id"]: window["device"] for window in windows}
    nodes = {node["id"]: node for node in patterns["nodes"]}
    assignments = [
        assignment
        for assignment in patterns["assignments"]
        if (assignment.get("place") or {}).get("id")
        and (assignment.get("action") or {}).get("id")
    ]
    inserted = 0
    for row in snapshots:
        payload = row["payload"]
        session_at = dt(payload["session_at"])
        nearby = [
            assignment
            for assignment in assignments
            if devices.get(assignment["source_id"]) == (payload.get("device_id") or "legacy")
            and dt(assignment["end"]).date() == session_at.date()
            and abs((dt(assignment["end"]) - session_at).total_seconds())
            <= fresh_seconds
        ]
        if not nearby:
            continue
        assignment = min(
            nearby,
            key=lambda value: abs(
                (dt(value["end"]) - session_at).total_seconds()
            ),
        )
        node = nodes[assignment["state_id"]]
        inserted += store.save(
            "state_step_snapshot",
            row["id"],
            participant,
            dt(payload["measurement_at"]),
            dict(
                state_version=TOPOLOGY_VERSION,
                state_id=assignment["state_id"],
                state_observed_at=assignment["end"],
                place=assignment["place"],
                action=assignment["action"],
                state_features=node["center"],
                step_count=payload["step_count"],
                measurement_at=payload["measurement_at"],
                session_at=payload["session_at"],
                source_session_id=payload["source_session_id"],
                device_id=payload.get("device_id"),
                received_at=at.isoformat(),
            ),
        )
    return inserted


# 追加: 既存sessionと新しいstep_snapshotを同じ鮮度付き歩数観測にする。
def step_observations(rows, at, measurement_fresh_seconds=900):
    visible = available_rows(rows, at)
    observations = {}
    for r in visible:
        payload = r["payload"]
        if r["kind"] == "step_snapshot":
            steps = payload.get("step_count")
            if type(steps) not in (int, float) or not math.isfinite(steps) or steps < 0:
                continue
            # 追加: 旧・外部レコードの不正な任意時刻は観測だけ除外する。
            try:
                measured_at = dt(payload["measurement_at"])
                session_at = dt(payload["session_at"])
            except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
                continue
            source_id = payload.get("source_session_id", r["id"])
            device_id = payload.get("device_id")
            explicit = True
        elif r["kind"] == "session":
            context, measured = _step_context(payload)
            steps = context.get("step_count")
            if (
                measured is None
                or type(steps) not in (int, float)
                or not math.isfinite(steps)
                or steps < 0
            ):
                continue
            # 追加: 保存済みセッション内の不正な任意時刻でpreviewを失敗させない。
            try:
                measured_at = dt(measured)
                session_at = dt(payload["ended_at"])
            except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
                continue
            source_id = payload.get("session_id", r["id"])
            device_id = payload.get("device_id")
            explicit = False
        else:
            continue
        if measured_at > at or session_at > at or measured_at.date() != session_at.date():
            continue
        if not timedelta(0) <= session_at - measured_at <= timedelta(
            seconds=measurement_fresh_seconds
        ):
            continue
        observation = dict(
            at=measured_at,
            session_at=session_at,
            steps=float(steps),
            source_id=source_id,
            participant=r.get("participant"),
            device_id=device_id,
        )
        observation_id = (r.get("participant"), source_id)
        if explicit or observation_id not in observations:
            observations[observation_id] = observation
    return sorted(observations.values(), key=lambda x: (x["at"], x["source_id"]))


# 同じ状態で「観測した日累積値」を比較する。状態内で歩いた量ではない。
def step_shortage(
    rows,
    at,
    *,
    participant=None,
    state_aliases=None,
    condition_on_state=True,  # 追加: legacyは引き続き状態で条件付ける。
    provisional_days=3,
    formal_days=5,
    fresh_seconds=900,
    minimum_shortage_steps=500,
    minimum_shortage_fraction=0.25,
):
    at = dt(at)
    visible = available_rows(
        (row for row in rows if participant is None or row.get("participant") == participant),
        at,
    )
    observations = step_observations(
        visible, at, measurement_fresh_seconds=fresh_seconds
    )
    state_aliases = state_aliases or {}

    def canonical_state(identity):
        seen = set()
        while identity in state_aliases and identity not in seen:
            seen.add(identity)
            identity = state_aliases[identity]
        return identity

    today = at.date()
    current = next((value for value in reversed(observations)
                    if value["at"].date() == today), None)
    measurement_basis = "state_conditioned_daily_cumulative" if condition_on_state else "daily_cumulative"
    if current is None:
        return dict(
            status="insufficient_data",
            low=False,
            reason="today_step_measurement_missing",
            measurement_basis=measurement_basis,
            latest_measurement_at=observations[-1]["at"].isoformat() if observations else None,
        )

    age_seconds = (at - current["at"]).total_seconds()
    evidence = dict(
        measurement_basis=measurement_basis,
        measurement_at=current["at"].isoformat(),
        measurement_age_seconds=age_seconds,
        measurement_freshness="recent" if age_seconds <= fresh_seconds else "same_day",
        evidence_id=current["source_id"],
        today_steps=int(round(current["steps"])),
        device_id=current.get("device_id"),
        comparison_horizon=current["at"].time().isoformat(),
    )
    device_id = current.get("device_id")
    if not isinstance(device_id, str) or not device_id.strip():
        return dict(
            status="insufficient_data",
            low=False,
            reason="step_device_identity_missing",
            **evidence,
        )
    device_observations = [
        value for value in observations
        if value["participant"] == current["participant"]
        and value.get("device_id") == current.get("device_id")
    ]
    # 追加: discoveryは同端末の計測だけで比較でき、状態結合を必要としない。
    if condition_on_state:
        bindings = {}
        for row in visible:
            if row["kind"] != "state_step_snapshot":
                continue
            payload = row["payload"]
            if not isinstance(payload.get("place"), dict) or not isinstance(payload.get("action"), dict):
                continue
            if (
                payload.get("state_version") != TOPOLOGY_VERSION
                or not payload.get("state_id")
                or not (payload.get("place") or {}).get("id")
                or not (payload.get("action") or {}).get("id")
            ):
                continue
            bindings[(row.get("participant"), payload.get("source_session_id", row["id"]))] = dict(
                id=row["id"],
                participant=row.get("participant"),
                **payload,
            )

        def binding_for(value):
            binding = bindings.get((value["participant"], value["source_id"]))
            if binding is None or binding.get("device_id") != value.get("device_id"):
                return None
            # External/replicated bindings must still refer to the actual counter.
            try:
                if (dt(binding["measurement_at"]) != value["at"]
                        or binding["step_count"] != value["steps"]):
                    return None
            except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
                return None
            return binding

        anchor = next((value for value in reversed(device_observations)
                       if value["at"].date() == today and binding_for(value)), None)
        if anchor is None:
            return dict(
                status="insufficient_data",
                low=False,
                reason="today_state_assignment_missing",
                **evidence,
            )
        current_binding = binding_for(anchor)
        state_id = canonical_state(current_binding["state_id"])
        context = dict(
            basis="topological_state",
            state_id=state_id,
            state_version=current_binding["state_version"],
            place_id=current_binding["place"]["id"],
            place_name=current_binding["place"].get("name"),
            action_id=current_binding["action"]["id"],
            action_name=current_binding["action"].get("name"),
            observed_at=current_binding.get("state_observed_at", anchor["at"].isoformat()),
        )
        evidence.update(context=context, state_evidence_id=anchor["source_id"])
    # Counter resets invalidate that day's observations; a lower counter is not
    # an activity deficit. Unobserved days never enter this dictionary as zero.
    previous = {}
    invalid_days = set()
    for value in device_observations:
        date = value["at"].date()
        if date in previous and value["steps"] < previous[date]:
            invalid_days.add(date)
        previous[date] = value["steps"]
    if today in invalid_days:
        return dict(status="insufficient_data", low=False,
                    reason="daily_step_counter_decreased", **evidence)
    # A positive measured daily total proves steps were recorded by this device
    # today. It does not assert continuous carriage or present physical activity.
    if current["steps"] <= 0:
        return dict(status="insufficient_data", low=False,
                    reason="device_carry_not_observed", **evidence)
    evidence.update(carry_evidence_id=current["source_id"],
                    carry_evidence_kind="positive_daily_counter")

    daily = {}
    for value in device_observations:
        date = value["at"].date()
        if date >= today or date in invalid_days:
            continue
        # Match the observed progress horizon, without weekday/hour buckets or
        # treating a later historical reading as an earlier unobserved value.
        if value["at"].time() > current["at"].time():
            continue
        if condition_on_state:
            binding = binding_for(value)
            if binding is None or canonical_state(binding["state_id"]) != state_id:
                continue
        cell = daily.setdefault(date, dict(latest=value, occurrences=set()))
        cell["latest"] = value
        cell["occurrences"].add(value["at"])
    baseline = [value["latest"]["steps"] for _, value in sorted(daily.items())]
    baseline_days = len(baseline)
    baseline_occurrences = sum(len(value["occurrences"]) for value in daily.values())
    baseline_evidence = [
        dict(date=date.isoformat(), steps=value["latest"]["steps"],
             measurement_at=value["latest"]["at"].isoformat(),
             evidence_id=value["latest"]["source_id"])
        for date, value in sorted(daily.items())
    ]
    evidence.update(baseline_days=baseline_days,
                    baseline_occurrences=baseline_occurrences,
                    baseline_observations=baseline_evidence)
    if baseline_days < provisional_days:
        return dict(
            status="insufficient_data",
            low=False,
            reason="state_baseline_too_short" if condition_on_state else "baseline_too_short",
            required_days=provisional_days,
            **evidence,
        )
    usual = float(np.median(baseline))
    lower_quartile = float(np.quantile(baseline, 0.25))
    today_steps = current["steps"]
    shortage = max(0, int(round(usual - today_steps)))
    low = bool(
        today_steps < lower_quartile
        and shortage >= minimum_shortage_steps
        and shortage >= usual * minimum_shortage_fraction
    )
    result = dict(
        status="available",
        low=low,
        provisional=baseline_days < formal_days,
        baseline_stage="provisional" if baseline_days < formal_days else "formal",
        **evidence,
        usual_steps=int(round(usual)),
        lower_quartile_steps=int(round(lower_quartile)),
        shortage_steps=shortage,
        minimum_shortage_steps=minimum_shortage_steps,
        minimum_shortage_fraction=minimum_shortage_fraction,
        cadence_steps_per_minute=100,
        walking_equivalent_minutes=round(shortage / 100, 1),
        candidates=exercise_candidates(shortage) if low else [],
        note=("research threshold; observed daily cumulative steps conditioned on a persisted state; no interval attribution or extrapolation"
              if condition_on_state else "observed daily cumulative steps on the same device up to the measurement time"),
    )
    return result


# 追加: 両方式で日数・歩数・割合・計測鮮度の設定を共用する。
def configured_step_shortage(rows, at, config, **conditions):
    return step_shortage(
        rows, at, **conditions,
        provisional_days=config.get("exercise_baseline_provisional_days", 3),
        formal_days=config.get("exercise_baseline_days", 5),
        fresh_seconds=config.get("exercise_step_fresh_seconds", 900),
        minimum_shortage_steps=config.get(
            "exercise_minimum_shortage_steps", 500
        ),
        minimum_shortage_fraction=config.get(
            "exercise_minimum_shortage_fraction", 0.25
        ),
    )


def fatigue_change(rows, at, base, prediction, delta_min=1.0, z_min=2.0, *,
                   discovery_mode=None, allow_provisional=False):
    reference = base["fatigue"]

    def fatigue_item(payload):
        item = (payload.get("current") or {}).get("fatigue") or {}
        if discovery_mode is None:
            return item if item.get("source", "lstm") == "lstm" and not item.get("provisional") else {}
        # 追加: discoveryの実発行は本人のlive推定だけ。暫定値は明示設定に従う。
        if payload.get("architecture") != "discovery" or payload.get("data_mode") != discovery_mode:
            return {}
        if discovery_mode == "real" and (payload.get("mode") != "live" or payload.get("contains_sample", True)):
            return {}
        if item.get("source") == "discovery" or (allow_provisional and item.get("source") == "baseline"):
            return item
        return {}

    estimate = fatigue_item(prediction or {})
    value = estimate.get("value")
    if value is None:
        return dict(status="insufficient_data", acute=False, high=False)
    # 追加: 絶対高値は1件目から判定できる。個人基準のない差分・Zは欠測とする。
    provenance = (dict(source=estimate["source"], provisional=estimate.get("provisional", False))
                  if discovery_mode is not None else {})
    if reference["status"] != "available":
        if discovery_mode is None:
            return dict(status="insufficient_data", acute=False, high=False)
        return dict(status="available", value=value, high=value >= 4, acute=False,
                    expected=None, difference=None, z=None, evidence_windows=0, **provenance)
    delta = value - reference["mean"]
    z = delta / reference["sd"]
    buckets = {}
    for r in available_rows(rows, at):
        if r["kind"] != "inference" or dt(r["at"]) < at - timedelta(minutes=15):
            continue
        p = r["payload"]
        historical = fatigue_item(p)
        v = historical.get("value")
        if p.get("status") != "ready" or v is None:
            continue
        t = dt(r["at"])
        if discovery_mode is not None:
            # 追加: 遅延保存された過去の推定を新しい観測区間へ割り当てない。
            t = dt(p["at"])
            if not at - timedelta(minutes=15) <= t <= dt(r["at"]):
                continue
        bucket = t.replace(minute=(t.minute // 5) * 5, second=0, microsecond=0)
        if bucket + timedelta(minutes=5) > at:
            continue
        identity = p.get("model", {}).get("fingerprint", "legacy")
        if discovery_mode is not None:
            # 追加: 算出元・モデルを跨いだ持続上昇を数えない。
            identity = (historical["source"], p.get("model_id"))
            if identity != (estimate["source"], (prediction or {}).get("model_id")):
                continue
        buckets[bucket] = (float(v), identity)
    times = sorted(buckets)
    # Each bucket requires its own recent observed typing/sensor coverage, not repeated idle predictions.
    observed = [
        r
        for r in available_rows(rows, at)
        if r["kind"] in ("session", "switchbot_observation", "switchbot")
    ]
    valid = []
    for t in times:
        if not any(t <= dt(r["at"]) < t + timedelta(minutes=5) for r in observed):
            continue
        b = conditional(rows, t, min_days=5)["fatigue"]
        if (
            b["status"] == "available"
            and buckets[t][0] - b["mean"] >= delta_min
            and (buckets[t][0] - b["mean"]) / b["sd"] >= z_min
        ):
            valid.append(t)
    persistent = any(
        (b - a).total_seconds() == 300 and buckets[a][1] == buckets[b][1]
        for a, b in zip(valid, valid[1:])
    )
    return dict(
        status="available",
        value=value,
        expected=reference["mean"],
        difference=delta,
        z=z,
        acute=bool(delta >= delta_min and z >= z_min and persistent),
        high=bool(value >= 4),
        evidence_windows=len(valid),
        **provenance,
        note="research thresholds; not calibrated probabilities",
    )


def typing_change(
    windows,
    at,
    minimum=None,
    *,
    daily_min_inserts=50,
    formal_days=5,
    provisional_days=3,
    fresh_seconds=86400,
):
    if not windows:
        return dict(status="insufficient_data", unusual=False)
    if minimum is not None:
        daily_min_inserts = minimum
    current = windows[-1]
    if (at - current["end"]).total_seconds() > fresh_seconds:
        return dict(status="insufficient_data", unusual=False)

    current_date = current["at"].date()
    matching = [
        w
        for w in windows
        if w["device"] == current["device"] and w["mode"] == current["mode"]
    ]
    days = {}
    for window in matching:
        date = window["at"].date()
        pooled = days.setdefault(
            date, dict(inserts=0, bursts=0.0, windows=0, last=None)
        )
        pooled["inserts"] += window["inserts"]
        pooled["bursts"] += window["correction_rate"] * window["inserts"]
        pooled["windows"] += 1
        if pooled["last"] is None or window["end"] > pooled["last"]["end"]:
            pooled["last"] = window

    current_day = days[current_date]
    if current_day["inserts"] < daily_min_inserts:
        return dict(
            status="insufficient_data",
            unusual=False,
            inserts=current_day["inserts"],
        )

    valid_past = [
        (date, pooled)
        for date, pooled in days.items()
        if date < current_date and pooled["inserts"] >= daily_min_inserts
    ]
    valid_past.sort(key=lambda item: item[0])
    baseline_days = len(valid_past)
    baseline_windows = sum(pooled["windows"] for _, pooled in valid_past)
    if baseline_days < provisional_days:
        return dict(
            status="insufficient_data",
            unusual=False,
            baseline_windows=baseline_windows,
            baseline_days=baseline_days,
        )
    daily_rates = [
        pooled["bursts"] / pooled["inserts"] for _, pooled in valid_past
    ]
    threshold = max(
        float(np.quantile(daily_rates, 0.99)),
        0.02,
    )
    current_rate = current_day["bursts"] / current_day["inserts"]
    previous_rate = daily_rates[-1]
    result = dict(
        status="available",
        unusual=bool(current_rate > threshold and previous_rate > threshold),
        correction_rate=current_rate,
        threshold=threshold,
        inserts=current_day["inserts"],
        at=current_day["last"]["end"].isoformat(),
        evidence_id=current_day["last"]["id"],
        baseline_windows=baseline_windows,
        baseline_days=baseline_days,
        note="input corrections, not confirmed mistakes",
    )
    if baseline_days < formal_days:
        result["provisional"] = True
    return result


class InsightEngine:
    def __init__(self, store, config):
        self.store = store
        self.config = config
        self.cache = {}
        self.trend_cache = {}

    def snapshot(self, p, at, prediction=None, rows=None, data_mode="real", *, fingerprints=None):
        at = dt(at)
        supplied = self.store.rows(p) if rows is None else rows
        # Heartbeats choose combined source freshness, but no single-source
        # detector consumes them. Avoid sorting/parsing that large history.
        rows = available_rows(
            supplied if data_mode == "combined" else
            (r for r in supplied if r["kind"] != "heartbeat"), at,
        )
        if data_mode == "combined":
            from .data import inference_rows
            groups = {}
            for row in rows:
                groups.setdefault(row["participant"], []).append(row)
            if groups:
                _, selected = inference_rows(rows, at, p)
                by_source = {owner: self.snapshot(owner, at, prediction if owner == selected else None,
                              group, "sample" if owner.endswith("-sample") else "real",
                              fingerprints=fingerprints)
                             for owner, group in groups.items()}
                return dict(by_source[selected], by_source=by_source, sensor_source=selected, preview_support=True)
        rows = [r for r in rows if not (r["kind"] == "research_event" and r["payload"]["kind"] == "place_visit")]
        source = [
            r
            for r in rows
            if r["kind"]
            in (
                "session",
                "narrative",
                "correction",
                "research_event",
                "context_inference",
                "step_snapshot",
                "state_step_snapshot",
            )
        ]
        keys = (fingerprints or {}).get(p)
        label_source = [r for r in source if r["kind"] in ("narrative", "correction")]
        # Labels become baseline evidence strictly after reception. Equality and
        # one microsecond later must have different keys even within one bucket.
        label_key = keys[1] if keys else (
            content_fingerprint(label_source),
            sum(max(dt(r["at"]), dt(r["payload"].get("received_at", r["at"]))) < at
                for r in label_source),
        )
        signature = keys[0] if keys else (content_fingerprint(source), label_key)
        bucket = at.replace(minute=at.minute // 5 * 5, second=0, microsecond=0)
        cache_id = (p, data_mode)
        key = (cache_id, signature, bucket)
        cached = self.cache.get(cache_id)
        if cached is not None and cached["key"] == key:
            fixed = cached["data"]
        else:
            windows = typing_windows(rows, at)
            trend_key = (
                cache_id,
                label_key,
                at.date(),
            )
            trend = self.trend_cache.get(cache_id)
            if trend is None or trend["key"] != trend_key:
                trend = dict(
                    key=trend_key,
                    data=weekday_trends(
                        rows, at, min_weeks=self.config.get("trend_min_weeks", 6)
                    ),
                )
                self.trend_cache[cache_id] = trend
            fixed = dict(
                baseline=conditional(rows, at),
                trends=trend["data"],
                typing=typing_change(
                    windows,
                    at,
                    daily_min_inserts=self.config.get(
                        "typing_daily_min_inserts", 50
                    ),
                    formal_days=self.config.get("typing_baseline_days", 5),
                    provisional_days=self.config.get(
                        "typing_baseline_provisional_days", 3
                    ),
                    fresh_seconds=self.config.get("typing_fresh_seconds", 86400),
                ),
                patterns=behavior_map(
                    windows,
                    at,
                    radius=self.config.get("pattern_radius", 0.35),
                    rows=rows,
                ),
                places=dict(nodes=[],edges=[],current=None,latest=None,destination=dict(status='gps_disabled',places=[]),anomaly=None,time_anomaly=None),
                weather=[
                    dict(
                        at=r["at"],
                        weather=r["payload"]["payload"]["weather"],
                        source="self_report",
                    )
                    for r in source
                    if r["kind"] == "research_event"
                    and r["payload"]["kind"] == "weather_mood"
                ][-200:],
            )
            self.cache[cache_id] = dict(key=key, data=fixed)
        if prediction is None:
            latest = next(
                (
                    r
                    for r in reversed(rows)
                    if r["kind"] == "inference"
                    and (at - dt(r["at"])).total_seconds() <= 180
                ),
                None,
            )
            prediction = latest["payload"] if latest else None
        fatigue = fatigue_change(
            rows,
            at,
            fixed["baseline"],
            prediction,
            delta_min=self.config.get("fatigue_delta", 1.0),
            z_min=self.config.get("fatigue_z", 2.0),
        )
        # 追加: モデル入力とは独立した提案用の歩数検出器。
        exercise = configured_step_shortage(
            rows, at, self.config,
            participant=(next((r["participant"] for r in reversed(rows)
                               if r["kind"] in ("state_step_snapshot", "step_snapshot", "session")), p)
                         if data_mode == "sample" else p),
            state_aliases=fixed["patterns"].get("aliases"),
        )
        return dict(
            version="insights-v1",
            at=at.isoformat(),
            **fixed,
            fatigue=fatigue,
            exercise=exercise,
        )


ACTIONS = {
    "short_break": "短い休憩",
    "refresh": "軽い気分転換",
    "switch_task": "作業の切り替え",
}


def recommend(rows, at, fatigue, typing):
    """Singleton-consequent weighted rules, ranked by explicit self-reported usefulness."""
    f = max(0.0, min(1.0, ((fatigue.get("value") or 1) - 2) / 2))
    change = max(0.0, min(1.0, (fatigue.get("difference") or 0) / 2))
    correction = 1.0 if typing.get("unusual") else 0.0
    # Rule firing strengths and singleton consequents (short_break, refresh, switch_task).
    rules = [
        (f, (1.0, 0.6, 0.3)),
        (change, (0.8, 0.7, 0.5)),
        (correction, (0.9, 0.6, 0.8)),
    ]
    total = sum(w for w, _ in rules)
    scores = {
        a: sum(w * v[i] for w, v in rules) / total if total else 0.0
        for i, a in enumerate(ACTIONS)
    }
    evidence = {}
    outcomes = {a: [] for a in ACTIONS}
    for r in reversed(available_rows(rows, at)):
        if (
            r["kind"] != "research_event"
            or r["payload"]["kind"] != "intervention_outcome"
        ):
            continue
        p = r["payload"]["payload"]
        if p["executed"] and p.get("helpfulness") in ("helpful", "unchanged", "worse"):
            # Only use an actually offered intervention; never fabricate a successful memory.
            q = next(
                (
                    x["payload"]
                    for x in rows
                    if x["kind"] == "question_issued" and x["id"] == p["question_id"]
                ),
                None,
            )
            if q and q.get("kind") == "breakCheck":
                reason = "typing" if typing.get("unusual") else "fatigue"
                if q.get("eventType") == "support_" + reason:
                    quality = {"helpful": 1, "unchanged": 0, "worse": -1}[
                        p["helpfulness"]
                    ]
                    outcomes[p["action"]].append(quality)
                    if quality > 0:
                        evidence.setdefault(p["action"], r["id"])
    for a, values in outcomes.items():
        if values:
            quality = sum(values) / len(values)
            scores[a] += 0.15 * quality
            if quality <= 0:
                evidence.pop(a, None)
    ranked = sorted(scores, key=lambda a: (-scores[a], list(ACTIONS).index(a)))
    return [
        dict(
            action=a,
            label=ACTIONS[a],
            score=round(scores[a], 3),
            based_on_event_id=evidence.get(a),
        )
        for a in ranked
    ]
