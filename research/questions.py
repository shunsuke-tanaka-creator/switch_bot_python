"""One durable shared queue/budget for keyboard, parent app and local notifications."""

from datetime import timedelta
from uuid import uuid4
from .data import dt
from .insights import recommend
from . import weekly_routine


def render_context_check(rows, at, axis):
    """Render neutral context choices and separate server-side presentation metadata."""
    from .context_data import (
        catalog,
        ident,
        node_descriptions,
        node_occurrences,
        node_profiles,
        resolve,
        summary,
    )

    at = dt(at)
    nodes, aliases = catalog(rows, at)
    current = summary(rows, at)["current"].get(axis) or {}
    candidate = current.get("candidate_id") or current.get("id")
    candidate = resolve(aliases[axis], candidate)
    occurrences = node_occurrences(rows, at)[axis]
    ordered = sorted(
        (key for key in nodes[axis] if occurrences[key]["occurrence_days"] >= 2),
        key=lambda key: (
            -occurrences[key]["occurrence_days"],
            -occurrences[key]["record_count"],
            key,
        ),
    )[:5]
    from .task_categories import categories
    profiles = node_profiles(rows, at)[axis]
    codes = categories(rows, at, profiles=profiles) if axis == "task" else {}
    descriptions = node_descriptions(axis, nodes[axis], profiles, codes)
    options = [
        dict(label=descriptions[key]["label"], value=key) for key in ordered
    ]
    label_sources = {key: descriptions[key]["source"] for key in ordered}
    noun = "拠点" if axis == "place" else "タスク"
    special = [
        dict(label="新しい" + noun, value=ident(axis, at.isoformat())),
        dict(label="わからない", value="unknown"),
    ]
    if axis == "place":
        special.append(dict(label="移動中", value="moving"))
    options.extend(special)
    # Special options have fixed literal names, independent of node evidence.
    for option in special:
        label_sources.setdefault(option["value"], "name")
    prompt = (
        "今いる拠点はどれですか？ 作業が変わっただけなら同じ拠点です。"
        if axis == "place"
        else "今のタスクはどれですか？ 拠点が変わっても同じ作業なら同じタスクです。"
    )
    prompt += " 説明から判断できなければ『わからない』を選んでください。"
    result = dict(
        kind="placeCheck" if axis == "place" else "taskCheck",
        prompt=prompt,
        options=options,
        presentation=dict(
            format="descriptive-v1",
            axis=axis,
            candidate_id=candidate,
            ordered_option_values=[option["value"] for option in options],
            label_sources=label_sources,
        ),
    )
    if axis == "task":
        result["unclassifiedTaskIDs"] = [
            o["value"] for o in options
            if o["value"].startswith("task_") and o["value"] not in codes
        ]
        visible_codes = {k: codes[k] for k in ordered if k in codes}
        if visible_codes:
            result["presentation"]["task_categories"] = visible_codes
    return result


def context_session_fresh(rows, at):
    """Presence window for context-question *selection* only.

    The shared context_data.fresh (1h from session end) still governs model
    inference and training. For selection it misaligns with this queue: while
    a routine question is unexpired, already_pending returns it instead, and
    by the time it expires the last session is usually more than 1h old, so
    the context check was effectively never selectable in real mode. A
    same-day session that ended within 3h is enough evidence that asking now
    is worthwhile; the answer still labels the 5 minutes before detectedAt,
    the question still expires in 30 minutes, and rows are pre-filtered to
    received_at <= at by the caller.
    """
    at = dt(at)
    return any(
        r["kind"] == "session"
        and dt(r["at"]).date() == at.date()
        and timedelta(0) <= at - dt(r["at"]) <= timedelta(hours=3)
        for r in rows
    )


def settings(rows, *, discovery=False):
    value = dict(
        questions_enabled=True,
        interventions_enabled=True,
        # 追加: discoveryの既定値。保存済みの個別設定はこの後に優先する。
        exercise_proposals_enabled=discovery,
        baseline_estimates_enabled=discovery,
        daily_limit=4,
        intervention_limit=2,
        gap_minutes=60,
    )
    explicit = set()
    for r in sorted(rows, key=lambda r: (dt(r["at"]), r.get("seq", 0))):
        if r["kind"] == "heartbeat":
            for k in ("questions_enabled", "interventions_enabled"):
                if k in r["payload"] and k not in explicit:
                    value[k] = r["payload"][k]
        if r["kind"] == "intervention_feedback" and r["payload"].get("outcome") in (
            "stop",
            "resume",
        ):
            value["interventions_enabled"] = r["payload"]["outcome"] == "resume"
        if r["kind"] == "research_event":
            p = r["payload"]
            if p["kind"] == "preferences":
                value.update(p["payload"])
                explicit.update(p["payload"])
            if p["kind"] == "question_state" and p["payload"]["state"] in (
                "stop",
                "resume",
            ):
                value["interventions_enabled"] = p["payload"]["state"] == "resume"
    return value


class QuestionQueue:
    def __init__(self, store, insights, *, discovery=False):
        self.store = store
        self.insights = insights
        self.discovery = discovery  # 追加: 発行・プレビューで同じ既定値を使う。

    def _candidate(self, p, rows, insight, pref, at, issued_history_rows, persist, weekly_capable=False, weekly_question_id=None):
        """Shared selector for issuing and read-only previews.

        Trigger and answer evidence comes from ``rows`` (the requested mode).
        Pending state, budgets, gaps, intervention counts, and duplicate suppression
        come from ``issued_history_rows`` (always the real participant history).
        """
        at = dt(at)
        from .discovery_support import PRE, BREAK, POST, followup, linked_question
        support_mode = getattr(self.insights, "support_mode", None)
        support_enabled = support_mode == "live" or (not persist and support_mode == "shadow")
        gates = {
            name: dict(passed=False, detail="not evaluated")
            for name in (
                "questions_enabled",
                "active_hours",
                "calendar_suppressed",
                "already_pending",
                "daily_budget",
                "gap",
                "interventions_enabled",
                "intervention_limit",
                "exercise_proposals_enabled",
                "exercise_data",
                "exercise_cooldown",
                "exercise_pending_evidence",
                "exercise_hours",
                "fatigue_high",
                "fatigue_acute",
                "typing_reason_chain",
                "place_anomaly",
                "followup_outcome",
                "discovery_support",
                "discovery_support_budget",
                "scheduled_kinds",
                "scheduled_weather_mood",
                "scheduled_current_state",
                "scheduled_night_reflection",
            )
        }

        def gate(name, passed, detail):
            gates[name] = dict(passed=bool(passed), detail=detail)
            return passed

        def result(question):
            return dict(question=question, gates=gates)

        def canonical_state(identity, snapshot):
            aliases = (snapshot.get("patterns") or {}).get("aliases") or {}
            seen = set()
            while identity in aliases and identity not in seen:
                seen.add(identity)
                identity = aliases[identity]
            return identity

        # GET is an atomic reservation. Different surfaces reuse the same pending ID.
        with self.store.lock:
            rows = [
                r
                for r in rows
                if dt(r["at"]) <= at
                and dt(r["payload"].get("received_at", r["at"])) <= at
            ]
            history_rows = [
                r
                for r in issued_history_rows
                if dt(r["at"]) <= at
                and dt(r["payload"].get("received_at", r["at"])) <= at
            ]
            if not gate(
                "questions_enabled",
                pref["questions_enabled"],
                "enabled" if pref["questions_enabled"] else "disabled by preferences",
            ):
                return result(None)
            if not gate(
                "active_hours",
                8 <= at.hour < 24,
                f"hour={at.hour}; active range is 08:00-24:00",
            ):
                return result(None)
            def session_end(row):
                try:
                    return dt(row["payload"].get("ended_at") or row["at"])
                except (TypeError, ValueError, AttributeError, OverflowError):
                    return dt(row["at"])

            session = max(
                (r for r in rows if r["kind"] == "session"),
                key=lambda r: (session_end(r), dt(r["at"]), r.get("seq", 0)),
                default=None,
            )
            context = session["payload"].get("context") if session else None
            context = context if isinstance(context, dict) else {}
            updated = context.get("measurement_updated_at")
            updated = updated if isinstance(updated, dict) else {}
            try:
                calendar_at = dt(updated.get("calendar_events"))
            except (TypeError, ValueError, AttributeError, OverflowError):
                calendar_at = None
            calendar_busy = False
            if calendar_at and timedelta(0) <= at - calendar_at <= timedelta(
                hours=2
            ):
                events = context.get("calendar_events")
                for event in events if isinstance(events, (list, tuple)) else []:
                    if not isinstance(event, dict):
                        continue
                    try:
                        if dt(event.get("start")) <= at < dt(event.get("end")):
                            calendar_busy = True
                            break
                    except (TypeError, ValueError, AttributeError, OverflowError):
                        continue
            if not gate(
                "calendar_suppressed",
                not calendar_busy,
                "active recent calendar event" if calendar_busy else "not suppressed",
            ):
                return result(None)
            issued = [r for r in history_rows if r["kind"] == "question_issued"]
            answered = {r["id"] for r in history_rows if r["kind"] == "narrative"}
            states = {}
            weather_q = set()
            reason_q = set()
            for r in reversed(history_rows):
                if r["kind"] != "research_event":
                    continue
                ev = r["payload"]
                body = ev["payload"]
                qid = body.get("question_id")
                if ev["kind"] == "question_state":
                    states[qid] = (body["state"], dt(r["at"]))
                if ev["kind"] == "weather_mood":
                    weather_q.add(qid)
                if ev["kind"] == "typing_reason":
                    reason_q.add(qid)
            context_q={r["payload"]["payload"].get("question_id") for r in history_rows
                       if r["kind"]=="research_event" and r["payload"]["kind"]=="context_label"}
            done = answered | weather_q | reason_q | context_q

            def expiry(r):
                return dt(
                    r["payload"].get("expiresAt") or (dt(r["at"]) + timedelta(hours=1))
                )

            def completed(r):
                return r["id"] in done or states.get(r["id"], ("",))[0] in (
                    "declined",
                    "stop",
                )

            for r in issued:
                if weekly_question_id is not None and (r["id"] != weekly_question_id
                        or r["payload"]["kind"] != weekly_routine.KIND):
                    continue
                if completed(r) or expiry(r) <= at:
                    continue
                # 追加: モード切替前の単発休憩をliveで再提示しない。暫定値の停止も即反映する。
                if self.discovery and r["payload"]["kind"] == "breakCheck":
                    if support_mode == "live" and not r["payload"].get("eventType", "").startswith(BREAK):
                        continue
                    if (r["payload"].get("fatigue") or {}).get("provisional") and not pref["baseline_estimates_enabled"]:
                        continue
                if linked_question(r["payload"], issued) and (
                    not support_enabled or not pref["interventions_enabled"]
                ):
                    continue
                if (
                    r["payload"]["kind"] in ("breakCheck", "exerciseProposal")
                    and not pref["interventions_enabled"]
                ):
                    continue
                if (
                    r["payload"]["kind"] == "exerciseProposal"
                    and not pref["exercise_proposals_enabled"]
                ):
                    continue
                if r["payload"]["kind"] == "exerciseProposal":
                    # A reservation is an immutable evidence snapshot. Recheck
                    # before any surface shows it: later steps can remove the
                    # shortage, and a new state must not inherit an old prompt.
                    if insight is None:
                        insight = self.insights.snapshot(p, at)
                    # Preview triggers may come from a sample mode; an existing
                    # real reservation must still be checked against real data.
                    pending_insight = (
                        insight if persist else self.insights.snapshot(p, at)
                    )
                    current_exercise = pending_insight.get("exercise") or {}
                    previous_exercise = r["payload"].get("pmtt") or {}
                    same_evidence = (
                        current_exercise.get("status") == "available"
                        and current_exercise.get("low")
                        and canonical_state(
                            (current_exercise.get("context") or {}).get("state_id"),
                            pending_insight,
                        ) == canonical_state(
                            (previous_exercise.get("state") or {}).get("state_id"),
                            pending_insight,
                        )
                        and current_exercise.get("evidence_id")
                        == previous_exercise.get("evidence_id")
                        and current_exercise.get("state_evidence_id")
                        == previous_exercise.get("state_evidence_id")
                        and current_exercise.get("measurement_basis")
                        == previous_exercise.get("measurement_basis")
                    )
                    if not gate(
                        "exercise_pending_evidence",
                        same_evidence,
                        "same shortage evidence"
                        if same_evidence
                        else "reserved exercise evidence changed or shortage no longer available",
                    ):
                        continue
                if r["payload"]["kind"] == weekly_routine.KIND:
                    if not pref["interventions_enabled"] or pref["intervention_limit"] < 1:
                        continue
                    if not weekly_capable:
                        # Older clients cannot decode the new kind or reserve a second slot.
                        return result(None)
                    # Data may arrive late between the parent notification and the keyboard.
                    previous = (r["payload"].get("weeklyRoutine") or {}).get("task_id")
                    valid, _ = weekly_routine.candidate(history_rows, at, expected_id=previous)
                    if not previous or valid is None or valid["prompt"] != r["payload"]["prompt"]:
                        continue
                if states.get(r["id"], ("",))[0] == "deferred":
                    if at - states[r["id"]][1] < timedelta(minutes=30):
                        gate("already_pending", False, "pending question is deferred")
                        return result(None)
                gate("already_pending", False, f"reusing pending {r['payload']['kind']}")
                pending = r["payload"]
                if pending["kind"] == "taskCheck" and "unclassifiedTaskIDs" in pending:
                    # Do not rewrite issued options or re-open a prompt if a
                    # different device already classified this task.
                    pending = dict(pending)
                    if persist:
                        from .task_categories import categories
                        assigned = categories(history_rows, at)
                        pending["unclassifiedTaskIDs"] = [
                            k for k in pending["unclassifiedTaskIDs"] if k not in assigned
                        ]
                    else:
                        pending.pop("unclassifiedTaskIDs")
                return result(pending)
            if weekly_question_id is not None:
                return result(None)  # Revalidation is read-only: never reserve a replacement.
            gate("already_pending", True, "none")
            # Actual display counts plus live reservations bound cross-surface races.
            shown = {
                r["payload"]["payload"]["question_id"]: dt(r["at"])
                for r in history_rows
                if r["kind"] == "research_event"
                and r["payload"]["kind"] == "question_state"
                and r["payload"]["payload"]["state"] in ("shown", "scheduled")
                and dt(r["at"]).date() == at.date()
            }
            budget = {
                r["id"]
                for r in issued
                if dt(r["at"]).date() == at.date()
                and (expiry(r) > at or r["id"] in done)
            } | shown.keys()
            if not gate(
                "daily_budget",
                len(budget) < pref["daily_limit"],
                f"{len(budget)}/{pref['daily_limit']} used",
            ):
                return result(None)
            # Keep one assessment opportunity for the daily head at night.
            if (
                at.hour < 22
                and pref["daily_limit"] > 1
                and len(budget) >= pref["daily_limit"] - 1
            ):
                gates["daily_budget"]["passed"] = False
                gates["daily_budget"]["detail"] += "; reserved night slot"
                return result(None)
            def issue_support(spec):
                question = dict(
                    id=str(uuid4()), participantID=p, kind=spec["kind"],
                    prompt=spec["prompt"],
                    options=[dict(label=a, value=b) for a,b in spec["options"]],
                    allowFreeText=False, eventType=spec["event"],
                    detectedAt=at.isoformat(timespec="milliseconds"),
                    questionShownAt=None, snoozeCount=0,
                    expiresAt=(at+timedelta(minutes=spec["ttl"])).isoformat(timespec="milliseconds"),
                    context=dict(time_of_day="night" if at.hour>=22 else "afternoon",
                                 typing_active=False, calendar_busy=False,
                                 external_trigger="server-v2"),
                )
                if spec.get("related"):
                    question["relatedID"] = spec["related"]
                if spec.get("support"):
                    question["support"] = spec["support"]
                if persist:
                    self.store.save("question_issued",question["id"],p,at,question)
                gate("discovery_support",True,spec["event"])
                return result(question)

            # Only linked follow-ups bypass the ordinary inter-question gap. All
            # questions still consume the same daily budget and respect opt-out.
            if support_enabled and pref["interventions_enabled"]:
                active, spec = followup(history_rows, at)
                if active:
                    if spec is not None:
                        return issue_support(spec)
                    gate("discovery_support",False,"waiting for accepted action")
                    return result(None)

            recent = [dt(r["at"]) for r in issued if dt(r["at"]).date() == at.date()]
            gap_ok = not recent or at - max(recent) >= timedelta(
                minutes=pref["gap_minutes"]
            )
            if not gate(
                "gap",
                gap_ok,
                "no issue today"
                if not recent
                else f"{int((at-max(recent)).total_seconds()//60)}m since last; requires {pref['gap_minutes']}m",
            ):
                return result(None)
            if insight is None:
                insight = self.insights.snapshot(p, at)
            fatigue, typing = insight["fatigue"], insight["typing"]
            decision = insight.get("support") or {}
            # Count episode starts rather than only accepted actions so repeated
            # declined or skipped pre-assessments cannot exceed the daily cap.
            today = [r for r in issued if dt(r["at"]).date()==at.date()]
            starts = sum(r["payload"].get("eventType","").startswith(PRE) for r in today)
            other_offers = sum(r["payload"]["kind"] in ("breakCheck","exerciseProposal")
                               and not r["payload"].get("eventType","").startswith(BREAK) for r in today)
            night_needed = not any(r["payload"]["kind"]=="nightReflection" for r in today)
            room = (pref["daily_limit"]>4 and len(budget)+4+int(night_needed)<=pref["daily_limit"]
                    and starts+other_offers<min(2,pref["intervention_limit"]))
            if support_mode is not None:
                gate("discovery_support_budget",room,
                     f"{starts+other_offers}/{min(2,pref['intervention_limit'])} episodes; four question slots required")
                gate("discovery_support",support_enabled and bool(decision.get("eligible")),
                     decision.get("reason","no decision") if support_enabled else "not live")
            if (support_enabled and pref["interventions_enabled"] and at.hour<22 and room
                    and decision.get("eligible") and decision.get("actions")
                    and (not persist or decision.get("data_mode")=="real")):
                event = PRE+decision["bucket"]
                if not any(r["payload"].get("eventType")==event for r in today):
                    return issue_support(dict(kind="currentState",event=event,ttl=15,
                        prompt="休憩の提案前に、現在の5つの状態を教えてください。全5項目の回答後に提案します。",
                        options=[("回答を始める","start_current_state")],support=decision))
            recent_reason = next(
                (
                    r["payload"]["payload"]["reason"]
                    for r in rows
                    if r["kind"] == "research_event"
                    and r["payload"]["kind"] == "typing_reason"
                    and at - dt(r["at"]) <= timedelta(hours=2)
                ),
                None,
            )
            offered = [
                r
                for r in issued
                if r["payload"]["kind"] in ("breakCheck", "exerciseProposal")
                and dt(r["at"]).date() == at.date()
            ]
            # 追加: 開始済みの適応的支援は受諾前・辞退後も介入1回。後続のbreakCheckと二重計上しない。
            offer_count = starts + other_offers if self.discovery else len(offered)
            gate(
                "interventions_enabled",
                pref["interventions_enabled"],
                "enabled" if pref["interventions_enabled"] else "disabled by preferences",
            )
            gate(
                "intervention_limit",
                offer_count < pref["intervention_limit"],
                f"{offer_count}/{pref['intervention_limit']} offered today",
            )
            gate(
                "fatigue_high",
                bool(fatigue.get("high")),
                "high fatigue detected" if fatigue.get("high") else "not detected",
            )
            gate(
                "fatigue_acute",
                bool(fatigue.get("acute")),
                "acute fatigue detected" if fatigue.get("acute") else "not detected",
            )
            gate(
                "typing_reason_chain",
                bool(typing.get("unusual") and recent_reason == "mistype"),
                f"typing unusual={bool(typing.get('unusual'))}; recent reason={recent_reason or 'none'}",
            )
            kind = prompt = event = None
            pmtt = None
            presentation = None
            options = []
            ttl = 60

            def opts(pairs):
                return [dict(label=a, value=b) for a, b in pairs]

            # Outcome is asked only after explicit acceptance, and never inferred from clicking alone.
            for r in issued:
                if (pref["daily_limit"] <= 4
                    or r["payload"]["kind"] != "breakCheck"
                    or r["payload"].get("eventType","").startswith(BREAK)) or not timedelta(
                    minutes=15
                ) <= at - dt(r["at"]) <= timedelta(hours=3):
                    continue
                answer = next(
                    (
                        x["payload"].get("answer", {}).get("label", "")
                        for x in rows
                        if x["kind"] == "narrative" and x["id"] == r["id"]
                    ),
                    "",
                )
                if not answer.startswith("accept:"):
                    continue
                if any(x["payload"].get("relatedID") == r["id"] for x in issued):
                    continue
                action = answer.split(":", 1)[1]
                kind = "supportOutcome"
                prompt = "先ほどの提案を実行しましたか？ 実行した場合、どうでしたか？"
                event = "outcome:" + r["id"]
                options = opts(
                    [
                        ("実行して役立った", f"outcome:{action}:helpful"),
                        ("実行して変わらない", f"outcome:{action}:unchanged"),
                        ("実行して悪化した", f"outcome:{action}:worse"),
                        ("実行していない", f"outcome:{action}:not_executed"),
                    ]
                )
                break
            gate(
                "followup_outcome",
                kind == "supportOutcome",
                "eligible accepted breakCheck found"
                if kind == "supportOutcome"
                else "no eligible accepted breakCheck",
            )
            if (
                kind is None
                and pref["daily_limit"] > 4
                and pref["interventions_enabled"]
                and offer_count < pref["intervention_limit"]
                and support_mode != "live"
                and (
                    fatigue.get("acute")
                    or fatigue.get("high")
                    or (typing.get("unusual") and recent_reason == "mistype")
                )
            ):
                reason = (
                    "typing"
                    if typing.get("unusual") and recent_reason == "mistype"
                    else "fatigue"
                )
                event = "support_" + reason
                kind = "breakCheck"
                ranked = recommend(rows, at, fatigue, typing)
                prompt = (
                    "入力の修正が普段より多めです。少し気分を変えますか？"
                    if reason == "typing"
                    else "疲労が高めと推定されています。少し休憩しませんか？"
                )
                if reason == "fatigue" and fatigue.get("provisional"):
                    prompt = "直前の本人回答による暫定値では疲労が高めです。少し休憩しませんか？"
                if ranked[0]["based_on_event_id"]:
                    prompt += (
                        " 以前、似た状況で役立ったと回答した行動を先頭にしています。"
                    )
                options = opts(
                    [(a["label"], "accept:" + a["action"]) for a in ranked]
                    + [("今はしない", "declined"), ("提案を停止", "stop")]
                )
            # 追加: 状態条件付き歩数不足を同じ提案上限・停止・延期基盤へ統合する。
            exercise = insight.get("exercise") or {}
            exercise_ready = exercise.get("status") == "available" and exercise.get(
                "low"
            )
            exercise_context = exercise.get("context") or {}
            exercise_state = canonical_state(exercise_context.get("state_id"), insight)
            cooldown_group = ("daily_cumulative" if exercise.get("measurement_basis") == "daily_cumulative"
                              else exercise_state or "unknown")  # 追加: 状態なしの提案は本人1日1回。
            exercise_token = (
                "exercise:"
                + at.date().isoformat()
                + ":"
                + cooldown_group
            )
            exercise_duplicate = any(
                r["payload"]["kind"] == "exerciseProposal"
                and dt(r["at"]).date() == at.date()
                and (
                    (
                        bool(exercise_state)
                        and canonical_state(
                            ((r["payload"].get("pmtt") or {}).get("state") or {}).get("state_id"),
                            insight,
                        ) == exercise_state
                    )
                    or r["payload"].get("eventType") == exercise_token
                )
                for r in issued
            )
            gate(
                "exercise_proposals_enabled",
                pref["exercise_proposals_enabled"],
                "enabled"
                if pref["exercise_proposals_enabled"]
                else "disabled by preferences",
            )
            gate(
                "exercise_data",
                exercise_ready,
                (
                    f"status={exercise.get('status')}; low={bool(exercise.get('low'))}; "
                    f"reason={exercise.get('reason', 'none')}"
                ),
            )
            gate(
                "exercise_cooldown",
                not exercise_duplicate,
                "same-day state already offered" if exercise_duplicate else "clear",
            )
            gate(
                "exercise_hours",
                at.hour < 22,
                "08:00-22:00; night assessment has priority after 22:00"
                if at.hour < 22
                else "night assessment has priority after 22:00",
            )
            if (
                kind is None
                and pref["interventions_enabled"]
                and pref["exercise_proposals_enabled"]
                and offer_count < pref["intervention_limit"]
                and exercise_ready
                and not exercise_duplicate
                and at.hour < 22
            ):
                event = exercise_token
                kind = "exerciseProposal"
                place = exercise_context.get("place_name") or exercise_context.get(
                    "place_id"
                )
                action = exercise_context.get("action_name") or exercise_context.get(
                    "action_id"
                )
                condition = f"「{place or 'この場所'}・{action or 'この行動'}」"
                if exercise.get("measurement_basis") in ("state_conditioned_daily_cumulative", "daily_cumulative"):
                    measured_at = dt(exercise["measurement_at"])
                    state_at = exercise_context.get("observed_at")
                    state_reference = (
                        f"{dt(state_at).strftime('%H:%M')}に観測された{condition}"
                        if state_at else f"観測された{condition}"
                    )
                    # 追加: 状態なしの比較では場所・行動を推測して表示しない。
                    reference = (f"{state_reference}を基準にした" if exercise["measurement_basis"]
                                 == "state_conditioned_daily_cumulative" else "同じ端末で計測した")
                    prompt = (
                        f"{measured_at.strftime('%H:%M')}計測の日累積歩数は"
                        f"{exercise['today_steps']}歩です。{reference}"
                        f"過去の同時刻以前の日累積歩数より"
                        f"{exercise['shortage_steps']}歩少なめです。"
                    )
                    if exercise.get("provisional"):
                        prompt += f"基準は{exercise['baseline_days']}日分の暫定値です。"
                else:
                    prompt = (
                        f"{condition}では普段より歩数が"
                        f"{exercise['shortage_steps']}歩少なめです。"
                    )
                prompt += (
                    f"100歩/分の歩行相当で約{exercise['walking_equivalent_minutes']:g}分です。"
                    "運動候補を選びますか？"
                )
                options = opts(
                    [
                        (
                            f"{candidate['label']} {candidate['minutes']}分"
                            f"（{candidate['mets']:.1f} METs）",
                            "accept:exercise:" + candidate["action"],
                        )
                        for candidate in exercise["candidates"]
                    ]
                    + [("今はしない", "declined"), ("提案を停止", "stop")]
                )
                pmtt = dict(
                    state=exercise_context,
                    usual_steps=exercise["usual_steps"],
                    lower_quartile_steps=exercise["lower_quartile_steps"],
                    today_steps=exercise["today_steps"],
                    shortage_steps=exercise["shortage_steps"],
                    minimum_shortage_steps=exercise["minimum_shortage_steps"],
                    minimum_shortage_fraction=exercise[
                        "minimum_shortage_fraction"
                    ],
                    cadence_steps_per_minute=exercise["cadence_steps_per_minute"],
                    walking_equivalent_minutes=exercise[
                        "walking_equivalent_minutes"
                    ],
                    baseline_days=exercise["baseline_days"],
                    baseline_occurrences=exercise["baseline_occurrences"],
                    baseline_stage=exercise["baseline_stage"],
                    provisional=exercise["provisional"],
                    candidates=exercise["candidates"],
                    evidence_id=exercise["evidence_id"],
                    carry_evidence_id=exercise["carry_evidence_id"],
                )
                for field in (
                    "measurement_basis",
                    "measurement_at",
                    "measurement_age_seconds",
                    "measurement_freshness",
                    "state_evidence_id",
                    "baseline_observations",
                    "carry_evidence_kind",
                    "comparison_horizon",
                    "device_id",
                ):
                    if field in exercise:
                        pmtt[field] = exercise[field]
            if kind is None and typing.get("unusual") and recent_reason is None:
                token = "typing:" + typing["evidence_id"]
                if not any(r["payload"].get("eventType") == token for r in issued):
                    kind = "typingReason"
                    event = token
                    prompt = "入力の修正が増えています。主な理由はどれですか？"
                    options = opts(
                        [
                            ("誤入力", "mistype"),
                            ("文章を考え直した", "rewrite"),
                            ("変換が合わない", "conversion"),
                            ("わからない", "unknown"),
                        ]
                    )
            # An explicit exercise opt-in can use the ordinary shared budget.
            # Other event proposals retain their larger-budget requirement.
            # The night assessment retains priority from 22:00 onward.
            if (pref['daily_limit'] <= 4 and kind != "exerciseProposal") or at.hour >= 22:
                kind = None
            # Share the existing daytime context slot, never add a fifth question.
            # While waiting for the usual time, leave weather/current/night slots alone.
            weekly_spec = None
            hold_context = False
            context_kinds = ("placeCheck", "taskCheck", weekly_routine.KIND)
            used_context = any(r["payload"]["kind"] in context_kinds for r in today)
            recent_weekly = sum(r["payload"]["kind"] == weekly_routine.KIND and
                                (at.date()-dt(r["at"]).date()).days < 7 for r in issued)
            can_reserve_weekly_slot = weekly_capable or (persist and any(
                r["kind"] == "weekly_keyboard_seen" and at-dt(r["at"]) < timedelta(days=7)
                for r in history_rows))
            if (kind is None and can_reserve_weekly_slot and self.discovery and at.hour < 22 and
                    pref["interventions_enabled"] and pref["intervention_limit"] > 0 and not used_context and recent_weekly < 2):
                weekly_spec, hold_context = weekly_routine.candidate(rows, at)
                if not weekly_capable:
                    # A parent poll can use weather/state slots but must not
                    # preempt the upgraded keyboard's context slot.
                    weekly_spec = None
                if weekly_spec:
                    kind, prompt = weekly_routine.KIND, weekly_spec["prompt"]
                    event = "weekly_routine:" + at.date().isoformat()
                    options = opts((label, key) for key, label in weekly_routine.OPTIONS.items())
                    ttl = min(30, 22 * 60 - (at.hour * 60 + at.minute))
            # One shared budget/gap for all surfaces. Alternate axes across days.
            if kind is None and at.hour < 22 and not hold_context and not used_context:
                if context_session_fresh(rows, at):
                    context_history=[r for r in issued if r["payload"]["kind"] in ("placeCheck","taskCheck")]
                    axis="task" if context_history and context_history[0]["payload"]["kind"]=="placeCheck" else "place"
                    previous=[r for r in context_history if dt(r["at"]).date()==at.date()]
                    if len(previous)<1:
                        rendered = render_context_check(rows, at, axis)
                        kind = rendered["kind"]
                        prompt = rendered["prompt"]
                        options = rendered["options"]
                        presentation = rendered["presentation"]
                        event="context:"+axis
                        ttl=30
            if kind is None:
                # Routine reports are kept alongside event-triggered reports to reduce selection bias.
                today = [r for r in issued if dt(r["at"]).date() == at.date()]
                if at.hour >= 22:
                    kind = "nightReflection"
                    prompt = "今日全体の状態を振り返りますか？"
                    options = opts([("回答を始める", "start_daily_reflection")])
                elif not any(r["payload"]["kind"] == "weatherMood" for r in today):
                    kind = "weatherMood"
                    prompt = "今の気分を天気でいうと？"
                    options = opts(
                        [
                            ("☀️ 晴れ・うれしい", "happy"),
                            ("☁️ くもり・ふつう", "normal"),
                            ("🌧️ 雨・悲しい", "sad"),
                            ("⛈️ 雷・いらだち", "angry"),
                        ]
                    )
                else:
                    kind = "currentState"
                    prompt = "今の状態を教えてください"
                    options = opts([("回答を始める", "start_current_state")])
                    previous = [
                        dt(r["at"])
                        for r in today
                        if r["payload"]["kind"] == "currentState"
                        and not r["payload"].get("eventType","").startswith((PRE,POST))
                    ]
                    if previous and (pref['daily_limit'] <= 4 or at - max(previous) < timedelta(hours=3)):
                        gate("scheduled_current_state", False, "issued within 3h")
                        return result(None)
                if kind == "nightReflection" and any(
                    r["payload"]["kind"] == kind for r in today
                ):
                    gate(
                        "scheduled_night_reflection",
                        False,
                        "already issued today",
                    )
                    return result(None)
                event = "routine_" + kind
            gate(
                "scheduled_kinds",
                kind in ("weatherMood", "currentState", "nightReflection"),
                f"selected {kind}"
                if kind in ("weatherMood", "currentState", "nightReflection")
                else "event-triggered candidate selected",
            )
            gate(
                "scheduled_weather_mood",
                kind == "weatherMood",
                "selected" if kind == "weatherMood" else "not selected",
            )
            gate(
                "scheduled_current_state",
                kind == "currentState",
                "selected" if kind == "currentState" else "not selected",
            )
            gate(
                "scheduled_night_reflection",
                kind == "nightReflection",
                "selected" if kind == "nightReflection" else "not selected",
            )
            q = dict(
                id=str(uuid4()),
                participantID=p,
                kind=kind,
                prompt=prompt,
                options=options,
                allowFreeText=False,
                eventType=event,
                detectedAt=at.isoformat(timespec="milliseconds"),
                questionShownAt=None,
                snoozeCount=0,
                expiresAt=(at + timedelta(minutes=ttl)).isoformat(
                    timespec="milliseconds"
                ),
                context=dict(
                    time_of_day="night" if at.hour >= 22 else "afternoon",
                    typing_active=False,
                    calendar_busy=False,
                    external_trigger="server-v2",
                ),
            )
            if weekly_spec is not None:
                q["weeklyRoutine"] = {k: v for k, v in weekly_spec.items() if k != "prompt"}
            if kind == "taskCheck" and persist:
                # Absent on older servers and read-only previews. The keyboard
                # continues this question, without reserving a second budget slot.
                q["unclassifiedTaskIDs"] = rendered["unclassifiedTaskIDs"]
            if kind == "supportOutcome":
                q["relatedID"] = event.split(":", 1)[1]
            if pmtt is not None:
                q["pmtt"] = pmtt
            if self.discovery and event == "support_fatigue":
                q["fatigue"] = fatigue  # 追加: 発行時の高値・持続上昇・暫定の根拠を保存する。
            if persist:
                self.store.save("question_issued", q["id"], p, at, q)
                if presentation is not None:
                    self.store.save(
                        "question_presentation",
                        q["id"],
                        p,
                        at,
                        dict(presentation, question_id=q["id"]),
                    )
            return result(q)

    def pending(self, p, at, *, weekly_capable=False, weekly_question_id=None):
        from .sample_registry import is_sample_participant
        if is_sample_participant(p):
            return None
        at = dt(at)
        with self.store.lock:
            rows = self.store.rows(p)
            visible = [
                r
                for r in rows
                if dt(r["at"]) <= at
                and dt(r["payload"].get("received_at", r["at"])) <= at
            ]
            pref = settings(visible, discovery=self.discovery)
            if (self.discovery and weekly_capable and weekly_question_id is None and
                    pref["questions_enabled"] and 8 <= at.hour < 22 and not any(
                        r["kind"] == "weekly_keyboard_seen" and dt(r["at"]).date() == at.date()
                        for r in visible)):
                # Capability only: no observation, no question or budget usage.
                # Expires after a week without the supported keyboard.
                self.store.save("weekly_keyboard_seen", at.date().isoformat(), p, at, {})
            selected = self._candidate(
                p,
                rows,
                None,
                pref,
                at,
                rows,
                True,
                weekly_capable=weekly_capable, weekly_question_id=weekly_question_id,
            )
            return selected["question"]

    def preview(self, p, at, rows, insight, real_rows):
        """Return selection and explanatory gates without saving any record."""
        at = dt(at)
        visible_real = [
            r
            for r in real_rows
            if dt(r["at"]) <= at
            and dt(r["payload"].get("received_at", r["at"])) <= at
        ]
        return self._candidate(
            p, rows, insight, settings(visible_real, discovery=self.discovery), at, real_rows, False
        )
