"""Synthetic-only regressions for frequent placeCheck/taskCheck options."""

from datetime import timedelta
import json
import unittest

from lifelog.store import Store
from research.context_data import catalog, ident, node_occurrences, node_profiles, summary
from research.data import dt
from research.questions import QuestionQueue, render_context_check


START = dt("2026-11-01T10:00:00+09:00")
AT = START + timedelta(days=9)


def row(kind, key, at, payload):
    return dict(
        kind=kind, id=key, participant="p001", at=dt(at).isoformat(), payload=payload
    )


def candidate(axis, key, at=START):
    return row(
        "context_candidate", "candidate:" + key, at,
        dict(axis=axis, class_id=key, anchor=dt(at).isoformat()),
    )


def inference(axis, key, at, *, field="candidate_id", suffix=""):
    return row(
        "context_inference", f"inference:{axis}:{key}:{at}:{suffix}", at,
        {axis: {field: key}},
    )


def label(axis, key, end, *, received=None):
    end = dt(end)
    return row(
        "research_event", f"label:{axis}:{key}:{end}", received or end,
        dict(kind="context_label", payload=dict(
            axis=axis, class_id=key,
            start=(end - timedelta(minutes=5)).isoformat(), end=end.isoformat(),
        )),
    )


def special_options(axis, at=AT):
    options = [
        dict(label="新しい拠点" if axis == "place" else "新しいタスク",
             value=ident(axis, at.isoformat())),
        dict(label="わからない", value="unknown"),
    ]
    if axis == "place":
        options.append(dict(label="移動中", value="moving"))
    return options


class ContextCheckFrequencyTests(unittest.TestCase):
    def assert_options(self, rows, axis, expected, at=AT):
        original = json.dumps(rows)
        rendered = render_context_check(rows, at, axis)
        options = rendered["options"]
        self.assertEqual(rendered["kind"], "placeCheck" if axis == "place" else "taskCheck")
        self.assertEqual([o["value"] for o in options[:len(expected)]], expected)
        self.assertEqual(options[len(expected):], special_options(axis, at))
        values = [o["value"] for o in options]
        self.assertEqual(rendered["presentation"]["ordered_option_values"], values)
        self.assertEqual(set(rendered["presentation"]["label_sources"]), set(values))
        self.assertEqual(json.dumps(rows), original)
        return rendered

    def test_one_day_excluded_even_with_many_records_and_current_candidate(self):
        for axis in ("place", "task"):
            with self.subTest(axis=axis):
                key = axis + "_one_day"
                rows = [candidate(axis, key, AT - timedelta(hours=1))]
                rows += [
                    inference(axis, key, AT - timedelta(minutes=i))
                    for i in range(20)
                ]
                rendered = self.assert_options(rows, axis, [])
                self.assertEqual(rendered["presentation"]["candidate_id"], key)
                self.assertEqual(node_occurrences(rows, AT)[axis][key], dict(
                    occurrence_days=1, record_count=21,
                ))

    def test_anchor_and_later_inference_qualify_on_both_axes(self):
        for axis in ("place", "task"):
            with self.subTest(axis=axis):
                key = axis + "_frequent"
                rows = [candidate(axis, key), inference(axis, key, AT)]
                self.assert_options(rows, axis, [key])

    def test_occurrence_days_then_count_then_id_determine_order(self):
        # More same-day records cannot outrank more dates. Equal support uses ID.
        rows = []
        for key, days, extra in [
            ("place_many_records", 2, 12),
            ("place_count", 3, 2),
            ("place_a", 3, 0),
            ("place_b", 3, 0),
            ("place_more_days", 4, 0),
        ]:
            rows.append(candidate("place", key))
            rows += [
                inference("place", key, START + timedelta(days=day))
                for day in range(1, days)
            ]
            rows += [
                inference("place", key, START + timedelta(minutes=i + 1))
                for i in range(extra)
            ]
        expected = [
            "place_more_days", "place_count", "place_a", "place_b", "place_many_records",
        ]
        self.assert_options(rows, "place", expected)
        self.assert_options(list(reversed(rows)), "place", expected)

    def test_cap_is_five_and_current_candidate_does_not_bypass_it(self):
        for axis in ("place", "task"):
            with self.subTest(axis=axis):
                keys = [f"{axis}_{i}" for i in range(7)]
                rows = []
                for index, key in enumerate(keys):
                    rows.append(candidate(axis, key))
                    rows += [
                        inference(axis, key, START + timedelta(days=day))
                        for day in range(1, 8 - index)
                    ]
                # This candidate has three days, fewer than the five leaders.
                rows.append(inference(axis, keys[-1], AT))
                rendered = self.assert_options(rows, axis, keys[:5])
                self.assertEqual(rendered["presentation"]["candidate_id"], keys[-1])

    def test_current_candidate_does_not_jump_frequency_order(self):
        rows = [
            candidate("place", "place_a"),
            inference("place", "place_a", START + timedelta(days=1)),
            inference("place", "place_a", START + timedelta(days=2)),
            candidate("place", "place_z"),
            inference("place", "place_z", AT),
        ]
        rendered = self.assert_options(rows, "place", ["place_a", "place_z"])
        self.assertEqual(rendered["presentation"]["candidate_id"], "place_z")

    def test_empty_catalog_still_has_exact_special_options(self):
        for axis in ("place", "task"):
            with self.subTest(axis=axis):
                self.assert_options([], axis, [])

    def test_jst_midnight_splits_one_utc_date(self):
        rows = [
            candidate("place", "place_a", "2026-11-01T14:59:00+00:00"),
            inference("place", "place_a", "2026-11-01T15:01:00+00:00"),
        ]
        self.assert_options(rows, "place", ["place_a"])
        self.assertEqual(node_occurrences(rows, AT)["place"]["place_a"], dict(
            occurrence_days=2, record_count=2,
        ))

    def test_two_utc_dates_on_one_jst_date_are_excluded(self):
        rows = [
            candidate("task", "task_a", "2026-11-01T23:30:00+00:00"),
            inference("task", "task_a", "2026-11-02T00:30:00+00:00"),
        ]
        self.assert_options(rows, "task", [])
        self.assertEqual(node_occurrences(rows, AT)["task"]["task_a"]["occurrence_days"], 1)

    def test_alias_chain_combines_anchor_and_inference_days_per_axis(self):
        for axis in ("place", "task"):
            with self.subTest(axis=axis):
                rows = [
                    candidate(axis, "old"),
                    inference(axis, "middle", START + timedelta(days=1), field="id"),
                    inference(axis, "old", AT),
                ]
                for source, target in [("old", "middle"), ("middle", "survivor")]:
                    rows.append(row(
                        "research_event", "merge:" + source, AT,
                        dict(kind="context_merge", payload=dict(
                            axis=axis, source_id=source, target_id=target,
                        )),
                    ))
                rendered = self.assert_options(rows, axis, ["survivor"])
                self.assertEqual(rendered["presentation"]["candidate_id"], "survivor")
                self.assertEqual(node_occurrences(rows, AT)[axis], {
                    "survivor": dict(occurrence_days=3, record_count=3),
                })

    def test_inference_uses_candidate_id_or_id_once_per_axis(self):
        rows = [
            candidate("place", "shared"), candidate("task", "shared", AT),
            candidate("place", "other", AT),
            row("context_inference", "both", START + timedelta(days=1), dict(
                place=dict(candidate_id="shared", id="shared"),
                task=dict(candidate_id=None, id="shared"),
            )),
            row("context_inference", "preferred", AT, dict(
                place=dict(candidate_id="shared", id="other"),
            )),
        ]
        self.assert_options(rows, "place", ["shared"])
        self.assert_options(rows, "task", ["shared"])
        self.assertEqual(node_occurrences(rows, AT)["place"]["shared"]["record_count"], 3)
        self.assertEqual(node_occurrences(rows, AT)["place"]["other"]["record_count"], 1)

    def test_future_and_not_yet_received_records_do_not_qualify(self):
        rows = [candidate("place", "place_a")]
        late = inference("place", "place_a", START + timedelta(days=1))
        late["payload"]["received_at"] = (AT + timedelta(hours=1)).isoformat()
        rows += [late, inference("place", "place_a", AT + timedelta(days=1))]
        rows.append(row(
            "research_event", "rename", AT,
            dict(kind="context_name", payload=dict(
                axis="place", class_id="place_a", name="Synthetic name",
            )),
        ))
        rows.append(row(
            "context_review", "review", AT,
            dict(episodes=[dict(at=AT.isoformat(), place=dict(candidate_id="place_a"))]),
        ))
        self.assert_options(rows, "place", [])
        self.assertEqual(node_occurrences(rows, AT)["place"]["place_a"]["record_count"], 1)

    def test_confirmed_label_endpoints_count_without_model_predictions(self):
        for axis in ("place", "task"):
            with self.subTest(axis=axis):
                # Upload date is unrelated to the dates the user labelled.
                rows = [
                    label(axis, axis + "_confirmed", START, received=AT),
                    label(axis, axis + "_confirmed", START + timedelta(days=1), received=AT),
                ]
                self.assert_options(rows, axis, [axis + "_confirmed"])
                self.assertEqual(node_occurrences(rows, AT)[axis][axis + "_confirmed"], dict(
                    occurrence_days=2, record_count=2,
                ))

    def test_superseded_labels_do_not_add_occurrences(self):
        rows = [
            label("place", "place_old", START),
            label("place", "place_old", START + timedelta(days=1)),
            label("place", "place_new", START + timedelta(days=1), received=AT),
        ]
        duplicate = dict(rows[0], id="duplicate", at=(START + timedelta(seconds=1)).isoformat())
        rows.append(duplicate)
        self.assert_options(rows, "place", [])
        support = node_occurrences(rows, AT)["place"]
        self.assertEqual(support["place_old"], dict(occurrence_days=1, record_count=1))
        self.assertEqual(support["place_new"], dict(occurrence_days=1, record_count=1))
        self.assertEqual(node_profiles(rows, AT)["place"]["place_old"]["confirmed_count"], 1)

    def test_anchor_inference_and_label_share_dates_and_resolve_label_aliases(self):
        rows = [
            candidate("place", "place_old"),
            inference("place", "place_old", START),
            label("place", "place_old", START),
            label("place", "place_old", START + timedelta(days=1)),
            row("research_event", "merge", AT, dict(
                kind="context_merge", payload=dict(
                    axis="place", source_id="place_old", target_id="place_survivor",
                ),
            )),
        ]
        self.assert_options(rows, "place", ["place_survivor"])
        self.assertEqual(node_occurrences(rows, AT)["place"], {
            "place_survivor": dict(occurrence_days=2, record_count=4),
        })

    def test_special_labels_and_unrelated_records_do_not_create_occurrences(self):
        rows = [candidate("place", "place_a", AT)]
        rows += [
            label("place", special, START + timedelta(days=day))
            for day, special in enumerate(("unknown", "moving"))
        ]
        rows += [
            row("session", "session", START, dict(events=[])),
            row("heartbeat", "heartbeat", START + timedelta(days=1), {}),
            row("switchbot_observation", "door", START + timedelta(days=2), {}),
        ]
        self.assert_options(rows, "place", [])
        self.assertEqual(set(node_occurrences(rows, AT)["place"]), {"place_a"})

    def test_catalog_and_web_summary_keep_all_nodes(self):
        rows = [
            candidate("place", "place_one_day"),
            candidate("place", "place_frequent"),
            inference("place", "place_frequent", AT),
        ]
        before = summary(rows, AT)
        self.assert_options(rows, "place", ["place_frequent"])
        self.assertEqual(set(catalog(rows, AT)[0]["place"]), {"place_one_day", "place_frequent"})
        self.assertEqual({n["id"] for n in before["nodes"]["place"]},
                         {"place_one_day", "place_frequent"})
        self.assertEqual(summary(rows, AT), before)

    def test_zero_qualifiers_still_issue_and_alternate_with_existing_selection_window(self):
        class Insights:
            def snapshot(self, *args):
                return dict(fatigue={}, typing={}, places={})

        store = Store(":memory:")
        self.addCleanup(store.close)
        queue = QuestionQueue(store, Insights())
        for day, axis in enumerate(("place", "task")):
            at = AT + timedelta(days=day, hours=2)
            end = at - timedelta(hours=2)
            store.save("session", f"s{day}", "p001", end, dict(
                started_at=(end - timedelta(minutes=1)).isoformat(),
                ended_at=end.isoformat(), events=[],
            ))
            question = queue.pending("p001", at)
            self.assertEqual(question["kind"], "placeCheck" if axis == "place" else "taskCheck")
            self.assertEqual(question["options"], special_options(axis, at))
            self.assertEqual(dt(question["expiresAt"]) - at, timedelta(minutes=30))
