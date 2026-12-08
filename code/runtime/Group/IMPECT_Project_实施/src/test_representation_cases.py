#!/usr/bin/env python3
"""Regression checks against independently reviewed real-event fixtures.

Run after representation build:
  python3 Group/IMPECT_Project_实施/src/test_representation_cases.py

The fixtures describe expected grouping, rather than reimplementing the
production boundary rules. Full match context is always supplied to the
segmenter, including the header sensitivity calculation.
"""

from __future__ import annotations

import gzip
import itertools
import json
from pathlib import Path
import unittest

import build_representation as representation

BASE = Path(__file__).resolve().parents[1]
RAW = BASE.parent / "IMPECT" / "IMPECT_DM_Candidate_2026-11-24" / "raw" / "data" / "events"
OUTPUT = BASE / "outputs" / "representation_v0_1"


class ReviewedBoundaryCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = json.loads(
            (BASE / "cases" / "boundary_review_real_sequences.json").read_text(encoding="utf-8")
        )
        cls.cases = fixture["cases"]
        cls.matches = {}
        for mid in {c["matchId"] for c in cls.cases} | {122932}:
            events = json.loads((RAW / f"events_{mid}.json").read_text(encoding="utf-8"))
            primary, parents, chains = representation.segment(mid, events)
            headers = representation.isolated_headers(events, parents)
            alternate, alt_parents, alt_chains = representation.segment(
                mid, events, headers, "header_context"
            )
            cls.matches[mid] = {
                "events": events,
                "by_index": {e["index"]: i for i, e in enumerate(events)},
                "primary": primary,
                "parents": parents,
                "chains": chains,
                "alternate": alternate,
                "alt_parents": alt_parents,
                "alt_chains": alt_chains,
            }

    def test_all_171_reviewed_rows_group_and_null_relationships(self):
        self.assertEqual(12, len(self.cases))
        self.assertEqual(171, sum(len(c["rows"]) for c in self.cases))
        views = (
            ("primaryParentContext", "primary", "parent_id"),
            ("alternativeParentContext", "alternate", "parent_id"),
            ("localChain", "primary", "chain_id"),
        )
        for case in self.cases:
            data = self.matches[case["matchId"]]
            for expected_key, actual_view, actual_key in views:
                observed = {}
                expected = {}
                for row in case["rows"]:
                    index = row["raw"]["index"]
                    position = data["by_index"][index]
                    actual = data[actual_view][position]
                    with self.subTest(case=case["caseId"], view=expected_key, index=index):
                        self.assertEqual(row["raw"]["id"], actual["event_id"])
                        self.assertEqual(row[expected_key] is None, actual[actual_key] is None)
                    expected[index] = row[expected_key]
                    observed[index] = actual[actual_key]
                # Relative group membership matters; generated IDs can change
                # without changing the intended partition.
                for first, second in itertools.combinations(expected, 2):
                    if expected[first] is None or expected[second] is None:
                        continue
                    with self.subTest(case=case["caseId"], view=expected_key, pair=(first, second)):
                        self.assertEqual(
                            expected[first] == expected[second], observed[first] == observed[second]
                        )

    def test_real_penalty_is_explicit_restart_and_new_parent(self):
        data = self.matches[122932]
        penalty = data["events"][data["by_index"][1802]]
        self.assertEqual(4751291339, penalty["id"])
        self.assertEqual(("SHOT", "PENALTY_KICK"), (penalty["actionType"], penalty["action"]))
        self.assertTrue(representation.restart(penalty))
        before = data["primary"][data["by_index"][1800]]
        foul = data["primary"][data["by_index"][1801]]
        shot = data["primary"][data["by_index"][1802]]
        self.assertEqual(before["parent_id"], foul["parent_id"])
        self.assertNotEqual(foul["parent_id"], shot["parent_id"])
        parents = {p["parent_id"]: p for p in data["parents"]}
        shot_parent = parents[shot["parent_id"]]
        self.assertEqual(penalty["id"], shot_parent["start_event_id"])
        self.assertEqual("EXPLICIT_RESTART", shot_parent["start_reason"])
        self.assertEqual([penalty["id"]], shot_parent["shot_ids"])
        old_parent = parents[foul["parent_id"]]
        self.assertEqual("FOUL_CONFIRMED_STOP", old_parent["end_reason"])
        self.assertFalse(old_parent["right_censored"])

    def test_restart_parent_header_is_not_isolated_opponent_microparent(self):
        data = self.matches[122932]
        position = data["by_index"][1794]
        header = data["events"][position]
        self.assertEqual(4751291331, header["id"])
        self.assertEqual(("PASS", "HEADER"), (header["actionType"], header["action"]))
        assignment = data["primary"][position]
        parents = {p["parent_id"]: p for p in data["parents"]}
        parent = parents[assignment["parent_id"]]
        self.assertEqual(4751291328, parent["start_event_id"])
        self.assertEqual("EXPLICIT_RESTART", parent["start_reason"])
        self.assertEqual([header["id"]], parent["own_handling_ids"])
        self.assertNotIn(position, representation.isolated_headers(data["events"], data["parents"]))

    def test_written_full_season_chains_have_observed_ball_actions(self):
        chain_file = OUTPUT / "local_chain.jsonl.gz"
        self.assertTrue(
            chain_file.exists(),
            f"Build the full representation before running this test: {chain_file}",
        )
        empty = []
        count = 0
        with gzip.open(chain_file, "rt", encoding="utf-8") as stream:
            for line in stream:
                chain = json.loads(line)
                count += 1
                if not chain["ball_action_ids"]:
                    empty.append(chain["chain_id"])
        self.assertGreater(count, 0)
        self.assertEqual([], empty, f"{len(empty)} zero-ball-action chains; first 10: {empty[:10]}")
        summary = json.loads((OUTPUT / "representation_summary.json").read_text(encoding="utf-8"))
        self.assertTrue(summary["passed"], summary.get("errors"))
        self.assertEqual(8069, summary["counts"]["shots"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
