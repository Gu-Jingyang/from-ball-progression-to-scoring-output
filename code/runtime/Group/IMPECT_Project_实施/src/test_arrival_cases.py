#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent regression checks against saved arrival outputs and real cases.

This file never imports/calls build_arrival_anchors or build_match. Run after
building outputs/arrival_v0_1; fixture expectations are evidence episodes,
not assertions that every window begins at a parent's first arrival.
"""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
import gzip
import json
from pathlib import Path
import unittest

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs" / "arrival_v0_1"
AUDIT = BASE / "audits"


def read_jsonl(path, matches):
    selected = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["match_id"] in matches:
                selected.append(row)
    return selected


def exact_period_time(event):
    value = Decimal(str(event["gameTime"]["gameTimeInSec"]))
    return value - (Decimal(10000) if event["periodId"] == 2 else Decimal(0))


class SavedArrivalCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(
            (BASE / "cases" / "arrival_review_cases.json").read_text(encoding="utf-8")
        )
        cls.cases = cls.fixture["cases"]
        cls.by_case = {c["caseId"]: c for c in cls.cases}
        matches = {c["matchId"] for c in cls.cases}
        cls.anchors = read_jsonl(OUT / "arrival_anchor.jsonl.gz", matches)
        cls.parents = read_jsonl(OUT / "parent_arrival.jsonl.gz", matches)
        cls.carries = read_jsonl(OUT / "carry_evidence.jsonl.gz", matches)
        cls.anchor_lookup = defaultdict(list)
        for row in cls.anchors:
            cls.anchor_lookup[
                (row["match_id"], row["target"], row["observed_contact_event_id"])
            ].append(row)
        cls.carry_lookup = defaultdict(list)
        for row in cls.carries:
            cls.carry_lookup[(row["match_id"], row["target"], row["carry_event_id"])].append(row)
        cls.parent_lookup = {p["parent_id"]: p for p in cls.parents}
        cls.summary = json.loads((OUT / "arrival_summary.json").read_text(encoding="utf-8"))

    def raw_by_index(self, case):
        return {row["raw"]["index"]: row["raw"] for row in case["rows"]}

    def anchor_for(self, case, expected):
        key = (case["matchId"], expected["zone"], expected["strictAnchorEventId"])
        rows = self.anchor_lookup[key]
        self.assertEqual(
            1, len(rows), f"{case['caseId']}: expected one strict evidence episode at {key}"
        )
        return rows[0]

    def test_fixture_covers_16_real_cases_and_121_rows(self):
        self.assertEqual(16, len(self.cases))
        self.assertEqual(121, sum(len(c["rows"]) for c in self.cases))
        for case in self.cases:
            for row in case["rows"]:
                self.assertIsInstance(row["raw"]["id"], int)
                self.assertIn(
                    row["raw"]["index"], range(case["windowIndex"][0], case["windowIndex"][1] + 1)
                )

    def test_all_positive_strict_evidence_episodes_and_exact_raw_times(self):
        for case in self.cases:
            raw = self.raw_by_index(case)
            for expected in case["expectedEvidence"]:
                if expected["strictAnchorIndex"] is None:
                    continue
                with self.subTest(case=case["caseId"], target=expected["zone"]):
                    anchor = self.anchor_for(case, expected)
                    event = raw[expected["strictAnchorIndex"]]
                    self.assertEqual(event["index"], anchor["observed_contact_index"])
                    self.assertEqual(
                        exact_period_time(event), Decimal(str(anchor["strict_period_elapsed_s"]))
                    )
                    regulation = exact_period_time(event) + (
                        Decimal(2700) if event["periodId"] == 2 else Decimal(0)
                    )
                    self.assertEqual(regulation, Decimal(str(anchor["strict_regulation_clock_s"])))
                    regions = (
                        {"FINAL_THIRD", "OPPONENT_BOX"}
                        if expected["zone"] == "FT"
                        else {"OPPONENT_BOX"}
                    )
                    self.assertIn(event["start"]["pitchPosition"], regions)
                    if expected["isFirstOfParent"] is not None:
                        self.assertEqual(expected["isFirstOfParent"], anchor["is_first_in_parent"])

    def test_negative_events_do_not_create_own_arrival(self):
        # Each negative expectation concerns these particular events/contact
        # endpoints, not the possibility of an earlier arrival elsewhere.
        for case in self.cases:
            raw = self.raw_by_index(case)
            for expected in case["expectedEvidence"]:
                if expected["strictAnchorIndex"] is not None:
                    continue
                for index in expected["supportEventIndexes"]:
                    eid = raw[index]["id"]
                    with self.subTest(case=case["caseId"], target=expected["zone"], event_id=eid):
                        self.assertEqual(
                            [], self.anchor_lookup[(case["matchId"], expected["zone"], eid)]
                        )

    def test_carry_intervals_have_exact_expected_bounds(self):
        for case in self.cases:
            raw = self.raw_by_index(case)
            for expected in case["expectedEvidence"]:
                indexes = expected["supplementaryCarryIntervalIndexes"]
                if not indexes:
                    continue
                carry, contact = (raw[indexes[0]], raw[indexes[1]])
                with self.subTest(case=case["caseId"], target=expected["zone"]):
                    anchor = self.anchor_for(case, expected)
                    self.assertEqual(
                        "CORROBORATED_CARRY_INTERVAL", anchor["supplementary_evidence"]
                    )
                    self.assertEqual(carry["id"], anchor["carry_evidence_event_id"])
                    self.assertEqual(
                        exact_period_time(carry),
                        Decimal(str(anchor["supplementary_interval_start_period_s"])),
                    )
                    self.assertEqual(
                        exact_period_time(contact),
                        Decimal(str(anchor["supplementary_interval_end_period_s"])),
                    )
                    rows = self.carry_lookup[(case["matchId"], expected["zone"], carry["id"])]
                    self.assertEqual(1, len(rows))
                    self.assertEqual("CORROBORATED_CARRY_INTERVAL", rows[0]["status"])
                    self.assertEqual(contact["id"], rows[0]["next_event_id"])

    def test_failed_and_success_without_own_contact_are_not_corroborated(self):
        for cid, index, target in [("A06", 284, "FT"), ("A07", 2026, "BOX"), ("A09", 1412, "FT")]:
            case = self.by_case[cid]
            event = self.raw_by_index(case)[index]
            with self.subTest(case=cid):
                rows = self.carry_lookup[(case["matchId"], target, event["id"])]
                self.assertEqual(1, len(rows))
                self.assertNotEqual("CORROBORATED_CARRY_INTERVAL", rows[0]["status"])
                self.assertEqual(event["result"], rows[0]["result_audit_only"])
        # The opposite result category has a valid same-team contact.
        case = self.by_case["A08"]
        event = self.raw_by_index(case)[1708]
        self.assertEqual("NEUTRAL", event["result"])
        rows = self.carry_lookup[(case["matchId"], "BOX", event["id"])]
        self.assertEqual("CORROBORATED_CARRY_INTERVAL", rows[0]["status"])

    def test_pass_contact_is_one_anchor_not_a_second_progression(self):
        for cid, target, index, status in [
            ("A01", "FT", 126, "VERIFIED_TEAMMATE_RECEPTION"),
            ("A02", "BOX", 2555, "VERIFIED_TEAMMATE_CONTACT_REGAIN_NOT_RECEPTION"),
            ("A13", "BOX", 1741, "VERIFIED_TEAMMATE_RECEPTION"),
        ]:
            case = self.by_case[cid]
            row = next(r for r in case["rows"] if r["raw"]["index"] == index)
            with self.subTest(case=cid):
                self.assertEqual(status, row["passContactAudit"]["status"])
                expected = next(e for e in case["expectedEvidence"] if e["zone"] == target)
                anchor = self.anchor_for(case, expected)
                self.assertEqual(
                    row["passContactAudit"]["linked_contact_event_id"],
                    anchor["observed_contact_event_id"],
                )
                self.assertEqual(
                    [], self.anchor_lookup[(case["matchId"], target, row["raw"]["id"])]
                )

    def test_reentry_and_direct_box_and_gap_origins(self):
        case = self.by_case["A11"]
        second = next(e for e in case["expectedEvidence"] if e["strictAnchorIndex"] == 508)
        first = next(e for e in case["expectedEvidence"] if e["strictAnchorIndex"] == 491)
        a, b = self.anchor_for(case, first), self.anchor_for(case, second)
        self.assertEqual(a["parent_id"], b["parent_id"])
        self.assertTrue(b["is_verified_reentry_after_observed_outside"])
        self.assertFalse(b["is_first_in_parent"])
        self.assertLess(a["observation_order"], b["observation_order"])
        for cid in ["A12", "A13"]:
            case = self.by_case[cid]
            a = self.anchor_for(
                case, next(e for e in case["expectedEvidence"] if e["zone"] == "FT")
            )
            b = self.anchor_for(
                case, next(e for e in case["expectedEvidence"] if e["zone"] == "BOX")
            )
            self.assertEqual(a["observed_contact_event_id"], b["observed_contact_event_id"])
            self.assertEqual(a["strict_period_elapsed_s"], b["strict_period_elapsed_s"])
        case = self.by_case["A14"]
        gap = self.anchor_for(case, case["expectedEvidence"][0])
        self.assertTrue(gap["parent_left_censored"])
        self.assertEqual("LEFT_TRUNCATED_OBSERVATION", gap["arrival_source"])
        self.assertEqual("AFTER_NO_VIDEO", gap["parent_start_reason"])
        self.assertIsNone(gap["carry_evidence_event_id"])

    def test_front_regain_and_restart_location_source_are_distinct(self):
        case = self.by_case["A10"]
        regain = self.anchor_for(case, case["expectedEvidence"][0])
        self.assertEqual("OBSERVED_FRONT_REGAIN_TOUCH", regain["arrival_source"])
        self.assertEqual("HANDLING_CONFIRMED_REGAIN_TOUCH_START", regain["strict_evidence"])
        case = self.by_case["A05"]
        raw = self.raw_by_index(case)
        self.assertEqual([], self.anchor_lookup[(case["matchId"], "FT", raw[27]["id"])])
        arrival = self.anchor_for(case, case["expectedEvidence"][0])
        self.assertEqual("RESTART_ORIGIN_CONTINUATION", arrival["arrival_source"])

    def test_saved_summary_passed_and_box_has_ft(self):
        self.assertTrue(self.summary["passed"], self.summary["errors"])
        for p in self.parents:
            if p["first_box_anchor_id"] is not None:
                self.assertIsNotNone(p["first_ft_anchor_id"])


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SavedArrivalCases)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    AUDIT.mkdir(parents=True, exist_ok=True)
    report = {
        "date": "2026-11-24",
        "test_file": str(Path(__file__).resolve()),
        "method": "Independent fixture expectations against saved outputs; no production anchor builder imported/called",
        "cases": 16,
        "reviewed_rows": 121,
        "tests_run": result.testsRun,
        "failures": [{"test": str(t), "details": s} for t, s in result.failures],
        "errors": [{"test": str(t), "details": s} for t, s in result.errors],
        "passed": result.wasSuccessful(),
    }
    (AUDIT / "arrival_case_regression.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md = [
        "# 区域到达真实案例独立回归",
        "",
        "从保存的arrival输出与16个真实案例/121条原事件独立核对；不调用生产build_match。",
        "",
        f"结果：{'通过' if report['passed'] else '未通过'}；运行{result.testsRun}项测试。",
        "",
        "覆盖：严格实际位置锚点、原始Decimal时钟、负例、carry区间、SUCCESS/FAIL/NEUTRAL对照、PASS接收去重、回做再进入、直接BOX、缺口来源、前场夺回与重启分层、BOX包含FT守恒。",
        "",
        "窗口内预期不自动等同整parent首次到达；只对isFirstOfParent已明确的例子验证首次标记。",
    ]
    for item in report["failures"] + report["errors"]:
        md += ["", item["test"], "```", item["details"], "```"]
    (AUDIT / "arrival_case_regression.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    raise SystemExit(0 if report["passed"] else 1)
