#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent audit of saved analysis joins; imports no production builder.

Raw event/KPI82 facts, saved event state, representation, arrivals and coverage
CSV are compared match by match. Scores are additionally reconstructed directly
from the ordered raw GOAL/OWN_GOAL events before every referenced event.
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from decimal import Decimal
import gzip
import itertools
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
RAW = BASE.parent / "IMPECT" / "IMPECT_DM_Candidate_2026-11-24" / "raw" / "data"
REP = BASE / "outputs" / "representation_v0_1"
ARR = BASE / "outputs" / "arrival_v0_1"
STATE = BASE / "outputs" / "state_v0_1"
JOIN = BASE / "outputs" / "analysis_join_v0_1"
AUDIT = BASE / "audits"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def grouped(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        yield from (
            (mid, list(rows))
            for mid, rows in itertools.groupby(
                (json.loads(s) for s in handle), key=lambda x: x["match_id"]
            )
        )


def exact_time(e):
    return Decimal(str(e["gameTime"]["gameTimeInSec"]))


def close_decimal(actual, expected):
    return actual is not None and abs(Decimal(str(actual)) - expected) <= Decimal("0.000000000001")


def main():
    summary = read(JOIN / "analysis_join_summary.json")  # Require closed, completed output.
    state_audit = read(STATE / "match_state_audit.json")
    raw_matches = {m["id"]: m for m in read(RAW / "matches" / "matches_743.json")}
    issues = []
    counts = Counter()
    groups_coverage = Counter()
    all_shots = set()
    xg_sum = Decimal(0)
    interval_internal_unknown = []
    right_censored_with_shots = []
    no_ft_with_shots = []
    shot_at_ft_examples = []
    shot_before_ft_examples = []

    def require(ok, code, **context):
        counts["checks"] += 1
        if not ok:
            counts["failed_checks"] += 1
            if len(issues) < 100:
                issues.append({"code": code, **context})

    streams = {
        "event_state": STATE / "event_state.jsonl.gz",
        "shot_outcome": JOIN / "shot_outcome.jsonl.gz",
    }
    for variant, prefix in [("primary", ""), ("sensitivity", "sensitivity_")]:
        streams[variant + "_assignment"] = REP / f"{prefix}event_assignment.jsonl.gz"
        streams[variant + "_parents"] = REP / f"{prefix}parent_attack.jsonl.gz"
        streams[variant + "_anchors"] = ARR / f"{prefix}arrival_anchor.jsonl.gz"
        streams[variant + "_parent_arrival"] = ARR / f"{prefix}parent_arrival.jsonl.gz"
        streams[variant + "_state_at_anchor"] = JOIN / f"{prefix}state_at_anchor.jsonl.gz"
        streams[variant + "_parent_outcome"] = JOIN / f"{prefix}parent_outcome.jsonl.gz"
    names = list(streams)
    iterators = [grouped(streams[n]) for n in names]
    for bundle in itertools.zip_longest(*iterators):
        require(not any(b is None for b in bundle), "MATCH_GROUP_MISSING")
        if any(b is None for b in bundle):
            break
        mids = {b[0] for b in bundle}
        require(len(mids) == 1, "MATCH_ORDER_MISMATCH", matches=sorted(mids))
        if len(mids) != 1:
            break
        mid = bundle[0][0]
        tables = {name: b[1] for name, b in zip(names, bundle)}
        events = read(RAW / "events" / f"events_{mid}.json")
        raw_by_id = {e["id"]: e for e in events}
        raw_shots = {e["id"]: e for e in events if e["actionType"] == "SHOT"}
        kpis = defaultdict(list)
        for k in read(RAW / "events_kpis" / f"events_kpis_{mid}.json"):
            if k["kpiId"] == 82:
                kpis[k["eventId"]].append(k)
        require(set(kpis) == set(raw_shots), "RAW_SHOT_KPI82_ID_SET", match_id=mid)
        require(all(len(v) == 1 for v in kpis.values()), "RAW_SHOT_KPI82_CARDINALITY", match_id=mid)
        state = {s["event_id"]: s for s in tables["event_state"]}
        require(set(state) == set(raw_by_id), "STATE_EVENT_COMPLETENESS", match_id=mid)
        scores = {raw_matches[mid]["homeSquadId"]: 0, raw_matches[mid]["awaySquadId"]: 0}
        before = {}
        for e in events:
            before[e["id"]] = dict(scores)
            if e["actionType"] in {"GOAL", "OWN_GOAL"}:
                awarded = (
                    e["squadId"]
                    if e["actionType"] == "GOAL"
                    else next(s for s in scores if s != e["squadId"])
                )
                scores[awarded] += 1

        def audit_projection(saved, eid, squad, location):
            ss = state[eid]
            home, away = raw_matches[mid]["homeSquadId"], raw_matches[mid]["awaySquadId"]
            opponent = away if squad == home else home
            own_key, opp_key = ("home", "away") if squad == home else ("away", "home")
            diff = before[eid][squad] - before[eid][opponent]
            expected = {
                "squad_id": squad,
                "opponent_id": opponent,
                "home_squad_id": home,
                "away_squad_id": away,
                "is_home": squad == home,
                "team_score": before[eid][squad],
                "opponent_score": before[eid][opponent],
                "score_difference": diff,
                "score_state": "leading" if diff > 0 else "trailing" if diff < 0 else "level",
                "team_players": ss["manpower_before"][own_key],
                "opponent_players": ss["manpower_before"][opp_key],
                "manpower_confidence": ss["manpower_before"]["confidence"],
                "unknown_squad_ids": ss["manpower_before"]["unknown_squad_ids"],
            }
            own, other = expected["team_players"], expected["opponent_players"]
            expected["player_difference"] = (
                own - other if own is not None and other is not None else None
            )
            require(
                saved == expected,
                "PRIOR_STATE_OR_SQUAD_PROJECTION",
                match_id=mid,
                event_id=eid,
                location=location,
                expected=expected,
                actual=saved,
            )

        shots = tables["shot_outcome"]
        require(
            len(shots) == len(raw_shots) and {s["shot_id"] for s in shots} == set(raw_shots),
            "SHOT_TABLE_CARDINALITY",
            match_id=mid,
        )
        for shot in shots:
            eid = shot["shot_id"]
            e = raw_shots[eid]
            require(eid not in all_shots, "CROSS_MATCH_DUPLICATE_SHOT", shot_id=eid)
            all_shots.add(eid)
            require(
                shot["xg_kpi_id"] == 82
                and shot["xg_source_row"] == kpis[eid][0]
                and Decimal(str(shot["xg_pre_shot"])) == Decimal(str(kpis[eid][0]["value"])),
                "SHOT_XG_FACT",
                shot_id=eid,
            )
            xg_sum += Decimal(str(kpis[eid][0]["value"]))
            audit_projection(shot["state_before_shot"], eid, e["squadId"], "shot")
        for variant in ["primary", "sensitivity"]:
            assignment = {r["event_id"]: r for r in tables[variant + "_assignment"]}
            parents = {p["parent_id"]: p for p in tables[variant + "_parents"]}
            pa = {p["parent_id"]: p for p in tables[variant + "_parent_arrival"]}
            anchors = {a["anchor_id"]: a for a in tables[variant + "_anchors"]}
            anchor_state = {a["anchor_id"]: a for a in tables[variant + "_state_at_anchor"]}
            outcomes = {p["parent_id"]: p for p in tables[variant + "_parent_outcome"]}
            require(
                set(outcomes) == set(parents) == set(pa)
                and len(outcomes) == len(tables[variant + "_parent_outcome"]),
                "ALL_PARENT_CARDINALITY",
                match_id=mid,
                variant=variant,
            )
            require(
                set(anchor_state) == set(anchors)
                and len(anchor_state) == len(tables[variant + "_state_at_anchor"]),
                "ALL_ANCHOR_STATE_CARDINALITY",
                match_id=mid,
                variant=variant,
            )
            assigned_shots = []
            for pid, p in parents.items():
                row = outcomes[pid]
                actual_ids = [eid for eid in raw_shots if assignment[eid]["parent_id"] == pid]
                require(
                    sorted(p["shot_ids"])
                    == sorted(actual_ids)
                    == sorted(row["all_parent_shot_ids"]),
                    "PARENT_SHOT_MEMBERSHIP",
                    parent_id=pid,
                )
                assigned_shots.extend(row["all_parent_shot_ids"])
                require(
                    row["squad_id"] == p["squad_id"]
                    and all(raw_shots[eid]["squadId"] == p["squad_id"] for eid in actual_ids),
                    "PARENT_SHOT_TEAM",
                    parent_id=pid,
                )
                ft = anchors.get(pa[pid]["first_ft_anchor_id"])
                box = anchors.get(pa[pid]["first_box_anchor_id"])
                if ft is None:
                    require(
                        row["first_ft_anchor_id"] is None
                        and row["outcome_status"] == "NO_OBSERVED_FT_ANCHOR"
                        and row["observed_xg_at_or_after_ft"] is None
                        and row["xg_to_recorded_end_if_complete"] is None
                        and row["shots_at_or_after_observed_ft_ids"] is None
                        and row["followup_to_recorded_end_complete"] is None,
                        "NO_FT_RETAINED_UNKNOWN_OUTCOME",
                        parent_id=pid,
                    )
                    if actual_ids and len(no_ft_with_shots) < 5:
                        no_ft_with_shots.append(
                            {
                                "variant": variant,
                                "match_id": mid,
                                "parent_id": pid,
                                "shots": actual_ids,
                            }
                        )
                    counts[variant + "_no_ft_parents"] += 1
                else:
                    fi = raw_by_id[ft["observed_contact_event_id"]]["index"]
                    after = [eid for eid in actual_ids if raw_by_id[eid]["index"] >= fi]
                    earlier = [eid for eid in actual_ids if raw_by_id[eid]["index"] < fi]
                    at = [eid for eid in actual_ids if raw_by_id[eid]["index"] == fi]
                    strictly = [eid for eid in actual_ids if raw_by_id[eid]["index"] > fi]
                    for key, want in [
                        ("shots_before_observed_ft_ids", earlier),
                        ("shots_at_or_after_observed_ft_ids", after),
                        ("shots_at_ft_contact_ids", at),
                        ("shots_strictly_after_ft_contact_ids", strictly),
                    ]:
                        require(
                            sorted(row[key]) == sorted(want),
                            "FT_SHOT_TEMPORAL_PARTITION",
                            parent_id=pid,
                            field=key,
                        )
                    xg = sum((Decimal(str(kpis[eid][0]["value"])) for eid in after), Decimal(0))
                    np = sum(
                        (
                            Decimal(str(kpis[eid][0]["value"]))
                            for eid in after
                            if raw_shots[eid]["action"] != "PENALTY_KICK"
                        ),
                        Decimal(0),
                    )
                    require(
                        close_decimal(row["observed_xg_at_or_after_ft"], xg)
                        and close_decimal(row["observed_nonpenalty_xg_at_or_after_ft"], np),
                        "PARENT_OBSERVED_XG_FACT",
                        parent_id=pid,
                    )
                    complete = not p["right_censored"]
                    require(
                        row["followup_to_recorded_end_complete"] == complete
                        and row["right_censored"] == p["right_censored"],
                        "FOLLOWUP_CENSOR_FLAG",
                        parent_id=pid,
                    )
                    if complete:
                        require(
                            close_decimal(row["xg_to_recorded_end_if_complete"], xg)
                            and close_decimal(row["nonpenalty_xg_to_recorded_end_if_complete"], np),
                            "COMPLETE_RECORDED_TOTAL",
                            parent_id=pid,
                        )
                    else:
                        require(
                            row["xg_to_recorded_end_if_complete"] is None
                            and row["nonpenalty_xg_to_recorded_end_if_complete"] is None
                            and row["outcome_status"].endswith("CONTINUATION_UNKNOWN"),
                            "CENSORED_TOTAL_NOT_ZERO_OR_COMPLETE",
                            parent_id=pid,
                        )
                        if after and len(right_censored_with_shots) < 5:
                            right_censored_with_shots.append(
                                {
                                    "variant": variant,
                                    "match_id": mid,
                                    "parent_id": pid,
                                    "observed_xg": str(xg),
                                    "complete_total": None,
                                }
                            )
                    require(
                        row["first_ft_anchor_id"] == ft["anchor_id"]
                        and row["first_box_anchor_id"] == pa[pid]["first_box_anchor_id"],
                        "PARENT_ANCHOR_CONNECTION",
                        parent_id=pid,
                    )
                    audit_projection(
                        row["state_at_first_ft"],
                        ft["observed_contact_event_id"],
                        p["squad_id"],
                        "parent_first_ft",
                    )
                    if earlier and len(shot_before_ft_examples) < 10:
                        shot_before_ft_examples.append(
                            {
                                "variant": variant,
                                "match_id": mid,
                                "parent_id": pid,
                                "first_ft_event_id": ft["observed_contact_event_id"],
                                "first_ft_index": fi,
                                "earlier_shots": [
                                    {
                                        "event_id": eid,
                                        "index": raw_by_id[eid]["index"],
                                        "start": raw_by_id[eid].get("start"),
                                        "xg": kpis[eid][0]["value"],
                                    }
                                    for eid in earlier
                                ],
                                "at_or_after_shot_ids": after,
                                "parent_observed_xg_at_or_after_ft": str(xg),
                            }
                        )
                    if at and len(shot_at_ft_examples) < 5:
                        shot_at_ft_examples.append(
                            {
                                "variant": variant,
                                "match_id": mid,
                                "parent_id": pid,
                                "at": at,
                                "strict_after": strictly,
                            }
                        )
                    counts[variant + "_ft_parents"] += 1
                first_state = row["state_at_first_ft"]
                key = (
                    variant,
                    str(mid),
                    str(p["squad_id"]),
                    pa[pid]["first_ft_source"] or "NO_FT",
                    pa[pid]["first_ft_phase"] or "NO_FT",
                    str(pa[pid]["first_ft_has_set_piece_id"]),
                    first_state["score_state"] if first_state else "NO_FT",
                    str(first_state["score_difference"]) if first_state else "NO_FT",
                    str(first_state["player_difference"]) if first_state else "NO_FT",
                    str(p["left_censored"]),
                    str(p["right_censored"]),
                    row["outcome_status"],
                )
                groups_coverage[key] += 1
            require(
                len(assigned_shots) == len(raw_shots)
                and len(set(assigned_shots)) == len(raw_shots)
                and set(assigned_shots) == set(raw_shots),
                "VARIANT_SHOT_CONSERVATION",
                match_id=mid,
                variant=variant,
            )
            for a in anchors.values():
                eid = a["observed_contact_event_id"]
                saved = anchor_state[a["anchor_id"]]
                p = parents[a["parent_id"]]
                require(
                    saved["state_timing"] == "BEFORE_ANCHOR_EVENT"
                    and saved["state_reference_event_id"] == eid
                    and saved["state_reference_index"] == raw_by_id[eid]["index"]
                    and saved["parent_id"] == p["parent_id"],
                    "ANCHOR_REFERENCE_BEFORE_EVENT",
                    anchor_id=a["anchor_id"],
                )
                audit_projection(saved["state_before_contact"], eid, p["squad_id"], "anchor")
                iv = saved["carry_interval_state"]
                if a["carry_evidence_event_id"] is not None:
                    lo = exact_time(raw_by_id[a["carry_evidence_event_id"]])
                    hi = exact_time(raw_by_id[eid])
                    overlaps = [
                        u
                        for u in state_audit["unknown_manpower_intervals"]
                        if u["match_id"] == mid
                        and Decimal(str(u["start_raw_time"])) <= hi
                        and (u["end_raw_time"] is None or Decimal(str(u["end_raw_time"])) >= lo)
                    ]
                    require(
                        iv["unknown_lineup_intervals"] == overlaps,
                        "WHOLE_CARRY_INTERVAL_LINEUP_UNCERTAINTY",
                        anchor_id=a["anchor_id"],
                        expected=overlaps,
                        actual=iv["unknown_lineup_intervals"],
                    )
                    if overlaps:
                        require(
                            iv["state_ambiguous_within_interval"] is True,
                            "CARRY_INTERVAL_INTERNAL_UNCERTAINTY_FLAG",
                            anchor_id=a["anchor_id"],
                        )
                        counts["carry_intervals_intersecting_unknown_lineup"] += 1
                        interior = [
                            u
                            for u in overlaps
                            if lo < Decimal(str(u["start_raw_time"]))
                            and u["end_raw_time"] is not None
                            and Decimal(str(u["end_raw_time"])) < hi
                        ]
                        if interior and len(interval_internal_unknown) < 10:
                            interval_internal_unknown.append(
                                {
                                    "variant": variant,
                                    "anchor_id": a["anchor_id"],
                                    "carry_start": str(lo),
                                    "contact_end": str(hi),
                                    "internal_unknown": interior,
                                    "endpoint_prior_states_agree": iv[
                                        "endpoint_prior_states_agree"
                                    ],
                                    "ambiguous": iv["state_ambiguous_within_interval"],
                                }
                            )
                    counts[variant + "_carry_state_intervals"] += 1
                else:
                    require(
                        iv["kind"] == "POINT_OBSERVATION"
                        and iv["state_ambiguous_within_interval"] is None,
                        "POINT_STATE_NOT_INTERVAL",
                        anchor_id=a["anchor_id"],
                    )
            for shot in shots:
                eid = shot["shot_id"]
                link = shot["representation_links"][variant]
                assignment_row = assignment[eid]
                require(
                    link["parent_id"] == assignment_row["parent_id"]
                    and link["chain_id"] == assignment_row["chain_id"],
                    "SHOT_VARIANT_LINK",
                    shot_id=eid,
                    variant=variant,
                )
            counts[variant + "_parents"] += len(parents)
            counts[variant + "_anchors"] += len(anchors)
        counts["matches"] += 1
        counts["shots"] += len(shots)
    csv_coverage = Counter()
    with (JOIN / "coverage_by_match_team_source_phase_state.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        for row in csv.DictReader(stream):
            key = tuple(
                row[k]
                for k in [
                    "variant",
                    "match_id",
                    "squad_id",
                    "first_ft_source",
                    "first_ft_phase",
                    "first_ft_has_set_piece_id",
                    "score_state",
                    "score_difference",
                    "player_difference",
                    "left_censored",
                    "right_censored",
                    "outcome_status",
                ]
            )
            csv_coverage[key] += int(row["parents"])
    require(
        csv_coverage == groups_coverage,
        "COVERAGE_CSV_EXACT_GROUPS",
        expected_total=sum(groups_coverage.values()),
        actual_total=sum(csv_coverage.values()),
    )
    require(
        counts["matches"] == 306 and counts["shots"] == len(all_shots) == 8069,
        "FULL_DATASET_CARDINALITY",
        matches=counts["matches"],
        shots=counts["shots"],
        unique_shots=len(all_shots),
    )
    require(
        Decimal(summary["unique_shot_xg_sum_accounting_only"]) == xg_sum,
        "UNIQUE_SHOT_XG_SUM",
        expected=str(xg_sum),
        actual=summary["unique_shot_xg_sum_accounting_only"],
    )
    for variant in ["primary", "sensitivity"]:
        require(
            counts[variant + "_parents"] == summary["totals"][variant + "_parents"],
            "SUMMARY_PARENT_TOTAL",
            variant=variant,
        )
        counts[variant + "_coverage_csv_parents"] = sum(
            n for k, n in csv_coverage.items() if k[0] == variant
        )
    counts["unique_shots"] = len(all_shots)
    report = {
        "date": "2026-11-24",
        "audit": "saved-table independent audit; production builder is not imported",
        "counts": dict(counts),
        "unique_shot_xg_sum_accounting_only": str(xg_sum),
        "passed": not counts["failed_checks"],
        "issues": issues,
        "examples": {
            "unknown_lineup_wholly_inside_carry_interval": interval_internal_unknown,
            "right_censored_with_observed_shot_facts": right_censored_with_shots,
            "no_ft_parent_with_retained_shots": no_ft_with_shots,
            "shot_before_first_observed_ft_excluded_from_post_ft_xg": shot_before_ft_examples,
            "shot_at_ft_distinct_from_strictly_after": shot_at_ft_examples,
        },
        "interpretation": "Checks validate joins and accounting only; eligibility, features, tokens and mining remain unfrozen.",
    }
    AUDIT.mkdir(parents=True, exist_ok=True)
    (AUDIT / "analysis_join_post_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# 分析联接独立后验审计",
        "",
        f"结果：{'通过' if report['passed'] else '未通过'}；{counts['checks']:,}次独立核对，{counts['failed_checks']:,}项失败。",
        "",
        "不导入生产构建器。以原始事件和KPI82独立核验每脚射门；从原始GOAL/OWN_GOAL按事件顺序重建before比分；结合保存的state、parent、arrival表检查两种分段口径。",
        "",
        f"覆盖{counts['matches']}场、{counts['shots']}条唯一SHOT；primary父级{counts['primary_parents']:,}，sensitivity父级{counts['sensitivity_parents']:,}。",
        "",
        "核对内容：SHOT/KPI82一对一；双口径parent与chain归属；anchor事件之前的比分/人数与parent视角；carry整个闭区间与lineup未知区间相交；已观察xG与右删失完整总量分开；首次FT同时射门与严格后续射门分开；所有无FT父级保留；覆盖CSV逐组与总量守恒。",
        "",
        f"carry与lineup未知区间相交{counts['carry_intervals_intersecting_unknown_lineup']}次（含两口径）。完整位于carry内部的未知区间反例数={len(interval_internal_unknown)}（最多列10例）。",
        "",
        "本审计不确定主样本资格，不构建行为特征或token，不进行挖掘。",
    ]
    if issues:
        lines += ["", "失败详情见同名JSON。"]
    (AUDIT / "analysis_join_post_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"passed": report["passed"], "counts": dict(counts), "issues": issues[:10]},
            ensure_ascii=False,
            indent=2,
        )
    )
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
