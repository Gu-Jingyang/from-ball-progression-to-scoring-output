#!/usr/bin/env python3
"""Describe frozen ordered paths' later depth/contact/shot facts, without refitting.

Run --prepare-only first. The separately saved protocol precedes this run's
new aggregations. This post hoc module retains the original parent x pattern
first completion and the original local x episode observation boundary.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import html
import itertools
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from build_behavior_tokens import semantic_token

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs/depth_followup_v1"
REPORT = BASE.parent / "成果报告/13_横向至纵深后续分析.html"
DEPTHS = ["OWN_BOX", "FIRST_THIRD", "MIDDLE_THIRD", "FINAL_THIRD", "OPPONENT_BOX"]
RANK = {s: i for i, s in enumerate(DEPTHS)}
HANDLING = {"PASS", "RECEPTION", "DRIBBLE", "SHOT", "GK_CATCH"}
REGAIN = {"INTERCEPTION", "LOOSE_BALL_REGAIN", "GROUND_DUEL"}
BRANCHES = [
    "CROSS_TIER_FORWARD",
    "SAME_TIER_FORWARD",
    "SAME_TIER_LATERAL",
    "SAME_TIER_STATIONARY",
    "RECYCLE_OR_BACKWARD",
    "UNKNOWN_ACTION_GEOMETRY",
    "NO_NEXT_PROGRESS_COMPLETE",
    "NO_NEXT_PROGRESS_INCOMPLETE",
]
LABELS = {
    "CROSS_TIER_FORWARD": "跨纵深向前",
    "SAME_TIER_FORWARD": "同层向前",
    "SAME_TIER_LATERAL": "同层横向",
    "SAME_TIER_STATIONARY": "同层静止",
    "RECYCLE_OR_BACKWARD": "回收／向后",
    "UNKNOWN_ACTION_GEOMETRY": "动作几何未知",
    "NO_NEXT_PROGRESS_COMPLETE": "无下一推进·完整结束",
    "NO_NEXT_PROGRESS_INCOMPLETE": "无下一推进·观测不全",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def save_rows(path, data):
    with path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as f:
            for row in data:
                f.write(
                    (
                        json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                        + "\n"
                    ).encode()
                )


def save_csv(path, data):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sem_parts(token):
    p = token.split("|")
    return {
        "form": p[0],
        "direction": p[1],
        "start_depth": p[3] if len(p) == 6 else p[2],
        "end_depth": p[-1],
    }


def focus(pattern):
    parts = [sem_parts(t) for t in pattern["token_strings"]]
    return all(p["direction"] == "LATERAL" and p["start_depth"] == p["end_depth"] for p in parts)


def protocol():
    registry = read(BASE / "outputs/football_diagnostics_v1/all48_alias_registry.json")
    ps = [p for p in registry if p["method"] == "prefixspan"]
    paths = [
        "outputs/football_diagnostics_v1/all48_alias_registry.json",
        "outputs/opportunity_state_v1/first_completion_opportunity_ledger.jsonl.gz",
        "outputs/preprocessing_v1/episode_first_ft.jsonl.gz",
        "outputs/representation_v0_1/standard_action.jsonl.gz",
        "outputs/analysis_join_v0_1/shot_outcome.jsonl.gz",
        "outputs/temporal_recheck_v1/audit/temporal_acceptance_gate.json",
        "outputs/joint_pattern_freeze_v2/joint_pattern_interpretation_freeze_v2.json",
    ]
    return {
        "version": "depth_followup_v1.0",
        "date": "2026-11-25",
        "status": "POST_HOC_DESCRIPTIVE_SUPPLEMENT_NOT_NEW_INDEPENDENT_VALIDATION",
        "new_aggregation_read_during_preparation": False,
        "frozen_inputs": {p: {"sha256": sha(BASE / p)} for p in paths},
        "all24_ordered_patterns": [
            {
                k: p[k]
                for k in (
                    "alias",
                    "pattern_id",
                    "representation",
                    "interpretation_class",
                    "token_strings",
                )
            }
            for p in ps
        ],
        "focus_rule": "all pattern tokens direction LATERAL and start_depth=end_depth; split by completion depth and representation",
        "focus_aliases": [p["alias"] for p in ps if focus(p)],
        "pattern_selection_uses_xg_or_followup": False,
        "anchor": "existing primary parent x pattern first completion FINAL_ACTION_ONSET, not physical receipt",
        "window": "original same-local x episode intersection only; strict raw index after completion, nonnegative exact decimal time",
        "next_progression": "first later original PASS/DRIBBLE; intervening original events and exact elapsed time retained; no new gap bridge",
        "depth_branch_priority": "positive supplied endpoint depth delta; negative delta or BACKWARD; same-tier geometric FORWARD/LATERAL/STATIONARY; unknown; no-next split by original completeness",
        "supply_endpoints": "attempted supplied endpoint only, never inferred reception or actual contact",
        "observed_contact": {
            "handling_types": sorted(HANDLING),
            "confirmed_regain_types": sorted(REGAIN),
            "regain_requirement": "candidate_start_confirmed_by points to parent own_handling_ids",
            "location": "recorded action START only; evidence action type retained; PASS/DRIBBLE start is observed handling, not inferred reception",
            "relation": "own/opponent/unknown squad; opponent beyond local is terminal context only",
            "pass_links": "original strict link status retained; matched contact split inside/outside local; unknown never failure",
        },
        "later_depth": "first later observed own handling/confirmed regain at depth above completion START tier; also first later BOX contact",
        "shots": "same original strictly later unique SHOT facts and pre-shot xG, positions from actual SHOT start; no goal efficiency",
        "group_union": "per split x representation x focus completion depth, choose earliest completion per parent; tie alias lexicographic; union not sum of overlapping patterns",
        "all_pattern_rows": "separate rows overlap and must not be summed; fine/coarse rows not independent",
        "sparse": {
            "min_anchors_for_rate_interpretation": 100,
            "min_matches": 5,
            "below": "counts and coverage only",
        },
        "case_selection": "earliest chronological anchor within predefined categories, no xG selection; complete and unknown counterexamples where present",
        "inference": "descriptive observed sequence continuation, no causal path effect/optimal choice/training benefit; no fitting, rematching, vocabulary additions or new window",
    }


def seconds(a):
    return Decimal(str(a["raw_clock"]["gameTimeInSec"])) - (
        Decimal(10000) if a["period_id"] == 2 else Decimal(0)
    )


def point(a, field="start_raw_and_adjusted"):
    p = a.get(field) or {}
    return {"depth": p.get("pitchPosition"), "lane": p.get("lane"), "xy": p.get("adjCoordinates")}


def compact(a, own):
    return {
        "event_id": a["event_id"],
        "raw_index": a["index"],
        "action_type": a["action_type"],
        "action": a["action"],
        "raw_clock": a["raw_clock"],
        "squad_id": a.get("squad_id"),
        "team_relation": "OWN"
        if a.get("squad_id") == own
        else "UNKNOWN"
        if a.get("squad_id") is None
        else "OPPONENT",
        "evidence": "OBSERVED_HANDLING_START"
        if a["action_type"] in HANDLING
        else "REGAIN_START_WITH_CONFIRMATION_FIELD"
        if a["action_type"] in REGAIN
        else "EXCLUDED_BOUNDARY_CONTEXT_NOT_HANDLING",
        "start": point(a),
        "supplied_end_not_reception": point(a, "end_raw_and_adjusted"),
    }


def contact(a, ep):
    return (
        a["action_type"] in HANDLING
        or a["action_type"] in REGAIN
        and a.get("candidate_start_confirmed_by") in set(ep["parent_scope"]["own_handling_ids"])
    )


def link(a, local_ids, actions):
    if a["action_type"] != "PASS":
        return {
            "status": "NOT_PASS_NOT_APPLICABLE",
            "linked_contact_scope": "NOT_APPLICABLE",
            "actual_contact": None,
        }
    raw = a.get("pass_contact_link") or {}
    eid = raw.get("linked_contact_event_id")
    c = actions.get(eid)
    return {
        "status": raw.get("status", "UNKNOWN_NO_LINK_RECORD"),
        "linked_contact_scope": "INSIDE_ORIGINAL_LOCAL_EPISODE"
        if eid in local_ids
        else "OUTSIDE_WINDOW_CONTEXT_ONLY"
        if eid
        else "UNKNOWN_OR_UNMATCHED",
        "actual_contact": compact(c, a["squad_id"]) if c else None,
        "unknown_is_failure": False,
    }


def progression_branch(a, complete):
    if a is None:
        return "NO_NEXT_PROGRESS_COMPLETE" if complete else "NO_NEXT_PROGRESS_INCOMPLETE"
    s = semantic_token(a)
    delta, direction = s["depth_delta_steps"], s["direction"]
    if delta is None or direction is None:
        return "UNKNOWN_ACTION_GEOMETRY"
    if delta > 0:
        return "CROSS_TIER_FORWARD"
    if delta < 0 or direction == "BACKWARD":
        return "RECYCLE_OR_BACKWARD"
    return {
        "FORWARD": "SAME_TIER_FORWARD",
        "LATERAL": "SAME_TIER_LATERAL",
        "STATIONARY": "SAME_TIER_STATIONARY",
    }.get(direction, "UNKNOWN_ACTION_GEOMETRY")


def process(anchor, ep, actions, shots, pattern):
    ci = anchor["completion_raw_index"]
    a = actions[anchor["completion_event_id"]]
    assert a["index"] == ci and a["action_type"] in {"PASS", "DRIBBLE"}
    (ref,) = [r for r in ep["local_chain_refs"] if r["chain_id"] == anchor["chain_id"]]
    local_ids = set(ref["event_ids"])
    assert a["event_id"] in local_ids
    assert all(ep[k] == anchor[k] for k in ("parent_id", "episode_id", "match_id", "squad_id"))
    later = [actions[i] for i in ref["event_ids"] if actions[i]["index"] > ci]
    assert all(r["period_id"] == a["period_id"] and seconds(r) >= seconds(a) for r in later)
    later_p = [r for r in later if r["action_type"] in {"PASS", "DRIBBLE"}]
    nxt = later_p[0] if later_p else None
    contacts = [r for r in later if contact(r, ep)]
    own_contacts = [r for r in contacts if r["squad_id"] == ep["squad_id"]]
    after_next = [r for r in contacts if nxt and r["index"] > nxt["index"]]
    base_rank = RANK.get(point(a)["depth"])
    deeper = [
        r
        for r in own_contacts
        if base_rank is not None and RANK.get(point(r)["depth"], -1) > base_rank
    ]
    boxes = [r for r in own_contacts if point(r)["depth"] == "OPPONENT_BOX"]
    shot_ids = [r["event_id"] for r in later if r["action_type"] == "SHOT"]
    assert shot_ids == anchor["shot_ids_strictly_after_completion"]
    sf = []
    for sid in shot_ids:
        s = shots[sid]
        assert s["squad_id"] == ep["squad_id"] and s["period_id"] == ep["period_id"]
        sf.append(
            {
                "shot_id": sid,
                "raw_index": s["index"],
                "start": point(s),
                "xg_pre_shot": s["xg_pre_shot"],
                "is_penalty": s["is_penalty"],
            }
        )
    missing_region = any(point(r)["depth"] not in RANK for r in own_contacts)
    first_contact = contacts[0] if contacts else None
    first_after_next = after_next[0] if after_next else None
    complete = anchor["local_followup_complete"]
    end_status = "COMPLETE_DEFINED_LOCAL_END" if complete else "INCOMPLETE_LOCAL_OBSERVATION"
    if first_contact:
        contact_status = (
            first_contact["action_type"]
            + ":"
            + (
                "OWN"
                if first_contact["squad_id"] == ep["squad_id"]
                else "OPPONENT"
                if first_contact.get("squad_id")
                else "UNKNOWN_TEAM"
            )
        )
    else:
        contact_status = "NO_LATER_CONTACT_COMPLETE" if complete else "NO_LATER_CONTACT_INCOMPLETE"
    terminal = actions.get(ep["parent_scope"].get("boundary_event_id"))
    # The first excluded raw event explains an endpoint; never join it as later observation.
    max_index = ref["indices"][-1]
    next_raw = next((r for r in actions.values() if r["index"] == max_index + 1), None)
    stage_index = nxt["index"] if nxt else ci
    stage_contacts = [r for r in contacts if r["index"] > stage_index]
    stage_own = [r for r in stage_contacts if r["squad_id"] == ep["squad_id"]]
    stage_deeper = [
        r
        for r in stage_own
        if base_rank is not None and RANK.get(point(r)["depth"], -1) > base_rank
    ]
    stage_boxes = [r for r in stage_own if point(r)["depth"] == "OPPONENT_BOX"]
    stage_unknown = any(point(r)["depth"] not in RANK for r in stage_own)

    def relative_to_next(event):
        if event is None:
            return "NO_OBSERVED_CONTACT"
        if nxt is None:
            return "NO_NEXT_PROGRESS_ANCHOR_RELATIVE_ONLY"
        return (
            "BEFORE_NEXT"
            if event["index"] < nxt["index"]
            else "AT_NEXT_START"
            if event["index"] == nxt["index"]
            else "STRICTLY_AFTER_NEXT"
        )

    stage = {
        "entry": "NEXT_PROGRESSION_START" if nxt else "COMPLETION_START_NO_NEXT_PROGRESSION",
        "stage_event_id": nxt["event_id"] if nxt else a["event_id"],
        "stage_raw_index": stage_index,
        "actual_contact": compact(stage_contacts[0], ep["squad_id"]) if stage_contacts else None,
        "actual_deeper_contact": compact(stage_deeper[0], ep["squad_id"]) if stage_deeper else None,
        "actual_BOX_contact": compact(stage_boxes[0], ep["squad_id"]) if stage_boxes else None,
        "deeper_observation_status": "OBSERVED_DEEPER_CONTACT"
        if stage_deeper
        else "UNKNOWN_REGION_OR_INCOMPLETE"
        if stage_unknown or not complete
        else "COMPLETE_NO_OBSERVED_DEEPER_CONTACT",
        "BOX_observation_status": "OBSERVED_BOX"
        if stage_boxes
        else "UNKNOWN_REGION_OR_INCOMPLETE"
        if stage_unknown or not complete
        else "COMPLETE_NO_OBSERVED_LATER_BOX",
        "depth_reference": "ORIGINAL_COMPLETION_START_TIER",
        "later_shots": [s for s in sf if s["raw_index"] > stage_index],
        "first_deeper_contact_is_SHOT": bool(
            stage_deeper and stage_deeper[0]["action_type"] == "SHOT"
        ),
        "first_BOX_contact_is_SHOT": bool(stage_boxes and stage_boxes[0]["action_type"] == "SHOT"),
    }
    return {
        "split": anchor["split"],
        "alias": pattern["alias"],
        "pattern_id": anchor["pattern_id"],
        "representation": pattern["representation"],
        "interpretation_class": pattern["interpretation_class"],
        "pure_lateral_same_tier_focus": focus(pattern),
        **{
            k: anchor[k]
            for k in (
                "match_id",
                "squad_id",
                "parent_id",
                "episode_id",
                "chain_id",
                "transaction_id",
                "completion_event_id",
                "completion_raw_index",
            )
        },
        "completion_start_depth": point(a)["depth"],
        "completion_start": point(a),
        "completion_action": compact(a, ep["squad_id"]),
        "completion_pass_link": link(a, local_ids, actions),
        "local_followup_complete": complete,
        "end_status": end_status,
        "raw_chain_end_reason": anchor["raw_chain_end_reason"],
        "terminal_unknown_reasons": ref.get("terminal_unknown_reasons", []),
        "local_last_index": max_index,
        "remaining_local_seconds": anchor["remaining_observed_local_seconds"],
        "next_progression": compact(nxt, ep["squad_id"]) if nxt else None,
        "next_progression_semantics": semantic_token(nxt) if nxt else None,
        "next_progression_branch": progression_branch(nxt, complete),
        "next_progression_elapsed_seconds_decimal": str(seconds(nxt) - seconds(a)) if nxt else None,
        "intervening_original_events": [
            r["event_id"] for r in later if nxt and r["index"] < nxt["index"]
        ],
        "next_progression_pass_link": link(nxt, local_ids, actions) if nxt else None,
        "first_later_observed_contact": compact(first_contact, ep["squad_id"])
        if first_contact
        else None,
        "first_later_contact_status": contact_status,
        "first_contact_after_next_progression": compact(first_after_next, ep["squad_id"])
        if first_after_next
        else None,
        "own_actual_contact_depths": [point(r)["depth"] for r in own_contacts],
        "first_actual_deeper_contact": compact(deeper[0], ep["squad_id"]) if deeper else None,
        "actual_deeper_status": "OBSERVED_DEEPER_CONTACT"
        if deeper
        else "UNKNOWN_REGION_OR_INCOMPLETE"
        if missing_region or not complete
        else "COMPLETE_NO_DEEPER_CONTACT",
        "first_later_BOX_contact": compact(boxes[0], ep["squad_id"]) if boxes else None,
        "completion_first_contact_relative_to_next": relative_to_next(first_contact),
        "completion_first_deeper_relative_to_next": relative_to_next(deeper[0] if deeper else None),
        "completion_first_BOX_relative_to_next": relative_to_next(boxes[0] if boxes else None),
        "completion_first_deeper_proof_is_SHOT": bool(
            deeper and deeper[0]["action_type"] == "SHOT"
        ),
        "completion_first_BOX_proof_is_SHOT": bool(boxes and boxes[0]["action_type"] == "SHOT"),
        "strict_stage_followup": stage,
        "observed_later_BOX_status": "OBSERVED_BOX"
        if boxes
        else "UNKNOWN_REGION_OR_INCOMPLETE"
        if missing_region or not complete
        else "COMPLETE_NO_LATER_BOX",
        "later_shots": sf,
        "observed_shot_count": len(sf),
        "observed_nonpenalty_xg_sum": sum(s["xg_pre_shot"] for s in sf if not s["is_penalty"]),
        "first_excluded_raw_event_context_only": compact(next_raw, ep["squad_id"])
        if next_raw
        else None,
        "parent_boundary_context_only": compact(terminal, ep["squad_id"]) if terminal else None,
        "excluded_event_never_used_as_followup": True,
    }


def summarize(data, identity):
    n = len(data)
    c = Counter(r["next_progression_branch"] for r in data)
    complete = [r for r in data if r["local_followup_complete"]]
    shots = {s["shot_id"]: s for r in data for s in r["later_shots"]}
    npshots = [s for s in shots.values() if not s["is_penalty"]]
    matches = len({r["match_id"] for r in data})
    out = {
        **identity,
        "anchors": n,
        "parents": len({r["parent_id"] for r in data}),
        "episodes": len({r["episode_id"] for r in data}),
        "matches": matches,
        "complete_anchors": len(complete),
        "incomplete_anchors": n - len(complete),
        "interpretation_eligible": n >= 100 and matches >= 5,
        "next_progression_observed": sum(r["next_progression"] is not None for r in data),
        "actual_deeper_observed": sum(r["first_actual_deeper_contact"] is not None for r in data),
        "deeper_unknown": sum(
            r["actual_deeper_status"] == "UNKNOWN_REGION_OR_INCOMPLETE" for r in data
        ),
        "later_BOX_observed": sum(r["first_later_BOX_contact"] is not None for r in data),
        "BOX_unknown": sum(
            r["observed_later_BOX_status"] == "UNKNOWN_REGION_OR_INCOMPLETE" for r in data
        ),
        "observed_any_shot_anchors": sum(bool(r["later_shots"]) for r in data),
        "complete_any_shot_anchors": sum(bool(r["later_shots"]) for r in complete),
        "unique_later_shots": len(shots),
        "unique_later_nonpenalty_xg_sum": sum(
            s["xg_pre_shot"] for s in shots.values() if not s["is_penalty"]
        ),
        "unique_later_nonpenalty_shots": len(npshots),
        "conditional_nonpenalty_xg_mean": sum(s["xg_pre_shot"] for s in npshots) / len(npshots)
        if npshots
        else None,
        "shot_BOX": sum(s["start"]["depth"] == "OPPONENT_BOX" for s in shots.values()),
        "shot_OUTSIDE_BOX": sum(
            s["start"]["depth"] in RANK and s["start"]["depth"] != "OPPONENT_BOX"
            for s in shots.values()
        ),
        "shot_UNKNOWN_REGION": sum(s["start"]["depth"] not in RANK for s in shots.values()),
    }
    out.update({b: c[b] for b in BRANCHES})
    assert sum(c.values()) == n
    return out


def tabulate(ledger, keys):
    groups = defaultdict(list)
    for r in ledger:
        groups[tuple(r[k] for k in keys)].append(r)
    return [summarize(groups[k], dict(zip(keys, k))) for k in sorted(groups)]


def shot_disposition(r):
    if not r["later_shots"]:
        return (
            "NO_OBSERVED_SHOT_COMPLETE"
            if r["local_followup_complete"]
            else "NO_OBSERVED_SHOT_INCOMPLETE"
        )
    depths = [s["start"]["depth"] for s in r["later_shots"]]
    if any(d not in RANK for d in depths):
        return "UNKNOWN_SHOT_REGION"
    box = any(d == "OPPONENT_BOX" for d in depths)
    outside = any(d != "OPPONENT_BOX" for d in depths)
    return "MIXED_BOX_AND_OUTSIDE" if box and outside else "BOX_ONLY" if box else "OUTSIDE_BOX_ONLY"


def joint_row(r):
    st = r["strict_stage_followup"]
    c = st["actual_contact"]
    fake = {**r, "later_shots": st["later_shots"]}
    return {
        **r,
        "joint_stage_entry": st["entry"],
        "later_shots": st["later_shots"],
        "first_later_observed_contact_relation": c["team_relation"]
        if c
        else "NONE_COMPLETE"
        if r["local_followup_complete"]
        else "NONE_INCOMPLETE",
        "first_later_observed_contact_type": c["action_type"] if c else "NONE",
        "first_later_observed_contact_depth": (c["start"]["depth"] or "UNKNOWN") if c else "NONE",
        "first_actual_deeper_contact": st["actual_deeper_contact"],
        "first_later_BOX_contact": st["actual_BOX_contact"],
        "actual_deeper_status": st["deeper_observation_status"],
        "observed_later_BOX_status": st["BOX_observation_status"],
        "deeper_observation_status": st["deeper_observation_status"],
        "BOX_observation_status": st["BOX_observation_status"],
        "deeper_proof_is_SHOT": st["first_deeper_contact_is_SHOT"],
        "BOX_proof_is_SHOT": st["first_BOX_contact_is_SHOT"],
        "shot_location_disposition": shot_disposition(fake),
    }


def joint_tables(out, union):
    spec = read(out / "additive_table_spec.json")
    assert spec["anchor_window_patterns_denominators_changed"] is False
    data = [joint_row(r) for r in union]
    full = tabulate(data, spec["full_joint_grouping"])
    compact = tabulate(data, spec["compact_joint_grouping"])
    save_csv(out / "horizontal_focus_joint_full.csv", full)
    save_csv(out / "horizontal_focus_joint_compact.csv", compact)
    tests = []
    for source in tabulate(union, ["split", "representation", "completion_start_depth"]):
        key = tuple(source[k] for k in ("split", "representation", "completion_start_depth"))
        for name, table in [("full", full), ("compact", compact)]:
            chosen = [
                r
                for r in table
                if tuple(r[k] for k in ("split", "representation", "completion_start_depth")) == key
            ]
            tests.append(
                {
                    "split": key[0],
                    "representation": key[1],
                    "completion_start_depth": key[2],
                    "joint_table": name,
                    "source_anchors": source["anchors"],
                    "joint_endpoint_anchor_sum": sum(r["anchors"] for r in chosen),
                    "status": "PASS"
                    if sum(r["anchors"] for r in chosen) == source["anchors"]
                    else "FAIL",
                }
            )
    save_csv(out / "joint_denominator_reconciliation.csv", tests)
    assert all(r["status"] == "PASS" for r in tests)
    return full, compact


def shot_locations(data, keys):
    facts = defaultdict(dict)
    for r in data:
        for s in r["later_shots"]:
            key = tuple(r[k] for k in keys) + (
                s["start"]["depth"] or "UNKNOWN",
                s["start"]["lane"] or "UNKNOWN",
            )
            facts[key][s["shot_id"]] = s
    result = []
    for k, ss in sorted(facts.items()):
        np = [s["xg_pre_shot"] for s in ss.values() if not s["is_penalty"]]
        result.append(
            {
                **dict(zip(keys + ["actual_shot_start_depth", "actual_shot_start_lane"], k)),
                "unique_shots": len(ss),
                "unique_nonpenalty_shots": len(np),
                "nonpenalty_xg_sum": sum(np),
                "conditional_nonpenalty_xg_mean": sum(np) / len(np) if np else None,
            }
        )
    return result


def run(out):
    p = read(out / "analysis_protocol.json")
    assert p == protocol(), "Prepared protocol or a frozen input changed"
    patterns = {r["pattern_id"]: r for r in p["all24_ordered_patterns"]}
    anchors = defaultdict(list)
    for r in rows(
        BASE / "outputs/opportunity_state_v1/first_completion_opportunity_ledger.jsonl.gz"
    ):
        if r["method"] == "prefixspan":
            anchors[r["match_id"]].append(r)
    wanted_eps = {r["episode_id"] for rs in anchors.values() for r in rs}
    episodes = {
        r["episode_id"]: r
        for r in rows(BASE / "outputs/preprocessing_v1/episode_first_ft.jsonl.gz")
        if r["episode_id"] in wanted_eps
    }
    shots = {
        r["shot_id"]: r for r in rows(BASE / "outputs/analysis_join_v0_1/shot_outcome.jsonl.gz")
    }
    ledger = []
    for mid, group in itertools.groupby(
        rows(BASE / "outputs/representation_v0_1/standard_action.jsonl.gz"), lambda r: r["match_id"]
    ):
        actions = {r["event_id"]: r for r in group}
        for a in anchors[mid]:
            ledger.append(
                process(a, episodes[a["episode_id"]], actions, shots, patterns[a["pattern_id"]])
            )
    assert len(ledger) == sum(map(len, anchors.values()))
    assert len({(r["split"], r["parent_id"], r["pattern_id"]) for r in ledger}) == len(ledger)
    ledger.sort(key=lambda r: (r["split"], r["alias"], r["match_id"], r["completion_raw_index"]))
    save_rows(out / "all24_anchor_followup_ledger.jsonl.gz", ledger)
    table = tabulate(
        ledger,
        [
            "split",
            "alias",
            "representation",
            "interpretation_class",
            "pure_lateral_same_tier_focus",
            "completion_start_depth",
        ],
    )
    save_csv(out / "all24_followup_summary.csv", table)
    branches = tabulate(ledger, ["split", "alias", "next_progression_branch"])
    save_csv(out / "all24_next_branch_outcomes.csv", branches)
    contact_table = []
    for field in ("first_later_observed_contact", "first_contact_after_next_progression"):
        counts = Counter(
            (
                r["split"],
                r["alias"],
                (r[field] or {}).get("team_relation", "NO_CONTACT"),
                (r[field] or {}).get("action_type", "NONE"),
                (((r[field] or {}).get("start") or {}).get("depth") or "UNKNOWN_OR_NONE"),
            )
            for r in ledger
        )
        contact_table.extend(
            {
                "contact_stage": field,
                "split": k[0],
                "alias": k[1],
                "team_relation": k[2],
                "evidence_action_type": k[3],
                "actual_start_depth": k[4],
                "anchors": n,
            }
            for k, n in sorted(counts.items())
        )
    save_csv(out / "actual_contact_regions.csv", contact_table)
    link_table = []
    for field in ("completion_pass_link", "next_progression_pass_link"):
        c = Counter(
            (
                r["split"],
                r["alias"],
                (r.get(field) or {}).get("status", "NO_NEXT_PROGRESSION"),
                (r.get(field) or {}).get("linked_contact_scope", "NOT_APPLICABLE"),
            )
            for r in ledger
        )
        link_table.extend(
            {
                "stage": field,
                "split": k[0],
                "alias": k[1],
                "strict_link_status": k[2],
                "contact_scope": k[3],
                "anchors": n,
            }
            for k, n in sorted(c.items())
        )
    save_csv(out / "strict_pass_link_coverage.csv", link_table)
    form_links = Counter()
    for r in ledger:
        for stage, actionfield, linkfield in [
            ("completion", "completion_action", "completion_pass_link"),
            ("next_progression", "next_progression", "next_progression_pass_link"),
        ]:
            a = r[actionfield]
            if a and a["action_type"] == "PASS":
                li = r[linkfield]
                form_links[
                    (
                        r["split"],
                        r["alias"],
                        stage,
                        a["action"],
                        li["status"],
                        li["linked_contact_scope"],
                    )
                ] += 1
    save_csv(
        out / "strict_pass_links_by_supply_action.csv",
        [
            {
                "split": k[0],
                "alias": k[1],
                "stage": k[2],
                "raw_pass_action": k[3],
                "strict_link_status": k[4],
                "contact_scope": k[5],
                "anchors": n,
            }
            for k, n in sorted(form_links.items())
        ],
    )
    union_groups = defaultdict(list)
    for r in ledger:
        if r["pure_lateral_same_tier_focus"]:
            union_groups[
                (r["split"], r["representation"], r["completion_start_depth"], r["parent_id"])
            ].append(r)
    union = []
    for k, rs in sorted(union_groups.items()):
        selected = min(rs, key=lambda r: (r["completion_raw_index"], r["alias"]))
        union.append(
            {
                **selected,
                "focus_overlapping_aliases": sorted({r["alias"] for r in rs}),
                "focus_union_anchor_choice": "EARLIEST_PARENT_COMPLETION_THEN_ALIAS",
            }
        )
    save_rows(out / "horizontal_focus_parent_union.jsonl.gz", union)
    union_table = tabulate(union, ["split", "representation", "completion_start_depth"])
    save_csv(out / "horizontal_focus_union_summary.csv", union_table)
    union_branch = tabulate(
        union, ["split", "representation", "completion_start_depth", "next_progression_branch"]
    )
    save_csv(out / "horizontal_focus_union_branches.csv", union_branch)
    cross_group = []
    timing = []
    for split in ("development", "validation"):
        for representation in ("fine6", "coarse4"):
            data = [
                r for r in union if r["split"] == split and r["representation"] == representation
            ]
            depth_membership = defaultdict(set)
            for r in data:
                depth_membership[r["parent_id"]].add(r["completion_start_depth"])
            cross_group.append(
                {
                    "split": split,
                    "representation": representation,
                    "depth_group_anchor_rows": len(data),
                    "unique_parents_across_depths": len(depth_membership),
                    "parents_in_multiple_depth_groups": sum(
                        len(v) > 1 for v in depth_membership.values()
                    ),
                    "extra_depth_memberships": len(data) - len(depth_membership),
                    "must_not_sum_as_independent_attacks": True,
                }
            )
            for field in (
                "completion_first_contact_relative_to_next",
                "completion_first_deeper_relative_to_next",
                "completion_first_BOX_relative_to_next",
            ):
                for label, n in sorted(Counter(r[field] for r in data).items()):
                    timing.append(
                        {
                            "split": split,
                            "representation": representation,
                            "contact_relation_field": field,
                            "time_relation_to_next": label,
                            "group_anchor_rows": n,
                        }
                    )
            timing.append(
                {
                    "split": split,
                    "representation": representation,
                    "contact_relation_field": "completion_first_deeper_proof_is_SHOT",
                    "time_relation_to_next": "SHOT_ITSELF_IS_PROOF",
                    "group_anchor_rows": sum(
                        r["completion_first_deeper_proof_is_SHOT"] for r in data
                    ),
                }
            )
    save_csv(out / "focus_cross_depth_parent_overlap.csv", cross_group)
    save_csv(out / "contact_time_order_audit.csv", timing)
    joint_full, joint_compact = joint_tables(out, union)
    save_csv(out / "shot_location_xg_all24.csv", shot_locations(ledger, ["split", "alias"]))
    save_csv(
        out / "shot_location_xg_focus_union.csv",
        shot_locations(union, ["split", "representation", "completion_start_depth"]),
    )
    # Deterministic, outcome-independent category sampling; positive/counterexamples disclosed together.
    predicates = {
        "NEXT_CROSS_TIER_ACTUAL_DEEPER": lambda r: (
            r["next_progression_branch"] == "CROSS_TIER_FORWARD"
            and r["first_actual_deeper_contact"]
        ),
        "NEXT_CROSS_TIER_NO_CONFIRMED_DEEPER": lambda r: (
            r["next_progression_branch"] == "CROSS_TIER_FORWARD"
            and not r["first_actual_deeper_contact"]
        ),
        "LATERAL_NEXT_THEN_ACTUAL_DEEPER": lambda r: (
            r["next_progression_branch"] == "SAME_TIER_LATERAL" and r["first_actual_deeper_contact"]
        ),
        "RECYCLE_NEXT": lambda r: r["next_progression_branch"] == "RECYCLE_OR_BACKWARD",
        "COMPLETE_NO_NEXT_PROGRESS": lambda r: (
            r["next_progression_branch"] == "NO_NEXT_PROGRESS_COMPLETE"
        ),
        "INCOMPLETE_OBSERVATION": lambda r: not r["local_followup_complete"],
        "SUPPLIED_BOX_WITHOUT_ACTUAL_BOX": lambda r: (
            r["next_progression"]
            and r["next_progression"]["supplied_end_not_reception"]["depth"] == "OPPONENT_BOX"
            and not r["first_later_BOX_contact"]
        ),
    }
    cases = []
    for split in ("development", "validation"):
        source = sorted(
            [r for r in union if r["split"] == split and r["representation"] == "coarse4"],
            key=lambda r: (r["match_id"], r["completion_raw_index"], r["alias"]),
        )
        for name, pred in predicates.items():
            candidate = next((r for r in source if pred(r)), None)
            cases.append(
                {
                    "split": split,
                    "case_category": name,
                    "found": candidate is not None,
                    "anchor": candidate,
                }
            )
    save_rows(out / "deterministic_review_cases.jsonl.gz", cases)
    overlaps = []
    for split in ("development", "validation"):
        data = [r for r in ledger if r["split"] == split]
        links = [s["shot_id"] for r in data for s in r["later_shots"]]
        overlaps.append(
            {
                "split": split,
                "pattern_anchor_links": len(data),
                "unique_parents_any24": len({r["parent_id"] for r in data}),
                "unique_episodes_any24": len({r["episode_id"] for r in data}),
                "pattern_shot_links": len(links),
                "unique_shots_any24": len(set(links)),
                "shots_in_multiple_pattern_anchors": sum(n > 1 for n in Counter(links).values()),
                "all24_present": len({r["alias"] for r in data}) == 24,
                "zero_remaining_complete": sum(
                    r["local_followup_complete"] and r["remaining_local_seconds"] == 0 for r in data
                ),
                "zero_remaining_incomplete": sum(
                    not r["local_followup_complete"] and r["remaining_local_seconds"] == 0
                    for r in data
                ),
            }
        )
    save_csv(out / "overlap_and_denominator_audit.csv", overlaps)
    status = {
        "status": "PASS",
        "analysis_status": p["status"],
        "original_denominators_changed": False,
        "all_frozen_inputs_unchanged": all(
            sha(BASE / f) == meta["sha256"] for f, meta in p["frozen_inputs"].items()
        ),
        "anchor_rows": len(ledger),
        "pattern_summary_rows": len(table),
        "focus_aliases": p["focus_aliases"],
        "overlap": overlaps,
        "focus_union": union_table,
        "focus_cross_depth_overlap": cross_group,
        "unknown_not_failure": True,
        "boundary_events_included_as_followup": 0,
        "next_progression_time_ties": sum(
            r["next_progression_elapsed_seconds_decimal"] is not None
            and Decimal(r["next_progression_elapsed_seconds_decimal"]) == 0
            for r in ledger
        ),
        "within_window_opponent_first_contact_count": sum(
            bool(
                r["first_later_observed_contact"]
                and r["first_later_observed_contact"]["team_relation"] == "OPPONENT"
            )
            for r in ledger
        ),
        "script_sha256": sha(Path(__file__)),
        "protocol_sha256": sha(out / "analysis_protocol.json"),
    }
    status.update(
        {
            "joint_full_rows": len(joint_full),
            "joint_compact_rows": len(joint_compact),
            "additive_table_spec_sha256": sha(out / "additive_table_spec.json"),
        }
    )
    write(out / "analysis_summary.json", status)
    report(out, table, union_table, union_branch, joint_compact, cross_group, cases, p)
    artifacts = [
        {"path": f.name, "bytes": f.stat().st_size, "sha256": sha(f)}
        for f in sorted(out.iterdir())
        if f.is_file() and f.name != "artifact_manifest.json"
    ]
    write(
        out / "artifact_manifest.json",
        {
            "status": "PASS",
            "artifacts": artifacts,
            "source": str(Path(__file__).relative_to(BASE)),
            "source_sha256": sha(Path(__file__)),
        },
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "anchors": len(ledger),
                "summary_rows": len(table),
                "focus_aliases": p["focus_aliases"],
                "output": str(out),
            },
            ensure_ascii=False,
        )
    )


def pct(n, d):
    return f"{100 * n / d:.1f}%" if d else "—"


def chart(out, target):
    """A count chart with nested observed BOX evidence, not an effect comparison."""
    ordered = sorted(target, key=lambda r: BRANCHES.index(r["next_progression_branch"]))
    pieces = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="450" viewBox="0 0 1100 450">',
        '<rect width="1100" height="450" rx="12" fill="#f2f6f8"/>',
        '<style>text{font-family:Arial,"PingFang SC",sans-serif;fill:#193443}.t{font-size:15px}.s{font-size:12px}</style>',
        '<text x="28" y="34" font-size="23" font-weight="700">90场 · 前场纯横向接续后的下一推进分支</text>',
        '<text x="28" y="61" class="t">1,278个parent去重锚；蓝：分支锚数；绿：完成锚后曾实际禁区处理；右：观察射门锚</text>',
        '<text x="934" y="101" class="t">射门锚数</text>',
    ]
    for i, r in enumerate(ordered):
        y = 120 + 43 * i
        pieces += [
            f'<text x="28" y="{y + 19}" class="t">{LABELS[r["next_progression_branch"]]}</text>',
            f'<rect x="255" y="{y}" width="{r["anchors"] * 1.2:.2f}" height="27" rx="3" fill="#adc8d7"/>',
            f'<rect x="255" y="{y}" width="{r["later_BOX_observed"] * 1.2:.2f}" height="27" rx="3" fill="#16857f"/>',
            f'<text x="{265 + r["anchors"] * 1.2:.2f}" y="{y + 19}" class="t">{r["anchors"]} / 禁区{r["later_BOX_observed"]}</text>',
            f'<text x="966" y="{y + 19}" class="t">{r["observed_any_shot_anchors"]}</text>',
        ]
    pieces += [
        '<text x="28" y="410" class="s">绿色从完成锚后起算，是与下一分支交叉的事实；不是下一动作之后的严格中介链，也不是该供球接收率。</text>',
        '<text x="28" y="432" class="s">无下一推进仍可直接起脚；观测不全类别保留在完整表，本焦点并集实际为0。静止分支20锚，仅描述计数。</text></svg>',
    ]
    (out / "application_horizontal_branch_counts.svg").write_text(
        "\n".join(pieces), encoding="utf-8"
    )


def report(out, table, union, branches, joint, cross_group, cases, p):
    esc = html.escape
    head = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>横向至纵深后续分析</title><style>body{font-family:Arial,"PingFang SC",sans-serif;background:#f2f5f7;color:#193443;line-height:1.8;margin:0}main{max-width:1150px;margin:24px auto;background:white;padding:36px}h1{font-size:30px}h2{margin-top:32px}table{border-collapse:collapse;width:100%;font-size:13px}td,th{border:1px solid #dce4e9;padding:9px;text-align:left}th{background:#ecf3f6}.note{padding:16px;background:#fff5dc;border-left:4px solid #bc872b;margin:20px 0}code{overflow-wrap:anywhere;font-size:12px}.scroll{overflow:auto}a{color:#146c8a}svg{max-width:100%;height:auto}summary{cursor:pointer;color:#146c8a}details{margin:15px 0;padding:12px;border:1px solid #dce4e9}.small{font-size:13px;color:#596d79}</style><main><a href="../00_项目入口.html">项目入口</a> · <a href="02_机会情境与球队诊断.html">原机会与情境分析</a><h1>横向组织之后，实际怎样转向纵深？</h1><p>2026-11-25 · 事后描述性补充 · 全部24项冻结有序路径 · 216场开发／90场固定应用分别报告</p>"""
    pieces = [
        head,
        '<div class="note">本轮沿用原parent×模式首次完成锚及same-local×episode窗口。完成时点是末动作记录起始节点；供球端点属于动作几何，实际接触来自后续记录的动作起点。新统计不构成新假设的独立验证，也不改变原分母、模式或机会窗口。</div>',
        "<h2>统计怎样连接足球问题</h2><p>先问下一原PASS／DRIBBLE是同层横向、同层向前、跨纵深还是回收，再沿原窗口检查真实的后续有球处理区域，最后核对实际起脚位置。下一推进动作允许夹有原始RECEPTION等事件；具体间隔和夹杂事件保存在逐锚账本。PASS起点可以证明球在该处被处理，不能单凭它声称之前的传球已被指定队友接收。</p>",
        "<p>纯横向同层焦点只按冻结token语义确定：所有token均为LATERAL且起止纵深相同。前场与中场分开，细／粗表示分开；原解释等级保留，动作组合层级的重复项不能升级为战术套路。焦点包括：<code>"
        + esc(", ".join(p["focus_aliases"]))
        + "</code>。</p><p>本表的分母是已命中冻结PS路径的原首次完成锚，不是全部前场进攻。由于原共同链匹配资格，本轮锚的局部观察均完整；未命中的未知/OOV和未赋类总体覆盖仍由原报告保留。完整local并不意味着传球接收已确认，严格接收未知状态仍在独立覆盖表中。</p>",
        "<h2>横向焦点：按parent取最早完成的真实集合并集</h2><p>同一parent可命中多个模式。下表按同一split×表示×完成深度内最早完成锚去重；若同时完成则以alias排序确定。它描述这个合并观察入口的后续，不是各模式支持度相加。细／粗两行也是同一批事件的不同表示，不能合并为更多样本。</p>",
        '<div class="scroll"><table><tr><th>阶段／表示／完成层</th><th>parent锚／比赛</th><th>下一跨层向前</th><th>下一同层向前</th><th>下一同层横向</th><th>下一回收</th><th>实际更深接触</th><th>实际禁区接触</th><th>观察到射门</th></tr>',
    ]
    for r in union:
        n = r["anchors"]
        pieces.append(
            "<tr><td>"
            + esc(f"{r['split']} / {r['representation']} / {r['completion_start_depth']}")
            + f"</td><td>{n} / {r['matches']}</td>"
            + "".join(
                f"<td>{r[k]} ({pct(r[k], n)})</td>"
                for k in (
                    "CROSS_TIER_FORWARD",
                    "SAME_TIER_FORWARD",
                    "SAME_TIER_LATERAL",
                    "RECYCLE_OR_BACKWARD",
                    "actual_deeper_observed",
                    "later_BOX_observed",
                    "observed_any_shot_anchors",
                )
            )
            + "</tr>"
        )
    overlap_text = "；".join(
        f"{r['split']} {r['representation']}：{r['depth_group_anchor_rows']}个深度分组锚／{r['unique_parents_across_depths']}唯一parent，{r['parents_in_multiple_depth_groups']}个parent跨完成深度"
        for r in cross_group
    )
    pieces += [
        '</table></div><p class="small">接触／射门列为全锚下观察下界；观测不全与未知仍在分母，详见CSV。实际更深接触相对完成动作START层级判定；前场完成后主要对应禁区，中场完成后也可对应前场。不能据行间机会率裁决路径优劣。</p>',
        '<div class="note"><strong>跨深度组也会重叠：</strong>'
        + esc(overlap_text)
        + "。同一parent可能先在前场完成一种横向模式，回收后在中场完成另一种。分深度行不能相加称独立进攻，细／粗也不能相加。</div>",
        "<h2>下一步不同，原窗口内最终观察到什么？</h2>",
    ]
    target = [
        r
        for r in branches
        if r["split"] == "validation"
        and r["representation"] == "coarse4"
        and r["completion_start_depth"] == "FINAL_THIRD"
    ]
    chart(out, target)
    pieces += [
        '<figure><img src="../IMPECT_Project_实施/outputs/depth_followup_v1/application_horizontal_branch_counts.svg" alt="90场前场纯横向接续后的下一推进分支及真实后续" style="width:100%"><figcaption class="small">以数量展示下一步与真实后续的区别，避免把供球端点、接球和机会混为一个指标。</figcaption></figure>'
    ]
    pieces += [
        '<p>以下固定显示90场、粗空间、前场纯横向焦点的所有后继分支。分支按数据事实划分；没有达到100锚／5场者只报告计数，不作效果比较或训练处方。</p><div class="scroll"><table><tr><th>下一推进分支</th><th>锚／比赛</th><th>实际更深接触</th><th>更深接触未知</th><th>观察到射门</th><th>唯一射门：禁区／外围／未知</th><th>解释门槛</th></tr>'
    ]
    for r in target:
        pieces.append(
            f"<tr><td>{LABELS[r['next_progression_branch']]}</td><td>{r['anchors']} / {r['matches']}</td><td>{r['actual_deeper_observed']}</td><td>{r['deeper_unknown']}</td><td>{r['observed_any_shot_anchors']}</td><td>{r['shot_BOX']} / {r['shot_OUTSIDE_BOX']} / {r['shot_UNKNOWN_REGION']}</td><td>{'达到' if r['interpretation_eligible'] else '仅计数与覆盖'}</td></tr>"
        )
    indexed = {r["next_progression_branch"]: r for r in target}
    lateral = indexed["SAME_TIER_LATERAL"]
    cross = indexed["CROSS_TIER_FORWARD"]
    no = indexed["NO_NEXT_PROGRESS_COMPLETE"]
    recycle = indexed["RECYCLE_OR_BACKWARD"]
    pieces += [
        "</table></div><h3>从数据转成具体足球观察</h3><ul>",
        f"<li>横向后继续横向，不代表纵深推进停止：下一步仍同层横向的{lateral['anchors']}锚中，{lateral['actual_deeper_observed']}锚在原局部过程稍后观察到禁区处理。它提示复核“横向延续之后在哪一步转入纵深”，而不是仅数最后一脚的方向。</li>",
        f"<li>跨层供球几何与实际进入应分开：下一步端点跨纵深的{cross['anchors']}锚中，{cross['actual_deeper_observed']}锚后来观察到实际禁区处理。这里既有接收未确认、边界终止，也可能有后续其他动作；该数字不能改称这脚供球的成功率。</li>",
        f"<li>无下一PASS／DRIBBLE不等于没有机会：{no['anchors']}锚无下一推进，其中{no['observed_any_shot_anchors']}锚直接观察到后续射门，这些起脚均在禁区外。把短链或结束归成低质量进攻会错失这一现实。</li>",
        f"<li>回收后仍有不同后续：下一步回收／向后的{recycle['anchors']}锚中，{recycle['actual_deeper_observed']}锚稍后实际处理到更深区域。回收是需要展开检查的接续分支，不能自动贴上进攻失败标签。</li>",
        "</ul><p>这些是固定对象内的描述性计数。分支的完成位置、后续时间和供给动作不同，不能把机会率差解释为选择某一分支的收益。</p>",
        '<h2>严格后继闭环：下一推进之后，实际接触与起脚在哪里？</h2><p>这张联合表把每个锚放入一个且仅一个终点，避免只靠边际数字联想路径。有下一推进时，以该PASS／DRIBBLE的记录START为入口，只跟踪raw index严格更大的实际接触和SHOT；无下一推进时，以原完成锚START为入口单列。因此本表与上面的完成锚后边际统计具有不同起算点。纵深参照仍为原完成动作START层级。</p><p>首个实际接触可能发生在下一推进之前，也可能就是下一动作本身；这些BEFORE／AT／AFTER关系在contact_time_order_audit.csv中另列。严格表排除了入口动作本身。若SHOT是首次禁区证据，则实际禁区处理和起脚由同一事件证明，不能解释为两次独立成功；full表保留该证据标记。</p><p>下列90场粗空间前场焦点全部终点行可回加为1,278锚。完整joint表另含严格入口后的首个接触类型和区域、更深接触状态、比赛数及唯一SHOT／xG。</p><div class="scroll"><table><tr><th>下一推进／入口</th><th>严格入口后实际禁区处理</th><th>互斥射门终点</th><th>锚／比赛</th><th>唯一非点球射门</th><th>条件平均xG</th></tr>',
    ]
    disp = {
        "NO_OBSERVED_SHOT_COMPLETE": "完整窗口·无观察射门",
        "NO_OBSERVED_SHOT_INCOMPLETE": "观测不全·无观察射门",
        "BOX_ONLY": "仅禁区起脚",
        "OUTSIDE_BOX_ONLY": "仅外围起脚",
        "MIXED_BOX_AND_OUTSIDE": "禁区与外围均有",
        "UNKNOWN_SHOT_REGION": "起脚区域未知",
    }
    for r in joint:
        if (
            r["split"] == "validation"
            and r["representation"] == "coarse4"
            and r["completion_start_depth"] == "FINAL_THIRD"
        ):
            npn = r["unique_later_nonpenalty_shots"]
            mean = r["conditional_nonpenalty_xg_mean"]
            pieces.append(
                f"<tr><td>{LABELS[r['next_progression_branch']]}<br><span class='small'>{'下一推进START之后' if r['joint_stage_entry'] == 'NEXT_PROGRESSION_START' else '完成锚START之后'}</span></td><td>{'已观察' if r['BOX_observation_status'] == 'OBSERVED_BOX' else '完整·未观察' if r['BOX_observation_status'] == 'COMPLETE_NO_OBSERVED_LATER_BOX' else '未知'}</td><td>{disp[r['shot_location_disposition']]}</td><td>{r['anchors']} / {r['matches']}</td><td>{npn}</td><td>{f'{mean:.3f}' if mean is not None else '—'}</td></tr>"
            )
    pieces += [
        '</table></div><p class="small">平均xG仅对已观察非点球射门描述，须与实际射门数一起读；低于100锚／5场的小分支只作计数和覆盖。联合终点表是首轮结果后补充的分组定义，记录在additive_table_spec.json；原协议和观察对象保留。</p>',
        '<h2>全24项对照与边界</h2><p>全部模式、完成深度、解释等级、完整／不完整窗口和终止情况见下表及下载。各模式锚与射门会重叠，不构成互斥类别。xG描述基于射门前特征评估的机会质量，不是供给成功率、终结效率或因果效果。</p><div class="scroll"><table><tr><th>阶段／路径／解释等级</th><th>锚／比赛</th><th>完整／不完整</th><th>实际更深／未知</th><th>唯一射门</th><th>射门禁区／外围</th></tr>',
    ]
    for r in table:
        pieces.append(
            f"<tr><td>{esc(r['split'])} / {esc(r['alias'])}<br><span class='small'>{esc(r['interpretation_class'])}</span></td><td>{r['anchors']} / {r['matches']}</td><td>{r['complete_anchors']} / {r['incomplete_anchors']}</td><td>{r['actual_deeper_observed']} / {r['deeper_unknown']}</td><td>{r['unique_later_shots']}</td><td>{r['shot_BOX']} / {r['shot_OUTSIDE_BOX']}</td></tr>"
        )
    pieces += [
        '</table></div><div class="note">对手触球常是local终止边界，因此窗口内出现对手实际处理很少或为零是协议的结果；边界对手接触仅保存在终止上下文。剩余局部观察时间为0也可能是已知完整结束，不自动认定为观测缺陷。严格接收未匹配保留未知，不能跨传中与地传比较“确认接收率”来排名。</div>',
        "<h2>真实路径与反例：可复核对象</h2><p>案例在既定类别内按match_id、完成raw index、alias选首条，未按xG选取；它们不是随机代表。供球指向禁区但未观察禁区实际接触的情况与观察到真实纵深接触的情况一并保留。</p>",
    ]
    for c in cases:
        if not c["found"]:
            pieces.append(
                f"<p class='small'>{esc(c['split'])} / {esc(c['case_category'])}：在粗空间焦点并集中无对应案例。</p>"
            )
            continue
        r = c["anchor"]
        nxt = r["next_progression"]
        deeper = r["first_actual_deeper_contact"]
        pieces.append(
            f"<details><summary>{esc(c['split'])} · {esc(c['case_category'])} · {esc(r['alias'])} · match {r['match_id']}</summary><p><code>{esc(r['parent_id'])}</code><br><code>{esc(r['transaction_id'])}</code></p><p>完成锚 raw {r['completion_raw_index']}／event {r['completion_event_id']}；下一推进 {('raw ' + str(nxt['raw_index']) + ' ' + nxt['action_type'] + ' ' + str(nxt['action'])) if nxt else '无'}；间隔 {r['next_progression_elapsed_seconds_decimal']} 秒。实际更深接触 {('raw ' + str(deeper['raw_index']) + ' ' + deeper['action_type'] + ' ' + str(deeper['start']['depth'])) if deeper else r['actual_deeper_status']}；local结束原因 {esc(r['raw_chain_end_reason'])}。</p><p>后续唯一射门ID：{esc(', '.join(str(s['shot_id']) for s in r['later_shots']) or '无观察射门')}。边界后事件不计入后续。</p></details>"
        )
    pieces += [
        "<h2>能够形成的技术分析结论</h2><p>模型识别的横向接续，只确定一个可复核的过程入口。下一动作的几何向前、跨层供球端点、队友实际在更深处处理，以及在那里起脚，是不同证据层级。沿这些层级统计，可以区分“横向后继续横向但稍后进入纵深”“直接尝试跨层但未确认更深接触”“回收再组织”和“局部过程已终止”。这些是分析者安排技术复核的对象；观测差异不能直接转化为某种踢法更优或训练后一定提高。</p>",
        "<h2>代码、完整表和复核</h2><ul>",
    ]
    for name in (
        "analysis_protocol.json",
        "additive_table_spec.json",
        "analysis_summary.json",
        "all24_followup_summary.csv",
        "all24_next_branch_outcomes.csv",
        "actual_contact_regions.csv",
        "strict_pass_link_coverage.csv",
        "strict_pass_links_by_supply_action.csv",
        "horizontal_focus_union_summary.csv",
        "horizontal_focus_union_branches.csv",
        "horizontal_focus_joint_full.csv",
        "horizontal_focus_joint_compact.csv",
        "joint_denominator_reconciliation.csv",
        "focus_cross_depth_parent_overlap.csv",
        "contact_time_order_audit.csv",
        "shot_location_xg_all24.csv",
        "shot_location_xg_focus_union.csv",
        "overlap_and_denominator_audit.csv",
        "all24_anchor_followup_ledger.jsonl.gz",
        "horizontal_focus_parent_union.jsonl.gz",
        "deterministic_review_cases.jsonl.gz",
    ):
        pieces.append(
            f'<li><a href="../IMPECT_Project_实施/outputs/depth_followup_v1/{name}">{name}</a></li>'
        )
    pieces += [
        '</ul><p><a href="../IMPECT_Project_实施/src/analyze_depth_followup_v1.py">分析代码</a> · <a href="../IMPECT_Project_实施/src/audit_depth_followup_v1.py">独立核验代码</a> · <a href="../IMPECT_Project_实施/outputs/depth_followup_v1/independent_audit.json">独立核验结果</a></p></main></html>'
    ]
    REPORT.write_text("\n".join(pieces), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--prepare-only", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        value = protocol()
        path = args.out / "analysis_protocol.json"
        if path.exists() and read(path) != value:
            raise ValueError("Existing protocol differs; version instead of overwriting")
        write(path, value)
        print(
            json.dumps(
                {
                    "status": "PREPARED_NO_NEW_AGGREGATION_READ",
                    "sha256": sha(path),
                    "focus_aliases": value["focus_aliases"],
                },
                ensure_ascii=False,
            )
        )
    else:
        run(args.out)


if __name__ == "__main__":
    main()
