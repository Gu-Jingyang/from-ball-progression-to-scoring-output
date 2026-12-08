#!/usr/bin/env python3
"""Independent final preprocessing audit.

The production builders are deliberately not imported.  Expected sample
windows, atomic behaviors, token labels and feature numerators are rebuilt
from raw event records and already-audited saved representation membership.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path


HANDLING = {"PASS", "RECEPTION", "DRIBBLE", "SHOT", "GK_CATCH"}
REGAIN = {"INTERCEPTION", "LOOSE_BALL_REGAIN", "GROUND_DUEL"}
FT = {"FINAL_THIRD", "OPPONENT_BOX"}
MAIN_PHASES = {"IN_POSSESSION", "ATTACKING_TRANSITION", "SECOND_BALL"}
DEPTH_REGIONS = ("OWN_BOX", "FIRST_THIRD", "MIDDLE_THIRD", "FINAL_THIRD", "OPPONENT_BOX")
DEPTH_RANK = {label: index for index, label in enumerate(DEPTH_REGIONS)}
ZONES = set(DEPTH_REGIONS)
RESTART_TYPES = {"KICK_OFF", "THROW_IN", "FREE_KICK", "GOAL_KICK", "CORNER"}
RESTART_SHOTS = {"PENALTY_KICK", "DIRECT_FREE_KICK"}
LANES = ["LEFT_WING", "LEFT_HALF_SPACE", "CENTER", "RIGHT_HALF_SPACE", "RIGHT_WING"]
FORMS = {
    "LOW_PASS": "ground",
    "DIAGONAL_PASS": "ground",
    "CHIPPED_PASS": "aerial",
    "SHORT_AERIAL_PASS": "aerial",
    "LOW_CROSS": "cross",
    "HIGH_CROSS": "cross",
    "HEADER": "header",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def grouped(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for mid, rows in itertools.groupby(
            (json.loads(x) for x in handle if x.strip()), key=lambda row: row["match_id"]
        ):
            yield mid, list(rows)


class Cursor:
    def __init__(self, path):
        self.iterator = iter(grouped(path))
        self.current = next(self.iterator, None)

    def take(self, mid):
        if self.current is None or self.current[0] > mid:
            return []
        if self.current[0] < mid:
            raise ValueError(f"Unconsumed match group {self.current[0]} before {mid}")
        rows = self.current[1]
        self.current = next(self.iterator, None)
        return rows


def snapshot(paths):
    return {
        name: {"bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
        for name, path in paths.items()
    }


def restart(event):
    return (
        event.get("actionType") in RESTART_TYPES
        or event.get("actionType") == "SHOT"
        and event.get("action") in RESTART_SHOTS
    )


def clock(event):
    return Decimal(str(event["gameTime"]["gameTimeInSec"])) - (
        10000 if event["periodId"] == 2 else 0
    )


def zone(event, which="start"):
    return (event.get(which) or {}).get("pitchPosition")


def lane(event, which="start"):
    value = (event.get(which) or {}).get("lane")
    return value if value in LANES else None


def xy(event, which="start"):
    point = (event.get(which) or {}).get("adjCoordinates") or {}
    if point.get("x") is None or point.get("y") is None:
        return None
    return Decimal(str(point["x"])), Decimal(str(point["y"]))


def direction(event):
    a, b = xy(event), xy(event, "end")
    if a is None or b is None:
        return None
    dx, dy = b[0] - a[0], b[1] - a[1]
    if dx == dy == 0:
        return "STATIONARY"
    if dx > abs(dy):
        return "FORWARD"
    if -dx > abs(dy):
        return "BACKWARD"
    return "LATERAL"


def side(value):
    if value in {"LEFT_WING", "LEFT_HALF_SPACE"}:
        return "LEFT"
    if value in {"RIGHT_WING", "RIGHT_HALF_SPACE"}:
        return "RIGHT"
    return "CENTER" if value == "CENTER" else None


def close(a, b):
    if a is None or b is None:
        return a is b
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(close(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float, Decimal)) and isinstance(b, (int, float, Decimal)):
        return (
            math.isfinite(float(a))
            and math.isfinite(float(b))
            and math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10)
        )
    return a == b


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


class Findings:
    def __init__(self):
        self.counts = Counter()
        self.errors = []
        self.error_counts = Counter()
        self.coverage = Counter()
        self.examples = defaultdict(list)

    def check(self, code, actual, expected, **context):
        self.counts["checks"] += 1
        if not close(actual, expected):
            self.error_counts[code] += 1
            if len(self.errors) < 1000:
                self.errors.append(
                    {"code": code, "actual": actual, "expected": expected, **context}
                )

    def unique(self, rows, key, kind, **context):
        result = {}
        for row in rows:
            identifier = row[key]
            if identifier in result:
                self.check("DUPLICATE_" + kind, True, False, record_id=identifier, **context)
            result[identifier] = row
        return result


def independent_contacts(parent, raw, primary_assignments):
    """Arrival-eligible contact starts, independently from raw action types."""
    handling = set(parent["own_handling_ids"])
    result = []
    for eid in parent["event_ids"]:
        event = raw[eid]
        if event.get("squadId") != parent["squad_id"]:
            continue
        if eid in handling and event.get("actionType") in HANDLING:
            result.append(eid)
        elif (
            event.get("actionType") in REGAIN
            and primary_assignments[eid].get("candidate_start_confirmed_by") in handling
        ):
            result.append(eid)
    return result


def independent_window(parent, raw, primary_assignments, assignments):
    contacts = independent_contacts(parent, raw, primary_assignments)
    first = next((eid for eid in contacts if zone(raw[eid]) in FT), None)
    if first is None:
        return None
    anchor = raw[first]
    start_index = anchor["index"]
    stop = next(
        (
            raw[eid]
            for eid in parent["event_ids"]
            if raw[eid]["index"] > start_index
            and (
                (
                    raw[eid].get("squadId") == parent["squad_id"]
                    and raw[eid].get("phase") == "SET_PIECE"
                )
                or restart(raw[eid])
            )
        ),
        None,
    )
    stop_index = stop["index"] if stop else math.inf
    context = [eid for eid in parent["event_ids"] if start_index <= raw[eid]["index"] < stop_index]
    own = [eid for eid in context if raw[eid].get("squadId") == parent["squad_id"]]
    actions = [
        eid
        for eid in own
        if raw[eid].get("actionType") in {"PASS", "DRIBBLE"}
        and eid in set(parent["own_handling_ids"])
    ]
    handling = [eid for eid in own if eid in set(parent["own_handling_ids"])]
    eligible = not parent["left_censored"] and anchor.get("phase") in MAIN_PHASES
    return {
        "first_id": first,
        "first_index": start_index,
        "stop": stop,
        "context_ids": context,
        "own_ids": own,
        "actions": actions,
        "handling": handling,
        "main_eligible": eligible,
        "complete": bool(stop) or not parent["right_censored"],
        "assignments": assignments,
    }


def independent_features(window, raw):
    """Feature values and their actual, non-zero-filled applicability counts."""
    ids = window["actions"]
    events = [raw[eid] for eid in ids]
    valid_geo = [
        event for event in events if xy(event) is not None and xy(event, "end") is not None
    ]
    known_start_lane = [event for event in events if lane(event) is not None]
    known_start_region = [event for event in events if zone(event) in ZONES]
    known_end_region = [event for event in events if zone(event, "end") in ZONES]
    known_depth_pair = [
        event for event in events if zone(event) in ZONES and zone(event, "end") in ZONES
    ]
    depth_steps = [
        DEPTH_RANK[zone(event, "end")] - DEPTH_RANK[zone(event)] for event in known_depth_pair
    ]
    passes = [event for event in events if event["actionType"] == "PASS"]
    forms = [event for event in passes if event.get("action") in FORMS]
    known_pass_lanes = [
        event for event in passes if lane(event) is not None and lane(event, "end") is not None
    ]
    pairs = []
    for left, right in zip(ids, ids[1:]):
        lc, rc = window["assignments"][left]["chain_id"], window["assignments"][right]["chain_id"]
        if (
            lc is not None
            and lc == rc
            and direction(raw[left]) is not None
            and direction(raw[right]) is not None
        ):
            pairs.append((left, right))
    c = Counter(
        action_count=len(events),
        valid_geometry_count=len(valid_geo),
        known_start_lane_count=len(known_start_lane),
        known_start_region_count=len(known_start_region),
        known_end_region_count=len(known_end_region),
        known_depth_pair_count=len(known_depth_pair),
        pass_count=len(passes),
        recognized_pass_count=len(forms),
        known_pass_lane_count=len(known_pass_lanes),
        pair_count=len(pairs),
        carry_count=sum(event["actionType"] == "DRIBBLE" for event in events),
    )
    values = {}
    for label in LANES:
        key = "start_" + label.lower() + "_share"
        c[key + ":numerator"] = sum(lane(event) == label for event in known_start_lane)
        values[key] = ratio(c[key + ":numerator"], len(known_start_lane))
    for label in ("FORWARD", "BACKWARD", "LATERAL", "STATIONARY"):
        key = label.lower() + "_share"
        c[key + ":numerator"] = sum(direction(event) == label for event in valid_geo)
        values[key] = ratio(c[key + ":numerator"], len(valid_geo))
    for label in DEPTH_REGIONS:
        for which, applicable in (("start", known_start_region), ("end", known_end_region)):
            key = which + "_" + label.lower() + "_share"
            c[key + ":numerator"] = sum(zone(event, which) == label for event in applicable)
            values[key] = ratio(c[key + ":numerator"], len(applicable))
    for name, predicate in (
        ("advance", lambda step: step > 0),
        ("retreat", lambda step: step < 0),
        ("same", lambda step: step == 0),
    ):
        c["depth_" + name + ":numerator"] = sum(predicate(step) for step in depth_steps)
        values["depth_" + name + "_share"] = ratio(
            c["depth_" + name + ":numerator"], len(depth_steps)
        )
    c["depth_delta_sum"] = sum(depth_steps)
    c["depth_abs_delta_sum"] = sum(abs(step) for step in depth_steps)
    values["mean_depth_delta_steps"] = ratio(c["depth_delta_sum"], len(depth_steps))
    values["mean_abs_depth_delta_steps"] = ratio(c["depth_abs_delta_sum"], len(depth_steps))
    distances, lateral = [], []
    for event in valid_geo:
        a, b = xy(event), xy(event, "end")
        dx, dy = b[0] - a[0], b[1] - a[1]
        distances.append(math.hypot(float(dx), float(dy)))
        lateral.append(abs(float(dy)))
    values["log1p_mean_displacement"] = (
        math.log1p(sum(distances) / len(distances)) if distances else None
    )
    values["log1p_mean_lateral_displacement"] = (
        math.log1p(sum(lateral) / len(lateral)) if lateral else None
    )
    for label in ("ground", "aerial", "cross", "header"):
        key = label + ("_share" if label == "cross" else "_pass_share")
        c[key + ":numerator"] = sum(FORMS[event["action"]] == label for event in forms)
        values[key] = ratio(c[key + ":numerator"], len(forms))
    values["carry_share"] = ratio(c["carry_count"], len(events))
    c["back_then_forward_share:numerator"] = sum(
        direction(raw[a]) == "BACKWARD" and direction(raw[b]) == "FORWARD" for a, b in pairs
    )
    c["lateral_then_forward_share:numerator"] = sum(
        direction(raw[a]) == "LATERAL" and direction(raw[b]) == "FORWARD" for a, b in pairs
    )
    values["back_then_forward_share"] = ratio(c["back_then_forward_share:numerator"], len(pairs))
    values["lateral_then_forward_share"] = ratio(
        c["lateral_then_forward_share:numerator"], len(pairs)
    )
    c["opposite_flank_pass_share:numerator"] = sum(
        {side(lane(event)), side(lane(event, "end"))} == {"LEFT", "RIGHT"}
        for event in known_pass_lanes
    )
    values["opposite_flank_pass_share"] = ratio(
        c["opposite_flank_pass_share:numerator"], len(known_pass_lanes)
    )
    values["log1p_action_count"] = math.log1p(len(events))
    last = window["handling"][-1] if window["handling"] else window["first_id"]
    span = clock(raw[last]) - clock(raw[window["first_id"]])
    values["log1p_observed_span_s"] = math.log1p(float(span))
    c["observed_span_s"] = float(span)
    return values, dict(c), pairs


def independent_token(event):
    family = (
        "CARRY"
        if event.get("actionType") == "DRIBBLE"
        else {
            "ground": "GROUND_PASS",
            "aerial": "AERIAL_PASS",
            "cross": "CROSS",
            "header": "HEADER",
        }.get(FORMS.get(event.get("action")))
    )
    reasons = []
    if family is None:
        reasons.append("UNKNOWN_ACTION_FORM")
    start, end = xy(event), xy(event, "end")
    if start is None or end is None:
        reasons.append("MISSING_OR_NONFINITE_ADJUSTED_GEOMETRY")
    a, b = side(lane(event)), side(lane(event, "end"))
    if a is None or b is None:
        reasons.append("MISSING_OR_UNKNOWN_LANE")
    start_depth, end_depth = zone(event), zone(event, "end")
    start_rank, end_rank = DEPTH_RANK.get(start_depth), DEPTH_RANK.get(end_depth)
    if start_rank is None or end_rank is None:
        reasons.append("MISSING_OR_UNKNOWN_DEPTH_REGION")
    a = "CENTRE" if a == "CENTER" else a
    b = "CENTRE" if b == "CENTER" else b
    d = direction(event)
    label = "|".join((family, d, a, start_depth, b, end_depth)) if not reasons else None
    return (
        label,
        {
            "form": family,
            "direction": d,
            "start_side": a,
            "end_side": b,
            "start_depth": start_depth,
            "end_depth": end_depth,
            "start_depth_rank": start_rank,
            "end_depth_rank": end_rank,
            "depth_delta_steps": end_rank - start_rank
            if start_rank is not None and end_rank is not None
            else None,
        },
        reasons,
    )


def check_depth_contract(findings, cfg):
    """Exercise independently implemented semantics against explicit examples.

    The deliberately identical coordinates isolate the extra information in the
    provider depth categories.  Missing depth must not be inferred from them.
    These checks complement comparison of production outputs against raw data;
    they do not call the production tokenizer.
    """
    components = ["form", "direction", "start_side", "start_depth", "end_side", "end_depth"]
    findings.check("TOKEN_ATOMIC_COMPONENT_CONTRACT", cfg["atomic_components"], components)
    findings.check(
        "TOKEN_DEPTH_REGION_CONTRACT", cfg["depth_regions"]["ordered_regions"], list(DEPTH_REGIONS)
    )
    findings.check("TOKEN_DEPTH_RANK_CONTRACT", cfg["depth_regions"]["rank_by_region"], DEPTH_RANK)
    templates = {
        "|".join(parts)
        for parts in itertools.product(
            ("GROUND_PASS", "AERIAL_PASS", "CROSS", "HEADER", "CARRY"),
            ("FORWARD", "BACKWARD", "LATERAL", "STATIONARY"),
            ("LEFT", "CENTRE", "RIGHT"),
            DEPTH_REGIONS,
            ("LEFT", "CENTRE", "RIGHT"),
            DEPTH_REGIONS,
        )
    }
    findings.check("TOKEN_TEMPLATE_SIZE", cfg["raw_template_space_size"], 4500)
    findings.check("TOKEN_TEMPLATE_SET", set(cfg["raw_template_space"]), templates)
    findings.check("TOKEN_TEMPLATE_NO_DUPLICATES", len(cfg["raw_template_space"]), len(templates))

    def example(start_depth, end_depth):
        return {
            "actionType": "PASS",
            "action": "LOW_PASS",
            "start": {
                "lane": "LEFT_WING",
                "pitchPosition": start_depth,
                "adjCoordinates": {"x": 30, "y": 15},
            },
            "end": {
                "lane": "LEFT_WING",
                "pitchPosition": end_depth,
                "adjCoordinates": {"x": 40, "y": 15},
            },
        }

    labels = []
    for start_depth, end_depth, delta in (
        ("MIDDLE_THIRD", "FINAL_THIRD", 1),
        ("FINAL_THIRD", "OPPONENT_BOX", 1),
        ("MIDDLE_THIRD", "OPPONENT_BOX", 2),
        ("OPPONENT_BOX", "FINAL_THIRD", -1),
        ("FINAL_THIRD", "FINAL_THIRD", 0),
    ):
        label, parts, reasons = independent_token(example(start_depth, end_depth))
        expected = f"GROUND_PASS|FORWARD|LEFT|{start_depth}|LEFT|{end_depth}"
        findings.check("TOKEN_CONTROLLED_DEPTH_LABEL", label, expected)
        findings.check("TOKEN_CONTROLLED_DEPTH_DELTA", parts["depth_delta_steps"], delta)
        findings.check("TOKEN_CONTROLLED_DEPTH_NO_BARRIER", reasons, [])
        labels.append(label)
    findings.check("TOKEN_CONTROLLED_DISTINCT_DEPTHS", len(set(labels)), 5)
    for start_depth, end_depth in (
        (None, "OPPONENT_BOX"),
        ("FINAL_THIRD", None),
        ("NOT_A_REGION", "OPPONENT_BOX"),
    ):
        label, parts, reasons = independent_token(example(start_depth, end_depth))
        findings.check(
            "TOKEN_CONTROLLED_UNKNOWN_DEPTH_BARRIER", reasons, ["MISSING_OR_UNKNOWN_DEPTH_REGION"]
        )
        findings.check("TOKEN_CONTROLLED_UNKNOWN_DEPTH_LABEL", label, None)
        findings.check("TOKEN_CONTROLLED_UNKNOWN_DEPTH_DELTA", parts["depth_delta_steps"], None)
        findings.check(
            "TOKEN_CONTROLLED_UNKNOWN_DEPTH_RAW_PRESERVED",
            (parts["start_depth"], parts["end_depth"]),
            (start_depth, end_depth),
        )


def check_token_episode(
    findings,
    episode,
    window,
    raw,
    standard,
    records,
    transactions,
    coverage,
    entry,
    vocabulary,
    common_ids,
    empty_ids,
    one_ids,
    supply_by_contact,
):
    """Verify atomic tokens from original events and immutable local membership."""
    context = {"episode_id": episode["episode_id"], "match_id": episode["match_id"]}
    by_event = findings.unique(records, "event_id", "TOKEN_EVENT", **context)
    findings.check("TOKEN_ACTION_COVERAGE", set(by_event), set(window["actions"]), **context)
    chain_actions = defaultdict(list)
    chain_ordinal = Counter()
    expected_records = {}
    for ordinal, eid in enumerate(window["actions"], 1):
        event = raw[eid]
        cid = window["assignments"][eid]["chain_id"]
        chain_ordinal[cid] += 1
        label, components, reasons = independent_token(event)
        if cid is None:
            reasons.append("NO_LOCAL_CHAIN_MEMBERSHIP")
        if label is not None and label not in vocabulary:
            reasons.append("OUT_OF_DEVELOPMENT_VOCABULARY")
        barrier = bool(reasons)
        rid = episode["episode_id"] + ":E" + str(eid)
        token = "UNK" if barrier else vocabulary[label]
        expected = {
            "token_record_id": rid,
            "event_id": eid,
            "raw_index": event["index"],
            "period_id": event["periodId"],
            "chain_id": cid,
            "transaction_id": f"{episode['episode_id']}:{cid}" if cid else None,
            "episode_progression_ordinal": ordinal,
            "chain_progression_ordinal": chain_ordinal[cid] if cid else None,
            "action_type": event["actionType"],
            "raw_action": event.get("action"),
            "raw_token": label,
            "token_id": token,
            "is_barrier": barrier,
            "barrier_reasons": reasons,
            **components,
            "is_strict_ft_anchor_action": eid == window["first_id"],
            "start_raw_and_adjusted": event.get("start") or {},
            "end_raw_and_adjusted": event.get("end") or {},
            "start_lane_five": (event.get("start") or {}).get("lane"),
            "end_lane_five": (event.get("end") or {}).get("lane"),
            "start_region": zone(event),
            "end_region": zone(event, "end"),
            "raw_clock": event["gameTime"],
            "period_elapsed_s": float(clock(event)),
            "regulation_clock_s": float(clock(event) + (2700 if event["periodId"] == 2 else 0)),
        }
        expected.update(
            {
                key: episode[key]
                for key in (
                    "episode_id",
                    "parent_id",
                    "header_variant",
                    "representation_variant",
                    "match_id",
                    "split",
                    "squad_id",
                    "main_observation_eligible",
                )
            }
        )
        a, b = xy(event), xy(event, "end")
        expected["dx_adjusted_m"] = float(b[0] - a[0]) if a is not None and b is not None else None
        expected["dy_adjusted_m"] = float(b[1] - a[1]) if a is not None and b is not None else None
        actual = by_event.get(eid)
        if actual:
            for key, value in expected.items():
                findings.check(
                    "TOKEN_" + key.upper(), actual.get(key), value, event_id=eid, **context
                )
            link = standard[eid].get("pass_contact_link")
            attribute = actual.get("pass_contact_attribute_audit")
            if not link:
                findings.check("TOKEN_NO_FAKE_PASS_LINK", attribute, None, event_id=eid, **context)
            else:
                contact = link.get("linked_contact_event_id")
                inside = contact in window["context_ids"]
                same = (
                    contact is not None
                    and window["assignments"].get(contact, {}).get("chain_id") is not None
                    and window["assignments"][contact]["chain_id"] == cid
                )
                expected_attribute = {
                    "status": link.get("status"),
                    "linked_contact_event_id": contact,
                    "linked_contact_index": link.get("next_index"),
                    "linked_contact_action_type": link.get("next_action_type"),
                    "linked_contact_in_episode_window": inside,
                    "linked_contact_in_same_local_chain": same and inside,
                    "actual_receiver_id_raw_audit_only": link.get("receiver_id"),
                    "actual_receiver_type_raw_audit_only": link.get("receiver_type"),
                    "usable_in_window_teammate_contact_attribute": bool(
                        inside
                        and same
                        and str(link.get("status", "")).startswith("VERIFIED_TEAMMATE")
                    ),
                    "use_in_atomic_token": False,
                    "outside_window_link_is_audit_fact_only": bool(
                        contact is not None and not inside
                    ),
                }
                findings.check(
                    "TOKEN_CONTACT_ATTRIBUTE",
                    attribute,
                    expected_attribute,
                    event_id=eid,
                    **context,
                )
        expected_records[eid] = expected
        chain_actions[cid].append(expected)
        findings.coverage[(episode["header_variant"], episode["split"], "token_actions")] += 1
        findings.coverage[(episode["header_variant"], episode["split"], "token_barriers")] += (
            barrier
        )
        findings.coverage[(episode["header_variant"], episode["split"], "token_oov")] += (
            "OUT_OF_DEVELOPMENT_VOCABULARY" in reasons
        )

    refs = episode["local_chain_refs"]
    txmap = findings.unique(transactions, "transaction_id", "TRANSACTION", **context)
    expected_tids = [f"{episode['episode_id']}:{ref['chain_id']}" for ref in refs]
    if not refs:
        expected_tids = [episode["episode_id"] + ":NO_LOCAL_CHAIN"]
    findings.check("TRANSACTION_INTERSECTION_COVERAGE", set(txmap), set(expected_tids), **context)
    local_common = []
    for ref in refs or [None]:
        cid = ref["chain_id"] if ref else None
        tid = f"{episode['episode_id']}:{cid}" if cid else episode["episode_id"] + ":NO_LOCAL_CHAIN"
        tx = txmap.get(tid)
        if tx is None:
            continue
        rr = chain_actions[cid] if ref else []
        known = [record for record in rr if not record["is_barrier"]]
        barriers = [record for record in rr if record["is_barrier"]]
        complete = bool(ref["window_followup_complete"]) if ref else True
        common = bool(episode["main_observation_eligible"] and complete and not barriers and ref)
        check_fields = {
            "episode_id": episode["episode_id"],
            "parent_id": episode["parent_id"],
            "chain_id": cid,
            "intersection_event_ids": ref["event_ids"] if ref else [],
            "original_progression_count": len(rr),
            "known_token_count": len(known),
            "barrier_count": len(barriers),
            "barrier_token_record_ids": [r["token_record_id"] for r in barriers],
            "ordered_token_record_ids": [r["token_record_id"] for r in rr],
            "ordered_token_ids_with_barriers": [r["token_id"] for r in rr],
            "ordered_raw_tokens_with_unknowns": [r["raw_token"] for r in rr],
            "original_chain_action_ordinals": [r["chain_progression_ordinal"] for r in rr],
            "original_raw_indices": [r["raw_index"] for r in rr],
            "period_elapsed_s": [r["period_elapsed_s"] for r in rr],
            "partial_unknown": bool(barriers or not complete),
            "pattern_absence_fully_determinable": bool(complete and not barriers and ref),
            "known_positive_matches_are_observed_lower_bounds": bool(barriers or not complete),
            "is_observed_empty": not rr,
            "is_one_action": len(rr) == 1,
            "is_one_known_token": len(known) == 1,
            "common_eligible": common,
            "apriori_items": sorted({r["token_id"] for r in known}) if common else None,
            "prefixspan_sequence": [r["token_id"] for r in known] if common else None,
            "segments_are_not_transactions": True,
        }
        check_fields.update(
            {
                "window_followup_complete": complete,
                "local_window_observation_complete": complete,
                "chain_observation_complete": bool(ref["chain_observation_complete"])
                if ref
                else True,
            }
        )
        for field, expected_value in check_fields.items():
            findings.check(
                "TRANSACTION_" + field.upper(),
                tx.get(field),
                expected_value,
                transaction_id=tid,
                **context,
            )
        expected_segments, run = [], []
        for record in rr:
            if record["is_barrier"]:
                if run:
                    expected_segments.append(run)
                    run = []
            else:
                run.append(record)
        if run:
            expected_segments.append(run)
        segments = tx.get("known_segments", [])
        findings.check(
            "KNOWN_SEGMENT_COUNT",
            len(segments),
            len(expected_segments),
            transaction_id=tid,
            **context,
        )
        for seg, expected_segment in zip(segments, expected_segments):
            for key, source in (
                ("token_record_ids", "token_record_id"),
                ("token_ids", "token_id"),
                ("tokens", "raw_token"),
                ("original_chain_action_ordinals", "chain_progression_ordinal"),
                ("original_raw_indices", "raw_index"),
                ("period_elapsed_s", "period_elapsed_s"),
            ):
                findings.check(
                    "KNOWN_SEGMENT_" + key.upper(),
                    seg.get(key),
                    [r[source] for r in expected_segment],
                    transaction_id=tid,
                    **context,
                )
        if common:
            common_ids.append(tid)
            local_common.append(tid)
            if not rr:
                empty_ids.append(tid)
            if len(rr) == 1:
                one_ids.append(tid)
        findings.coverage[(episode["header_variant"], episode["split"], "transactions")] += 1
        findings.coverage[(episode["header_variant"], episode["split"], "common_transactions")] += (
            common
        )
        findings.coverage[(episode["header_variant"], episode["split"], "common_empty")] += (
            common and not rr
        )
        findings.coverage[(episode["header_variant"], episode["split"], "common_one")] += (
            common and len(rr) == 1
        )
    if coverage:
        expected_coverage = {
            "candidate_progression_count": len(window["actions"]),
            "transaction_ids": expected_tids,
            "common_transaction_ids": local_common,
            "null_chain_progression_record_ids": [
                r["token_record_id"] for r in chain_actions[None]
            ],
            "null_chain_progression_count": len(chain_actions[None]),
            "has_null_chain_progression": bool(chain_actions[None]),
            "all_empty_local_chains_retained": True,
            "all_single_action_local_chains_retained": True,
        }
        for field, expected_value in expected_coverage.items():
            findings.check(
                "TOKEN_COVERAGE_" + field.upper(), coverage.get(field), expected_value, **context
            )
    if entry:
        findings.check(
            "ENTRY_CONTEXT_NOT_TOKEN_SOURCE", entry.get("is_main_token_source"), False, **context
        )
        expected_entry = []
        for eid in supply_by_contact.get(window["first_id"], []):
            event = raw[eid]
            if (
                event["index"] < window["first_index"]
                and event.get("squadId") == episode["squad_id"]
            ):
                expected_entry.append((eid, "PRE_ANCHOR_VERIFIED_SUPPLY_PASS"))
        carry = episode.get("carry_evidence_event_id")
        if (
            carry is not None
            and carry in raw
            and raw[carry]["index"] < window["first_index"]
            and raw[carry]["actionType"] == "DRIBBLE"
        ):
            expected_entry.append((carry, "PRE_ANCHOR_CORROBORATED_CARRY_INTERVAL"))
        findings.check(
            "ENTRY_CONTEXT_SOURCE_COVERAGE",
            [
                (row["event_id"], row["reason"])
                for row in entry.get("pre_anchor_supply_actions", [])
            ],
            expected_entry,
            **context,
        )
        if coverage:
            findings.check(
                "ENTRY_CONTEXT_COVERAGE_IDS",
                coverage.get("entry_context_action_ids"),
                [eid for eid, _ in expected_entry],
                **context,
            )
        for action in entry.get("pre_anchor_supply_actions", []):
            eid = action["event_id"]
            findings.check(
                "ENTRY_PRECEDES_WINDOW",
                raw[eid]["index"] < window["first_index"],
                True,
                event_id=eid,
                **context,
            )
            findings.check("ENTRY_NOT_MAIN_TOKEN", eid in by_event, False, event_id=eid, **context)
            findings.check(
                "ENTRY_NOT_TOKEN_FLAG", action.get("is_main_token"), False, event_id=eid, **context
            )
            _, parts, _ = independent_token(raw[eid])
            expected_depth = {
                key: parts[key]
                for key in (
                    "start_depth",
                    "end_depth",
                    "start_depth_rank",
                    "end_depth_rank",
                    "depth_delta_steps",
                )
            }
            a, b = xy(raw[eid]), xy(raw[eid], "end")
            expected_depth["dx_adjusted_m"] = (
                float(b[0] - a[0]) if a is not None and b is not None else None
            )
            findings.check(
                "ENTRY_DEPTH_CONTEXT",
                action.get("depth_context"),
                expected_depth,
                event_id=eid,
                **context,
            )


def check_feature_episode(
    findings,
    episode,
    window,
    raw,
    standard,
    row,
    ledger,
    matrix,
    cfg,
    transform,
    fit_values,
    sample_ids,
    clips,
):
    context = {"episode_id": episode["episode_id"], "match_id": episode["match_id"]}
    values, c, valid_pairs = independent_features(window, raw)
    ids = window["actions"]
    events = [raw[eid] for eid in ids]
    unknown = {
        "geometry": sum(direction(e) is None for e in events),
        "start_lane": sum(lane(e) is None for e in events),
        "pass_end_lane": sum(e["actionType"] == "PASS" and lane(e, "end") is None for e in events),
        "start_zone": sum(zone(e) not in ZONES for e in events),
        "end_zone": sum(zone(e, "end") not in ZONES for e in events),
        "pass_form": sum(
            e["actionType"] == "PASS" and e.get("action") not in FORMS for e in events
        ),
        "local_chain": sum(window["assignments"][eid]["chain_id"] is None for eid in ids),
    }
    candidates = [
        (a, b)
        for a, b in zip(ids, ids[1:])
        if window["assignments"][a]["chain_id"] is not None
        and window["assignments"][a]["chain_id"] == window["assignments"][b]["chain_id"]
    ]
    denominator = {
        "progression_actions": len(ids),
        "passes": c["pass_count"],
        "carries": c["carry_count"],
        "known_start_lane": c["known_start_lane_count"],
        "known_geometry": c["valid_geometry_count"],
        "known_start_zone": c["known_start_region_count"],
        "known_depth_pair": c["known_depth_pair_count"],
        "known_end_zone": c["known_end_region_count"],
        "recognized_pass_form": c["recognized_pass_count"],
        "valid_consecutive_progression_pairs": len(valid_pairs),
        "candidate_consecutive_progression_pairs": len(candidates),
        "passes_with_two_known_lanes": c["known_pass_lane_count"],
    }
    numerator = {
        "start_lanes": dict(Counter(lane(e) for e in events if lane(e) is not None)),
        "directions": dict(Counter(direction(e) for e in events if direction(e) is not None)),
        "start_zones": dict(Counter(zone(e) for e in events if zone(e) in ZONES)),
        "end_zones": dict(Counter(zone(e, "end") for e in events if zone(e, "end") in ZONES)),
        "depth_transitions": dict(
            Counter(
                zone(e) + ">" + zone(e, "end")
                for e in events
                if zone(e) in ZONES and zone(e, "end") in ZONES
            )
        ),
        "depth_advance": c["depth_advance:numerator"],
        "depth_retreat": c["depth_retreat:numerator"],
        "depth_same": c["depth_same:numerator"],
        "depth_delta_sum": c["depth_delta_sum"],
        "depth_abs_delta_sum": c["depth_abs_delta_sum"],
        "pass_forms": dict(
            Counter(
                FORMS[e["action"]]
                for e in events
                if e["actionType"] == "PASS" and e.get("action") in FORMS
            )
        ),
        "back_then_forward": c["back_then_forward_share:numerator"],
        "lateral_then_forward": c["lateral_then_forward_share:numerator"],
        "opposite_flank_pass": c["opposite_flank_pass_share:numerator"],
    }
    reasons = []
    if not window["main_eligible"]:
        reasons.append("OUTSIDE_MAIN_OBSERVATION_POPULATION")
    if not ids:
        reasons.append("NO_PASS_DRIBBLE_BEHAVIOR")
    if not window["complete"]:
        reasons.append("INCOMPLETE_WINDOW_ENDING")
    for key, reason in (
        ("geometry", "UNKNOWN_PROGRESSION_GEOMETRY"),
        ("start_lane", "UNKNOWN_START_LANE"),
        ("pass_end_lane", "UNKNOWN_PASS_END_LANE"),
        ("start_zone", "UNKNOWN_RECORDED_START_ZONE"),
        ("end_zone", "UNKNOWN_RECORDED_END_ZONE"),
        ("pass_form", "UNKNOWN_PASS_FORM"),
        ("local_chain", "NO_LOCAL_CHAIN_MEMBERSHIP"),
    ):
        if unknown[key]:
            reasons.append(reason)
    eligible = not reasons
    findings.check("FEATURE_COLUMN_SET", set(row["features"]), set(values), **context)
    for name, value in values.items():
        findings.check("FEATURE_VALUE", row["features"].get(name), value, feature=name, **context)
        if value is not None:
            applicability = "OBSERVED_KNOWN_SUBSET" if any(unknown.values()) else "OBSERVED"
        elif name in {
            "ground_pass_share",
            "aerial_pass_share",
            "cross_share",
            "header_pass_share",
            "opposite_flank_pass_share",
        }:
            applicability = "STRUCTURAL_NA" if c["pass_count"] == 0 else "UNKNOWN"
        elif name in {"back_then_forward_share", "lateral_then_forward_share"}:
            applicability = (
                "STRUCTURAL_NA" if not candidates and unknown["local_chain"] == 0 else "UNKNOWN"
            )
        else:
            applicability = "STRUCTURAL_NA" if not ids else "UNKNOWN"
        findings.check(
            "FEATURE_APPLICABILITY",
            row["applicability"].get(name),
            applicability,
            feature=name,
            **context,
        )
    for key, value in (
        ("denominators", denominator),
        ("numerators", numerator),
        ("unknown_counts", unknown),
        ("behavior_event_ids", ids),
        ("observed_span_s", c["observed_span_s"]),
        ("cluster_eligible", eligible),
        ("cluster_ineligibility_reasons", reasons),
        ("window_followup_complete", window["complete"]),
        ("main_observation_eligible", window["main_eligible"]),
    ):
        findings.check("FEATURE_" + key.upper(), row.get(key), value, **context)
    ledgermap = findings.unique(ledger, "event_id", "FEATURE_LEDGER_EVENT", **context)
    findings.check("FEATURE_LEDGER_COVERAGE", set(ledgermap), set(ids), **context)
    for eid in ids:
        event, actual = raw[eid], ledgermap.get(eid)
        if actual is None:
            continue
        a, b = xy(event), xy(event, "end")
        g = None
        if a is not None and b is not None:
            dx, dy = b[0] - a[0], b[1] - a[1]
            g = {
                "direction": direction(event),
                "dx": str(dx),
                "dy": str(dy),
                "displacement": math.hypot(float(dx), float(dy)),
                "lateral_displacement": abs(float(dy)),
            }
        expected = {
            "index": event["index"],
            "period_id": event["periodId"],
            "chain_id": window["assignments"][eid]["chain_id"],
            "raw_time": event["gameTime"]["gameTimeInSec"],
            "action_type": event["actionType"],
            "raw_action": event.get("action"),
            "form": FORMS.get(event.get("action")) if event["actionType"] == "PASS" else "carry",
            "geometry": g,
            "start": event.get("start"),
            "end": event.get("end"),
            "start_lane": (event.get("start") or {}).get("lane"),
            "end_lane": (event.get("end") or {}).get("lane"),
            "start_zone": zone(event),
            "end_zone": zone(event, "end"),
            "start_depth_rank": DEPTH_RANK.get(zone(event)),
            "end_depth_rank": DEPTH_RANK.get(zone(event, "end")),
            "depth_delta_steps": (
                DEPTH_RANK[zone(event, "end")] - DEPTH_RANK[zone(event)]
                if zone(event) in ZONES and zone(event, "end") in ZONES
                else None
            ),
            "pass_contact_link": standard[eid].get("pass_contact_link")
            if event["actionType"] == "PASS"
            else None,
            "at_first_ft_contact": eid == window["first_id"],
        }
        for key, value in expected.items():
            findings.check(
                "FEATURE_LEDGER_" + key.upper(), actual.get(key), value, event_id=eid, **context
            )
    group = (episode["header_variant"], episode["split"])
    for label, value in (
        ("feature_episodes", 1),
        ("main_observations", window["main_eligible"]),
        ("cluster_eligible", eligible),
        ("cluster_one_action", eligible and len(ids) == 1),
        ("main_no_actions", window["main_eligible"] and not ids),
        ("feature_actions", len(ids)),
    ):
        findings.coverage[(*group, label)] += value
    findings.check("MATRIX_ELIGIBILITY_COVERAGE", matrix is not None, eligible, **context)
    if eligible:
        sample_ids[episode["header_variant"] + ":" + episode["split"]].append(episode["episode_id"])
        expected_vector, imputed = [], []
        for name in transform["columns"]:
            stat, value = transform["statistics"][name], values[name]
            if value is None:
                imputed.append(name)
                findings.check(
                    "NO_UNKNOWN_IMPUTED_IN_MODEL",
                    row["applicability"][name],
                    "STRUCTURAL_NA",
                    feature=name,
                    **context,
                )
            z = (
                0.0
                if value is None or not stat["active"]
                else (value - stat["mean"]) / stat["population_std"]
            )
            if abs(z) > 4:
                clips[(*group, name)] += 1
            expected_vector.append(
                max(-4, min(4, z)) * stat["group_factor"] if stat["active"] else 0.0
            )
            if group == ("primary", "development") and value is not None:
                fit_values[name].append(value)
        if matrix:
            findings.check(
                "MATRIX_DIMENSION", len(matrix["model_input"]), len(transform["columns"]), **context
            )
            for i, (actual, expected) in enumerate(zip(matrix["model_input"], expected_vector)):
                findings.check(
                    "MATRIX_FROZEN_TRANSFORM_VALUE", actual, expected, column=i, **context
                )
            findings.check(
                "MATRIX_STRUCTURAL_NA_COLUMNS", matrix["structural_na_columns"], imputed, **context
            )
            findings.check(
                "MATRIX_TRANSFORM_VERSION",
                matrix["transform_version"],
                "feature_transform_v1.1_depth",
                **context,
            )
            for key in ("episode_id", "parent_id", "match_id", "header_variant", "split"):
                findings.check(
                    "MATRIX_METADATA", matrix.get(key), episode[key], field=key, **context
                )
    return eligible, values


def local_terminal_reason(chain_ids, parent, events, positions, primary, standard, header):
    """Read the first actual local closure after a saved chain's final event.

    Parent terminal metadata were independently audited earlier; use that
    boundary only when no earlier, observed local break has occurred.
    This does not replay the production parent/local segmenter.
    """
    last = chain_ids[-1]
    if events[positions[last]]["actionType"] == "SHOT":
        return "SHOT"
    boundary = parent.get("boundary_event_id")
    boundary_pos = positions.get(boundary, len(events))
    for pos in range(positions[last] + 1, len(events)):
        event = events[pos]
        if pos >= boundary_pos:
            return parent["end_reason"]
        typ = event["actionType"]
        if typ in {"BLOCK", "CLEARANCE", "GK_SAVE"}:
            return "DISPUTED_TOUCH_OR_DEFENSIVE_INTERVENTION"
        if typ in REGAIN and event.get("squadId") != parent["squad_id"]:
            return "DISPUTED_TOUCH_OR_DEFENSIVE_INTERVENTION"
        if header and primary[event["id"]].get("isolated_header_boundary_ambiguous"):
            return "DISPUTED_TOUCH_OR_DEFENSIVE_INTERVENTION"
        if typ in REGAIN:
            previous = events[pos - 1] if pos else None
            link = (
                (standard.get(previous["id"], {}).get("pass_contact_link") or {})
                if previous
                else {}
            )
            linked = (
                previous
                and previous["actionType"] == "PASS"
                and link.get("linked_contact_event_id") == event["id"]
                and link.get("status") == "VERIFIED_TEAMMATE_CONTACT_REGAIN_NOT_RECEPTION"
            )
            if not linked:
                return "REGAIN_CONTACT"
    return parent["end_reason"]


def expected_reasons(parent, first, raw):
    if first is None:
        return ["NO_OBSERVED_FT_ANCHOR"], "NO_OBSERVED_FT"
    reasons = []
    phase = raw[first].get("phase")
    if parent["left_censored"]:
        reasons.append("PARENT_LEFT_TRUNCATED_TRUE_FIRST_ARRIVAL_UNKNOWN")
    if phase == "SET_PIECE":
        reasons.append("ANCHOR_PHASE_SET_PIECE")
    elif phase is None:
        reasons.append("ANCHOR_PHASE_UNKNOWN")
    elif phase not in MAIN_PHASES:
        reasons.append("ANCHOR_PHASE_OUTSIDE_MAIN_ATTACKING_PHASES")
    stratum = (
        "LEFT_TRUNCATED_OBSERVED_FT"
        if parent["left_censored"]
        else "SET_PIECE_PHASE_OBSERVED_FT"
        if phase == "SET_PIECE"
        else "UNKNOWN_PHASE_OBSERVED_FT"
        if phase is None
        else "OTHER_PHASE_OBSERVED_FT"
        if phase not in MAIN_PHASES
        else "MAIN_NON_SET_PIECE_PHASE_OBSERVED_FT"
    )
    return reasons, stratum


def check_sample(
    findings,
    parent,
    ledger,
    episode,
    result,
    window,
    raw,
    events,
    positions,
    primary,
    assignments,
    standard,
    anchor,
    anchor_state,
    all_anchors,
    xg,
    split,
    header,
):
    context = {"parent_id": parent["parent_id"], "match_id": parent["match_id"]}
    first = window["first_id"] if window else None
    reasons, stratum = expected_reasons(parent, first, raw)
    boundary = raw.get(parent.get("boundary_event_id"))
    scope = {
        key: parent[key]
        for key in (
            "start_event_id",
            "start_index",
            "start_reason",
            "left_censored",
            "end_reason",
            "right_censored",
            "boundary_event_id",
            "last_assigned_event_id",
            "event_ids",
            "own_handling_ids",
            "own_ball_action_ids",
            "shot_ids",
        )
    }
    scope.update(
        {
            "boundary_index": boundary["index"] if boundary else None,
            "last_assigned_index": raw[parent["last_assigned_event_id"]]["index"],
        }
    )
    metadata = {
        "parent_id": parent["parent_id"],
        "match_id": parent["match_id"],
        "squad_id": parent["squad_id"],
        "period_id": parent["period_id"],
        "split": split,
        "header_variant": header,
        "representation_variant": "primary" if header == "primary" else "sensitivity",
        "parent_scope": scope,
        "first_ft_event_id": first,
        "first_ft_anchor_id": anchor["anchor_id"] if anchor else None,
        "first_ft_phase": raw[first].get("phase") if first else None,
        "first_ft_source": anchor["arrival_source"] if anchor else None,
        "first_ft_has_set_piece_id": ((raw[first].get("setPiece") or {}).get("id") is not None)
        if first
        else None,
        "main_observation_eligible": not reasons,
        "main_observation_reasons": reasons,
        "observation_stratum": stratum,
        "episode_id": parent["parent_id"] + ":FT:EP1" if first else None,
    }
    for key, value in metadata.items():
        findings.check("PARENT_LEDGER_" + key.upper(), ledger.get(key), value, **context)
    findings.check("EPISODE_FIRST_FT_COVERAGE", episode is not None, first is not None, **context)
    if not window or episode is None:
        return
    for key in (
        "parent_id",
        "match_id",
        "squad_id",
        "period_id",
        "split",
        "header_variant",
        "representation_variant",
        "parent_scope",
        "first_ft_event_id",
        "first_ft_anchor_id",
        "first_ft_phase",
        "first_ft_source",
        "first_ft_has_set_piece_id",
        "main_observation_eligible",
        "main_observation_reasons",
        "observation_stratum",
        "episode_id",
    ):
        findings.check("EPISODE_METADATA", episode.get(key), metadata[key], field=key, **context)
    stop = window["stop"]
    actual_phase = bool(
        stop and stop.get("squadId") == parent["squad_id"] and stop.get("phase") == "SET_PIECE"
    )
    actual_restart = bool(stop and restart(stop))
    stop_rule = (
        "OWN_SET_PIECE_AND_ACTUAL_RESTART"
        if actual_phase and actual_restart
        else "OWN_PHASE_SET_PIECE"
        if actual_phase
        else "ACTUAL_EXPLICIT_RESTART"
        if stop
        else "RECORDED_PARENT_END"
    )
    shots = [eid for eid in window["own_ids"] if raw[eid]["actionType"] == "SHOT"]
    at = [eid for eid in shots if raw[eid]["index"] == window["first_index"]]
    after = [eid for eid in shots if raw[eid]["index"] > window["first_index"]]
    chain_members = defaultdict(list)
    all_chain_members = defaultdict(list)
    for eid in parent["event_ids"]:
        cid = assignments[eid]["chain_id"]
        if cid:
            all_chain_members[cid].append(eid)
            if eid in window["own_ids"]:
                chain_members[cid].append(eid)
    refs = findings.unique(episode["local_chain_refs"], "chain_id", "EPISODE_CHAIN", **context)
    findings.check("EPISODE_LOCAL_INTERSECTION_COVERAGE", set(refs), set(chain_members), **context)
    unknown_end = {
        "NO_VIDEO_RIGHT_CENSOR",
        "FILE_END_RIGHT_CENSOR",
        "FOUL_UNRESOLVED_END",
        "REFEREE_INTERRUPTION_UNRESOLVED",
    }
    for cid, ids in chain_members.items():
        ref = refs.get(cid)
        if ref is None:
            continue
        full = all_chain_members[cid]
        terminal = local_terminal_reason(
            full, parent, events, positions, primary, standard, header != "primary"
        )
        complete = terminal not in unknown_end
        includes_end = stop is None or raw[full[-1]]["index"] < stop["index"]
        expected = {
            "event_ids": ids,
            "indices": [raw[eid]["index"] for eid in ids],
            "handling_ids": [eid for eid in ids if raw[eid]["actionType"] in HANDLING],
            "ball_action_ids": [
                eid for eid in ids if raw[eid]["actionType"] in HANDLING | RESTART_TYPES
            ],
            "shot_ids": [eid for eid in ids if raw[eid]["actionType"] == "SHOT"],
            "contains_anchor": first in ids,
            "chain_end_reason": terminal,
            "end_reason": terminal,
            "chain_observation_complete": complete,
            "terminal_observation_unknown": not complete,
            "window_followup_complete": bool(not includes_end or complete),
            "window_includes_chain_end": includes_end,
            "window_start_truncated_at_anchor": raw[full[0]]["index"] < window["first_index"],
            "original_start_index": raw[full[0]]["index"],
            "original_last_index": raw[full[-1]]["index"],
        }
        for key, value in expected.items():
            findings.check(
                "LOCAL_WINDOW_" + key.upper(), ref.get(key), value, chain_id=cid, **context
            )
        findings.coverage[(header, split, "complete_local_intersections")] += (
            not includes_end or complete
        )
        findings.coverage[(header, split, "unknown_local_intersections")] += (
            includes_end and not complete
        )
    null = [eid for eid in window["own_ids"] if assignments[eid]["chain_id"] is None]
    expected = {
        "first_ft_index": window["first_index"],
        "first_ft_strict_period_elapsed_s": float(clock(raw[first])),
        "first_ft_strict_regulation_clock_s": float(
            clock(raw[first]) + (2700 if parent["period_id"] == 2 else 0)
        ),
        "first_ft_anchor_action_type": raw[first]["actionType"],
        "restart_origin": parent["start_reason"] == "EXPLICIT_RESTART",
        "main_without_restart_origin_eligible": window["main_eligible"]
        and parent["start_reason"] != "EXPLICIT_RESTART",
        "behavior_event_ids": window["own_ids"],
        "behavior_event_indices": [raw[eid]["index"] for eid in window["own_ids"]],
        "window_context_event_ids": window["context_ids"],
        "window_context_event_indices": [raw[eid]["index"] for eid in window["context_ids"]],
        "behavior_start_index": window["first_index"],
        "behavior_end_index": raw[window["own_ids"][-1]]["index"],
        "behavior_start_event_id": window["own_ids"][0],
        "behavior_end_event_id": window["own_ids"][-1],
        "window_context_end_index": raw[window["context_ids"][-1]]["index"],
        "exclusive_stop_event_id": stop["id"] if stop else None,
        "exclusive_stop_index": stop["index"] if stop else None,
        "exclusive_stop_action_type": stop["actionType"] if stop else None,
        "exclusive_stop_action": stop.get("action") if stop else None,
        "exclusive_stop_phase": stop.get("phase") if stop else None,
        "exclusive_stop_squad_id": stop.get("squadId") if stop else None,
        "stop_rule": stop_rule,
        "window_end_reason": stop_rule if stop else parent["end_reason"],
        "window_followup_complete": window["complete"],
        "followup_complete_to_window_end": window["complete"],
        "window_right_censored": not window["complete"],
        "parent_right_censored": parent["right_censored"],
        "window_shot_ids": shots,
        "shots_at_anchor_ids": at,
        "shots_strictly_after_anchor_ids": after,
        "progression_event_ids": window["actions"],
        "has_pass_dribble_behavior": bool(window["actions"]),
        "kmeans_base_eligible": window["main_eligible"] and bool(window["actions"]),
        "apriori_base_eligible": window["main_eligible"],
        "prefixspan_base_eligible": window["main_eligible"],
        "null_chain_event_ids": null,
        "null_chain_event_indices": [raw[eid]["index"] for eid in null],
        "state_at_first_ft": anchor_state["state_before_contact"],
        "carry_interval_state": anchor_state["carry_interval_state"],
        "entry_context_event_ids": anchor["event_ids_for_evidence"],
        "carry_evidence_event_id": anchor["carry_evidence_event_id"],
        "pre_anchor_carry_evidence_event_id": anchor["carry_evidence_event_id"],
    }
    for key, value in expected.items():
        findings.check("EPISODE_" + key.upper(), episode.get(key), value, **context)
    findings.check("EPISODE_RESULT_ONE_TO_ONE", result is not None, True, **context)
    if result:
        nonpen = [eid for eid in shots if raw[eid].get("action") != "PENALTY_KICK"]
        total = float(sum((Decimal(str(xg[eid])) for eid in shots), Decimal(0)))
        npxg = float(sum((Decimal(str(xg[eid])) for eid in nonpen), Decimal(0)))
        boxids = [
            a["anchor_id"]
            for a in all_anchors
            if a["parent_id"] == parent["parent_id"]
            and a["target"] == "BOX"
            and a["observed_contact_event_id"] in window["context_ids"]
        ]
        expected_result = {
            "window_shot_ids": shots,
            "shots_at_anchor_ids": at,
            "shots_strictly_after_anchor_ids": after,
            "window_nonpenalty_shot_ids": nonpen,
            "observed_shot_count": len(shots),
            "observed_nonpenalty_shot_count": len(nonpen),
            "observed_xg": total,
            "observed_nonpenalty_xg": npxg,
            "shot_count_if_complete": len(shots) if window["complete"] else None,
            "xg_if_complete": total if window["complete"] else None,
            "nonpenalty_xg_if_complete": npxg if window["complete"] else None,
            "followup_complete_to_window_end": window["complete"],
            "window_right_censored": not window["complete"],
            "parent_right_censored": parent["right_censored"],
            "window_box_anchor_ids": boxids,
            "first_box_anchor_id_in_window": boxids[0] if boxids else None,
            "box_observation": "OBSERVED"
            if boxids
            else "NOT_OBSERVED_WITHIN_COMPLETE_WINDOW"
            if window["complete"]
            else "UNKNOWN_CONTINUATION",
            "true_first_arrival_unknown_left_truncation": parent["left_censored"],
        }
        for key, value in expected_result.items():
            findings.check("EPISODE_RESULT_" + key.upper(), result.get(key), value, **context)
    for label, condition in (
        ("episodes", True),
        ("main_shot_anchor", window["main_eligible"] and raw[first]["actionType"] == "SHOT"),
        (
            "main_restart_origin",
            window["main_eligible"] and parent["start_reason"] == "EXPLICIT_RESTART",
        ),
        ("main_right_censored", window["main_eligible"] and not window["complete"]),
        ("exclusive_stops", stop is not None),
    ):
        findings.coverage[(header, split, label)] += condition
    if window["main_eligible"] and (
        not window["actions"] or raw[first]["actionType"] == "SHOT" or not window["complete"]
    ):
        key = (
            "empty"
            if not window["actions"]
            else "shot_anchor"
            if raw[first]["actionType"] == "SHOT"
            else "right_censored"
        )
        if len(findings.examples[key]) < 3:
            findings.examples[key].append(
                {
                    "episode_id": episode["episode_id"],
                    "match_id": parent["match_id"],
                    "first_event_id": first,
                    "first_index": window["first_index"],
                    "first_clock": raw[first]["gameTime"],
                    "behavior_action_ids": window["actions"],
                    "shot_ids": shots,
                    "window_complete": window["complete"],
                }
            )


def audit(base, output):
    rep, arr, joins, pre = [
        base / "outputs" / name
        for name in (
            "representation_v0_1",
            "arrival_v0_1",
            "analysis_join_v0_1",
            "preprocessing_v1",
        )
    ]
    raw_root = base.parent / "IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data"
    cfgpaths = {
        name: base / "configs" / name
        for name in (
            "sample_policy_v1.json",
            "feature_dictionary_v1.json",
            "token_dictionary_v1.json",
            "match_split_v1.json",
        )
    }
    paths = {
        "standard": rep / "standard_action.jsonl.gz",
        "primary_assignments": rep / "event_assignment.jsonl.gz",
        "header_assignments": rep / "sensitivity_event_assignment.jsonl.gz",
        "primary_parents": rep / "parent_attack.jsonl.gz",
        "header_parents": rep / "sensitivity_parent_attack.jsonl.gz",
        "primary_anchors": arr / "arrival_anchor.jsonl.gz",
        "header_anchors": arr / "sensitivity_arrival_anchor.jsonl.gz",
        "primary_states": joins / "state_at_anchor.jsonl.gz",
        "header_states": joins / "sensitivity_state_at_anchor.jsonl.gz",
    }
    for name in (
        "sample_parent_ledger",
        "episode_first_ft",
        "episode_result",
        "feature_table",
        "behavior_action_ledger",
        "feature_matrix",
        "token_ledger",
        "token_transactions",
        "token_episode_coverage",
        "token_entry_context",
    ):
        paths[name] = pre / (name + ".jsonl.gz")
    jsonpaths = {
        name: pre / name
        for name in (
            "feature_transform.json",
            "feature_model_samples.json",
            "feature_summary.json",
            "token_common_sample.json",
            "token_summary.json",
            "sample_policy_summary.json",
        )
    }
    all_inputs = {**paths, **cfgpaths, **jsonpaths}
    all_inputs["raw_matches"] = raw_root / "matches/matches_743.json"
    for mid in range(122838, 123144):
        all_inputs[f"raw_events:{mid}"] = raw_root / "events" / f"events_{mid}.json"
        all_inputs[f"raw_kpis:{mid}"] = raw_root / "events_kpis" / f"events_kpis_{mid}.json"
    missing = [str(path) for path in all_inputs.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Complete preprocessing outputs required: " + ", ".join(missing))
    before = snapshot(all_inputs)
    for summary, names in (
        (
            "sample_policy_summary.json",
            ("sample_parent_ledger", "episode_first_ft", "episode_result"),
        ),
        ("feature_summary.json", ("feature_table", "behavior_action_ledger", "feature_matrix")),
        (
            "token_summary.json",
            ("token_ledger", "token_transactions", "token_episode_coverage", "token_entry_context"),
        ),
    ):
        if jsonpaths[summary].stat().st_mtime_ns < max(
            paths[name].stat().st_mtime_ns for name in names
        ):
            raise RuntimeError("Completion summary predates output tables: " + summary)
    samplecfg, featurecfg, tokencfg, splitcfg = [load(cfgpaths[name]) for name in cfgpaths]
    transform, model_samples, feature_summary, common, token_summary, sample_summary = [
        load(jsonpaths[name]) for name in jsonpaths
    ]
    findings = Findings()
    matches = sorted(
        load(all_inputs["raw_matches"]), key=lambda row: (row["scheduledDate"], row["id"])
    )
    expected_splits = {
        row["id"]: "development" if index < 216 else "validation"
        for index, row in enumerate(matches)
    }
    for split in ("development", "validation"):
        findings.check(
            "SPLIT_RAW_DATE_INDEPENDENT",
            splitcfg[split]["match_ids"],
            [row["id"] for row in matches if expected_splits[row["id"]] == split],
            split=split,
        )
    findings.check(
        "SPLIT_DISJOINT",
        set(splitcfg["development"]["match_ids"]) & set(splitcfg["validation"]["match_ids"]),
        set(),
    )
    columns = [name for group in featurecfg["feature_groups"].values() for name in group["columns"]]
    findings.check("FEATURE_REPRESENTATION_VERSION", featurecfg["version"], "1.1.0")
    findings.check("TOKEN_REPRESENTATION_VERSION", tokencfg["version"], "1.1.0")
    findings.check("FEATURE_SUMMARY_DIMENSION", feature_summary["feature_count"], 36)
    findings.check("FEATURE_WHITELIST", transform["columns"], columns)
    findings.check("FEATURE_WHITELIST_DIMENSION", len(set(columns)), 36)
    depth_columns = (
        ["start_" + label.lower() + "_share" for label in DEPTH_REGIONS]
        + ["end_" + label.lower() + "_share" for label in DEPTH_REGIONS]
        + [
            "depth_advance_share",
            "depth_retreat_share",
            "depth_same_share",
            "mean_depth_delta_steps",
            "mean_abs_depth_delta_steps",
        ]
    )
    findings.check(
        "DEPTH_FEATURE_GROUP", featurecfg["feature_groups"]["depth"]["columns"], depth_columns
    )
    expected_weights = {
        "space": 0.15,
        "direction": 0.15,
        "depth": 0.20,
        "supply": 0.15,
        "carry": 0.10,
        "continuation": 0.15,
        "scale": 0.10,
    }
    findings.check(
        "FEATURE_GROUP_WEIGHTS",
        {name: group["weight"] for name, group in featurecfg["feature_groups"].items()},
        expected_weights,
    )
    findings.check(
        "OBSOLETE_DEPTH_ALIASES_ABSENT",
        {"end_box_share", "end_outside_ft_share"} & set(columns),
        set(),
    )
    findings.check("FIT_VARIANT", transform["fit_variant"], "primary")
    findings.check("FIT_SPLIT", transform["fit_split"], "development")
    findings.check(
        "MAIN_PHASE_CONTRACT",
        set(samplecfg["main_observation"]["allowed_anchor_phases"]),
        MAIN_PHASES,
    )
    vocabulary = {row["token"]: row["token_id"] for row in tokencfg["vocabulary"]}
    check_depth_contract(findings, tokencfg)
    findings.check("TRANSFORM_VERSION", transform["version"], "feature_transform_v1.1_depth")
    fit_values = {name: [] for name in columns}
    fit_tokens, fit_episode_ids, sample_ids, clips = Counter(), [], defaultdict(list), Counter()
    common_ids, empty_ids, one_ids = [], [], []
    cursors = {name: Cursor(path) for name, path in paths.items() if name != "primary_assignments"}
    seen_parent_ids, seen_episode_ids, seen_transaction_ids = set(), set(), set()
    match_coverage = []

    def by_episode(rows):
        out = defaultdict(list)
        for row in rows:
            out[row["episode_id"]].append(row)
        return out

    for mid, primary_rows in grouped(paths["primary_assignments"]):
        tables = {name: cursor.take(mid) for name, cursor in cursors.items()}
        events = load(all_inputs[f"raw_events:{mid}"])
        raw = findings.unique(events, "id", "RAW_EVENT", match_id=mid)
        positions = {event["id"]: index for index, event in enumerate(events)}
        primary = findings.unique(primary_rows, "event_id", "PRIMARY_ASSIGNMENT", match_id=mid)
        standard = findings.unique(tables["standard"], "event_id", "STANDARD_ACTION", match_id=mid)
        supply_by_contact = defaultdict(list)
        for eid, action in standard.items():
            link = action.get("pass_contact_link") or {}
            if raw[eid]["actionType"] == "PASS" and str(link.get("status", "")).startswith(
                "VERIFIED_TEAMMATE"
            ):
                supply_by_contact[link.get("linked_contact_event_id")].append(eid)
        xg = {}
        for row in load(all_inputs[f"raw_kpis:{mid}"]):
            if row["kpiId"] == 82:
                findings.check(
                    "UNIQUE_RAW_XG_ROW",
                    row["eventId"] in xg,
                    False,
                    match_id=mid,
                    shot_id=row["eventId"],
                )
                xg[row["eventId"]] = row["value"]
        findings.check(
            "RAW_SHOT_XG_COVERAGE",
            set(xg),
            {e["id"] for e in events if e["actionType"] == "SHOT"},
            match_id=mid,
        )
        ledger_map = findings.unique(
            tables["sample_parent_ledger"], "parent_id", "SAMPLE_PARENT", match_id=mid
        )
        episodes = findings.unique(
            tables["episode_first_ft"], "parent_id", "EPISODE_PARENT", match_id=mid
        )
        results = findings.unique(
            tables["episode_result"], "episode_id", "EPISODE_RESULT", match_id=mid
        )
        features = findings.unique(
            tables["feature_table"], "episode_id", "FEATURE_EPISODE", match_id=mid
        )
        matrices = findings.unique(
            tables["feature_matrix"], "episode_id", "MATRIX_EPISODE", match_id=mid
        )
        token_cover = findings.unique(
            tables["token_episode_coverage"], "episode_id", "TOKEN_COVERAGE_EPISODE", match_id=mid
        )
        entry = findings.unique(
            tables["token_entry_context"], "episode_id", "ENTRY_CONTEXT_EPISODE", match_id=mid
        )
        feature_ledger = by_episode(tables["behavior_action_ledger"])
        token_ledger = by_episode(tables["token_ledger"])
        transactions = by_episode(tables["token_transactions"])
        expected_parent_ids, expected_episode_ids = set(), set()
        local_match_counts = Counter(match_id=mid)
        for header, stem in (("primary", "primary"), ("header_context", "header")):
            parents = tables[stem + "_parents"]
            assignments = (
                primary
                if header == "primary"
                else findings.unique(
                    tables["header_assignments"], "event_id", "HEADER_ASSIGNMENT", match_id=mid
                )
            )
            anchors = tables[stem + "_anchors"]
            first_anchors = {
                a["parent_id"]: a
                for a in anchors
                if a["target"] == "FT" and a["is_first_in_parent"]
            }
            states = findings.unique(
                tables[stem + "_states"], "anchor_id", "ANCHOR_STATE", match_id=mid, header=header
            )
            for parent in parents:
                pid = parent["parent_id"]
                findings.check(
                    "GLOBAL_PARENT_ID_UNIQUE", pid in seen_parent_ids, False, parent_id=pid
                )
                seen_parent_ids.add(pid)
                expected_parent_ids.add(pid)
                findings.counts["parents"] += 1
                findings.coverage[(header, expected_splits[mid], "parents")] += 1
                window = independent_window(parent, raw, primary, assignments)
                ep = episodes.get(pid)
                anchor = first_anchors.get(pid)
                findings.check(
                    "FIRST_FT_RAW_RECONSTRUCTION",
                    anchor["observed_contact_event_id"] if anchor else None,
                    window["first_id"] if window else None,
                    parent_id=pid,
                    match_id=mid,
                )
                result = results.get(ep["episode_id"]) if ep else None
                check_sample(
                    findings,
                    parent,
                    ledger_map.get(pid, {}),
                    ep,
                    result,
                    window,
                    raw,
                    events,
                    positions,
                    primary,
                    assignments,
                    standard,
                    anchor,
                    states.get(anchor["anchor_id"]) if anchor else None,
                    anchors,
                    xg,
                    expected_splits[mid],
                    header,
                )
                if not window or ep is None:
                    continue
                epid = pid + ":FT:EP1"
                findings.check(
                    "GLOBAL_EPISODE_ID_UNIQUE", epid in seen_episode_ids, False, episode_id=epid
                )
                seen_episode_ids.add(epid)
                expected_episode_ids.add(epid)
                findings.counts["episodes"] += 1
                for eid in window["own_ids"]:
                    findings.check(
                        "WINDOW_SAME_PERIOD",
                        raw[eid]["periodId"],
                        parent["period_id"],
                        episode_id=epid,
                        event_id=eid,
                    )
                row = features.get(epid)
                findings.check(
                    "FEATURE_ALL_EPISODES_RETAINED", row is not None, True, episode_id=epid
                )
                if row:
                    eligible, _ = check_feature_episode(
                        findings,
                        ep,
                        window,
                        raw,
                        standard,
                        row,
                        feature_ledger[epid],
                        matrices.get(epid),
                        featurecfg,
                        transform,
                        fit_values,
                        sample_ids,
                        clips,
                    )
                    local_match_counts[header + ":cluster_eligible"] += eligible
                check_token_episode(
                    findings,
                    ep,
                    window,
                    raw,
                    standard,
                    token_ledger[epid],
                    transactions[epid],
                    token_cover.get(epid),
                    entry.get(epid),
                    vocabulary,
                    common_ids,
                    empty_ids,
                    one_ids,
                    supply_by_contact,
                )
                for tx in transactions[epid]:
                    findings.check(
                        "GLOBAL_TRANSACTION_ID_UNIQUE",
                        tx["transaction_id"] in seen_transaction_ids,
                        False,
                        transaction_id=tx["transaction_id"],
                    )
                    seen_transaction_ids.add(tx["transaction_id"])
                if (
                    header == "primary"
                    and expected_splits[mid] == "development"
                    and window["main_eligible"]
                ):
                    fit_episode_ids.append(epid)
                    for eid in window["actions"]:
                        label, _, _ = independent_token(raw[eid])
                        if label is not None and assignments[eid]["chain_id"] is not None:
                            fit_tokens[label] += 1
            findings.counts[header + ":parents"] += len(parents)
        findings.check(
            "ALL_PARENT_LEDGER_CONSERVATION", set(ledger_map), expected_parent_ids, match_id=mid
        )
        for label, rows in (
            ("results", results),
            ("features", features),
            ("token_coverage", token_cover),
            ("entry_context", entry),
        ):
            findings.check(
                "ALL_EPISODE_" + label.upper() + "_CONSERVATION",
                set(rows),
                expected_episode_ids,
                match_id=mid,
            )
        findings.check(
            "ALL_EPISODE_SOURCE_CONSERVATION",
            {row["episode_id"] for row in episodes.values()},
            expected_episode_ids,
            match_id=mid,
        )
        findings.check(
            "NO_ORPHAN_FEATURE_MATRIX", set(matrices) - expected_episode_ids, set(), match_id=mid
        )
        findings.check(
            "NO_ORPHAN_TOKEN_LEDGER", set(token_ledger) - expected_episode_ids, set(), match_id=mid
        )
        findings.counts["matches"] += 1
        findings.counts["raw_events"] += len(events)
        findings.counts["raw_shots"] += len(xg)
        match_coverage.append(dict(local_match_counts))
    for name, cursor in cursors.items():
        findings.check("NO_UNCONSUMED_MATCH_GROUP", cursor.current is None, True, table=name)
    findings.check("COMPLETE_MATCH_COVERAGE", findings.counts["matches"], 306)
    findings.check(
        "TOKEN_COMMON_IDENTICAL_ALGORITHMS",
        common["apriori_transaction_ids"],
        common["prefixspan_transaction_ids"],
    )
    for key, expected in (
        ("transaction_ids", common_ids),
        ("apriori_transaction_ids", common_ids),
        ("prefixspan_transaction_ids", common_ids),
        ("empty_transaction_ids", empty_ids),
        ("one_action_transaction_ids", one_ids),
    ):
        findings.check("TOKEN_COMMON_" + key.upper(), common[key], expected)
    expected_vocab = [
        {"token_id": f"T{index + 1:03d}", "token": label, "development_count": fit_tokens[label]}
        for index, label in enumerate(sorted(fit_tokens))
    ]
    findings.check("VOCABULARY_PRIMARY_DEV_ONLY", tokencfg["vocabulary"], expected_vocab)
    findings.check(
        "VOCABULARY_FIT_EPISODE_COUNT",
        tokencfg["fit"]["eligible_episode_count"],
        len(fit_episode_ids),
    )
    findings.check(
        "VOCABULARY_FIT_EPISODE_HASH",
        tokencfg["fit"]["eligible_episode_ids_sha256"],
        hashlib.sha256("\n".join(sorted(fit_episode_ids)).encode()).hexdigest(),
    )
    findings.check(
        "VOCABULARY_FIT_EVENT_COUNT",
        tokencfg["fit"]["known_in_chain_progression_events"],
        sum(fit_tokens.values()),
    )
    findings.check(
        "VOCABULARY_FIT_NO_VALIDATION", tokencfg["fit"]["outcomes_or_validation_used"], False
    )
    findings.check("NO_MINING_PERFORMED", token_summary["mining_performed"], False)
    expected_stats = {}
    for column in columns:
        values = fit_values[column]
        mean = math.fsum(values) / len(values) if values else None
        std = (
            math.sqrt(math.fsum((value - mean) ** 2 for value in values) / len(values))
            if values
            else None
        )
        expected_stats[column] = {
            "n_applicable": len(values),
            "mean": mean,
            "population_std": std,
            "active": std is not None and std > 1e-12,
            "structural_na_impute": mean,
        }
    for name, group in featurecfg["feature_groups"].items():
        n_active = sum(expected_stats[column]["active"] for column in group["columns"])
        findings.check(
            "TRANSFORM_GROUP_INDICES",
            transform["group_indices"][name],
            [columns.index(c) for c in group["columns"]],
            group=name,
        )
        for column in group["columns"]:
            expected_stats[column].update(
                group=name,
                group_factor=math.sqrt(group["weight"] / n_active)
                if expected_stats[column]["active"]
                else 0.0,
            )
    for column, stats in expected_stats.items():
        for key, expected in stats.items():
            findings.check(
                "TRANSFORM_PRIMARY_DEV_STATISTIC",
                transform["statistics"][column].get(key),
                expected,
                feature=column,
                statistic=key,
            )
    findings.check(
        "TRANSFORM_PRIMARY_DEV_FIT_COUNT",
        transform["fit_episodes"],
        len(sample_ids["primary:development"]),
    )
    findings.check("MODEL_SAMPLE_IDS", model_samples, dict(sample_ids))
    expected_clips = {
        (row["variant"], row["split"], row["feature"]): row["count"]
        for row in feature_summary["clipped_values"]
    }
    findings.check("TRANSFORM_CLIP_ACCOUNTING", expected_clips, dict(clips))
    findings.check(
        "SCALE_ONLY_INDICES", transform["scale_only_indices"], transform["group_indices"]["scale"]
    )
    findings.check(
        "WITHOUT_SCALE_INDICES",
        transform["without_scale_indices"],
        [i for i in range(len(columns)) if i not in transform["group_indices"]["scale"]],
    )
    if before != snapshot(all_inputs):
        raise RuntimeError("An input changed during independent audit; results are not accepted")
    coverage_rows = [
        {"header_variant": key[0], "split": key[1], "measure": key[2], "count": value}
        for key, value in sorted(findings.coverage.items())
    ]
    summary = {
        "date": "2026-11-25",
        "representation_version": "1.1.0",
        "method": "Independent raw/saved-table audit; no production builder imported or executed",
        "input_snapshots": before,
        "counts": dict(findings.counts),
        "coverage": coverage_rows,
        "feature_count": len(columns),
        "vocabulary_size": len(vocabulary),
        "common_transactions": len(common_ids),
        "common_empty_transactions": len(empty_ids),
        "common_one_action_transactions": len(one_ids),
        "all_transactions": len(seen_transaction_ids),
        "fit_episodes_primary_development": len(sample_ids["primary:development"]),
        "checks": findings.counts["checks"],
        "error_counts": dict(findings.error_counts),
        "errors": findings.errors,
        "passed": not findings.error_counts,
        "examples": dict(findings.examples),
        "limits": [
            "Internal event semantics/accounting consistency is not video ground truth.",
            "No clustering, itemsets, sequence patterns, model selection or tactical ranking performed.",
            "Main observations, cluster rows and common local transactions are different explicitly retained populations.",
            "Chronological validation was previously exposed historically and is replication, not pristine external testing.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)

    def fallback(value):
        if isinstance(value, set):
            return sorted(value)
        if isinstance(value, Decimal):
            return str(value)
        raise TypeError(type(value).__name__)

    (output / "preprocessing_post_audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=fallback) + "\n", encoding="utf-8"
    )
    (output / "preprocessing_post_audit_match_rows.json").write_text(
        json.dumps(match_coverage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "preprocessing_post_audit_coverage.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["header_variant", "split", "measure", "count"])
        writer.writeheader()
        writer.writerows(coverage_rows)
    report = [
        "# 预处理最终独立验收",
        "",
        f"状态：{'通过' if summary['passed'] else '未通过'}。独立核对 {summary['checks']:,} 次；错误 {sum(findings.error_counts.values()):,} 项。",
        "",
        f"从原始事件、KPI82与保存的分段归属重建firstFT、主总体、exclusive窗口、局部链交集、窗口SHOT/xG、{len(columns)}列行为特征、含起止纵深的token与开发侧转换；没有import或执行生产构建器。",
        "",
        "| 对象 | 数量 |",
        "|---|---:|",
        f"| 比赛 / 原始事件 | {findings.counts['matches']:,} / {findings.counts['raw_events']:,} |",
        f"| 全parent / firstFT episode | {len(seen_parent_ids):,} / {len(seen_episode_ids):,} |",
        f"| 共同局部链 / 空链 / 单动作链 | {len(common_ids):,} / {len(empty_ids):,} / {len(one_ids):,} |",
        f"| 行为特征 / 开发词典 | {len(columns)} / {len(vocabulary)} |",
        "",
        "## 实际覆盖",
        "",
        "| header | split | 指标 | 数量 |",
        "|---|---|---|---:|",
    ]
    for row in coverage_rows:
        report.append(
            f"| {row['header_variant']} | {row['split']} | {row['measure']} | {row['count']:,} |"
        )
    report += [
        "",
        "## 检查范围",
        "",
        "全parent留账；同场split继承；首FT/SHOT起点与空行为保留；同队SET_PIECE/任意actual restart之前exclusive截止；原局部链不跨SHOT/缺口/防守干预拼接；PASS只计一次；RECEPTION及入区前供给不制造token。",
        "",
        "逐列重算分子、适用分母、方向Decimal边界、起止纵深分布、纵深跨层与类别序差、比例、结构不适用与真实未知；纵深来自供应商pitchPosition而非坐标补推，序差不解释为等距米数。只在primary开发合格行拟合适用均值/总体标准差，检查inactive、组权重、z clipping与两header/validation固定变换；未知不得假补入主矩阵。",
        "",
        "逐事件重算token原子标签/词典计数；未知与OOV保留位置并断known segment；empty/短链共享Apriori与PrefixSpan同一分母；分段不扩充交易数；窗口结果独立重算，右删失总量为空而已知SHOT/xG保留。",
        "",
        f"错误类型：`{json.dumps(dict(findings.error_counts), ensure_ascii=False)}`。完整输入快照、核查账目及真实回溯例子见JSON。",
        "",
        "通过只表示本预处理合同与已记录事件一致；没有完成挖掘、模型参数选择或战术效果验证。",
        "",
    ]
    (output / "preprocessing_post_audit.md").write_text("\n".join(report), encoding="utf-8")
    print(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "counts",
                    "feature_count",
                    "vocabulary_size",
                    "all_transactions",
                    "common_transactions",
                    "common_empty_transactions",
                    "common_one_action_transactions",
                    "error_counts",
                    "passed",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(
        args.base.resolve(),
        args.output.resolve() if args.output else args.base.resolve() / "audits",
    )
    if not result["passed"]:
        raise SystemExit(1)
