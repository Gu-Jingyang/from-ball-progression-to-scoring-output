#!/usr/bin/env python3
"""Independently audit saved arrival and representation tables.

No builder is imported or executed.  Expected evidence is reconstructed from
saved event membership, standard-action starts, explicit regain confirmation,
and published clocks.  Sensitivity uses event IDs and actual arrival context,
not differences between renamed primary/alternative parent ID strings.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path


HANDLING = {"PASS", "RECEPTION", "DRIBBLE", "SHOT", "GK_CATCH"}
REGAIN = {"INTERCEPTION", "LOOSE_BALL_REGAIN", "GROUND_DUEL"}
ADJACENT_TOUCH = REGAIN | {"BLOCK", "CLEARANCE", "GK_SAVE"}
TARGETS = {"FT": {"FINAL_THIRD", "OPPONENT_BOX"}, "BOX": {"OPPONENT_BOX"}}
REP_TABLES = (
    "event_assignment",
    "standard_action",
    "parent_attack",
    "sensitivity_event_assignment",
    "sensitivity_parent_attack",
)
ARR_TABLES = (
    "arrival_anchor",
    "parent_arrival",
    "carry_evidence",
    "sensitivity_arrival_anchor",
    "sensitivity_parent_arrival",
    "sensitivity_carry_evidence",
)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def grouped(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for mid, rows in itertools.groupby(
            (json.loads(x) for x in handle if x.strip()), key=lambda x: x["match_id"]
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
            raise ValueError(
                f"Unconsumed or nonincreasing match group: {self.current[0]} before {mid}"
            )
        rows = self.current[1]
        self.current = next(self.iterator, None)
        return rows


def snapshot(paths):
    return {
        name: {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
        for name, p in paths.items()
    }


def decimal_clock(action):
    return Decimal(str(action["raw_clock"]["gameTimeInSec"]))


def period_clock(action):
    return decimal_clock(action) - (10000 if action["period_id"] == 2 else 0)


def raw_xy(action, which):
    coord = (action.get(which + "_raw_and_adjusted") or {}).get("coordinates") or {}
    if coord.get("x") is None or coord.get("y") is None:
        return None
    return tuple(Decimal(str(coord[k])) for k in ("x", "y"))


def zone(action, which="start"):
    return (action.get(which + "_raw_and_adjusted") or {}).get("pitchPosition")


def same_published_number(actual, expected):
    return actual is not None and Decimal(str(actual)) == expected


def counter_rows(counter, labels):
    return [
        {**dict(zip(labels, key if isinstance(key, tuple) else (key,))), "count": n}
        for key, n in sorted(counter.items(), key=lambda kv: str(kv[0]))
    ]


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                    for k, v in row.items()
                }
            )


def audit(representation, arrival, out, cases_path):
    paths = {"rep:" + n: representation / (n + ".jsonl.gz") for n in REP_TABLES}
    paths.update({"arr:" + n: arrival / (n + ".jsonl.gz") for n in ARR_TABLES})
    completion = arrival / "arrival_summary.json"
    missing = [str(p) for p in [*paths.values(), completion] if not p.exists()]
    if missing:
        raise FileNotFoundError("Complete arrival outputs required: " + ", ".join(missing))
    before = snapshot(paths)
    if completion.stat().st_mtime_ns < max(
        v["mtime_ns"] for k, v in before.items() if k.startswith("arr:")
    ):
        raise RuntimeError(
            "Arrival completion summary predates a table; do not audit an unfinished run"
        )
    builder_summary = load(completion)
    out.mkdir(parents=True, exist_ok=True)
    errors, match_rows, team_rows, shot_rows, case_results = [], [], {}, [], []
    team_matches = defaultdict(set)
    counts, sensitivity, phase_counts, sources, carry_statuses, evidence_counts = (
        Counter() for _ in range(6)
    )
    source_changes, anchor_changes = Counter(), Counter()
    global_parent_ids, global_anchor_ids, all_shots = set(), set(), set()
    fixtures = load(cases_path)["cases"] if cases_path.exists() else []
    case_by_match = defaultdict(list)
    for case in fixtures:
        case_by_match[case["matchId"]].append(case)
    cursors = {name: Cursor(path) for name, path in paths.items() if name != "rep:event_assignment"}

    def error(code, **details):
        errors.append({"code": code, **details})

    def map_unique(rows, key, kind, mid):
        result = {}
        for row in rows:
            rid = row[key]
            if rid in result:
                error("DUPLICATE_" + kind, match_id=mid, record_id=rid)
            result[rid] = row
        return result

    previous_match = None
    for mid, E in grouped(paths["rep:event_assignment"]):
        if previous_match is not None and mid <= previous_match:
            error("NONINCREASING_MATCH_ORDER", match_id=mid)
        previous_match = mid
        tables = {name: cursor.take(mid) for name, cursor in cursors.items()}
        S = tables["rep:standard_action"]
        emap = map_unique(E, "event_id", "EVENT", mid)
        smap = map_unique(S, "event_id", "STANDARD_ACTION", mid)
        ordered_ids = [e["event_id"] for e in E]
        positions = {eid: i for i, eid in enumerate(ordered_ids)}
        raw_shots = {eid for eid, e in smap.items() if e["action_type"] == "SHOT"}
        if all_shots & raw_shots:
            error("CROSS_MATCH_SHOT_DUPLICATION", match_id=mid)
        all_shots.update(raw_shots)
        counts["matches"] += 1
        counts["shots"] += len(raw_shots)
        local = {"match_id": mid, "shots": len(raw_shots)}
        variant_data = {}

        for variant, prefix in (("primary", ""), ("header_context", "sensitivity_")):
            P = tables["rep:" + prefix + "parent_attack"]
            PA = tables["arr:" + prefix + "parent_arrival"]
            A = tables["arr:" + prefix + "arrival_anchor"]
            C = tables["arr:" + prefix + "carry_evidence"]
            assignments = E if not prefix else tables["rep:sensitivity_event_assignment"]
            amap = map_unique(assignments, "event_id", variant.upper() + "_ASSIGNMENT", mid)
            pmap = map_unique(P, "parent_id", variant.upper() + "_PARENT", mid)
            pamap = map_unique(PA, "parent_id", variant.upper() + "_PARENT_ARRIVAL", mid)
            anchor_map = map_unique(A, "anchor_id", variant.upper() + "_ANCHOR", mid)
            if set(emap) != set(amap):
                error("ASSIGNMENT_EVENT_COVERAGE", match_id=mid, variant=variant)
            if set(pmap) != set(pamap):
                error(
                    "PARENT_ARRIVAL_COVERAGE",
                    match_id=mid,
                    variant=variant,
                    missing=len(set(pmap) - set(pamap)),
                    extra=len(set(pamap) - set(pmap)),
                )
            if set(pmap) & global_parent_ids:
                error("GLOBAL_PARENT_ID_DUPLICATION", match_id=mid, variant=variant)
            global_parent_ids.update(pmap)
            if set(anchor_map) & global_anchor_ids:
                error("GLOBAL_ANCHOR_ID_DUPLICATION", match_id=mid, variant=variant)
            global_anchor_ids.update(anchor_map)
            parent_anchors = defaultdict(list)
            contact_anchor = {}
            for a in A:
                parent_anchors[a["parent_id"]].append(a)
                key = (a["parent_id"], a["target"], a["observed_contact_event_id"])
                if key in contact_anchor:
                    error("DUPLICATE_CONTACT_TARGET_ANCHOR", match_id=mid, variant=variant, key=key)
                contact_anchor[key] = a
            if set(parent_anchors) - set(pmap):
                error("ANCHOR_WITHOUT_PARENT", match_id=mid, variant=variant)

            # Independent eligible evidence inventory, retaining confirmations
            # whose handler survives the relevant sensitivity parent.
            eligible, own_by_parent = {}, {}
            for pid, p in pmap.items():
                handling = set(p["own_handling_ids"])
                own_contacts = []
                for eid in p["event_ids"]:
                    e = emap[eid]
                    if e["squad_id"] != p["squad_id"]:
                        continue
                    if eid in handling:
                        if eid not in smap or smap[eid]["action_type"] not in HANDLING:
                            error(
                                "HANDLING_INVENTORY_TYPE",
                                match_id=mid,
                                variant=variant,
                                event_id=eid,
                            )
                        eligible[eid] = "OBSERVED_HANDLING_START"
                        own_contacts.append(eid)
                    elif e["action_type"] in REGAIN:
                        confirm_id = e.get("candidate_start_confirmed_by")
                        if confirm_id in handling:
                            if (
                                confirm_id not in positions
                                or positions[confirm_id] <= positions[eid]
                            ):
                                error(
                                    "REGAIN_CONFIRMATION_NOT_FUTURE",
                                    match_id=mid,
                                    variant=variant,
                                    event_id=eid,
                                )
                            else:
                                between = E[positions[eid] : positions[confirm_id]]
                                if any(
                                    x["action_type"] not in ADJACENT_TOUCH
                                    or x["squad_id"] != p["squad_id"]
                                    or x["period_id"] != p["period_id"]
                                    for x in between
                                ):
                                    error(
                                        "REGAIN_CONFIRMATION_CROSSES_INVALID_EVENT",
                                        match_id=mid,
                                        variant=variant,
                                        event_id=eid,
                                    )
                                if amap[confirm_id]["parent_id"] != pid:
                                    error(
                                        "REGAIN_CONFIRMATION_OTHER_PARENT",
                                        match_id=mid,
                                        variant=variant,
                                        event_id=eid,
                                    )
                            eligible[eid] = "HANDLING_CONFIRMED_REGAIN_TOUCH_START"
                            own_contacts.append(eid)
                own_by_parent[pid] = own_contacts

            # All carry attempts must survive in the evidence table, including
            # failed/neutral and uncorroborated endpoint-only observations.
            ckeys = {}
            for c in C:
                key = (c["carry_event_id"], c["target"])
                if key in ckeys:
                    error("DUPLICATE_CARRY_TARGET", match_id=mid, variant=variant, key=key)
                ckeys[key] = c
            expected_carry_keys, corroborated_contact = set(), {}
            for eid, e in smap.items():
                if e["action_type"] != "DRIBBLE":
                    continue
                i = positions[eid]
                next_id = ordered_ids[i + 1] if i + 1 < len(ordered_ids) else None
                ne = emap.get(next_id)
                ns = smap.get(next_id)
                for target, regions in TARGETS.items():
                    start, end = zone(e), zone(e, "end")
                    if start is None or end is None or start in regions or end not in regions:
                        continue
                    expected_carry_keys.add((eid, target))
                    c = ckeys.get((eid, target))
                    if c is None:
                        continue
                    if ne is None or ne["period_id"] != e["period_id"]:
                        expected_status = "NO_SAME_PERIOD_NEXT_EVENT"
                    elif ne["action_type"] == "NO_VIDEO":
                        expected_status = "NEXT_EVENT_OBSERVATION_GAP"
                    elif ne["squad_id"] != e["squad_id"]:
                        expected_status = "NEXT_EVENT_OPPONENT_OR_UNKNOWN"
                    elif next_id not in eligible:
                        expected_status = "NEXT_EVENT_NOT_OWN_HANDLING_OR_CONFIRMED_REGAIN"
                    elif (
                        amap[eid]["parent_id"] is None
                        or amap[next_id]["parent_id"] != amap[eid]["parent_id"]
                    ):
                        expected_status = "NEXT_CONTACT_DIFFERENT_PARENT"
                    elif raw_xy(e, "end") is None or raw_xy(e, "end") != raw_xy(ns, "start"):
                        expected_status = "RAW_ENDPOINT_NEXT_START_NOT_EXACT"
                    elif e["duration_to_next_event_s"] is None or decimal_clock(ns) - decimal_clock(
                        e
                    ) != Decimal(str(e["duration_to_next_event_s"])):
                        expected_status = "PUBLISHED_TIME_DURATION_NOT_EXACT"
                    elif zone(ns) not in regions:
                        expected_status = "NEXT_CONTACT_REGION_NOT_TARGET"
                    else:
                        expected_status = "CORROBORATED_CARRY_INTERVAL"
                        corroborated_contact[(next_id, target)] = c
                    if c["status"] != expected_status:
                        error(
                            "CARRY_STATUS_CONFLICT",
                            match_id=mid,
                            variant=variant,
                            carry_id=eid,
                            target=target,
                            actual=c["status"],
                            expected=expected_status,
                        )
                    if c["next_event_id"] != next_id or c["parent_id"] != amap[eid]["parent_id"]:
                        error(
                            "CARRY_MEMBERSHIP_OR_NEXT_CONFLICT",
                            match_id=mid,
                            variant=variant,
                            carry_id=eid,
                            target=target,
                        )
                    expected_meta = {
                        "carry_index": e["index"],
                        "period_id": e["period_id"],
                        "squad_id": e["squad_id"],
                        "start_zone": start,
                        "end_zone": end,
                        "next_action_type": ne["action_type"] if ne else None,
                        "published_duration_s": e["duration_to_next_event_s"],
                        "end_raw_and_adjusted": e["end_raw_and_adjusted"],
                    }
                    if ns:
                        expected_meta["next_start_raw_and_adjusted"] = ns["start_raw_and_adjusted"]
                    for field, expected_value in expected_meta.items():
                        if c[field] != expected_value:
                            error(
                                "CARRY_METADATA_NOT_PRESERVED",
                                match_id=mid,
                                variant=variant,
                                carry_id=eid,
                                target=target,
                                field=field,
                            )
                    if c["result_audit_only"] != e["result_raw"]:
                        error(
                            "CARRY_RESULT_NOT_PRESERVED",
                            match_id=mid,
                            variant=variant,
                            carry_id=eid,
                        )
                    if not same_published_number(c["interval_start_period_s"], period_clock(e)):
                        error(
                            "CARRY_START_TIME_CONFLICT", match_id=mid, variant=variant, carry_id=eid
                        )
                    if (
                        ne
                        and ne["period_id"] == e["period_id"]
                        and ns
                        and not same_published_number(c["interval_end_period_s"], period_clock(ns))
                    ):
                        error(
                            "CARRY_END_TIME_CONFLICT", match_id=mid, variant=variant, carry_id=eid
                        )
                    carry_statuses[(variant, target, c["result_audit_only"], c["status"])] += 1
            if set(ckeys) != expected_carry_keys:
                error(
                    "CARRY_CANDIDATE_COVERAGE",
                    match_id=mid,
                    variant=variant,
                    missing=len(expected_carry_keys - set(ckeys)),
                    extra=len(set(ckeys) - expected_carry_keys),
                )

            variant_counts = Counter(
                parents=len(P),
                anchors=len(A),
                carry_candidates=len(C),
                corroborated_carry_intervals=sum(
                    c["status"] == "CORROBORATED_CARRY_INTERVAL" for c in C
                ),
            )
            expected_anchor_keys = set()
            variant_shots = []
            for pid, p in pmap.items():
                pa = pamap.get(pid)
                if pa is None:
                    continue
                own = own_by_parent[pid]
                pas = sorted(
                    parent_anchors[pid], key=lambda a: (a["target"], a["observation_order"])
                )
                if pa["shot_ids"] != p["shot_ids"]:
                    error("ARRIVAL_SHOT_MEMBERSHIP", match_id=mid, variant=variant, parent_id=pid)
                variant_shots.extend(pa["shot_ids"])
                for field in (
                    "squad_id",
                    "period_id",
                    "start_reason",
                    "left_censored",
                    "right_censored",
                    "end_reason",
                ):
                    if pa[field] != p[field]:
                        error(
                            "PARENT_METADATA_NOT_PRESERVED",
                            match_id=mid,
                            variant=variant,
                            parent_id=pid,
                            field=field,
                        )
                if pa["eligible_observed_contacts"] != len(own):
                    error("ELIGIBLE_CONTACT_COUNT", match_id=mid, variant=variant, parent_id=pid)
                missing_zones = sum(zone(smap[eid]) is None for eid in own)
                if pa["missing_start_zone_count"] != missing_zones:
                    error("MISSING_START_ZONE_COUNT", match_id=mid, variant=variant, parent_id=pid)
                by_target = {}
                for target, regions in TARGETS.items():
                    actual = [a for a in pas if a["target"] == target]
                    expected, previous_id, previous_inside = [], None, None
                    expected_meta, saw_missing, gap_since_known = {}, False, False
                    for eid in own:
                        e = smap[eid]
                        z = zone(e)
                        if z is None:
                            previous_id, previous_inside = None, None
                            saw_missing, gap_since_known = True, True
                            continue
                        inside = z in regions
                        if inside and previous_inside is not True:
                            order = len(expected) + 1
                            relation = (
                                "FIRST_IN_ZONE_AFTER_MISSING_START"
                                if order == 1 and gap_since_known
                                else "IN_ZONE_AT_FIRST_OBSERVATION"
                                if previous_id is None and order == 1
                                else "REOBSERVED_IN_ZONE_AFTER_MISSING_START"
                                if previous_id is None
                                else "OBSERVED_TRANSITION_FROM_OUTSIDE"
                            )
                            expected_meta[eid] = {
                                "observation_relation": relation,
                                "missing_start_region_precedes_this_anchor": saw_missing,
                                "region_gap_since_previous_known_contact": gap_since_known,
                            }
                            expected.append(
                                (eid, previous_id, len(expected) > 0 and previous_inside is False)
                            )
                        previous_id, previous_inside = eid, inside
                        gap_since_known = False
                    expected_anchor_keys.update((pid, target, eid) for eid, _, _ in expected)
                    if [a["observed_contact_event_id"] for a in actual] != [x[0] for x in expected]:
                        error(
                            "TARGET_EPISODES_DIFFER_FROM_SAVED_STARTS",
                            match_id=mid,
                            variant=variant,
                            parent_id=pid,
                            target=target,
                        )
                    field_prefix = "ft" if target == "FT" else "box"
                    first_a = actual[0] if actual else None
                    by_target[target] = actual
                    if pa["first_" + field_prefix + "_anchor_id"] != (
                        first_a["anchor_id"] if first_a else None
                    ):
                        error(
                            "PARENT_FIRST_ANCHOR_POINTER",
                            match_id=mid,
                            variant=variant,
                            parent_id=pid,
                            target=target,
                        )
                    if pa["first_" + field_prefix + "_event_id"] != (
                        first_a["observed_contact_event_id"] if first_a else None
                    ):
                        error(
                            "PARENT_FIRST_EVENT_POINTER",
                            match_id=mid,
                            variant=variant,
                            parent_id=pid,
                            target=target,
                        )
                    if pa[field_prefix + "_observation_episodes"] != len(actual):
                        error(
                            "PARENT_EPISODE_COUNT",
                            match_id=mid,
                            variant=variant,
                            parent_id=pid,
                            target=target,
                        )
                    expected_reentries = sum(x[2] for x in expected)
                    if pa["verified_" + field_prefix + "_reentries"] != expected_reentries:
                        error(
                            "PARENT_REENTRY_COUNT",
                            match_id=mid,
                            variant=variant,
                            parent_id=pid,
                            target=target,
                        )
                    variant_counts[field_prefix + "_parents"] += bool(actual)
                    variant_counts[field_prefix + "_anchors"] += len(actual)
                    variant_counts[field_prefix + "_verified_reentries"] += expected_reentries
                    if first_a:
                        first_id = first_a["observed_contact_event_id"]
                        first_action = smap[first_id]["action_type"]
                        if p["left_censored"]:
                            expected_source = "LEFT_TRUNCATED_OBSERVATION"
                        elif p["start_reason"] == "EXPLICIT_RESTART":
                            expected_source = "RESTART_ORIGIN_CONTINUATION"
                        elif expected_meta[first_id]["region_gap_since_previous_known_contact"]:
                            expected_source = "UNLOCATED_CONTACT_BEFORE_TARGET_OBSERVATION"
                        elif own[0] != first_id:
                            expected_source = "OBSERVED_PROGRESSION_FROM_OUTSIDE"
                        elif first_action in REGAIN and p["start_reason"] == "OBSERVED_TEAM_CHANGE":
                            expected_source = (
                                "OBSERVED_FRONT_REGAIN_TOUCH"
                                if target == "FT"
                                else "OBSERVED_BOX_REGAIN_TOUCH"
                            )
                        elif p["start_reason"] == "OBSERVED_TEAM_CHANGE":
                            expected_source = "IN_ZONE_HANDLING_START_WITHOUT_EXPLICIT_REGAIN"
                        else:
                            expected_source = "ORIGIN_UNRESOLVED"
                        if any(a["arrival_source"] != expected_source for a in actual):
                            error(
                                "TARGET_ORIGIN_SOURCE_NOT_FIXED",
                                match_id=mid,
                                variant=variant,
                                parent_id=pid,
                                target=target,
                                expected=expected_source,
                                observed=sorted({a["arrival_source"] for a in actual}),
                            )
                        sources[
                            (
                                variant,
                                target,
                                first_a["arrival_source"],
                                bool(p["left_censored"]),
                                bool(p["right_censored"]),
                            )
                        ] += 1
                        if target == "FT":
                            for field, value in (
                                ("first_ft_source", first_a["arrival_source"]),
                                ("first_ft_phase", first_a["phase"]),
                                ("first_ft_has_set_piece_id", first_a["has_set_piece_id"]),
                                (
                                    "first_ft_carry_interval",
                                    bool(first_a["carry_evidence_event_id"]),
                                ),
                            ):
                                if pa[field] != value:
                                    error(
                                        "PARENT_FT_FIRST_METADATA",
                                        match_id=mid,
                                        variant=variant,
                                        parent_id=pid,
                                        field=field,
                                    )
                    for order, a in enumerate(actual, 1):
                        eid = a["observed_contact_event_id"]
                        e = smap.get(eid)
                        if e is None:
                            error(
                                "ANCHOR_CONTACT_NOT_STANDARD_ACTION",
                                match_id=mid,
                                variant=variant,
                                anchor_id=a["anchor_id"],
                            )
                            continue
                        exp = expected[order - 1] if order <= len(expected) else None
                        if a["observation_order"] != order or a["is_first_in_parent"] != (
                            order == 1
                        ):
                            error(
                                "FIRST_ORDER_FLAGS",
                                match_id=mid,
                                variant=variant,
                                anchor_id=a["anchor_id"],
                            )
                        if exp and (
                            a["previous_observed_event_id"] != exp[1]
                            or a["is_verified_reentry_after_observed_outside"] != exp[2]
                        ):
                            error(
                                "PREVIOUS_OR_REENTRY_FLAG",
                                match_id=mid,
                                variant=variant,
                                anchor_id=a["anchor_id"],
                            )
                        for field, expected_value in expected_meta.get(eid, {}).items():
                            if a[field] != expected_value:
                                error(
                                    "ANCHOR_REGION_GAP_METADATA",
                                    match_id=mid,
                                    variant=variant,
                                    anchor_id=a["anchor_id"],
                                    field=field,
                                )
                        if a["strict_evidence"] != eligible.get(eid):
                            error(
                                "STRICT_EVIDENCE_TYPE",
                                match_id=mid,
                                variant=variant,
                                anchor_id=a["anchor_id"],
                            )
                        if amap[eid]["parent_id"] != pid or a["chain_id"] != amap[eid]["chain_id"]:
                            error(
                                "ANCHOR_ASSIGNMENT_MEMBERSHIP",
                                match_id=mid,
                                variant=variant,
                                anchor_id=a["anchor_id"],
                            )
                        if a["anchor_in_local_chain"] != (amap[eid]["chain_id"] is not None):
                            error(
                                "ANCHOR_LOCAL_CHAIN_FLAG",
                                match_id=mid,
                                variant=variant,
                                anchor_id=a["anchor_id"],
                            )
                        confirm_id = (
                            emap[eid].get("candidate_start_confirmed_by")
                            if e["action_type"] in REGAIN
                            else None
                        )
                        same_chain = (
                            (
                                amap[eid]["chain_id"] is not None
                                and amap[eid]["chain_id"] == amap[confirm_id]["chain_id"]
                            )
                            if confirm_id
                            else None
                        )
                        intervening = (
                            ordered_ids[positions[eid] + 1 : positions[confirm_id]]
                            if confirm_id
                            else []
                        )
                        for field, expected_value in (
                            ("confirmed_by_handling_event_id", confirm_id),
                            ("confirmation_in_same_local_chain", same_chain),
                            ("regain_confirmation_intervening_event_ids", intervening),
                        ):
                            if a[field] != expected_value:
                                error(
                                    "ANCHOR_REGAIN_CONFIRMATION_METADATA",
                                    match_id=mid,
                                    variant=variant,
                                    anchor_id=a["anchor_id"],
                                    field=field,
                                )
                        for field in ("squad_id", "period_id"):
                            if a[field] != e[field] or a[field] != p[field]:
                                error(
                                    "ANCHOR_TEAM_OR_PERIOD",
                                    match_id=mid,
                                    variant=variant,
                                    anchor_id=a["anchor_id"],
                                    field=field,
                                )
                        if (
                            a["observed_contact_index"] != e["index"]
                            or a["start_raw_and_adjusted"] != e["start_raw_and_adjusted"]
                        ):
                            error(
                                "ANCHOR_COORDINATES_OR_INDEX",
                                match_id=mid,
                                variant=variant,
                                anchor_id=a["anchor_id"],
                            )
                        if not same_published_number(a["strict_period_elapsed_s"], period_clock(e)):
                            error(
                                "STRICT_TIME",
                                match_id=mid,
                                variant=variant,
                                anchor_id=a["anchor_id"],
                            )
                        if not same_published_number(
                            a["strict_regulation_clock_s"],
                            period_clock(e) + (2700 if e["period_id"] == 2 else 0),
                        ):
                            error(
                                "REGULATION_TIME",
                                match_id=mid,
                                variant=variant,
                                anchor_id=a["anchor_id"],
                            )
                        if a["phase"] != e["phase"] or a["set_piece_raw"] != e["set_piece_raw"]:
                            error(
                                "ANCHOR_PHASE_ID_RAW",
                                match_id=mid,
                                variant=variant,
                                anchor_id=a["anchor_id"],
                            )
                        phase_sp, has_id = (
                            e["phase"] == "SET_PIECE",
                            (e["set_piece_raw"] or {}).get("id") is not None,
                        )
                        if (
                            a["phase_is_set_piece"] != phase_sp
                            or a["has_set_piece_id"] != has_id
                            or a["phase_id_disagree"] != (phase_sp != has_id)
                        ):
                            error(
                                "ANCHOR_PHASE_ID_FLAGS",
                                match_id=mid,
                                variant=variant,
                                anchor_id=a["anchor_id"],
                            )
                        if a["non_set_piece_phase_contact"] != (not phase_sp):
                            error(
                                "ANCHOR_NON_SET_PIECE_PHASE_FLAG",
                                match_id=mid,
                                variant=variant,
                                anchor_id=a["anchor_id"],
                            )
                        for field, pfield in (
                            ("parent_start_reason", "start_reason"),
                            ("parent_source_coarse", "source_label"),
                            ("parent_left_censored", "left_censored"),
                            ("parent_right_censored", "right_censored"),
                        ):
                            if a[field] != p[pfield]:
                                error(
                                    "ANCHOR_PARENT_METADATA",
                                    match_id=mid,
                                    variant=variant,
                                    anchor_id=a["anchor_id"],
                                    field=field,
                                )
                        corroborated = corroborated_contact.get((eid, target))
                        carry_id = corroborated["carry_event_id"] if corroborated else None
                        if a["carry_evidence_event_id"] != carry_id:
                            error(
                                "ANCHOR_CARRY_POINTER",
                                match_id=mid,
                                variant=variant,
                                anchor_id=a["anchor_id"],
                            )
                        expected_supplementary = (
                            "CORROBORATED_CARRY_INTERVAL" if carry_id else "SAME_AS_STRICT_CONTACT"
                        )
                        if a["supplementary_evidence"] != expected_supplementary:
                            error(
                                "ANCHOR_SUPPLEMENTARY_EVIDENCE",
                                match_id=mid,
                                variant=variant,
                                anchor_id=a["anchor_id"],
                            )
                        expected_start = (
                            period_clock(smap[carry_id]) if carry_id else period_clock(e)
                        )
                        if not same_published_number(
                            a["supplementary_interval_start_period_s"], expected_start
                        ) or not same_published_number(
                            a["supplementary_interval_end_period_s"], period_clock(e)
                        ):
                            error(
                                "SUPPLEMENTARY_INTERVAL",
                                match_id=mid,
                                variant=variant,
                                anchor_id=a["anchor_id"],
                            )
                        expected_evidence = [carry_id, eid] if carry_id else [eid]
                        if a["event_ids_for_evidence"] != expected_evidence:
                            error(
                                "EVIDENCE_EVENT_IDS",
                                match_id=mid,
                                variant=variant,
                                anchor_id=a["anchor_id"],
                            )
                        if "entry_type" in a:
                            typ = (
                                "VERIFIED_OBSERVED_REENTRY"
                                if exp and exp[2]
                                else "FIRST_OBSERVED_TARGET_CONTACT"
                                if order == 1
                                else "REOBSERVED_AFTER_MISSING_START"
                            )
                            if a["entry_type"] != typ:
                                error(
                                    "ENTRY_TYPE",
                                    match_id=mid,
                                    variant=variant,
                                    anchor_id=a["anchor_id"],
                                )
                        evidence_counts[
                            (
                                variant,
                                target,
                                a["strict_evidence"],
                                a["supplementary_evidence"],
                                bool(a["chain_id"]),
                            )
                        ] += 1
                        phase_counts[(variant, target, order == 1, a["phase"], has_id)] += 1
                if by_target["BOX"]:
                    if (
                        not by_target["FT"]
                        or by_target["FT"][0]["observed_contact_index"]
                        > by_target["BOX"][0]["observed_contact_index"]
                    ):
                        error("BOX_NOT_NESTED_IN_FT", match_id=mid, variant=variant, parent_id=pid)
                    for box in by_target["BOX"]:
                        if zone(smap[box["observed_contact_event_id"]]) not in TARGETS["FT"]:
                            error(
                                "BOX_CONTACT_NOT_FT_REGION",
                                match_id=mid,
                                variant=variant,
                                parent_id=pid,
                            )
                tr = team_rows.setdefault((variant, p["squad_id"]), Counter())
                team_matches[(variant, p["squad_id"])].add(mid)
                tr.update(
                    parents=1,
                    ft_parents=bool(by_target["FT"]),
                    box_parents=bool(by_target["BOX"]),
                    left_censored=bool(p["left_censored"]),
                    right_censored=bool(p["right_censored"]),
                    ft_left_censored=bool(by_target["FT"] and p["left_censored"]),
                    box_left_censored=bool(by_target["BOX"] and p["left_censored"]),
                    shots=len(p["shot_ids"]),
                )
            if set(contact_anchor) != expected_anchor_keys:
                error(
                    "ANCHOR_INCLUSION_COVERAGE",
                    match_id=mid,
                    variant=variant,
                    missing=len(expected_anchor_keys - set(contact_anchor)),
                    extra=len(set(contact_anchor) - expected_anchor_keys),
                )
            if set(variant_shots) != raw_shots or len(variant_shots) != len(raw_shots):
                error("SHOT_PARENT_CONSERVATION", match_id=mid, variant=variant)
            for key, value in variant_counts.items():
                counts[variant + ":" + key] += value
                local[variant + ":" + key] = value
            variant_data[variant] = {
                "pmap": pmap,
                "pamap": pamap,
                "amap": amap,
                "parent_anchors": parent_anchors,
                "eligible": eligible,
                "anchors": A,
                "carries": C,
            }

        # Every observed shot is compared using its actual preceding arrival
        # context.  Later anchors in the same parent are labelled separately.
        for shot_id in sorted(raw_shots, key=lambda x: smap[x]["index"]):
            shot = smap[shot_id]
            row = {
                "match_id": mid,
                "shot_id": shot_id,
                "squad_id": shot["squad_id"],
                "shot_index": shot["index"],
            }
            contexts = {}
            for variant, d in variant_data.items():
                pid = d["amap"][shot_id]["parent_id"]
                p = d["pmap"].get(pid)
                if p is None:
                    error(
                        "SHOT_WITHOUT_ARRIVAL_PARENT",
                        match_id=mid,
                        variant=variant,
                        shot_id=shot_id,
                    )
                    continue
                anchors = d["parent_anchors"][pid]
                context = {
                    "left_censored": p["left_censored"],
                    "right_censored": p["right_censored"],
                    "start_reason": p["start_reason"],
                    "parent_shot_ids": sorted(p["shot_ids"]),
                    "prefix_context_event_ids": [
                        eid for eid in p["event_ids"] if positions[eid] <= positions[shot_id]
                    ],
                    "prefix_observed_contact_ids": [
                        eid
                        for eid in p["event_ids"]
                        if eid in d["eligible"] and positions[eid] <= positions[shot_id]
                    ],
                }
                row[variant + "_parent_id"] = pid
                for target in TARGETS:
                    aa = sorted(
                        (a for a in anchors if a["target"] == target),
                        key=lambda a: a["observation_order"],
                    )
                    prefix_aa = [a for a in aa if a["observed_contact_index"] <= shot["index"]]
                    first, last = (prefix_aa[0], prefix_aa[-1]) if prefix_aa else (None, None)
                    context[target] = {
                        "parent_first_event_id": aa[0]["observed_contact_event_id"] if aa else None,
                        "prefix_event_ids": [a["observed_contact_event_id"] for a in prefix_aa],
                        "first_prefix_event_id": first["observed_contact_event_id"]
                        if first
                        else None,
                        "latest_prefix_event_id": last["observed_contact_event_id"]
                        if last
                        else None,
                        "first_prefix_period_s": first["strict_period_elapsed_s"]
                        if first
                        else None,
                        "first_prefix_source": first["arrival_source"] if first else None,
                        "first_prefix_phase": first["phase"] if first else None,
                        "first_prefix_has_set_piece_id": first["has_set_piece_id"]
                        if first
                        else None,
                        "first_prefix_carry_id": first["carry_evidence_event_id"]
                        if first
                        else None,
                        "first_prefix_left_censored": first["parent_left_censored"]
                        if first
                        else None,
                        "verified_reentries_before_shot": sum(
                            a["is_verified_reentry_after_observed_outside"] for a in prefix_aa
                        ),
                        "shot_is_first_observed_target": bool(
                            first and first["observed_contact_event_id"] == shot_id
                        ),
                        "parent_first_after_shot": bool(aa and not prefix_aa),
                    }
                    for field, value in context[target].items():
                        row[f"{variant}_{target}_{field}"] = value
                    counts[variant + ":" + target + ":shots_with_prior_or_same_contact"] += bool(
                        first
                    )
                    counts[variant + ":" + target + ":shots_are_first_evidence"] += bool(
                        first and first["observed_contact_event_id"] == shot_id
                    )
                    counts[variant + ":" + target + ":parent_first_after_shot"] += bool(
                        aa and not prefix_aa
                    )
                contexts[variant] = context
            if len(contexts) != 2:
                continue
            primary, alt = contexts["primary"], contexts["header_context"]
            for target in TARGETS:
                changed = primary[target] != alt[target]
                row[target + "_arrival_context_changed"] = changed
                sensitivity[target + ":arrival_context_changed_shots"] += changed
                for field in primary[target]:
                    sensitivity[target + ":" + field + "_changed_shots"] += (
                        primary[target][field] != alt[target][field]
                    )
                if primary[target]["first_prefix_source"] != alt[target]["first_prefix_source"]:
                    source_changes[
                        (
                            target,
                            primary[target]["first_prefix_source"],
                            alt[target]["first_prefix_source"],
                        )
                    ] += 1
                if primary[target]["first_prefix_event_id"] != alt[target]["first_prefix_event_id"]:
                    anchor_changes[
                        (
                            target,
                            bool(primary[target]["first_prefix_event_id"]),
                            bool(alt[target]["first_prefix_event_id"]),
                        )
                    ] += 1
            row["parent_prefix_context_changed"] = (
                primary["prefix_context_event_ids"] != alt["prefix_context_event_ids"]
            )
            row["parent_prefix_observed_contacts_changed"] = (
                primary["prefix_observed_contact_ids"] != alt["prefix_observed_contact_ids"]
            )
            row["parent_shot_group_changed"] = primary["parent_shot_ids"] != alt["parent_shot_ids"]
            row["parent_left_censor_changed"] = primary["left_censored"] != alt["left_censored"]
            row["added_prefix_context_event_ids"] = sorted(
                set(alt["prefix_context_event_ids"]) - set(primary["prefix_context_event_ids"])
            )
            row["removed_prefix_context_event_ids"] = sorted(
                set(primary["prefix_context_event_ids"]) - set(alt["prefix_context_event_ids"])
            )
            for field in (
                "parent_prefix_context_changed",
                "parent_prefix_observed_contacts_changed",
                "parent_shot_group_changed",
                "parent_left_censor_changed",
            ):
                sensitivity[field + "_shots"] += row[field]
            row["any_arrival_context_changed"] = (
                row["FT_arrival_context_changed"] or row["BOX_arrival_context_changed"]
            )
            sensitivity["any_arrival_context_changed_shots"] += row["any_arrival_context_changed"]
            shot_rows.append(row)

        # Fixtures specify positive/negative evidence within a window, not an
        # assertion that each listed contact is the whole-parent first anchor.
        d = variant_data["primary"]
        for case in case_by_match.get(mid, []):
            for expected in case["expectedEvidence"]:
                eid, target = expected.get("strictAnchorEventId"), expected["zone"]
                if eid is None:
                    forbidden_ids = set(expected["supportEventIds"])
                    first_support = expected["supportEventIds"][0]
                    own_team = emap[first_support]["squad_id"]
                    passed = not any(
                        a["target"] == target
                        and a["observed_contact_event_id"] in forbidden_ids
                        and a["squad_id"] == own_team
                        for a in d["anchors"]
                    )
                    detail = "No own start-based anchor manufactured from the specified endpoint/intervention."
                else:
                    pid = d["amap"][eid]["parent_id"]
                    found = [
                        a
                        for a in d["parent_anchors"][pid]
                        if a["target"] == target and a["observed_contact_event_id"] == eid
                    ]
                    passed = len(found) == 1
                    if found and expected.get("isFirstOfParent") is not None:
                        passed &= found[0]["is_first_in_parent"] == expected["isFirstOfParent"]
                    carry_ids = expected.get("supplementaryCarryIntervalEventIds")
                    if found and carry_ids:
                        passed &= found[0]["carry_evidence_event_id"] == carry_ids[0]
                    if found and case["caseId"] == "A14":
                        passed &= found[0]["arrival_source"] == "LEFT_TRUNCATED_OBSERVATION"
                    detail = "Specified real contact, first/reentry and carry evidence checked against full parent."
                case_results.append(
                    {
                        "case_id": case["caseId"],
                        "match_id": mid,
                        "target": target,
                        "expected_contact_event_id": eid,
                        "passed": bool(passed),
                        "detail": detail,
                    }
                )
                if not passed:
                    error(
                        "REAL_CASE_REGRESSION", case_id=case["caseId"], target=target, event_id=eid
                    )
        match_rows.append(local)

    for name, cursor in cursors.items():
        if cursor.current is not None:
            error("UNCONSUMED_TABLE_MATCHES", table=name, first_remaining_match=cursor.current[0])
    after = snapshot(paths)
    if before != after:
        raise RuntimeError("An input changed during audit; outputs are not accepted")
    if len(shot_rows) != len(all_shots) or len({r["shot_id"] for r in shot_rows}) != len(all_shots):
        error("SHOT_SENSITIVITY_COVERAGE", rows=len(shot_rows), unique_shots=len(all_shots))
    for (variant, team), row in team_rows.items():
        row["matches"] = len(team_matches[(variant, team)])
    team_output = [
        {"variant": v, "squad_id": t, **dict(c)} for (v, t), c in sorted(team_rows.items())
    ]
    primary_parents = counts["primary:parents"]
    header_parents = counts["header_context:parents"]
    summary = {
        "date": "2026-11-24",
        "method": "Independent saved-table audit; no builder imports or raw regeneration",
        "inputs": {
            "representation": str(representation),
            "arrival": str(arrival),
            "snapshots": before,
        },
        "counts": dict(counts),
        "unique_parent_ids_across_variants": len(global_parent_ids),
        "unique_anchor_ids_across_variants": len(global_anchor_ids),
        "unique_shots": len(all_shots),
        "parent_conservation": {"primary": primary_parents, "header_context": header_parents},
        "sensitivity_by_shot": dict(sensitivity),
        "first_source_transitions_for_changed_shots": counter_rows(
            source_changes, ["target", "primary_source", "header_context_source"]
        ),
        "first_anchor_change_presence": counter_rows(
            anchor_changes,
            ["target", "primary_has_prior_anchor", "header_context_has_prior_anchor"],
        ),
        "first_arrival_source_censor_strata": counter_rows(
            sources, ["variant", "target", "source", "left_censored", "right_censored"]
        ),
        "anchor_phase_id_strata": counter_rows(
            phase_counts, ["variant", "target", "is_first", "phase", "has_set_piece_id"]
        ),
        "carry_statuses": counter_rows(
            carry_statuses, ["variant", "target", "result_audit_only", "status"]
        ),
        "evidence_counts": counter_rows(
            evidence_counts,
            ["variant", "target", "strict_evidence", "supplementary_evidence", "in_local_chain"],
        ),
        "real_cases": case_results,
        "builder_reported_passed": builder_summary.get("passed"),
        "error_counts": dict(Counter(e["code"] for e in errors)),
        "errors": errors,
        "passed": not errors,
        "limits": [
            "These are observed handling starts, not video-verified possession or exact crossing truth.",
            "FT/BOX candidate counts are stratified coverage, not a frozen open-play analysis denominator.",
            "Each shot compares arrival context before or at that shot; later parent arrivals are kept separate.",
            "Header sensitivity is compared by observed event context; renamed parent IDs alone do not count as a change.",
        ],
    }
    (out / "arrival_coverage.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "arrival_coverage_match_rows.json").write_text(
        json.dumps(match_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(out / "arrival_coverage_team.csv", team_output)
    write_csv(out / "arrival_shot_context_sensitivity.csv", shot_rows)
    write_report(out / "arrival_coverage.md", summary, team_output)
    print(
        json.dumps(
            {
                "counts": dict(counts),
                "sensitivity_by_shot": dict(sensitivity),
                "errors": len(errors),
                "error_counts": summary["error_counts"],
                "passed": not errors,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return summary


def write_report(path, summary, teams):
    c, s = summary["counts"], summary["sensitivity_by_shot"]
    lines = [
        "# 区域到达覆盖独立审计",
        "",
        "日期：2026-11-24。仅独立读取已保存的representation与arrival；不import、不执行builder，不依赖builder自行通过的标志。",
        "",
        f"审计状态：{'通过' if summary['passed'] else '未通过'}；错误 {len(summary['errors'])} 项；真实案例断言 {len(summary['real_cases'])} 项。",
        "",
        "## 全parent与到达账目",
        "",
        "| 口径 | primary | header_context |",
        "|---|---:|---:|",
    ]
    for key, label in (
        ("parents", "父级记录"),
        ("anchors", "全部严格锚点"),
        ("ft_parents", "有FT首次证据的父级"),
        ("box_parents", "有BOX首次证据的父级"),
        ("ft_verified_reentries", "已观察外出后的FT重入"),
        ("box_verified_reentries", "已观察外出后的BOX重入"),
        ("carry_candidates", "跨区carry候选（含两target）"),
        ("corroborated_carry_intervals", "获支持carry区间（含两target）"),
    ):
        lines.append(
            f"| {label} | {c.get('primary:' + key, 0):,} | {c.get('header_context:' + key, 0):,} |"
        )
    lines += [
        "",
        "每个representation parent必须且仅有一条parent_arrival；没有到达者也保留。每个target在同parent仅有一个first，连续区域内接触不重复计锚点；重入须有已观察区域外证据。BOX父级嵌套于FT，首次FT不能晚于首次BOX，允许同一实际接触同时首见FT与BOX。",
        "",
        "严格时间、队伍、period、start坐标、phase和setPiece原对象逐锚点对回standard_action；phase与id分开保留。carry候选无论SUCCESS/FAIL/NEUTRAL均入账，补充证据独立检查紧邻接触、同parent/队伍/半场、原坐标相等及Decimal时间差=duration。补充区间不伪造跨线瞬间。",
        "",
        "## 每脚SHOT的header敏感性",
        "",
        f"全部 {summary['unique_shots']:,} 个唯一SHOT均输出逐脚对照。比较实际首锚点eventId/时间、首到达来源、SHOT之前/当时的锚点集合及重入次数、carry证据和截断状态；parent重编号本身不算改变。",
        "",
        "| 实际上下文变化 | SHOT数 |",
        "|---|---:|",
        f"| FT到达上下文变化 | {s.get('FT:arrival_context_changed_shots', 0):,} |",
        f"| BOX到达上下文变化 | {s.get('BOX:arrival_context_changed_shots', 0):,} |",
        f"| 任一到达上下文变化 | {s.get('any_arrival_context_changed_shots', 0):,} |",
        f"| 父级此前事件集合变化 | {s.get('parent_prefix_context_changed_shots', 0):,} |",
        f"| 同父级SHOT集合变化 | {s.get('parent_shot_group_changed_shots', 0):,} |",
        "",
        "parent的首次到达若在当前SHOT之后，不会被当成当前SHOT的先前到达；该情况单独记账。相同总SHOT数或相同总到达数不能证明逐脚分析上下文不变。完整变化分解及eventId列表见arrival_shot_context_sensitivity.csv。",
        "",
        "## 队伍、比赛、来源与截断覆盖",
        "",
        "| variant | squadId | 比赛 | parents | FT | BOX | FT左截断 | BOX左截断 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in teams:
        lines.append(
            f"| {r['variant']} | {r['squad_id']} | {r.get('matches', 0)} | {r['parents']:,} | {r['ft_parents']:,} | {r['box_parents']:,} | {r['ft_left_censored']:,} | {r['box_left_censored']:,} |"
        )
    lines += [
        "",
        "来源按parent/target首次来源固定，当前episode的首次/重入另用entry_type和observation_relation描述。NO_VIDEO后左截断、重启延续、区域外推进、前场确认争得及区域内直接处理分层报告；不把所有first合成已观察跨线进入。phase/id分歧、来源×截断及证据类型的完整计数在JSON内。",
        "",
        "## 错误与局限",
        "",
        f"错误类型：`{json.dumps(summary['error_counts'], ensure_ascii=False)}`。",
        "",
        "本审计验证内部覆盖与事件语义一致性，不代替录像真值。两种header方案及strict/carry口径须继续保留；这些计数尚不是冻结的运动战到达分母，也没有完成state、行为特征、token或挖掘。",
        "",
        "产物：arrival_coverage.json、arrival_coverage_match_rows.json、arrival_coverage_team.csv、arrival_shot_context_sensitivity.csv。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    base = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--representation", type=Path, default=base / "outputs" / "representation_v0_1"
    )
    parser.add_argument("--arrival", type=Path, default=base / "outputs" / "arrival_v0_1")
    parser.add_argument("--output", type=Path, default=base / "audits")
    parser.add_argument("--cases", type=Path, default=base / "cases" / "arrival_review_cases.json")
    args = parser.parse_args()
    result = audit(
        args.representation.resolve(),
        args.arrival.resolve(),
        args.output.resolve(),
        args.cases.resolve(),
    )
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
