#!/usr/bin/env python3
"""Observed start-based arrivals and corroborated carry intervals, no mining.

Restart locations and pass endpoints are not open-play arrival evidence.
Supplementary carries need the immediate same-team contact in the same parent,
with exact published raw endpoint/start coordinates. Success is never a gate.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

HANDLING = {"PASS", "RECEPTION", "DRIBBLE", "SHOT", "GK_CATCH"}
REGAIN = {"INTERCEPTION", "LOOSE_BALL_REGAIN", "GROUND_DUEL"}
TARGETS = {"FT": {"FINAL_THIRD", "OPPONENT_BOX"}, "BOX": {"OPPONENT_BOX"}}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def grouped(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for mid, group in itertools.groupby(
            (json.loads(x) for x in f), key=lambda x: x["match_id"]
        ):
            yield mid, list(group)


def time(e):
    return float(decimal_raw_time(e) - (10000 if e.get("periodId") == 2 else 0))


def decimal_raw_time(e):
    return Decimal(str((e.get("gameTime") or {}).get("gameTimeInSec")))


def raw_xy(e, which):
    co = (e.get(which) or {}).get("coordinates") or {}
    if co.get("x") is None or co.get("y") is None:
        return None
    return tuple(Decimal(str(co[k])) for k in ("x", "y"))


def write(f, row):
    f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def build_match(mid, events, assignments, parents, primary_assignment):
    index = {e["id"]: i for i, e in enumerate(events)}
    by_id = {e["id"]: e for e in events}
    amap = {e["event_id"]: e for e in assignments}
    observed = {}
    for p in parents:
        handling = set(p["own_handling_ids"])
        own = p["squad_id"]
        for eid in p["event_ids"]:
            e = by_id[eid]
            if e.get("squadId") != own:
                continue
            confirmed = primary_assignment[eid].get("candidate_start_confirmed_by")
            if eid in handling:
                observed[eid] = "OBSERVED_HANDLING_START"
            elif e.get("actionType") in REGAIN and confirmed in handling:
                observed[eid] = "HANDLING_CONFIRMED_REGAIN_TOUCH_START"

    carry_rows, carry_to_contact = [], {}
    for i, e in enumerate(events):
        if e.get("actionType") != "DRIBBLE":
            continue
        start_z = (e.get("start") or {}).get("pitchPosition")
        end_z = (e.get("end") or {}).get("pitchPosition")
        nxt = events[i + 1] if i + 1 < len(events) else None
        current = amap[e["id"]]
        for name, regions in TARGETS.items():
            target_origin_source = None
            if start_z is None or end_z is None or start_z in regions or end_z not in regions:
                continue
            status = "CORROBORATED_CARRY_INTERVAL"
            if nxt is None or nxt.get("periodId") != e.get("periodId"):
                status = "NO_SAME_PERIOD_NEXT_EVENT"
            elif nxt.get("actionType") == "NO_VIDEO":
                status = "NEXT_EVENT_OBSERVATION_GAP"
            elif nxt.get("squadId") != e.get("squadId"):
                status = "NEXT_EVENT_OPPONENT_OR_UNKNOWN"
            elif nxt["id"] not in observed:
                status = "NEXT_EVENT_NOT_OWN_HANDLING_OR_CONFIRMED_REGAIN"
            elif (
                current["parent_id"] is None or amap[nxt["id"]]["parent_id"] != current["parent_id"]
            ):
                status = "NEXT_CONTACT_DIFFERENT_PARENT"
            elif raw_xy(e, "end") is None or raw_xy(e, "end") != raw_xy(nxt, "start"):
                status = "RAW_ENDPOINT_NEXT_START_NOT_EXACT"
            elif e.get("duration") is None or decimal_raw_time(nxt) - decimal_raw_time(
                e
            ) != Decimal(str(e["duration"])):
                status = "PUBLISHED_TIME_DURATION_NOT_EXACT"
            elif (nxt.get("start") or {}).get("pitchPosition") not in regions:
                status = "NEXT_CONTACT_REGION_NOT_TARGET"
            row = {
                "match_id": mid,
                "parent_id": current["parent_id"],
                "target": name,
                "carry_event_id": e["id"],
                "carry_index": e["index"],
                "period_id": e["periodId"],
                "squad_id": e["squadId"],
                "result_audit_only": e.get("result"),
                "start_zone": start_z,
                "end_zone": end_z,
                "status": status,
                "next_event_id": nxt["id"] if nxt else None,
                "next_action_type": nxt.get("actionType") if nxt else None,
                "interval_start_period_s": time(e),
                "interval_end_period_s": time(nxt)
                if nxt and nxt["periodId"] == e["periodId"]
                else None,
                "published_duration_s": e.get("duration"),
                "time_check": "Exact Decimal(next raw time - carry raw time) == published duration; no tolerance",
                "end_raw_and_adjusted": e.get("end"),
                "next_start_raw_and_adjusted": nxt.get("start") if nxt else None,
            }
            carry_rows.append(row)
            if status == "CORROBORATED_CARRY_INTERVAL":
                carry_to_contact[(name, nxt["id"])] = row

    anchors, parent_rows = [], []
    for p in parents:
        own_events = [by_id[eid] for eid in p["event_ids"] if eid in observed]
        own_events.sort(key=lambda e: index[e["id"]])
        first = {}
        target_counts = Counter()
        missing_zones = 0
        for name, regions in TARGETS.items():
            prev_inside = None
            prev_event = None
            saw_missing_start = False
            missing_since_previous_known = False
            for e in own_events:
                z = (e.get("start") or {}).get("pitchPosition")
                if z is None:
                    missing_zones += name == "FT"
                    prev_inside, prev_event = None, None
                    saw_missing_start = missing_since_previous_known = True
                    continue
                inside = z in regions
                if inside and prev_inside is not True:
                    target_counts[name] += 1
                    order = target_counts[name]
                    first_eid = first.setdefault(name, e["id"])
                    relation = (
                        "FIRST_IN_ZONE_AFTER_MISSING_START"
                        if order == 1 and missing_since_previous_known
                        else "IN_ZONE_AT_FIRST_OBSERVATION"
                        if prev_event is None and order == 1
                        else "REOBSERVED_IN_ZONE_AFTER_MISSING_START"
                        if prev_event is None
                        else "OBSERVED_TRANSITION_FROM_OUTSIDE"
                    )
                    corroborated = carry_to_contact.get((name, e["id"]))
                    start_period = (
                        corroborated["interval_start_period_s"] if corroborated else time(e)
                    )
                    anchor = {
                        "anchor_id": f"{p['parent_id']}:{name}:A{order}",
                        "match_id": mid,
                        "parent_id": p["parent_id"],
                        "chain_id": amap[e["id"]]["chain_id"],
                        "squad_id": p["squad_id"],
                        "period_id": e["periodId"],
                        "target": name,
                        "observation_order": order,
                        "is_first_in_parent": e["id"] == first_eid,
                        "is_verified_reentry_after_observed_outside": order > 1
                        and prev_inside is False,
                        "observed_contact_event_id": e["id"],
                        "observed_contact_index": e["index"],
                        "strict_period_elapsed_s": time(e),
                        "strict_regulation_clock_s": float(
                            decimal_raw_time(e) - (7300 if e["periodId"] == 2 else 0)
                        ),
                        "strict_evidence": observed[e["id"]],
                        "observation_relation": relation,
                        "missing_start_region_precedes_this_anchor": saw_missing_start,
                        "region_gap_since_previous_known_contact": missing_since_previous_known,
                        "confirmed_by_handling_event_id": primary_assignment[e["id"]].get(
                            "candidate_start_confirmed_by"
                        )
                        if e.get("actionType") in REGAIN
                        else None,
                        "anchor_in_local_chain": amap[e["id"]]["chain_id"] is not None,
                        "previous_observed_event_id": prev_event["id"] if prev_event else None,
                        "supplementary_evidence": "CORROBORATED_CARRY_INTERVAL"
                        if corroborated
                        else "SAME_AS_STRICT_CONTACT",
                        "supplementary_interval_start_period_s": start_period,
                        "supplementary_interval_end_period_s": time(e),
                        "carry_evidence_event_id": corroborated["carry_event_id"]
                        if corroborated
                        else None,
                        "start_raw_and_adjusted": e.get("start"),
                        "phase": e.get("phase"),
                        "set_piece_raw": e.get("setPiece"),
                        "phase_is_set_piece": e.get("phase") == "SET_PIECE",
                        "has_set_piece_id": (e.get("setPiece") or {}).get("id") is not None,
                        "parent_start_reason": p["start_reason"],
                        "parent_source_coarse": p["source_label"],
                        "parent_left_censored": p["left_censored"],
                        "parent_right_censored": p["right_censored"],
                        "event_ids_for_evidence": (
                            [corroborated["carry_event_id"], e["id"]] if corroborated else [e["id"]]
                        ),
                    }
                    if p["left_censored"]:
                        source = "LEFT_TRUNCATED_OBSERVATION"
                    elif p["start_reason"] == "EXPLICIT_RESTART":
                        source = "RESTART_ORIGIN_CONTINUATION"
                    elif order == 1 and missing_since_previous_known:
                        source = "UNLOCATED_CONTACT_BEFORE_TARGET_OBSERVATION"
                    elif own_events and own_events[0]["id"] != first_eid:
                        source = "OBSERVED_PROGRESSION_FROM_OUTSIDE"
                    elif (
                        e.get("actionType") in REGAIN
                        and p["start_reason"] == "OBSERVED_TEAM_CHANGE"
                    ):
                        source = (
                            "OBSERVED_FRONT_REGAIN_TOUCH"
                            if name == "FT"
                            else "OBSERVED_BOX_REGAIN_TOUCH"
                        )
                    elif p["start_reason"] == "OBSERVED_TEAM_CHANGE":
                        source = "IN_ZONE_HANDLING_START_WITHOUT_EXPLICIT_REGAIN"
                    else:
                        source = "ORIGIN_UNRESOLVED"
                    if order == 1:
                        target_origin_source = source
                    anchor["arrival_source"] = target_origin_source
                    anchor["entry_type"] = (
                        "VERIFIED_OBSERVED_REENTRY"
                        if anchor["is_verified_reentry_after_observed_outside"]
                        else "FIRST_OBSERVED_TARGET_CONTACT"
                        if order == 1
                        else "REOBSERVED_AFTER_MISSING_START"
                    )
                    confirm_id = anchor["confirmed_by_handling_event_id"]
                    anchor["confirmation_in_same_local_chain"] = (
                        (
                            amap[e["id"]]["chain_id"] is not None
                            and amap[e["id"]]["chain_id"] == amap[confirm_id]["chain_id"]
                        )
                        if confirm_id
                        else None
                    )
                    anchor["regain_confirmation_intervening_event_ids"] = (
                        [x["id"] for x in events[index[e["id"]] + 1 : index[confirm_id]]]
                        if confirm_id
                        else []
                    )
                    # These flags describe candidate strata; phase duration and
                    # main analytic eligibility are audited later, not inferred.
                    anchor["non_set_piece_phase_contact"] = not anchor["phase_is_set_piece"]
                    anchor["phase_id_disagree"] = (
                        anchor["phase_is_set_piece"] != anchor["has_set_piece_id"]
                    )
                    anchors.append(anchor)
                prev_inside, prev_event = inside, e
                missing_since_previous_known = False
        current = [a for a in anchors if a["parent_id"] == p["parent_id"]]
        ft = next((a for a in current if a["target"] == "FT"), None)
        box = next((a for a in current if a["target"] == "BOX"), None)
        parent_rows.append(
            {
                "match_id": mid,
                "parent_id": p["parent_id"],
                "squad_id": p["squad_id"],
                "period_id": p["period_id"],
                "start_reason": p["start_reason"],
                "left_censored": p["left_censored"],
                "right_censored": p["right_censored"],
                "end_reason": p["end_reason"],
                "eligible_observed_contacts": len(own_events),
                "missing_start_zone_count": missing_zones,
                "first_ft_anchor_id": ft["anchor_id"] if ft else None,
                "first_box_anchor_id": box["anchor_id"] if box else None,
                "first_ft_event_id": ft["observed_contact_event_id"] if ft else None,
                "first_box_event_id": box["observed_contact_event_id"] if box else None,
                "ft_observation_episodes": target_counts["FT"],
                "box_observation_episodes": target_counts["BOX"],
                "verified_ft_reentries": sum(
                    a["target"] == "FT" and a["is_verified_reentry_after_observed_outside"]
                    for a in current
                ),
                "verified_box_reentries": sum(
                    a["target"] == "BOX" and a["is_verified_reentry_after_observed_outside"]
                    for a in current
                ),
                "first_ft_source": ft["arrival_source"] if ft else None,
                "first_ft_phase": ft["phase"] if ft else None,
                "first_ft_has_set_piece_id": ft["has_set_piece_id"] if ft else None,
                "first_ft_carry_interval": bool(ft and ft["carry_evidence_event_id"]),
                "shot_ids": p["shot_ids"],
            }
        )
    return anchors, parent_rows, carry_rows


def run(raw_root, representation, out, config):
    cfg = load(config)
    if cfg.get("status") != "reviewed_for_anchor_trial":
        raise ValueError("Arrival evidence rules must be reviewed before construction")
    if set(cfg["handling_start_types"]) != HANDLING or set(cfg["confirmed_regain_types"]) != REGAIN:
        raise ValueError("Versioned event collections do not match implementation")
    out.mkdir(parents=True, exist_ok=True)
    files = {
        name: gzip.open(out / f"{name}.jsonl.gz", "wt", encoding="utf-8")
        for name in (
            "arrival_anchor",
            "parent_arrival",
            "carry_evidence",
            "sensitivity_arrival_anchor",
            "sensitivity_parent_arrival",
            "sensitivity_carry_evidence",
        )
    }
    iterators = [
        grouped(representation / (name + ".jsonl.gz"))
        for name in (
            "event_assignment",
            "parent_attack",
            "sensitivity_event_assignment",
            "sensitivity_parent_attack",
        )
    ]
    counts, statuses, sources, errors, match_rows = Counter(), Counter(), Counter(), [], []
    for bundle in itertools.zip_longest(*iterators):
        if any(x is None for x in bundle) or len({x[0] for x in bundle}) != 1:
            raise ValueError("Representation table match-order mismatch")
        mid = bundle[0][0]
        events = load(raw_root / "events" / f"events_{mid}.json")
        E, P, W, A = [x[1] for x in bundle]
        emap = {x["event_id"]: x for x in E}
        row = {"match_id": mid}
        for prefix, assn, parents in (("", E, P), ("sensitivity_", W, A)):
            anchors, parents_out, carries = build_match(mid, events, assn, parents, emap)
            for name, rows in (
                ("arrival_anchor", anchors),
                ("parent_arrival", parents_out),
                ("carry_evidence", carries),
            ):
                for r in rows:
                    write(files[prefix + name], r)
            stats = {
                "parents": len(parents),
                "anchors": len(anchors),
                "ft_parents": sum(p["first_ft_anchor_id"] is not None for p in parents_out),
                "box_parents": sum(p["first_box_anchor_id"] is not None for p in parents_out),
                "verified_ft_reentries": sum(p["verified_ft_reentries"] for p in parents_out),
                "verified_box_reentries": sum(p["verified_box_reentries"] for p in parents_out),
                "corroborated_carry_intervals": sum(
                    c["status"] == "CORROBORATED_CARRY_INTERVAL" for c in carries
                ),
                "carry_candidates": len(carries),
                "ft_first_anchor_non_setpiece_phase": sum(
                    p["first_ft_anchor_id"] is not None and p["first_ft_phase"] != "SET_PIECE"
                    for p in parents_out
                ),
                "ft_first_anchor_with_carry_interval": sum(
                    p["first_ft_carry_interval"] for p in parents_out
                ),
            }
            for k, v in stats.items():
                counts[prefix + k] += v
                row[prefix + k] = v
            for c in carries:
                statuses[
                    (prefix or "primary", c["target"], c["result_audit_only"], c["status"])
                ] += 1
            for p in parents_out:
                if p["first_ft_anchor_id"]:
                    sources[(prefix or "primary", p["first_ft_source"], p["first_ft_phase"])] += 1
                if p["first_box_anchor_id"] and not p["first_ft_anchor_id"]:
                    errors.append(
                        {"match_id": mid, "parent_id": p["parent_id"], "error": "BOX_WITHOUT_FT"}
                    )
            for a in anchors:
                if (
                    a["supplementary_interval_start_period_s"]
                    > a["supplementary_interval_end_period_s"]
                ):
                    errors.append({"anchor_id": a["anchor_id"], "error": "NEGATIVE_INTERVAL"})
                if a["chain_id"] is None:
                    # A corroborated gain can precede a clearance; its touch
                    # evidence remains explicit, and it cannot be a path token.
                    counts[prefix + "anchors_outside_local_chain"] += 1
        match_rows.append(row)
    for f in files.values():
        f.close()
    summary = {
        "protocol": cfg,
        "stage": "arrival_representation_trial_before_feature_tokens",
        "counts": dict(counts),
        "errors": errors,
        "passed": not errors,
        "carry_statuses": [
            {"variant": v, "target": t, "result_audit_only": r, "status": s, "count": n}
            for (v, t, r, s), n in statuses.items()
        ],
        "first_ft_sources": [
            {"variant": v, "source": s, "phase": p, "count": n} for (v, s, p), n in sources.items()
        ],
        "limits": [
            "No restart location or pass endpoint is an open-play arrival.",
            "Confirmed carry intervals refine observed arrival timing, not automatically add an unobserved arrival.",
            "No exact crossing time, state within a crossing interval, or main analysis denominator is assumed.",
        ],
    }
    (out / "arrival_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "arrival_match_rows.json").write_text(
        json.dumps(match_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"counts": dict(counts), "passed": not errors, "errors": errors[:10]},
            ensure_ascii=False,
            indent=2,
        )
    )
    if errors:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    base = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--raw",
        type=Path,
        default=base.parent / "IMPECT" / "IMPECT_DM_Candidate_2026-11-24" / "raw" / "data",
    )
    parser.add_argument(
        "--representation", type=Path, default=base / "outputs" / "representation_v0_1"
    )
    parser.add_argument("--output", type=Path, default=base / "outputs" / "arrival_v0_1")
    parser.add_argument("--config", type=Path, default=base / "configs" / "arrival_v0_1.json")
    a = parser.parse_args()
    run(a.raw, a.representation, a.output, a.config)


if __name__ == "__main__":
    main()
