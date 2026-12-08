#!/usr/bin/env python3
"""Atomic behavior tokens; no mining, threshold tuning, or outcome encoding.

Each original local-chain/first-FT-episode intersection remains one transaction.
Incomplete geometry/OOV makes barriers within that transaction, not new samples.
The dictionary is fitted on primary, main-observation-eligible development only.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path


FORM = {
    "LOW_PASS": "GROUND_PASS",
    "DIAGONAL_PASS": "GROUND_PASS",
    "CHIPPED_PASS": "AERIAL_PASS",
    "SHORT_AERIAL_PASS": "AERIAL_PASS",
    "LOW_CROSS": "CROSS",
    "HIGH_CROSS": "CROSS",
    "HEADER": "HEADER",
}
SIDE = {
    "LEFT_WING": "LEFT",
    "LEFT_HALF_SPACE": "LEFT",
    "CENTER": "CENTRE",
    "RIGHT_HALF_SPACE": "RIGHT",
    "RIGHT_WING": "RIGHT",
}
FORMS = ["GROUND_PASS", "AERIAL_PASS", "CROSS", "HEADER", "CARRY"]
DIRECTIONS = ["FORWARD", "BACKWARD", "LATERAL", "STATIONARY"]
SIDES = ["LEFT", "CENTRE", "RIGHT"]
DEPTHS = ["OWN_BOX", "FIRST_THIRD", "MIDDLE_THIRD", "FINAL_THIRD", "OPPONENT_BOX"]
DEPTH_RANK = {region: rank for rank, region in enumerate(DEPTHS)}
PROGRESSION = {"PASS", "DRIBBLE"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def grouped_rows(path, key="match_id"):
    current, group = None, []
    for row in rows(path):
        value = row[key]
        if current is not None and current != value:
            yield current, group
            group = []
        current = value
        group.append(row)
    if group:
        yield current, group


def write_row(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_token(event):
    """Definition is fixed before fitting, with exact published decimal geometry."""
    action_type = event.get("action_type")
    form = "CARRY" if action_type == "DRIBBLE" else FORM.get(event.get("action"))
    start, end = event.get("start_raw_and_adjusted") or {}, event.get("end_raw_and_adjusted") or {}
    start_xy, end_xy = start.get("adjCoordinates") or {}, end.get("adjCoordinates") or {}
    reasons = []
    if form is None:
        reasons.append("UNKNOWN_ACTION_FORM")
    values = [obj.get(axis) for obj in (start_xy, end_xy) for axis in ("x", "y")]
    good_geometry = all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values
    )
    if not good_geometry:
        reasons.append("MISSING_OR_NONFINITE_ADJUSTED_GEOMETRY")
    start_side, end_side = SIDE.get(start.get("lane")), SIDE.get(end.get("lane"))
    if start_side is None or end_side is None:
        reasons.append("MISSING_OR_UNKNOWN_LANE")
    start_depth, end_depth = start.get("pitchPosition"), end.get("pitchPosition")
    start_rank, end_rank = DEPTH_RANK.get(start_depth), DEPTH_RANK.get(end_depth)
    if start_rank is None or end_rank is None:
        reasons.append("MISSING_OR_UNKNOWN_DEPTH_REGION")
    direction, dx, dy = None, None, None
    if good_geometry:
        dx = Decimal(str(end_xy["x"])) - Decimal(str(start_xy["x"]))
        dy = Decimal(str(end_xy["y"])) - Decimal(str(start_xy["y"]))
        direction = (
            "STATIONARY"
            if dx == 0 and dy == 0
            else "FORWARD"
            if dx > abs(dy)
            else "BACKWARD"
            if -dx > abs(dy)
            else "LATERAL"
        )
    raw_token = (
        "|".join((form, direction, start_side, start_depth, end_side, end_depth))
        if not reasons
        else None
    )
    return {
        "raw_token": raw_token,
        "form": form,
        "direction": direction,
        "start_side": start_side,
        "end_side": end_side,
        "start_depth": start_depth,
        "end_depth": end_depth,
        "start_depth_rank": start_rank,
        "end_depth_rank": end_rank,
        "depth_delta_steps": end_rank - start_rank
        if start_rank is not None and end_rank is not None
        else None,
        "dx_adjusted_m": float(dx) if dx is not None else None,
        "dy_adjusted_m": float(dy) if dy is not None else None,
        "semantic_barrier_reasons": reasons,
    }


def episode_maps(episode):
    event_chain = {}
    for ref in episode["local_chain_refs"]:
        for event_id in ref["event_ids"]:
            if event_id in event_chain:
                raise ValueError("Event assigned to two episode chain intersections")
            event_chain[event_id] = ref["chain_id"]
    return event_chain


def chain_observation(ref):
    """Use intersection completeness; retain original-chain status separately."""
    if "window_followup_complete" not in ref or "chain_observation_complete" not in ref:
        raise ValueError("local_chain_refs must carry raw-chain and window completeness")
    complete = bool(ref["window_followup_complete"])
    reasons = list(ref.get("terminal_unknown_reasons") or []) if not complete else []
    if not complete and not reasons:
        reasons.append("LOCAL_CHAIN_OBSERVATION_INCOMPLETE")
    return complete, reasons


def audit_semantics(all_actions, audit):
    for event in all_actions:
        action_type = event.get("action_type")
        if action_type not in PROGRESSION:
            continue
        counters = audit[action_type]
        counters["raw_action"][str(event.get("action"))] += 1
        for name, key in (("start", "start_raw_and_adjusted"), ("end", "end_raw_and_adjusted")):
            point = event.get(key) or {}
            counters[name + "_lane"][str(point.get("lane"))] += 1
            counters[name + "_region"][str(point.get("pitchPosition"))] += 1
            counters[name + "_adjusted_geometry"][
                "present" if isinstance(point.get("adjCoordinates"), dict) else "missing"
            ] += 1
        s = semantic_token(event)
        counters["direction"][str(s["direction"])] += 1
        counters["semantic_status"][
            "KNOWN"
            if not s["semantic_barrier_reasons"]
            else "+".join(s["semantic_barrier_reasons"])
        ] += 1


def fit_dictionary(episodes_by_match, action_path, split_config, dictionary_path):
    counts, fit_episode_ids, fit_event_keys = Counter(), [], set()
    audit = {a: defaultdict(Counter) for a in sorted(PROGRESSION)}
    for mid, actions in grouped_rows(action_path):
        audit_semantics(actions, audit)
        by_id = {e["event_id"]: e for e in actions}
        for episode in episodes_by_match.get(mid, []):
            if (
                episode["header_variant"] != "primary"
                or episode["split"] != "development"
                or not episode["main_observation_eligible"]
            ):
                continue
            fit_episode_ids.append(episode["episode_id"])
            mapping = episode_maps(episode)
            for eid in episode["progression_event_ids"]:
                event = by_id.get(eid)
                if not event or event["action_type"] not in PROGRESSION or eid not in mapping:
                    continue
                if event["index"] < episode["first_ft_index"]:
                    raise ValueError("Pre-arrival action leaked into behavior window")
                token = semantic_token(event)["raw_token"]
                if token is not None:
                    counts[token] += 1
                    key = (episode["episode_id"], eid)
                    if key in fit_event_keys:
                        raise ValueError("Duplicated fit progression event")
                    fit_event_keys.add(key)
    vocabulary = sorted(counts)
    template = [
        "|".join(parts)
        for parts in itertools.product(FORMS, DIRECTIONS, SIDES, DEPTHS, SIDES, DEPTHS)
    ]
    config = {
        "version": "1.1.0",
        "status": "fitted_before_mining_no_support_pruning",
        "frozen_on": "2026-11-25",
        "encoding": "one_original_PASS_or_DRIBBLE_one_atomic_token",
        "atomic_components": [
            "form",
            "direction",
            "start_side",
            "start_depth",
            "end_side",
            "end_depth",
        ],
        "depth_regions": {
            "ordered_regions": DEPTHS,
            "rank_by_region": DEPTH_RANK,
            "source": "start/end.pitchPosition, recorded actor-aligned categories",
            "span": "signed end_rank-start_rank; ordinal tiers, not equal metres",
            "unknown": "retain barrier; do not infer from result, reception, adjacent events or fill a default region",
            "interpretation": "recorded ball endpoint; not confirmed teammate contact, intended target or arrival outcome",
        },
        "raw_action_to_form": FORM | {"DRIBBLE": "CARRY"},
        "lane_to_side": SIDE,
        "direction": {
            "coordinate_source": "start/end.adjCoordinates",
            "unit": "metres",
            "arithmetic": "Decimal(str(published_coordinate)); no floating angle or metre cutoff",
            "STATIONARY": "dx == 0 and dy == 0",
            "FORWARD": "dx > abs(dy)",
            "BACKWARD": "-dx > abs(dy)",
            "LATERAL": "remaining nonzero vectors; exact 45 degree ties included",
        },
        "retained_attributes_not_token_components": [
            "five_lane_start_end",
            "packingZone_start_end",
            "depth_delta_steps",
            "raw_action",
            "pass_contact_link_status",
            "event_index_time",
        ],
        "excluded_from_token": [
            "RECEPTION",
            "LOOSE_BALL_REGAIN",
            "SHOT",
            "GOAL",
            "xG",
            "score_or_game_state",
            "arrival_metadata",
            "pre_anchor_supply_action",
            "result_SUCCESS_FAIL",
            "pass_receiver_outcome",
        ],
        "anchor_rule": "actual PASS/DRIBBLE at strict FT anchor is included; only original event index before strict anchor is excluded",
        "fit": {
            "header_variant": "primary",
            "main_observation_eligible": True,
            "split": "development",
            "development_match_ids": split_config["development"]["match_ids"],
            "eligible_episode_count": len(fit_episode_ids),
            "eligible_episode_ids_sha256": hashlib.sha256(
                "\n".join(sorted(fit_episode_ids)).encode()
            ).hexdigest(),
            "known_in_chain_progression_events": len(fit_event_keys),
            "support_pruning": False,
            "outcomes_or_validation_used": False,
            "applied_unchanged_to": [
                "primary:validation",
                "header_context:development",
                "header_context:validation",
            ],
        },
        "raw_template_space_size": len(template),
        "raw_template_space": template,
        "vocabulary_size": len(vocabulary),
        "vocabulary": [
            {"token_id": f"T{i + 1:03d}", "token": token, "development_count": counts[token]}
            for i, token in enumerate(vocabulary)
        ],
        "unknown_policy": "keep original ledger position; missing geometry/lane/depth/form or unseen semantic token is UNK barrier; never join its two sides; unknown reception remains separate contact metadata, never a failed token",
        "transaction_policy": "one original local_chain intersection per episode; known segments never become extra transactions; empty and length-one retained",
        "common_sample_policy": "same transaction IDs for Apriori and PrefixSpan; main observation eligible AND complete local observation AND no semantic/OOV barrier",
    }
    dictionary_path.parent.mkdir(parents=True, exist_ok=True)
    dictionary_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    semantic_audit = {a: {k: dict(c) for k, c in data.items()} for a, data in audit.items()}
    return config, semantic_audit


def link_attributes(event, episode, mapping):
    link = event.get("pass_contact_link")
    if not link:
        return None
    contact = link.get("linked_contact_event_id")
    window_ids = set(episode["window_context_event_ids"])
    same_chain = (
        contact is not None
        and mapping.get(contact) is not None
        and mapping.get(contact) == mapping.get(event["event_id"])
    )
    contact_inside = contact in window_ids
    return {
        "status": link.get("status"),
        "linked_contact_event_id": contact,
        "linked_contact_index": link.get("next_index"),
        "linked_contact_action_type": link.get("next_action_type"),
        "linked_contact_in_episode_window": contact_inside,
        "linked_contact_in_same_local_chain": same_chain,
        "actual_receiver_id_raw_audit_only": link.get("receiver_id"),
        "actual_receiver_type_raw_audit_only": link.get("receiver_type"),
        "usable_in_window_teammate_contact_attribute": bool(
            contact_inside
            and same_chain
            and str(link.get("status", "")).startswith("VERIFIED_TEAMMATE")
        ),
        "use_in_atomic_token": False,
        "outside_window_link_is_audit_fact_only": bool(contact is not None and not contact_inside),
    }


def entry_context(episode, by_id, inverse_pass):
    anchor_id = episode["first_ft_event_id"]
    entry = []
    # Strict immediate contact can identify the supplying pass, but cannot move
    # that earlier event into the post-arrival token window.
    for e in inverse_pass.get(anchor_id, []):
        if (
            e["index"] < episode["first_ft_index"]
            and e.get("squad_id") == episode["squad_id"]
            and str((e.get("pass_contact_link") or {}).get("status", "")).startswith(
                "VERIFIED_TEAMMATE"
            )
        ):
            s = semantic_token(e)
            entry.append(
                {
                    "event_id": e["event_id"],
                    "index": e["index"],
                    "action_type": e["action_type"],
                    "action": e["action"],
                    "reason": "PRE_ANCHOR_VERIFIED_SUPPLY_PASS",
                    "is_main_token": False,
                    "depth_context": {
                        k: s[k]
                        for k in (
                            "start_depth",
                            "end_depth",
                            "start_depth_rank",
                            "end_depth_rank",
                            "depth_delta_steps",
                            "dx_adjusted_m",
                        )
                    },
                }
            )
    # The saved supplementary arrival interval is optional and may name a carry.
    carry_id = episode.get("carry_evidence_event_id")
    if carry_id is not None and carry_id in by_id:
        e = by_id[carry_id]
        if e["index"] < episode["first_ft_index"] and e["action_type"] == "DRIBBLE":
            s = semantic_token(e)
            entry.append(
                {
                    "event_id": carry_id,
                    "index": e["index"],
                    "action_type": "DRIBBLE",
                    "action": e["action"],
                    "reason": "PRE_ANCHOR_CORROBORATED_CARRY_INTERVAL",
                    "is_main_token": False,
                    "depth_context": {
                        k: s[k]
                        for k in (
                            "start_depth",
                            "end_depth",
                            "start_depth_rank",
                            "end_depth_rank",
                            "depth_delta_steps",
                            "dx_adjusted_m",
                        )
                    },
                }
            )
    return entry


def token_record(episode, event, mapping, vocabulary, episode_ordinal, chain_ordinal):
    semantic = semantic_token(event)
    reasons = list(semantic.pop("semantic_barrier_reasons"))
    chain_id = mapping.get(event["event_id"])
    if chain_id is None:
        reasons.append("NO_LOCAL_CHAIN_MEMBERSHIP")
    raw_token = semantic["raw_token"]
    if raw_token is not None and raw_token not in vocabulary:
        reasons.append("OUT_OF_DEVELOPMENT_VOCABULARY")
    is_barrier = bool(reasons)
    start, end = event.get("start_raw_and_adjusted") or {}, event.get("end_raw_and_adjusted") or {}
    record = {
        "token_record_id": f"{episode['episode_id']}:E{event['event_id']}",
        "episode_id": episode["episode_id"],
        "parent_id": episode["parent_id"],
        "header_variant": episode["header_variant"],
        "representation_variant": episode["representation_variant"],
        "match_id": episode["match_id"],
        "split": episode["split"],
        "squad_id": episode["squad_id"],
        "main_observation_eligible": episode["main_observation_eligible"],
        "chain_id": chain_id,
        "transaction_id": f"{episode['episode_id']}:{chain_id}" if chain_id else None,
        "event_id": event["event_id"],
        "raw_index": event["index"],
        "period_id": event["period_id"],
        "raw_clock": event["raw_clock"],
        "period_elapsed_s": event["period_elapsed_s"],
        "regulation_clock_s": event["regulation_clock_s"],
        "episode_progression_ordinal": episode_ordinal,
        "chain_progression_ordinal": chain_ordinal,
        "action_type": event["action_type"],
        "raw_action": event["action"],
        "is_strict_ft_anchor_action": event["event_id"] == episode["first_ft_event_id"],
        "start_raw_and_adjusted": start,
        "end_raw_and_adjusted": end,
        "start_lane_five": start.get("lane"),
        "end_lane_five": end.get("lane"),
        "start_region": start.get("pitchPosition"),
        "end_region": end.get("pitchPosition"),
        **semantic,
        "token_id": vocabulary.get(raw_token) if not is_barrier else "UNK",
        "is_barrier": is_barrier,
        "barrier_reasons": reasons,
        "pass_contact_attribute_audit": link_attributes(event, episode, mapping),
    }
    return record


def make_transaction(episode, ref, records):
    chain_id = ref["chain_id"] if ref else None
    tid = (
        f"{episode['episode_id']}:{chain_id}"
        if chain_id
        else f"{episode['episode_id']}:NO_LOCAL_CHAIN"
    )
    complete, observation_reasons = chain_observation(ref) if ref else (True, [])
    known_segments, segment = [], []
    for record in records:
        if record["is_barrier"]:
            if segment:
                known_segments.append(segment)
                segment = []
            continue
        segment.append(record)
    if segment:
        known_segments.append(segment)
    segments = [
        {
            "known_segment_id": f"{tid}:K{i + 1}",
            "token_record_ids": [r["token_record_id"] for r in rs],
            "token_ids": [r["token_id"] for r in rs],
            "tokens": [r["raw_token"] for r in rs],
            "original_chain_action_ordinals": [r["chain_progression_ordinal"] for r in rs],
            "original_raw_indices": [r["raw_index"] for r in rs],
            "period_elapsed_s": [r["period_elapsed_s"] for r in rs],
        }
        for i, rs in enumerate(known_segments)
    ]
    barrier_records = [r for r in records if r["is_barrier"]]
    partial_unknown = bool(barrier_records or not complete)
    reasons = []
    if not episode["main_observation_eligible"]:
        reasons.append("OUTSIDE_MAIN_OBSERVATION_POPULATION")
    if not complete:
        reasons += observation_reasons
    if barrier_records:
        reasons.append("INTERNAL_SEMANTIC_OR_VOCABULARY_BARRIER")
    if not ref:
        reasons.append("NO_LOCAL_CHAIN_INTERSECTION")
    common = not reasons
    known = [r for r in records if not r["is_barrier"]]
    empty_reason = (
        None
        if records
        else "NO_PASS_OR_DRIBBLE_IN_LOCAL_WINDOW"
        if ref
        else "EPISODE_WITHOUT_LOCAL_CHAIN"
    )
    return {
        "transaction_id": tid,
        "episode_id": episode["episode_id"],
        "parent_id": episode["parent_id"],
        "chain_id": chain_id,
        "header_variant": episode["header_variant"],
        "representation_variant": episode["representation_variant"],
        "match_id": episode["match_id"],
        "split": episode["split"],
        "squad_id": episode["squad_id"],
        "first_ft_event_id": episode["first_ft_event_id"],
        "first_ft_index": episode["first_ft_index"],
        "main_observation_eligible": episode["main_observation_eligible"],
        "chain_observation_complete": bool(ref["chain_observation_complete"]) if ref else True,
        "window_followup_complete": complete,
        "local_window_observation_complete": complete,
        "window_observation_reasons": observation_reasons,
        "raw_chain_end_reason": ref.get("end_reason") if ref else None,
        "intersection_event_ids": ref["event_ids"] if ref else [],
        "original_progression_count": len(records),
        "known_token_count": len(known),
        "barrier_count": len(barrier_records),
        "barrier_token_record_ids": [r["token_record_id"] for r in barrier_records],
        "ordered_token_record_ids": [r["token_record_id"] for r in records],
        "ordered_token_ids_with_barriers": [r["token_id"] for r in records],
        "ordered_raw_tokens_with_unknowns": [r["raw_token"] for r in records],
        "original_chain_action_ordinals": [r["chain_progression_ordinal"] for r in records],
        "original_raw_indices": [r["raw_index"] for r in records],
        "period_elapsed_s": [r["period_elapsed_s"] for r in records],
        "known_segments": segments,
        "partial_unknown": partial_unknown,
        "pattern_absence_fully_determinable": bool(complete and not barrier_records and ref),
        "known_positive_matches_are_observed_lower_bounds": partial_unknown,
        "is_observed_empty": not records,
        "empty_reason": empty_reason,
        "is_one_action": len(records) == 1,
        "is_one_known_token": len(known) == 1,
        "common_eligible": common,
        "common_ineligibility_reasons": sorted(set(reasons)),
        "apriori_items": sorted(set(r["token_id"] for r in known)) if common else None,
        "prefixspan_sequence": [r["token_id"] for r in known] if common else None,
        "segments_are_not_transactions": True,
    }


def run(base):
    output = base / "outputs/preprocessing_v1"
    episode_path = output / "episode_first_ft.jsonl.gz"
    action_path = base / "outputs/representation_v0_1/standard_action.jsonl.gz"
    split_path = base / "configs/match_split_v1.json"
    dictionary_path = base / "configs/token_dictionary_v1.json"
    split_config = read_json(split_path)
    episodes_by_match = defaultdict(list)
    for episode in rows(episode_path):
        episodes_by_match[episode["match_id"]].append(episode)
    # Validate chain policy before writing any new representation output.
    for episodes in episodes_by_match.values():
        for episode in episodes:
            for ref in episode["local_chain_refs"]:
                chain_observation(ref)
    config, semantics = fit_dictionary(
        episodes_by_match, action_path, split_config, dictionary_path
    )
    vocabulary = {v["token"]: v["token_id"] for v in config["vocabulary"]}
    common_ids, empty_ids, one_ids, all_ids = [], [], [], []
    per_group = defaultdict(Counter)
    errors, fit_validation_events = [], 0
    paths = {
        name: output / f"token_{name}.jsonl.gz"
        for name in ("ledger", "transactions", "episode_coverage", "entry_context")
    }
    streams = {name: gzip.open(path, "wt", encoding="utf-8") for name, path in paths.items()}
    try:
        for mid, actions in grouped_rows(action_path):
            by_id = {e["event_id"]: e for e in actions}
            inverse_pass = defaultdict(list)
            for event in actions:
                if event["action_type"] == "PASS":
                    contact = (event.get("pass_contact_link") or {}).get("linked_contact_event_id")
                    if contact is not None:
                        inverse_pass[contact].append(event)
            for episode in episodes_by_match.get(mid, []):
                group_key = episode["header_variant"] + ":" + episode["split"]
                counts = per_group[group_key]
                counts["episodes"] += 1
                mapping = episode_maps(episode)
                progression_ids = set(episode["progression_event_ids"])
                progression = sorted(
                    (
                        by_id[eid]
                        for eid in episode["progression_event_ids"]
                        if eid in by_id and by_id[eid]["action_type"] in PROGRESSION
                    ),
                    key=lambda e: e["index"],
                )
                context_only_progression_type_ids = [
                    eid
                    for eid in episode["behavior_event_ids"]
                    if eid in by_id
                    and by_id[eid]["action_type"] in PROGRESSION
                    and eid not in progression_ids
                ]
                chain_ordinals, records, by_chain = Counter(), [], defaultdict(list)
                for ordinal, event in enumerate(progression, 1):
                    cid = mapping.get(event["event_id"])
                    chain_ordinals[cid] += 1
                    if (
                        event["index"] < episode["first_ft_index"]
                        or event["squad_id"] != episode["squad_id"]
                    ):
                        errors.append(
                            {
                                "episode_id": episode["episode_id"],
                                "event_id": event["event_id"],
                                "error": "PRE_WINDOW_OR_FOREIGN_ACTION",
                            }
                        )
                    record = token_record(
                        episode,
                        event,
                        mapping,
                        vocabulary,
                        ordinal,
                        chain_ordinals[cid] if cid else None,
                    )
                    records.append(record)
                    by_chain[cid].append(record)
                    write_row(streams["ledger"], record)
                    counts["progression_rows"] += 1
                    counts["barrier_rows"] += record["is_barrier"]
                    counts["oov_rows"] += (
                        "OUT_OF_DEVELOPMENT_VOCABULARY" in record["barrier_reasons"]
                    )
                    counts["stationary_rows"] += record["direction"] == "STATIONARY"
                    counts["anchor_progression_included"] += record["is_strict_ft_anchor_action"]
                transactions = [
                    make_transaction(episode, ref, by_chain[ref["chain_id"]])
                    for ref in episode["local_chain_refs"]
                ]
                if not transactions:
                    transactions = [make_transaction(episode, None, [])]
                for tx in transactions:
                    tid = tx["transaction_id"]
                    all_ids.append(tid)
                    if tx["common_eligible"]:
                        common_ids.append(tid)
                        if tx["is_observed_empty"]:
                            empty_ids.append(tid)
                        if tx["is_one_action"]:
                            one_ids.append(tid)
                    counts["transactions"] += 1
                    counts["common_transactions"] += tx["common_eligible"]
                    counts["common_empty_transactions"] += (
                        tx["common_eligible"] and tx["is_observed_empty"]
                    )
                    counts["common_one_action_transactions"] += (
                        tx["common_eligible"] and tx["is_one_action"]
                    )
                    counts["partial_unknown_transactions"] += tx["partial_unknown"]
                    counts["observed_empty_transactions"] += tx["is_observed_empty"]
                    write_row(streams["transactions"], tx)
                context = entry_context(episode, by_id, inverse_pass)
                write_row(
                    streams["entry_context"],
                    {
                        "episode_id": episode["episode_id"],
                        "parent_id": episode["parent_id"],
                        "header_variant": episode["header_variant"],
                        "match_id": mid,
                        "split": episode["split"],
                        "first_ft_event_id": episode["first_ft_event_id"],
                        "first_ft_index": episode["first_ft_index"],
                        "pre_anchor_supply_actions": context,
                        "is_main_token_source": False,
                    },
                )
                write_row(
                    streams["episode_coverage"],
                    {
                        "episode_id": episode["episode_id"],
                        "parent_id": episode["parent_id"],
                        "header_variant": episode["header_variant"],
                        "match_id": mid,
                        "split": episode["split"],
                        "main_observation_eligible": episode["main_observation_eligible"],
                        "candidate_progression_count": len(records),
                        "transaction_ids": [t["transaction_id"] for t in transactions],
                        "context_only_progression_type_event_ids": context_only_progression_type_ids,
                        "context_only_not_restored_as_behavior": True,
                        "common_transaction_ids": [
                            t["transaction_id"] for t in transactions if t["common_eligible"]
                        ],
                        "null_chain_progression_record_ids": [
                            r["token_record_id"] for r in by_chain[None]
                        ],
                        "null_chain_progression_count": len(by_chain[None]),
                        "has_partial_unknown_chain": any(
                            t["partial_unknown"] for t in transactions
                        ),
                        "has_null_chain_progression": bool(by_chain[None]),
                        "entry_context_action_ids": [e["event_id"] for e in context],
                        "all_empty_local_chains_retained": True,
                        "all_single_action_local_chains_retained": True,
                    },
                )
    finally:
        for stream in streams.values():
            stream.close()
    if len(all_ids) != len(set(all_ids)):
        errors.append({"error": "DUPLICATE_TRANSACTION_ID"})
    common = {
        "version": "1.1.0",
        "dictionary_sha256": sha(dictionary_path),
        "one_denominator_unit": "one original local_chain intersected with one first-FT episode",
        "same_ids_for_both_algorithms": True,
        "transaction_ids": common_ids,
        "apriori_transaction_ids": common_ids,
        "prefixspan_transaction_ids": common_ids,
        "empty_transaction_ids": empty_ids,
        "one_action_transaction_ids": one_ids,
        "common_transaction_count": len(common_ids),
        "empty_count": len(empty_ids),
        "one_action_count": len(one_ids),
        "empty_policy": "included in both support denominators; contributes no positive item/sequence match",
        "barrier_policy": "not common eligible; known segments may yield observed positive lower bounds, never absence or extra denominators",
        "not_frozen_yet": [
            "min_support",
            "max_span",
            "max_gap",
            "pattern_selection",
            "model_parameters",
        ],
        "per_variant_split": {k: dict(v) for k, v in per_group.items()},
    }
    (output / "token_common_sample.json").write_text(
        json.dumps(common, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "version": "1.1.0",
        "stage": "tokens_before_mining",
        "dictionary_path": str(dictionary_path),
        "dictionary_sha256": sha(dictionary_path),
        "split_sha256": sha(split_path),
        "episode_sha256": sha(episode_path),
        "vocabulary_size": len(vocabulary),
        "template_space_size": len(config["raw_template_space"]),
        "fit_population": config["fit"],
        "per_variant_split": {k: dict(v) for k, v in per_group.items()},
        "counts": {
            "all_transactions": len(all_ids),
            "common_transactions": len(common_ids),
            "common_empty": len(empty_ids),
            "common_one_action": len(one_ids),
        },
        "semantic_audit_season_wide_not_fit": semantics,
        "errors": errors,
        "passed": not errors,
        "mining_performed": False,
        "support_threshold_chosen": False,
    }
    (output / "token_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k not in {"semantic_audit_season_wide_not_fit", "fit_population"}
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[1])
    run(parser.parse_args().base)
