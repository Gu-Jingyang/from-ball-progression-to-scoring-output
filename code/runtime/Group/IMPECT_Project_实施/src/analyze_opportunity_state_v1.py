#!/usr/bin/env python3
"""Post-freeze chance/state description, gated by accepted temporal replication.

All modes and code are specified before any validation opportunity is read.
This program never fits a model, expands a vocabulary, mines or ranks patterns.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from decimal import Decimal
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs/opportunity_state_v1"
TEMP = BASE / "outputs/temporal_recheck_v1"
JOINT = BASE / "outputs/joint_pattern_freeze_v2"
MIN_N, MIN_MATCHES = 100, 5
SEED, REPS = 20261126, 1000


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def rows(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def grouped(path):
    return itertools.groupby(rows(path), lambda r: r["match_id"])


def gz_open(stack, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    raw = stack.enter_context(Path(path).open("wb"))
    return stack.enter_context(gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0))


def emit(handle, row):
    handle.write(
        (
            json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
        ).encode()
    )


def save_rows(path, data):
    with ExitStack() as stack:
        h = gz_open(stack, path)
        for row in data:
            emit(h, row)


def ticks(value):
    t = Decimal(str(value)) * 10000
    if t != t.to_integral_value():
        raise ValueError("Unexpected sub-100-microsecond input clock")
    return int(t)


def exact_period_seconds(row):
    """Retain published precision, including 5-decimal contact timestamps."""
    raw = (row.get("raw_clock") or {}).get("gameTimeInSec", row.get("game_time_in_sec_raw"))
    if raw is None:
        raise ValueError("Published raw clock required for exact onset ticks")
    return Decimal(str(raw)) - (Decimal(10000) if row["period_id"] == 2 else Decimal(0))


def context(state, squad_id, action):
    home_id, away_id = state["home_squad_id"], state["away_squad_id"]
    if squad_id not in (home_id, away_id):
        raise ValueError("Completion squad does not belong to match")
    home = squad_id == home_id
    s, m = state["score_before"], state["manpower_before"]
    own_s, other_s = (s["home"], s["away"]) if home else (s["away"], s["home"])
    own_m, other_m = (m["home"], m["away"]) if home else (m["away"], m["home"])
    score_diff = own_s - other_s
    clock = state["regulation_clock_s"]
    time_band = "0_30" if clock < 1800 else "30_60" if clock < 3600 else "60_plus"
    unknown = bool(m.get("unknown_squad_ids")) or own_m is None or other_m is None
    people = "unknown" if unknown else "11v11" if own_m == other_m == 11 else "other"
    exact_seconds = exact_period_seconds(state)
    exact_tick_value = exact_seconds * 10000
    integer_grid = exact_tick_value == exact_tick_value.to_integral_value()
    if action["action_type"] in {"PASS", "DRIBBLE"} and not integer_grid:
        raise ValueError("Frozen atomic progression onset is not on 100us grid")
    return {
        "score_difference": score_diff,
        "score_state": "behind" if score_diff < 0 else "ahead" if score_diff > 0 else "level",
        "is_home": home,
        "opponent_id": away_id if home else home_id,
        "team_players": own_m,
        "opponent_players": other_m,
        "player_difference": own_m - other_m if own_m is not None and other_m is not None else None,
        "manpower_group": people,
        "manpower_confidence": m.get("confidence"),
        "unknown_squad_ids": m.get("unknown_squad_ids", []),
        "period_id": state["period_id"],
        "exact_period_elapsed_ticks": int(exact_tick_value) if integer_grid else None,
        "exact_period_elapsed_seconds_decimal": str(exact_seconds),
        "nonprogression_contact_finer_than_100us": not integer_grid,
        "regulation_clock_s": clock,
        "time_band": time_band,
        "phase": action.get("phase"),
        "start_depth": (action.get("start_raw_and_adjusted") or {}).get("pitchPosition"),
        "start_lane": (action.get("start_raw_and_adjusted") or {}).get("lane"),
        "end_depth": (action.get("end_raw_and_adjusted") or {}).get("pitchPosition"),
        "end_lane": (action.get("end_raw_and_adjusted") or {}).get("lane"),
    }


def stratum(row):
    c = row["state"]
    return (c["score_state"], c["time_band"], c["is_home"])


def percentile(values):
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "q10": None,
            "q25": None,
            "q75": None,
            "q90": None,
        }
    x = np.asarray(values, dtype=float)
    a = np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist()
    return {
        "count": len(values),
        "mean": float(x.mean()),
        "median": a[2],
        "q10": a[0],
        "q25": a[1],
        "q75": a[3],
        "q90": a[4],
    }


def bootstrap_ratio(data, mids, weights, numerator, denominator):
    by_match = {m: i for i, m in enumerate(mids)}
    num, den = np.zeros(len(mids)), np.zeros(len(mids))
    for row in data:
        i = by_match[row["match_id"]]
        num[i] += numerator(row)
        den[i] += denominator(row)
    n, d = weights @ num, weights @ den
    valid = d > 0
    point = float(num.sum() / den.sum()) if den.sum() else None
    interval = (
        np.quantile(n[valid] / d[valid], [0.025, 0.975]).tolist() if valid.any() else [None, None]
    )
    return {
        "estimate": point,
        "ci95": interval,
        "valid_replicates": int(valid.sum()),
        "unit": "whole_match_both_teams",
    }


def post_completion(anchor, ep, actions, states, shot_map, arrivals, registry):
    """Only the saved local x first-FT episode intersection; no future reset."""
    eid = anchor["completion_event_id"]
    event = actions[eid]
    ci = anchor["completion_raw_index"]
    assert all(
        anchor[k] == ep[k] for k in ("parent_id", "episode_id", "match_id", "squad_id", "period_id")
    )
    assert event["index"] == ci and event["action_type"] in {"PASS", "DRIBBLE"}
    assert event["squad_id"] == ep["squad_id"] and event["period_id"] == ep["period_id"]
    refs = [r for r in ep["local_chain_refs"] if r["chain_id"] == anchor["chain_id"]]
    if len(refs) != 1:
        raise ValueError("Completion local ref is not unique")
    ref = refs[0]
    local_ids = set(ref["event_ids"])
    assert set(ref["shot_ids"]) == {e for e in local_ids if actions[e]["action_type"] == "SHOT"}
    assert eid in local_ids and all(e in ep["behavior_event_ids"] for e in local_ids)
    if ep["exclusive_stop_index"] is not None:
        assert max(ref["indices"]) < ep["exclusive_stop_index"]
    local_shots = [shot_map[s] for s in ref["shot_ids"]]
    for shot in local_shots:
        assert (
            shot["shot_id"] in local_ids
            and shot["period_id"] == ep["period_id"]
            and shot["squad_id"] == ep["squad_id"]
        )
        assert actions[shot["shot_id"]]["index"] == shot["index"]
        assert shot["xg_kpi_id"] == 82 and shot["xg_pre_shot"] is not None
        if shot["representation_links"]["primary"]["parent_id"] != ep["parent_id"]:
            raise ValueError("SHOT parent association mismatch")
    before = sorted((s for s in local_shots if s["index"] < ci), key=lambda s: s["index"])
    at = [s for s in local_shots if s["index"] == ci]
    later = sorted((s for s in local_shots if s["index"] > ci), key=lambda s: s["index"])
    assert not at, "PASS/DRIBBLE completion cannot simultaneously be SHOT"
    nplater = [s for s in later if not s["is_penalty"]]
    complete = bool(ref["window_followup_complete"])
    all_box = sorted(
        (
            a
            for a in arrivals
            if a["target"] == "BOX"
            and a["parent_id"] == ep["parent_id"]
            and a["squad_id"] == ep["squad_id"]
        ),
        key=lambda a: a["observed_contact_index"],
    )
    b_before = [a for a in all_box if a["observed_contact_index"] < ci]
    b_at = [a for a in all_box if a["observed_contact_index"] == ci]
    b_after = [
        a
        for a in all_box
        if a["observed_contact_event_id"] in local_ids and a["observed_contact_index"] > ci
    ]
    observed_contacts = [actions[i] for i in ep["parent_scope"]["own_handling_ids"] if i in actions]
    observed_contacts += [
        a
        for a in actions.values()
        if a.get("parent_id") == ep["parent_id"]
        and a.get("squad_id") == ep["squad_id"]
        and a.get("action_type") in {"INTERCEPTION", "LOOSE_BALL_REGAIN", "GROUND_DUEL"}
        and a.get("candidate_start_confirmed_by") in set(ep["parent_scope"]["own_handling_ids"])
    ]
    missing_history = any(
        (a.get("start_raw_and_adjusted") or {}).get("pitchPosition") is None
        for a in observed_contacts
        if a["index"] <= ci
    )
    missing_later_region = any(
        (actions[i].get("start_raw_and_adjusted") or {}).get("pitchPosition") is None
        for i in local_ids
        if actions[i]["index"] > ci
        and actions[i]["action_type"] in {"PASS", "RECEPTION", "DRIBBLE", "SHOT", "GK_CATCH"}
    )
    at_risk = not b_before and not b_at and not missing_history and not ep["left_censored"]
    first_box_positive = bool(at_risk and b_after)
    known_box_absence = bool(at_risk and complete and not missing_later_region and not b_after)
    if b_before:
        box_status = "ALREADY_OBSERVED_BOX_BEFORE_COMPLETION"
    elif b_at:
        box_status = "OBSERVED_BOX_AT_COMPLETION"
    elif missing_history:
        box_status = "UNKNOWN_FIRST_BOX_HISTORY"
    elif first_box_positive:
        box_status = "FIRST_OBSERVED_BOX_STRICTLY_AFTER_COMPLETION"
    elif known_box_absence:
        box_status = "KNOWN_COMPLETE_NO_LATER_BOX"
    else:
        box_status = "UNKNOWN_FOLLOWUP_OR_CONTACT_REGIONS"
    final_action = actions[ref["event_ids"][-1]]
    remaining_seconds = exact_period_seconds(final_action) - exact_period_seconds(event)
    assert remaining_seconds >= 0
    remaining_tick_value = remaining_seconds * 10000
    pattern = registry[anchor["pattern_id"]]
    return {
        "split": ep["split"],
        "match_id": ep["match_id"],
        "squad_id": ep["squad_id"],
        "pattern_id": anchor["pattern_id"],
        "method": pattern["method"],
        "representation": pattern["representation"],
        "interpretation_class": pattern["interpretation_class"],
        "completion_kind": "UNORDERED_SET_COMPLETION_BASELINE"
        if pattern["method"] == "apriori"
        else "ORDERED_ROUTE_COMPLETION",
        "parent_id": ep["parent_id"],
        "episode_id": ep["episode_id"],
        "transaction_id": anchor["transaction_id"],
        "chain_id": anchor["chain_id"],
        "completion_event_id": eid,
        "completion_raw_index": ci,
        "matched_raw_index_tuple": anchor.get("raw_index_tuple"),
        "completion_definition": "FINAL_ACTION_ONSET_NOT_PHYSICAL_RECEIPT",
        "state": context(states[eid], ep["squad_id"], event),
        "first_ft_source": ep["first_ft_source"],
        "restart_origin": ep["restart_origin"],
        "arrival_state": context(
            states[ep["first_ft_event_id"]], ep["squad_id"], actions[ep["first_ft_event_id"]]
        ),
        "local_last_index": ref["indices"][-1],
        "episode_exclusive_stop_index": ep["exclusive_stop_index"],
        "remaining_observed_local_ticks": int(remaining_tick_value)
        if remaining_tick_value == remaining_tick_value.to_integral_value()
        else None,
        "remaining_observed_local_seconds_decimal": str(remaining_seconds),
        "remaining_observed_local_seconds": float(remaining_seconds),
        "remaining_observed_local_raw_event_count": sum(i > ci for i in ref["indices"]),
        "local_followup_complete": complete,
        "raw_chain_observation_complete": ref["chain_observation_complete"],
        "episode_followup_complete": ep["window_followup_complete"],
        "raw_chain_end_reason": ref["chain_end_reason"],
        "shot_ids_before_completion": [s["shot_id"] for s in before],
        "shot_ids_at_completion": [],
        "shot_ids_strictly_after_completion": [s["shot_id"] for s in later],
        "nonpenalty_shot_ids_strictly_after_completion": [s["shot_id"] for s in nplater],
        "observed_any_shot": bool(later),
        "observed_shot_count": len(later),
        "observed_nonpenalty_shot_count": len(nplater),
        "observed_xg_sum": sum(float(s["xg_pre_shot"]) for s in later),
        "observed_nonpenalty_xg_sum": sum(float(s["xg_pre_shot"]) for s in nplater),
        "complete_any_shot": bool(later) if complete else None,
        "complete_shot_count": len(later) if complete else None,
        "complete_nonpenalty_xg": sum(float(s["xg_pre_shot"]) for s in nplater)
        if complete
        else None,
        "observed_shot_xgs": [float(s["xg_pre_shot"]) for s in later],
        "observed_nonpenalty_shot_xgs": [float(s["xg_pre_shot"]) for s in nplater],
        "outcome_status": "OBSERVED_SHOTS_COMPLETE_WINDOW"
        if later and complete
        else "NO_SHOT_COMPLETE_WINDOW"
        if complete
        else "OBSERVED_SHOTS_CONTINUATION_UNKNOWN"
        if later
        else "NO_OBSERVED_SHOT_CONTINUATION_UNKNOWN",
        "observed_BOX_before_completion": bool(b_before),
        "observed_BOX_at_completion": bool(b_at),
        "first_observed_BOX_after_completion_anchor_id": b_after[0]["anchor_id"]
        if b_after
        else None,
        "first_BOX_risk_set": at_risk,
        "first_BOX_positive": first_box_positive,
        "first_BOX_known_outcome": first_box_positive or known_box_absence,
        "first_BOX_status": box_status,
        "history_contact_region_unknown": missing_history,
        "later_contact_region_unknown": missing_later_region,
        "start_BOX_encoded": any(
            (t.split("|")[3] if len(t.split("|")) == 6 else t.split("|")[2]) == "OPPONENT_BOX"
            for t in pattern["token_strings"]
        ),
        "endpoint_BOX_encoded": any(
            t.split("|")[-1] == "OPPONENT_BOX" for t in pattern["token_strings"]
        ),
        "goals_per_completion": None,
        "goals_minus_xg": None,
        "goal_link_status": "NOT_AUDITED",
    }


def opportunity_summary(data, mids, weights, restricted=False):
    n = len(data)
    matches = len({r["match_id"] for r in data})
    complete = [r for r in data if r["local_followup_complete"]]
    shot_values = [v for r in data for v in r["observed_shot_xgs"]]
    np_values = [v for r in data for v in r["observed_nonpenalty_shot_xgs"]]
    allowed = n >= MIN_N and matches >= MIN_MATCHES
    row = {
        "completion_arrivals": n,
        "unique_matches": matches,
        "complete_followup_completions": len(complete),
        "incomplete_followup_completions": n - len(complete),
        "unknown_followup_fraction": (n - len(complete)) / n if n else None,
        "observed_any_shot_count_lower_bound": sum(r["observed_any_shot"] for r in data),
        "observed_shot_count_lower_bound": sum(r["observed_shot_count"] for r in data),
        "observed_nonpenalty_shot_count_lower_bound": sum(
            r["observed_nonpenalty_shot_count"] for r in data
        ),
        "observed_nonpenalty_xg_sum_lower_bound": sum(
            r["observed_nonpenalty_xg_sum"] for r in data
        ),
        "shot_fact_ids_unique_within_pattern": len(
            {s for r in data for s in r["shot_ids_strictly_after_completion"]}
        ),
        "before_completion_shot_count_excluded": sum(
            len(r["shot_ids_before_completion"]) for r in data
        ),
        "at_completion_shot_count": sum(len(r["shot_ids_at_completion"]) for r in data),
        "BOX_before_count": sum(r["observed_BOX_before_completion"] for r in data),
        "BOX_at_count": sum(r["observed_BOX_at_completion"] for r in data),
        "first_BOX_risk_set_count": sum(r["first_BOX_risk_set"] for r in data),
        "first_BOX_known_outcome_count": sum(r["first_BOX_known_outcome"] for r in data),
        "first_BOX_positive_count": sum(r["first_BOX_positive"] for r in data),
        "BOX_status_counts": dict(Counter(r["first_BOX_status"] for r in data)),
        "endpoint_BOX_encoded": bool(data and data[0]["endpoint_BOX_encoded"]),
        "remaining_observed_seconds": percentile(
            [r["remaining_observed_local_seconds"] for r in data]
        ),
        "completion_start_depth_counts": dict(
            Counter(str(r["state"]["start_depth"]) for r in data)
        ),
        "descriptive_interpretation_eligible": allowed,
        "minimum": {"arrival_observations": MIN_N, "matches": MIN_MATCHES},
        "low_sample_rule": "COUNTS_AND_COVERAGE_ONLY_NO_RANKING_OR_TRAINING_PRESCRIPTION"
        if not allowed
        else None,
        "goal_link_status": "NOT_AUDITED",
        "goals_per_completion": None,
        "goals_minus_xg": None,
    }
    complete_matches = len({r["match_id"] for r in complete})
    box_known = [r for r in data if r["first_BOX_known_outcome"]]
    box_matches = len({r["match_id"] for r in box_known})
    complete_allowed = len(complete) >= MIN_N and complete_matches >= MIN_MATCHES
    box_allowed = len(box_known) >= MIN_N and box_matches >= MIN_MATCHES
    row["actual_metric_denominators"] = {
        "complete_followup": {
            "arrivals": len(complete),
            "matches": complete_matches,
            "interpretation_eligible": complete_allowed,
        },
        "first_BOX_known_outcome": {
            "arrivals": len(box_known),
            "matches": box_matches,
            "interpretation_eligible": box_allowed,
        },
        "conditional_shot_xg": {
            "shots": len(shot_values),
            "shot_matches": len({r["match_id"] for r in data if r["observed_shot_xgs"]}),
            "parent_completion_cohort_arrivals": n,
            "parent_cohort_interpretation_eligible": allowed,
            "no_new_100_shot_threshold": True,
        },
    }
    row.update(
        {
            "complete_any_shot_rate": None,
            "complete_nonpenalty_xg_per_completion": None,
            "first_BOX_known_rate": None,
            "conditional_shot_xg": None,
            "conditional_nonpenalty_shot_xg": None,
        }
    )
    if complete_allowed:
        row["complete_any_shot_rate"] = bootstrap_ratio(
            data,
            mids,
            weights,
            lambda r: int(bool(r["complete_any_shot"])),
            lambda r: int(r["local_followup_complete"]),
        )
        row["complete_nonpenalty_xg_per_completion"] = bootstrap_ratio(
            data,
            mids,
            weights,
            lambda r: r["complete_nonpenalty_xg"] or 0,
            lambda r: int(r["local_followup_complete"]),
        )
    if box_allowed:
        row["first_BOX_known_rate"] = bootstrap_ratio(
            data,
            mids,
            weights,
            lambda r: int(r["first_BOX_positive"]),
            lambda r: int(r["first_BOX_known_outcome"]),
        )
    if allowed:
        row["conditional_shot_xg"], row["conditional_nonpenalty_shot_xg"] = (
            percentile(shot_values),
            percentile(np_values),
        )
    return row


def direct_standardization(all_rows, team, positive_ids, complete_episode_subset=False):
    """Descriptive overlap-standardized observed use; never fill empty cells."""
    reference_rows = [r for r in all_rows if r["state"]["manpower_group"] == "11v11"]
    selected = [
        r
        for r in reference_rows
        if not complete_episode_subset or r["whole_episode_absence_determinable"]
    ]
    own = [r for r in selected if r["squad_id"] == team]
    other = [r for r in selected if r["squad_id"] != team]
    a, b, ref = (
        Counter(stratum(r) for r in own),
        Counter(stratum(r) for r in other),
        Counter(stratum(r) for r in reference_rows),
    )
    shared = set(a) & set(b)
    total_ref = sum(ref.values())
    kept_ref = sum(ref[s] for s in shared)
    pa, pb = (
        Counter(stratum(r) for r in own if r["episode_id"] in positive_ids),
        Counter(stratum(r) for r in other if r["episode_id"] in positive_ids),
    )
    weights = {s: ref[s] / kept_ref for s in shared} if kept_ref else {}
    own_rate = sum(weights[s] * pa[s] / a[s] for s in shared) if shared else None
    other_rate = sum(weights[s] * pb[s] / b[s] for s in shared) if shared else None
    own_common_n = sum(a[s] for s in shared)
    own_common_matches = len({r["match_id"] for r in own if stratum(r) in shared})
    okay = own_common_n >= MIN_N and own_common_matches >= MIN_MATCHES
    return {
        "reference": "split_league_arrivals_reweighted_on_team_vs_other17_common_score_time_home_cells",
        "interval_status": "DESCRIPTIVE_POINT_ESTIMATE_ONLY_NO_STANDARDIZED_CI",
        "state_time": "ARRIVAL_BEFORE",
        "manpower": "11v11_only",
        "all_main_observed_confirmed_use_is_lower_bound": not complete_episode_subset,
        "shared_cell_count": len(shared),
        "reference_coverage": kept_ref / total_ref if total_ref else None,
        "team_coverage": own_common_n / len(own) if own else None,
        "team_common_arrivals": own_common_n,
        "team_common_matches": own_common_matches,
        "team_standardized_use_per100": own_rate * 100 if own_rate is not None and okay else None,
        "other17_standardized_use_per100": other_rate * 100
        if other_rate is not None and okay
        else None,
        "difference_percentage_points": (own_rate - other_rate) * 100
        if own_rate is not None and okay
        else None,
        "descriptive_interpretation_eligible": okay,
        "cells": [
            {
                "score_state": s[0],
                "time_band": s[1],
                "is_home": s[2],
                "weight": weights.get(s),
                "original_league_reference_count": ref[s],
                "original_league_weight": ref[s] / total_ref if total_ref else None,
                "included_common_support": s in shared,
                "exclusion_reason": None
                if s in shared
                else "NO_TEAM_OBSERVABLE_ARRIVAL"
                if a[s] == 0
                else "NO_OTHER17_OBSERVABLE_ARRIVAL",
                "team_arrivals": a[s],
                "other_arrivals": b[s],
                "team_positives": pa[s],
                "other_positives": pb[s],
            }
            for s in itertools.product(
                ["behind", "level", "ahead"], ["0_30", "30_60", "60_plus"], [False, True]
            )
        ],
        "causal_or_rank_claim_permitted": False,
    }


def contract():
    return {
        "schema_version": "opportunity_state_operations_v1.0.0",
        "specified_date": "2026-11-25",
        "status": "SPECIFIED_BEFORE_VALIDATION_CHANCE_READ_NOT_RETROACTIVE_V2_PREREGISTRATION",
        "source_protocol": str(
            (JOINT / "protocol_review/proposed_postfreeze_protocol_v2.json").relative_to(BASE)
        ),
        "source_protocol_sha256": digest(
            JOINT / "protocol_review/proposed_postfreeze_protocol_v2.json"
        ),
        "all48_retained": True,
        "all18_teams_retained": True,
        "outcomes_select_patterns": False,
        "splits_reported_separately": ["development", "validation"],
        "state_usage_reference": "first_FT_event_before_state",
        "state_opportunity_reference": "first_qualified_pattern_completion_event_before_state",
        "bootstrap": {
            "replicates": REPS,
            "seed": SEED,
            "unit": "whole_match_both_teams_and_descendants",
            "interval": "95_percentile",
            "paired_within_split": True,
        },
        "sparse_rule": {
            "minimum_actual_cohort_arrivals": MIN_N,
            "minimum_unique_matches": MIN_MATCHES,
            "below": "counts_and_coverage_only_no_ranking_or_prescription",
        },
        "usage_standardization": {
            "strata": ["score_behind_level_ahead", "time_0_30_30_60_60plus", "home_away"],
            "manpower": "11v11_main_other_unknown_descriptive",
            "comparison": "each_team_vs_other17",
            "reference": "same_split_league_main_arrival_distribution_common_cells_only_renormalized",
            "empty_cells": "excluded_no_zero_imputation",
            "coverage": "reference_and_team_fraction_plus_full_cell_counts_and_weights",
            "whole_episode_known_subset": "all_original_local_intersections_common_eligible_and_at_least_one_ref",
            "all_main_rate": "primary_confirmed_pattern_episodes_divided_by_all_main_arrivals_observed_lower_bound",
        },
        "opportunity_standardization": {
            "strata": "completion_before_score_time_home",
            "manpower": "11v11_main",
            "rule": "descriptive_common_cells_only; preserve_completion_location_and_remaining_observation; no_causal_claim",
            "low_sample": "team_pattern_rates_null_below_actual_completion_cohort_threshold",
        },
        "windows": "saved_same_local_x_first_FT_episode_only_no_new_fixed_duration_or_parent_extension",
        "shots": "unique_fact_and_many_to_many_pattern_relation; strict_after_separate_from_before_and_at",
        "BOX": "actual_confirmed_contact_anchor_only; known_observed_history_risk_set; endpoints_not_arrivals",
        "goals": "NOT_AUDITED_NULL",
        "supply": "separate_by_supply_type_coverage_not_success_ranking",
        "interpretation": "conditional_observed_process_association_not_causal_tactic_or_decision_quality; incomplete_opponent_strength_and_exposure_control",
    }


def clarifications():
    return {
        "schema_version": "opportunity_state_preexecution_clarifications_v1",
        "date": "2026-11-25",
        "validation_opportunity_rows_read_for_these_decisions": False,
        "origin": "independent_static_preexecution_review_of_v1_code; no_change_to_frozen_v2_patterns_or_boundaries",
        "BOX_history": "all_same_parent_confirmed_BOX_anchors_before_or_at_completion; strictly_later_BOX_limited_to_saved_local_episode_intersection",
        "minimum_actual_denominators": {
            "parent_completion_cohort": [MIN_N, MIN_MATCHES],
            "complete_local_outcome_cohort": [MIN_N, MIN_MATCHES],
            "known_first_BOX_outcome_cohort": [MIN_N, MIN_MATCHES],
            "conditional_shot_xg": "mother_completion_cohort_threshold_plus_actual_shot_count_and_match_disclosure; no_new_100_shot_threshold",
        },
        "shared_usage_reference": "all_league_11v11_main_arrivals_in_each_split_even_when_evaluating_whole_episode_known_subset",
        "state_cells": "all_18_score_by_time_by_home_cells_including_excluded_cells_with_reason_and_original_reference_weight",
        "interval_scope": "1000_whole_match_CIs_for_raw_eligible_usage_and_opportunity_rates; direct_standardization_is_descriptive_point_estimate_only_without_CI",
        "lower_bound_excluded_known_runs": "keep_temporal_original_ledger_separate; no_secondary_chance_rates_or_dev_validation_lower_bound_comparison_without_complete_anchors",
        "no_outcome_driven_rule_change": True,
    }


def verify_frozen_sources(out, acceptance_gate):
    """Validate declared old hashes and exact accepted temporal dependencies."""
    checked = []

    def verify(path, expected, origin):
        actual = digest(path)
        if actual != expected:
            raise ValueError(f"Frozen source mismatch: {path}")
        checked.append(
            {
                "path_from_group": str(path.relative_to(BASE.parent)),
                "sha256": actual,
                "expected_source": origin,
            }
        )

    freeze = read(BASE / "outputs/preprocessing_v1/preprocessing_freeze_v1.json")
    expected = {}
    for r in freeze["artifact_hashes"]:
        expected[(BASE / r["path"]).resolve()] = (
            r["sha256"],
            "preprocessing_freeze.artifact_hashes",
        )
    for r in freeze["audit_input_hashes"]:
        expected[(BASE.parent / r["path"]).resolve()] = (
            r["sha256"],
            "preprocessing_freeze.audit_input_hashes",
        )
    old_inputs = read(BASE / "outputs/preprocessing_v1/sample_policy_input_manifest.json")
    for path, record in old_inputs.items():
        expected[(BASE / path).resolve()] = (record["sha256"], "sample_policy_input_manifest")
    state_decl = read(BASE / "outputs/state_v0_1/match_state_audit.json")["output"]
    expected[(BASE / "outputs/state_v0_1/event_state.jsonl.gz").resolve()] = (
        state_decl["sha256"],
        "original_match_state_audit.output",
    )
    needed = [
        "outputs/preprocessing_v1/episode_first_ft.jsonl.gz",
        "outputs/preprocessing_v1/episode_result.jsonl.gz",
        "outputs/preprocessing_v1/token_transactions.jsonl.gz",
        "outputs/representation_v0_1/standard_action.jsonl.gz",
        "outputs/analysis_join_v0_1/shot_outcome.jsonl.gz",
        "outputs/arrival_v0_1/arrival_anchor.jsonl.gz",
        "outputs/state_v0_1/event_state.jsonl.gz",
    ]
    for rel in needed:
        path = (BASE / rel).resolve()
        if path not in expected:
            raise ValueError(f"No original declared SHA for {rel}")
        verify(path, *expected[path])
    delivery = read(JOINT / "joint_pattern_delivery_manifest_v2.json")
    frozen_binding = delivery["acceptance"]["freeze"]
    verify(
        BASE.parent / frozen_binding["path_from_group"],
        frozen_binding["sha256"],
        "joint_delivery.acceptance.freeze",
    )
    joint_freeze = read(JOINT / "joint_pattern_interpretation_freeze_v2.json")
    for field in ("registry", "temporal_and_opportunity_protocol"):
        binding = joint_freeze[field]
        verify(
            BASE.parent / binding["path_from_group"],
            binding["sha256"],
            "joint_interpretation_freeze." + field,
        )

    # The root gate may contain nested module manifests or individual artifacts.
    def gate_bindings(value):
        if isinstance(value, dict):
            path = None
            if "path_from_group" in value:
                path = BASE.parent / value["path_from_group"]
            elif "path_from_implementation" in value:
                path = BASE / value["path_from_implementation"]
            elif "path" in value and isinstance(value["path"], str):
                q = Path(value["path"])
                path = q if q.is_absolute() else BASE / q
            if path is not None and isinstance(value.get("sha256"), str):
                yield path.resolve(), value["sha256"]
            for nested in value.values():
                yield from gate_bindings(nested)
        elif isinstance(value, list):
            for nested in value:
                yield from gate_bindings(nested)

    accepted = dict(gate_bindings(read(acceptance_gate)))
    for path, expected_sha in list(accepted.items()):
        verify(path, expected_sha, "root_temporal_acceptance_gate")
        if path.name in {"pattern_artifact_manifest.json", "cluster_delivery_manifest.json"}:
            manifest = read(path)
            for binding in manifest["artifacts"]:
                p = (
                    BASE.parent / binding["path_from_group"]
                    if "path_from_group" in binding
                    else BASE / binding["path_from_implementation"]
                )
                verify(p, binding["sha256"], "accepted_temporal_module_manifest")
                accepted[p.resolve()] = binding["sha256"]
    for rel in [
        "patterns/development_primary_parent_pattern_anchors.jsonl.gz",
        "patterns/primary_parent_pattern_anchors.jsonl.gz",
        "patterns/development_main_episode_observability.jsonl.gz",
        "patterns/main_episode_observability.jsonl.gz",
        "cluster/cluster_assignments_validation.jsonl.gz",
    ]:
        if (TEMP / rel).resolve() not in accepted:
            raise ValueError(f"Dependency is not bound by accepted temporal gate: {rel}")
    write_json(
        out / "original_and_accepted_source_verification.json",
        {
            "status": "PASS",
            "checks": len(checked),
            "verified": checked,
            "validation_opportunity_rows_parsed_during_this_check": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Write contract only; reads no opportunity/state rows",
    )
    parser.add_argument(
        "--acceptance-gate", type=Path, default=TEMP / "audit/temporal_acceptance_gate.json"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    contract_path = args.out / "execution_contract.json"
    c = contract()
    if args.prepare_only:
        if contract_path.exists() and read(contract_path) != c:
            raise ValueError("Existing operation contract differs; version rather than overwrite")
        write_json(contract_path, c)
        write_json(args.out / "preexecution_clarifications.json", clarifications())
        write_json(
            args.out / "execution_contract_binding.json",
            {
                "path": contract_path.name,
                "sha256": digest(contract_path),
                "preexecution_clarifications_sha256": digest(
                    args.out / "preexecution_clarifications.json"
                ),
                "script_sha256": digest(Path(__file__)),
                "validation_opportunity_rows_read": False,
                "analysis_performed": False,
                "exposure_flag_scope": "this_prepare_only_invocation; previous_failed_attempt_exposure_is_retained_in_runtime_repair_log",
                "prior_failed_attempts_validation_opportunity_rows_processed": bool(
                    (args.out / "runtime_repair_log.json").exists()
                    and read(args.out / "runtime_repair_log.json").get(
                        "validation_opportunity_rows_processed"
                    )
                ),
            },
        )
        print(
            json.dumps(
                {"status": "PREPARED_NO_OUTCOMES_READ", "contract_sha256": digest(contract_path)}
            )
        )
        return
    if not contract_path.exists() or read(contract_path) != c:
        raise ValueError("Prepare and review operation contract before execution")
    if read(args.out / "preexecution_clarifications.json") != clarifications():
        raise ValueError("Preexecution clarifications differ")
    if read(args.out / "execution_contract_binding.json")["script_sha256"] != digest(
        Path(__file__)
    ):
        raise ValueError("Script changed since preexecution review binding")
    gate = read(args.acceptance_gate)
    if (
        gate.get("status") != "PASS"
        or gate.get("accepted_for_opportunity_state") is not True
        or gate.get("all_48_retained") is not True
    ):
        raise ValueError("Temporal independent acceptance gate has not passed")
    run(args.out, args.acceptance_gate)


def run(out, acceptance_gate):
    verify_frozen_sources(out, acceptance_gate)
    registry_list = read(JOINT / "evidence/display_pattern_registry.json")["patterns"]
    registry = {r["pattern_id"]: r for r in registry_list}
    assert len(registry) == 48
    split_cfg = read(BASE / "configs/match_split_v1.json")
    match_split = {m: s for s in ("development", "validation") for m in split_cfg[s]["match_ids"]}
    anchor_files = [
        TEMP / "patterns/development_primary_parent_pattern_anchors.jsonl.gz",
        TEMP / "patterns/primary_parent_pattern_anchors.jsonl.gz",
    ]
    anchors = defaultdict(list)
    unique_keys = set()
    for path in anchor_files:
        for a in rows(path):
            if a.get("header_variant", "primary") != "primary":
                continue
            key = (a["parent_id"], a["pattern_id"])
            if key in unique_keys:
                raise ValueError("Duplicate parent x pattern primary anchor")
            unique_keys.add(key)
            assert a["pattern_id"] in registry
            anchors[a["match_id"]].append(a)
    obs_files = [
        TEMP / "patterns/development_main_episode_observability.jsonl.gz",
        TEMP / "patterns/main_episode_observability.jsonl.gz",
    ]
    ep_observability = {}
    for path in obs_files:
        for r in rows(path):
            if r.get("header_variant", "primary") == "primary":
                ep_observability[r["episode_id"]] = r
    cluster_files = [
        BASE / "outputs/kmeans_development_v1/cluster_assignment_development.jsonl.gz",
        TEMP / "cluster/cluster_assignments_validation.jsonl.gz",
    ]
    clusters = {}
    for path in cluster_files:
        for r in rows(path):
            if r.get("header_variant", "primary") == "primary":
                clusters[r["episode_id"]] = r.get("cluster_label")
    raw_squads = (
        BASE.parent / "IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/squads/squads_743.json"
    )
    team_names = {r["id"]: r["name"] for r in read(raw_squads)}
    assert len(team_names) == 18
    inputs = {
        "episodes": BASE / "outputs/preprocessing_v1/episode_first_ft.jsonl.gz",
        "episode_results": BASE / "outputs/preprocessing_v1/episode_result.jsonl.gz",
        "transactions": BASE / "outputs/preprocessing_v1/token_transactions.jsonl.gz",
        "actions": BASE / "outputs/representation_v0_1/standard_action.jsonl.gz",
        "shots": BASE / "outputs/analysis_join_v0_1/shot_outcome.jsonl.gz",
        "arrivals": BASE / "outputs/arrival_v0_1/arrival_anchor.jsonl.gz",
        "states": BASE / "outputs/state_v0_1/event_state.jsonl.gz",
    }
    sources = [
        *inputs.values(),
        *anchor_files,
        *obs_files,
        *cluster_files,
        raw_squads,
        acceptance_gate,
        Path(__file__),
        out / "execution_contract.json",
        JOINT / "evidence/display_pattern_registry.json",
        BASE / "configs/match_split_v1.json",
    ]
    source_bindings = [
        {
            "path_from_group": str(p.relative_to(BASE.parent)),
            "bytes": p.stat().st_size,
            "sha256": digest(p),
        }
        for p in sources
    ]
    write_json(
        out / "source_bindings_at_start.json",
        {
            "sources": source_bindings,
            "gate_sha256": digest(acceptance_gate),
            "interpretation": "No original data/model/freeze artifact is modified by this runner",
        },
    )
    complete_rows, all_episodes = [], []
    supply_counts = defaultdict(Counter)
    all_global_shots, all_episode_ids = set(), set()
    totals = Counter()
    from build_behavior_tokens import FORM

    with ExitStack() as stack:
        ledger = gz_open(stack, out / "first_completion_opportunity_ledger.jsonl.gz")
        episode_stream = gz_open(stack, out / "all_main_arrival_portraits.jsonl.gz")
        relation_stream = gz_open(stack, out / "pattern_shot_links.jsonl.gz")
        fact_stream = gz_open(stack, out / "unique_shot_facts.jsonl.gz")
        supply_stream = gz_open(stack, out / "supply_action_observability.jsonl.gz")
        iterators = [grouped(p) for p in inputs.values()]
        for bundle in itertools.zip_longest(*iterators):
            if any(x is None for x in bundle) or len({x[0] for x in bundle}) != 1:
                raise ValueError("Source tables disagree on saved match grouping")
            mid = bundle[0][0]
            tables = {name: list(group[1]) for name, group in zip(inputs, bundle)}
            actions = {r["event_id"]: r for r in tables["actions"]}
            states = {r["event_id"]: r for r in tables["states"]}
            shots = {r["shot_id"]: r for r in tables["shots"]}
            assert len(shots) == len(tables["shots"])
            assert len(states) == len(tables["states"])
            result_map = {
                (r["header_variant"], r["episode_id"]): r for r in tables["episode_results"]
            }
            main_ep = {
                r["episode_id"]: r
                for r in tables["episodes"]
                if r["header_variant"] == "primary" and r["main_observation_eligible"]
            }
            transactions = defaultdict(list)
            for r in tables["transactions"]:
                if r["header_variant"] == "primary":
                    transactions[r["episode_id"]].append(r)
            for ep in main_ep.values():
                assert ep["episode_id"] not in all_episode_ids
                all_episode_ids.add(ep["episode_id"])
                assert ep["split"] == match_split[mid]
                result = result_map[("primary", ep["episode_id"])]
                txs = transactions[ep["episode_id"]]
                known = bool(
                    ep["local_chain_refs"]
                    and txs
                    and all(t["common_eligible"] for t in txs)
                    and ep["window_followup_complete"]
                )
                obs = ep_observability[ep["episode_id"]]
                if "episode_absence_fully_determinable" in obs:
                    assert known == obs["episode_absence_fully_determinable"]
                complete = bool(ep["window_followup_complete"])
                sid = ep["squad_id"]
                first_state = context(
                    states[ep["first_ft_event_id"]], sid, actions[ep["first_ft_event_id"]]
                )
                episode_shots = [shots[s] for s in result["window_shot_ids"]]
                for shot in episode_shots:
                    assert shot["squad_id"] == sid and shot["period_id"] == ep["period_id"]
                    assert shot["xg_kpi_id"] == 82 and shot["xg_pre_shot"] is not None
                    shot_id = shot["shot_id"]
                    if shot_id in all_global_shots:
                        raise ValueError("Unique shot fact repeated across primary episodes")
                    all_global_shots.add(shot_id)
                    emit(fact_stream, {"split": ep["split"], **shot})
                episode_row = {
                    "split": ep["split"],
                    "match_id": mid,
                    "squad_id": sid,
                    "team_name": team_names[sid],
                    "parent_id": ep["parent_id"],
                    "episode_id": ep["episode_id"],
                    "state": first_state,
                    "first_ft_event_id": ep["first_ft_event_id"],
                    "first_ft_source": ep["first_ft_source"],
                    "restart_origin": ep["restart_origin"],
                    "whole_episode_absence_determinable": known,
                    "at_least_one_common_intersection": any(t["common_eligible"] for t in txs),
                    "has_barrier": any(t["barrier_count"] for t in txs),
                    "has_OOV": obs.get("has_OOV", False),
                    "OOV_slots": obs.get("OOV_slots", 0),
                    "has_incomplete_local": any(
                        not t["local_window_observation_complete"] for t in txs
                    ),
                    "original_intersections": len(txs),
                    "common_intersections": sum(t["common_eligible"] for t in txs),
                    "cluster_label": clusters.get(ep["episode_id"]),
                    "all_arrival_complete": complete,
                    "shot_ids": result["window_shot_ids"],
                    "shot_ids_at_arrival": result["shots_at_anchor_ids"],
                    "shot_ids_strictly_after_arrival": result["shots_strictly_after_anchor_ids"],
                    "observed_shot_count": result["observed_shot_count"],
                    "observed_nonpenalty_shot_count": result["observed_nonpenalty_shot_count"],
                    "observed_nonpenalty_xg": result["observed_nonpenalty_xg"],
                    "shot_count_if_complete": result["shot_count_if_complete"],
                    "nonpenalty_xg_if_complete": result["nonpenalty_xg_if_complete"],
                    "observed_box": bool(result["window_box_anchor_ids"]),
                    "box_observation": result["box_observation"],
                    "outcome_status": result["outcome_status"],
                    "window_end_reason": ep["window_end_reason"],
                    "shot_xgs": [float(s["xg_pre_shot"]) for s in episode_shots],
                    "goals": None,
                    "goals_minus_xg": None,
                    "goal_link_status": "NOT_AUDITED",
                }
                emit(episode_stream, episode_row)
                all_episodes.append(episode_row)
                totals[ep["split"] + "_main_arrivals"] += 1
                for eid in ep["progression_event_ids"]:
                    a = actions[eid]
                    if a["action_type"] != "PASS":
                        continue
                    link = a.get("pass_contact_link") or {}
                    status = link.get("status", "UNRESOLVED_NO_CONTACT_LINK")
                    group = (
                        "confirmed_teammate"
                        if status.startswith("VERIFIED_TEAMMATE")
                        else "confirmed_opponent"
                        if status.startswith("VERIFIED_OPPONENT")
                        else "unresolved"
                    )
                    cid = link.get("linked_contact_event_id")
                    inside = cid in set(ep["behavior_event_ids"]) if cid is not None else False
                    same_local = bool(
                        cid in actions
                        and a.get("chain_id") is not None
                        and actions[cid].get("chain_id") == a.get("chain_id")
                    )
                    form = FORM.get(a.get("action"), "UNKNOWN_PASS_FORM")
                    usable = group == "confirmed_teammate" and inside and same_local
                    for team in (sid, "ALL"):
                        counts = supply_counts[(ep["split"], team, form)]
                        counts["all_supply_actions"] += 1
                        counts[group] += 1
                        counts["status:" + status] += 1
                        counts["confirmed_teammate_inside_episode_same_local"] += int(usable)
                        counts["confirmed_teammate_but_outside_episode_or_local"] += int(
                            group == "confirmed_teammate" and not usable
                        )
                    emit(
                        supply_stream,
                        {
                            "split": ep["split"],
                            "match_id": mid,
                            "squad_id": sid,
                            "episode_id": ep["episode_id"],
                            "event_id": eid,
                            "raw_index": a["index"],
                            "supply_type": form,
                            "raw_action": a.get("action"),
                            "strict_link_status": status,
                            "contact_group": group,
                            "linked_contact_event_id": cid,
                            "linked_contact_in_episode": inside,
                            "linked_contact_in_same_local": same_local,
                            "usable_teammate_contact": usable,
                            "not_success_or_quality_label": True,
                        },
                    )
            for a in anchors.get(mid, []):
                ep = main_ep[a["episode_id"]]
                row = post_completion(a, ep, actions, states, shots, tables["arrivals"], registry)
                emit(ledger, row)
                complete_rows.append(row)
                for relation, ids in (
                    ("BEFORE_COMPLETION_NOT_ATTRIBUTED", row["shot_ids_before_completion"]),
                    ("AT_COMPLETION", row["shot_ids_at_completion"]),
                    ("STRICTLY_AFTER_COMPLETION", row["shot_ids_strictly_after_completion"]),
                ):
                    for shot_id in ids:
                        emit(
                            relation_stream,
                            {
                                "split": ep["split"],
                                "match_id": mid,
                                "pattern_id": row["pattern_id"],
                                "method": row["method"],
                                "representation": row["representation"],
                                "parent_id": ep["parent_id"],
                                "episode_id": ep["episode_id"],
                                "transaction_id": row["transaction_id"],
                                "chain_id": row["chain_id"],
                                "completion_event_id": row["completion_event_id"],
                                "shot_id": shot_id,
                                "time_relation": relation,
                                "xg_pre_shot": shots[shot_id]["xg_pre_shot"],
                                "is_penalty": shots[shot_id]["is_penalty"],
                            },
                        )
                totals[ep["split"] + "_parent_pattern_completions"] += 1
            totals["matches_processed"] += 1
            if totals["matches_processed"] % 50 == 0:
                print(
                    f"opportunity/state joins {totals['matches_processed']}/306 matches", flush=True
                )
    if totals["development_main_arrivals"] != 16266 or totals["validation_main_arrivals"] != 6836:
        raise ValueError("Main arrival denominator changed")
    if len(complete_rows) != len(unique_keys):
        raise ValueError("Not all fixed first completions were processed")
    by_split = {
        s: [r for r in complete_rows if r["split"] == s] for s in ("development", "validation")
    }
    ep_split = {s: [r for r in all_episodes if r["split"] == s] for s in by_split}
    bootstrap_weights = {}
    rng = np.random.default_rng(SEED)
    for s in by_split:
        n = len(split_cfg[s]["match_ids"])
        draws = rng.integers(0, n, size=(REPS, n))
        w = np.zeros((REPS, n), dtype=np.int16)
        for i, d in enumerate(draws):
            w[i] = np.bincount(d, minlength=n)
        bootstrap_weights[s] = w
    np.savez_compressed(out / "whole_match_bootstrap_weights.npz", **bootstrap_weights)
    aggregate, state_results, state_usage_results, team_chances, team_usage = [], [], [], [], []
    full_portraits, cluster_portraits, team_state_portraits = [], [], []
    for split in by_split:
        mids, w, cohort, eps = (
            split_cfg[split]["match_ids"],
            bootstrap_weights[split],
            by_split[split],
            ep_split[split],
        )
        pattern_rows = {p: [r for r in cohort if r["pattern_id"] == p] for p in registry}
        positive_ids = {p: {r["episode_id"] for r in pattern_rows[p]} for p in registry}
        for pattern_id, meta in registry.items():
            pr = pattern_rows[pattern_id]
            label = {
                "split": split,
                "pattern_id": pattern_id,
                "method": meta["method"],
                "representation": meta["representation"],
                "interpretation_class": meta["interpretation_class"],
                "token_strings": meta["token_strings"],
            }
            aggregate.append({**label, **opportunity_summary(pr, mids, w)})
            for dimension, values in (
                ("score_state", ["behind", "level", "ahead"]),
                ("time_band", ["0_30", "30_60", "60_plus"]),
                ("manpower_group", ["11v11", "other", "unknown"]),
                ("is_home", [False, True]),
            ):
                for value in values:
                    selected = [r for r in pr if r["state"][dimension] == value]
                    state_results.append(
                        {
                            **label,
                            "dimension": dimension,
                            "value": value,
                            **opportunity_summary(selected, mids, w, restricted=True),
                        }
                    )
                    arrival_selected = [r for r in eps if r["state"][dimension] == value]
                    state_usage_results.append(
                        {
                            **label,
                            "dimension": dimension,
                            "value": value,
                            "state_time": "ARRIVAL_BEFORE",
                            **usage_summary(arrival_selected, positive_ids[pattern_id], mids, w),
                        }
                    )
            for score, band in itertools.product(
                ["behind", "level", "ahead"], ["0_30", "30_60", "60_plus"]
            ):
                selected = [
                    r
                    for r in pr
                    if r["state"]["score_state"] == score
                    and r["state"]["time_band"] == band
                    and r["state"]["manpower_group"] == "11v11"
                ]
                state_results.append(
                    {
                        **label,
                        "dimension": "score_time_11v11",
                        "value": [score, band],
                        **opportunity_summary(selected, mids, w, restricted=True),
                    }
                )
                arrival_selected = [
                    r
                    for r in eps
                    if r["state"]["score_state"] == score
                    and r["state"]["time_band"] == band
                    and r["state"]["manpower_group"] == "11v11"
                ]
                state_usage_results.append(
                    {
                        **label,
                        "dimension": "score_time_11v11",
                        "value": [score, band],
                        "state_time": "ARRIVAL_BEFORE",
                        **usage_summary(arrival_selected, positive_ids[pattern_id], mids, w),
                    }
                )
            for team in sorted(team_names):
                tep, selected = (
                    [r for r in eps if r["squad_id"] == team],
                    [r for r in pr if r["squad_id"] == team],
                )
                exact = [r for r in tep if r["whole_episode_absence_determinable"]]
                npos = sum(r["episode_id"] in positive_ids[pattern_id] for r in tep)
                exact_pos = sum(r["episode_id"] in positive_ids[pattern_id] for r in exact)
                usage = {
                    **label,
                    "squad_id": team,
                    "team_name": team_names[team],
                    "all_main_arrivals": len(tep),
                    "all_main_matches": len({r["match_id"] for r in tep}),
                    "confirmed_pattern_arrivals": npos,
                    "observed_confirmed_use_per100_lower_bound": npos / len(tep) * 100
                    if tep
                    else None,
                    "whole_episode_known_arrivals": len(exact),
                    "whole_episode_known_pattern_arrivals": exact_pos,
                    "whole_episode_known_use_per100": exact_pos / len(exact) * 100
                    if exact
                    else None,
                    "whole_episode_unknown_fraction": 1 - len(exact) / len(tep) if tep else None,
                    "manpower_counts": dict(Counter(r["state"]["manpower_group"] for r in tep)),
                    "direct_standardization_observed_use": direct_standardization(
                        eps, team, positive_ids[pattern_id]
                    ),
                    "direct_standardization_whole_episode_known": direct_standardization(
                        eps, team, positive_ids[pattern_id], True
                    ),
                    "not_a_rank": True,
                }
                team_usage.append(usage)
                team_chances.append(
                    {
                        **label,
                        "squad_id": team,
                        "team_name": team_names[team],
                        **opportunity_summary(selected, mids, w, restricted=True),
                        "completion_state_standardization": standardize_opportunity(pr, team),
                    }
                )
        for team in sorted(team_names):
            tep = [r for r in eps if r["squad_id"] == team]
            label = {"split": split, "squad_id": team, "team_name": team_names[team]}
            full_portraits.append({**label, **arrival_summary(tep, mids, w)})
            for value in ("behind", "level", "ahead"):
                selected = [r for r in tep if r["state"]["score_state"] == value]
                team_state_portraits.append(
                    {
                        **label,
                        "arrival_score_state": value,
                        **arrival_summary(selected, mids, w, restricted=True),
                    }
                )
        for cluster in (0, 1, None):
            selected = [r for r in eps if r["cluster_label"] == cluster]
            cluster_portraits.append(
                {
                    "split": split,
                    "cluster_label": cluster,
                    "role": "UNASSIGNED_RETAINED"
                    if cluster is None
                    else "FROZEN_K2_COARSE_BEHAVIOR_BASELINE_NOT_TACTICAL_STYLE",
                    **arrival_summary(selected, mids, w),
                }
            )
    save_rows(out / "all48_pattern_opportunity_summary.jsonl.gz", aggregate)
    save_rows(out / "all48_completion_state_strata.jsonl.gz", state_results)
    save_rows(out / "all48_arrival_state_usage.jsonl.gz", state_usage_results)
    save_rows(out / "all18_teams_all48_usage.jsonl.gz", team_usage)
    save_rows(out / "all18_teams_all48_opportunities.jsonl.gz", team_chances)
    save_rows(out / "all18_team_arrival_portraits.jsonl.gz", full_portraits)
    save_rows(out / "all18_team_arrival_score_portraits.jsonl.gz", team_state_portraits)
    save_rows(out / "all_clusters_and_unassigned_arrival_portraits.jsonl.gz", cluster_portraits)
    write_json(
        out / "league_all_arrival_portraits.json",
        [
            {
                "split": s,
                **arrival_summary(ep_split[s], split_cfg[s]["match_ids"], bootstrap_weights[s]),
            }
            for s in by_split
        ],
    )
    supply_summary = []
    for (split, team, form), counts in sorted(
        supply_counts.items(), key=lambda v: tuple(map(str, v[0]))
    ):
        den = counts["all_supply_actions"]
        supply_summary.append(
            {
                "split": split,
                "squad_id": team,
                "team_name": team_names.get(team, "LEAGUE"),
                "supply_type": form,
                **dict(counts),
                "confirmed_teammate_contact_fraction": counts["confirmed_teammate"] / den,
                "confirmed_opponent_contact_fraction": counts["confirmed_opponent"] / den,
                "unresolved_contact_fraction": counts["unresolved"] / den,
                "cross_type_success_or_quality_comparison_permitted": False,
            }
        )
    save_rows(out / "supply_type_contact_observability.jsonl.gz", supply_summary)
    baseline = ordered_unordered_context(complete_rows, registry)
    save_rows(out / "ordered_unordered_completion_context.jsonl.gz", baseline)
    overlap = []
    for split in by_split:
        rel = defaultdict(set)
        for r in by_split[split]:
            for sid in r["shot_ids_strictly_after_completion"]:
                rel[sid].add(r["pattern_id"])
        overlap.append(
            {
                "split": split,
                "unique_post_completion_shot_union": len(rel),
                "sum_pattern_shot_links_not_team_total": sum(map(len, rel.values())),
                "shots_linked_to_multiple_patterns": sum(len(p) > 1 for p in rel.values()),
                "pattern_link_count_distribution": dict(Counter(map(len, rel.values()))),
            }
        )
    audit = {
        "status": "PASS",
        "analysis_performed": True,
        "temporal_gate_passed_before_reading_chance": True,
        "all48_rows_per_split": {s: sum(r["split"] == s for r in aggregate) for s in by_split},
        "all18x48_team_rows_per_split": {
            s: sum(r["split"] == s for r in team_usage) for s in by_split
        },
        "all18_teams_retained": True,
        "source_hashes_unchanged": all(
            digest(BASE.parent / b["path_from_group"]) == b["sha256"] for b in source_bindings
        ),
        "totals": dict(totals),
        "unique_main_arrival_shots": len(all_global_shots),
        "overlap": overlap,
        "at_completion_shots": sum(len(r["shot_ids_at_completion"]) for r in complete_rows),
        "goal_link_status": "NOT_AUDITED",
        "all_goal_fields_null": all(
            r["goals_per_completion"] is None and r["goals_minus_xg"] is None for r in complete_rows
        ),
        "no_refit_no_remining_no_vocabulary_expansion_no_outcome_selection": True,
        "low_sample_team_pattern_cells": sum(
            not r["descriptive_interpretation_eligible"] for r in team_chances
        ),
        "contract_sha256": digest(out / "execution_contract.json"),
        "script_sha256": digest(Path(__file__)),
        "limits": [
            "prior season exploration: fixed-protocol temporal replication, not pristine external validation",
            "conditional observational association; opponent strength not fully controlled",
            "completion location and remaining observation duration differ; opportunity rates are not route benefits",
            "all-arrival whole-window portraits and post-completion same-local outcomes are separate",
            "primary common-chain opportunity cohorts are selective; partial/unknown chain positives require separate lower-bound extension",
            "SHOT-GOAL mapping unverified; goals and finishing remain null",
        ],
    }
    if (
        audit["all48_rows_per_split"] != {"development": 48, "validation": 48}
        or not audit["source_hashes_unchanged"]
    ):
        raise ValueError("Opportunity/state delivery accounting failed")
    write_json(out / "audit.json", audit)
    render_report(out, aggregate, full_portraits, team_usage, team_chances, supply_summary, audit)
    artifacts = [
        {"path": str(p.relative_to(out)), "bytes": p.stat().st_size, "sha256": digest(p)}
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "delivery_manifest.json"
    ]
    write_json(
        out / "delivery_manifest.json",
        {
            "schema_version": "opportunity_state_delivery_v1",
            "status": "COMPLETE_PENDING_INDEPENDENT_REVIEW",
            "artifacts": artifacts,
        },
    )
    print(
        json.dumps(
            {
                "status": "COMPLETE_PENDING_INDEPENDENT_REVIEW",
                "totals": dict(totals),
                "all48": audit["all48_rows_per_split"],
                "goals": "NOT_AUDITED_NULL",
            },
            ensure_ascii=False,
        )
    )


def arrival_summary(data, mids, weights, restricted=False):
    n, matches = len(data), len({r["match_id"] for r in data})
    complete = sum(r["all_arrival_complete"] for r in data)
    allowed = n >= MIN_N and matches >= MIN_MATCHES
    result = {
        "main_arrivals": n,
        "unique_matches": matches,
        "complete_defined_windows": complete,
        "incomplete_windows": n - complete,
        "known_whole_episode_pattern_absence": sum(
            r["whole_episode_absence_determinable"] for r in data
        ),
        "has_barrier_arrivals": sum(r["has_barrier"] for r in data),
        "has_OOV_arrivals": sum(r["has_OOV"] for r in data),
        "OOV_slots": sum(r["OOV_slots"] for r in data),
        "unassigned_cluster_arrivals": sum(r["cluster_label"] is None for r in data),
        "observed_unique_shots": len({s for r in data for s in r["shot_ids"]}),
        "observed_shots_at_arrival": sum(len(r["shot_ids_at_arrival"]) for r in data),
        "observed_shots_strictly_after_arrival": sum(
            len(r["shot_ids_strictly_after_arrival"]) for r in data
        ),
        "observed_nonpenalty_xg_lower_bound": sum(r["observed_nonpenalty_xg"] for r in data),
        "observed_BOX_arrivals_lower_bound": sum(r["observed_box"] for r in data),
        "end_reason_counts": dict(Counter(r["window_end_reason"] for r in data)),
        "state_manpower_counts": dict(Counter(r["state"]["manpower_group"] for r in data)),
        "descriptive_interpretation_eligible": allowed,
        "goals": None,
        "goals_minus_xg": None,
        "goal_link_status": "NOT_AUDITED",
    }
    complete_matches = len({r["match_id"] for r in data if r["all_arrival_complete"]})
    complete_allowed = complete >= MIN_N and complete_matches >= MIN_MATCHES
    result["actual_complete_metric_denominator"] = {
        "arrivals": complete,
        "matches": complete_matches,
        "interpretation_eligible": complete_allowed,
    }
    result["conditional_shot_sample"] = {
        "shots": sum(len(r["shot_xgs"]) for r in data),
        "matches": len({r["match_id"] for r in data if r["shot_xgs"]}),
    }
    result.update(
        {
            "complete_shots_per_arrival": None,
            "complete_nonpenalty_xg_per_arrival": None,
            "conditional_shot_xg": None,
        }
    )
    if complete_allowed:
        result["complete_shots_per_arrival"] = bootstrap_ratio(
            data,
            mids,
            weights,
            lambda r: r["shot_count_if_complete"] or 0,
            lambda r: int(r["all_arrival_complete"]),
        )
        result["complete_nonpenalty_xg_per_arrival"] = bootstrap_ratio(
            data,
            mids,
            weights,
            lambda r: r["nonpenalty_xg_if_complete"] or 0,
            lambda r: int(r["all_arrival_complete"]),
        )
    if allowed:
        result["conditional_shot_xg"] = percentile([v for r in data for v in r["shot_xgs"]])
    return result


def usage_summary(data, positive_ids, mids, weights):
    known = [r for r in data if r["whole_episode_absence_determinable"]]
    n, npos = len(data), sum(r["episode_id"] in positive_ids for r in data)
    nk, pk = len(known), sum(r["episode_id"] in positive_ids for r in known)
    matches, kmatches = len({r["match_id"] for r in data}), len({r["match_id"] for r in known})
    allowed, exact_allowed = (
        n >= MIN_N and matches >= MIN_MATCHES,
        nk >= MIN_N and kmatches >= MIN_MATCHES,
    )
    return {
        "all_main_arrivals": n,
        "all_main_matches": matches,
        "confirmed_pattern_arrivals": npos,
        "whole_episode_known_arrivals": nk,
        "whole_episode_known_matches": kmatches,
        "whole_episode_known_pattern_arrivals": pk,
        "whole_episode_unknown_fraction": 1 - nk / n if n else None,
        "observed_confirmed_use_rate_lower_bound": bootstrap_ratio(
            data, mids, weights, lambda r: int(r["episode_id"] in positive_ids), lambda r: 1
        )
        if allowed
        else None,
        "whole_episode_known_use_rate": bootstrap_ratio(
            known, mids, weights, lambda r: int(r["episode_id"] in positive_ids), lambda r: 1
        )
        if exact_allowed
        else None,
        "descriptive_interpretation_eligible": allowed,
        "whole_episode_known_interpretation_eligible": exact_allowed,
        "absence_unknown_not_negative": True,
    }


def standardize_opportunity(pattern_cohort, team):
    selected = [
        r
        for r in pattern_cohort
        if r["state"]["manpower_group"] == "11v11" and r["local_followup_complete"]
    ]
    own, other = (
        [r for r in selected if r["squad_id"] == team],
        [r for r in selected if r["squad_id"] != team],
    )
    a, b, ref = (
        Counter(stratum(r) for r in own),
        Counter(stratum(r) for r in other),
        Counter(stratum(r) for r in selected),
    )
    shared = set(a) & set(b)
    z = sum(ref[s] for s in shared)
    weights = {s: ref[s] / z for s in shared} if z else {}
    own_n = sum(a[s] for s in shared)
    own_matches = len({r["match_id"] for r in own if stratum(r) in shared})
    allowed = own_n >= MIN_N and own_matches >= MIN_MATCHES
    result = {
        "state_time": "COMPLETION_EVENT_BEFORE",
        "manpower": "11v11_complete_local_only",
        "team_shared_completions": own_n,
        "interval_status": "DESCRIPTIVE_POINT_ESTIMATE_ONLY_NO_STANDARDIZED_CI",
        "team_shared_matches": own_matches,
        "shared_cells": len(shared),
        "reference_coverage": z / len(selected) if selected else None,
        "team_coverage": own_n / len(own) if own else None,
        "descriptive_interpretation_eligible": allowed,
        "observed_duration_and_location_not_fully_controlled": True,
        "not_a_rank_or_causal_estimate": True,
    }
    cells = []
    for s in sorted(shared):
        oa, ob = [r for r in own if stratum(r) == s], [r for r in other if stratum(r) == s]
        cells.append(
            {
                "score_state": s[0],
                "time_band": s[1],
                "is_home": s[2],
                "weight": weights[s],
                "team_completions": len(oa),
                "other_completions": len(ob),
                "team_observed_shots": sum(r["observed_shot_count"] for r in oa),
                "other_observed_shots": sum(r["observed_shot_count"] for r in ob),
                "team_nonpenalty_xg": sum(r["complete_nonpenalty_xg"] for r in oa),
                "other_nonpenalty_xg": sum(r["complete_nonpenalty_xg"] for r in ob),
            }
        )
    result["cells"] = cells
    result["team_standardized_np_xg_per_completion"] = (
        sum(c["weight"] * c["team_nonpenalty_xg"] / c["team_completions"] for c in cells)
        if allowed
        else None
    )
    result["other_standardized_np_xg_per_completion"] = (
        sum(c["weight"] * c["other_nonpenalty_xg"] / c["other_completions"] for c in cells)
        if allowed
        else None
    )
    return result


def ordered_unordered_context(data, registry):
    output = []
    apr = {
        (r["representation"], frozenset(r["items"])): p
        for p, r in registry.items()
        if r["method"] == "apriori"
    }
    lookup = {(r["split"], r["pattern_id"], r["parent_id"]): r for r in data}
    for pid, pattern in registry.items():
        if pattern["method"] != "prefixspan":
            continue
        apid = apr.get((pattern["representation"], frozenset(pattern["items"])))
        for split in ("development", "validation"):
            routes = [r for r in data if r["split"] == split and r["pattern_id"] == pid]
            paired = (
                [
                    (r, lookup[(split, apid, r["parent_id"])])
                    for r in routes
                    if (split, apid, r["parent_id"]) in lookup
                ]
                if apid
                else []
            )
            delta = [
                (
                    r["state"]["exact_period_elapsed_ticks"]
                    - a["state"]["exact_period_elapsed_ticks"]
                )
                / 10000
                for r, a in paired
            ]
            output.append(
                {
                    "split": split,
                    "ordered_pattern_id": pid,
                    "unordered_baseline_pattern_id": apid,
                    "ordered_parent_count": len(routes),
                    "paired_parent_count": len(paired),
                    "same_completion_event_count": sum(
                        r["completion_event_id"] == a["completion_event_id"] for r, a in paired
                    ),
                    "different_local_anchor_count": sum(
                        r["chain_id"] != a["chain_id"] for r, a in paired
                    ),
                    "ordered_minus_set_completion_seconds": percentile(delta),
                    "unordered_vs_ordered_outcome_delta_is_not_order_effect": True,
                    "repeated_itemset_baseline_does_not_test_multiplicity": len(
                        set(pattern["items"])
                    )
                    < len(pattern["items"]),
                }
            )
    return output


def render_report(out, aggregate, portraits, team_usage, team_chances, supply, audit):
    v = [r for r in aggregate if r["split"] == "validation"]
    eligible = sum(r["descriptive_interpretation_eligible"] for r in v)
    team_v = [r for r in team_chances if r["split"] == "validation"]
    lines = [
        "# 首次模式完成后的机会、state与球队画像 v1",
        "",
        "日期：2026-11-25。只在90场固定协议时间复核独立验收后执行；开发与复核分开，全部48模式和18队保留。",
        "",
        f"机会层共有{audit['totals']['development_parent_pattern_completions']:,}条开发与{audit['totals']['validation_parent_pattern_completions']:,}条复核parent×pattern首次完成；它们重叠，不能当作独立进攻相加。",
        f"复核48项中{eligible}项达到100次完成/5场的描述解释门槛；18队×48项中{sum(r['descriptive_interpretation_eligible'] for r in team_v)}格达到同样门槛。其余保留计数和覆盖，机会率为空，不强行形成训练处方。",
        "",
        "主机会窗口是首次合格末动作起点之后的同一原local与既有first-FT窗口交集。它不是传球物理完成时刻，不拼二点后链，不新增固定秒窗；末动作前射门不计后续。SHOT在全局事实表只出现一次，模式—射门为多对多关系。",
        "",
        "## 全部48项复核结果",
        "",
        "下表完整保留冻结项。射门数量、射门条件xG和每次完成非点球xG分列；这些是已观察条件关联，未控制全部对手强度、完成位置与剩余观察时长，不能据此断言供给优劣。",
        "",
        "|方法/表示|固定模式|完成/比赛|完整后续|后续射门|条件xG均值|完整每次完成npxG|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in v:
        q = (r["conditional_shot_xg"] or {}).get("mean")
        xg = (r["complete_nonpenalty_xg_per_completion"] or {}).get("estimate")
        qtext, xtext = f"{q:.3f}" if q is not None else "—", f"{xg:.4f}" if xg is not None else "—"
        lines.append(
            f"|{r['method']}/{r['representation']}|`{r['pattern_id']}`|{r['completion_arrivals']}/{r['unique_matches']}|{r['complete_followup_completions']}|{r['observed_shot_count_lower_bound']}|{qtext}|{xtext}|"
        )
    lines += [
        "",
        "## 18队整体前场到达画像",
        "",
        "本表使用全部主arrival的完整既有窗口，含到达当点射门；与上表的模式后同local机会不是同一统计对象。每100次值使用完整结果可判定分母，未观察后续不补零。",
        "",
        "|球队|主arrival/比赛|完整窗口|未赋类|观察射门|完整每100次射门|完整每100次npxG|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in [r for r in portraits if r["split"] == "validation"]:
        shot = (r["complete_shots_per_arrival"] or {}).get("estimate")
        xg = (r["complete_nonpenalty_xg_per_arrival"] or {}).get("estimate")
        shottext, xtext = (
            f"{shot * 100:.2f}" if shot is not None else "—",
            f"{xg * 100:.2f}" if xg is not None else "—",
        )
        lines.append(
            f"|{r['team_name']}|{r['main_arrivals']}/{r['unique_matches']}|{r['complete_defined_windows']}|{r['unassigned_cluster_arrivals']}|{r['observed_unique_shots']}|{shottext}|{xtext}|"
        )
    lines += [
        "",
        "## state与技术分析用法",
        "",
        "使用率按arrival前比分/分钟/主客场分层；机会按完成事件前状态分层。主标准化仅限11v11，对每队和其余17队共同格使用同一联赛参考权重，空格不补零；共同支持和权重逐格保存在完整表中。other/unknown人数另报。",
        "",
        "每队全部48项原始/共同支持标准化使用率见`all18_teams_all48_usage.jsonl.gz`。这些是已确认主模式使用的观察下界，并列全部episode都可判未出现的子集。存在一个共同local不等于整个episode无缺口。",
        "",
        "原始率在达到实际分析分母门槛时附1000次整场bootstrap区间。共同支持标准化仅作描述性点估计，未提供标准化率的区间或显著性判断；不能用点差排球队名次。",
        "",
        "先用球队整体画像区分机会数量和起脚条件，再用固定模式使用结构与联赛层路径机会描述定位可观察接续环节；低样本队伍路径质量不作强诊断。训练输出应写成待试验的过程目标，例如在既定情境下观察同一路线的接触区域/后续射门是否增加，并通过后续训练或比赛复核，不能写成本项目证明收益。",
        "",
        "完成位置、剩余观察事件跨度和BOX已达标志逐条留存。第一BOX分析仅纳入完成前尚未观察到BOX且接触区域历史可观察的风险集；传球端点写BOX不等于已确认禁区接触。",
        "",
        "## 供给观察覆盖与局限",
        "",
        "分动作供给的严格队友/对手接触确认、未知接收及窗口内可用联系见`supply_type_contact_observability.jsonl.gz`；确认概率有动作类型差异，不按已确认接收率排列供球方式优劣。",
        "",
        "SHOT→GOAL逐脚关联尚未独立核验；所有进球/终结差字段保持null/NOT_AUDITED。SHOT SUCCESS不等于进球。原始身体部位FOOT_RIGHT/LEFT与稀疏post-shot xG保留在唯一射门表，未补零或替代pre-shot xG。",
        "",
        "模式不是独立组，同一shot可能属于多个模式。所有球队总量按shotId并集，不能将模式行的支持或xG相加。K=2仍只是冻结粗行为基线；两簇和未赋类的整体arrival机会画像完整保留，不命名完整球队战术。",
        "",
        "本赛季曾在历史探索中被接触，当前属于固定协议时间复核。本文没有因果推断、球员决策优劣或有效战术套路断言。",
        "",
        "## 文件入口",
        "",
        "- `first_completion_opportunity_ledger.jsonl.gz`：每parent×pattern最早完成、local界限、before-state、时长暴露、BOX/shot/xG事实与null类型。",
        "- `all48_pattern_opportunity_summary.jsonl.gz` / `all48_completion_state_strata.jsonl.gz`：开发/复核完整模式与state结果；1000次整场重采样区间。",
        "- `all18_teams_all48_usage.jsonl.gz` / `all18_teams_all48_opportunities.jsonl.gz`：所有队伍×固定项，用量、机会、共同支持与低样本限制。",
        "- `unique_shot_facts.jsonl.gz` / `pattern_shot_links.jsonl.gz`：唯一射门事实与多对多关系。",
        "- `all_main_arrival_portraits.jsonl.gz` / `all18_team_arrival_portraits.jsonl.gz` / `all_clusters_and_unassigned_arrival_portraits.jsonl.gz`：整体窗口画像，不能替代模式后结果。",
        "- `ordered_unordered_completion_context.jsonl.gz`：有序/无序模式的完成起点差异，不能把不同起点的结果差当顺序收益。",
        "- `execution_contract.json` / `source_bindings_at_start.json` / `audit.json` / `delivery_manifest.json`：新增操作化口径、源hash及交付审计。",
        "",
    ]
    (out / "机会_state与球队诊断报告_v1.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
