#!/usr/bin/env python3
"""Join audited contact anchors, prior match state and unique shot facts.

This creates auditable analysis scaffolding, not a feature table or an eligible
mining sample. Main sample/phase rules remain unfrozen. Outcome fields never
change a boundary or an arrival, and unknown continuations are never zeroed.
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


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def groups(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for mid, rows in itertools.groupby(
            (json.loads(s) for s in handle), key=lambda x: x["match_id"]
        ):
            yield mid, list(rows)


def write(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def raw_time(e):
    return Decimal(str(e["gameTime"]["gameTimeInSec"]))


def project_state(s, squad_id):
    if squad_id not in (s["home_squad_id"], s["away_squad_id"]):
        raise ValueError("Anchor/shot squad does not belong to match")
    home = squad_id == s["home_squad_id"]
    score = s["score_before"]
    people = s["manpower_before"]
    own_score, other_score = (
        (score["home"], score["away"]) if home else (score["away"], score["home"])
    )
    own_people, other_people = (
        (people["home"], people["away"]) if home else (people["away"], people["home"])
    )
    difference = own_score - other_score
    return {
        "home_squad_id": s["home_squad_id"],
        "away_squad_id": s["away_squad_id"],
        "squad_id": squad_id,
        "opponent_id": s["away_squad_id"] if home else s["home_squad_id"],
        "is_home": home,
        "team_score": own_score,
        "opponent_score": other_score,
        "score_difference": difference,
        "score_state": "leading" if difference > 0 else "trailing" if difference < 0 else "level",
        "team_players": own_people,
        "opponent_players": other_people,
        "player_difference": own_people - other_people
        if own_people is not None and other_people is not None
        else None,
        "manpower_confidence": people["confidence"],
        "unknown_squad_ids": people["unknown_squad_ids"],
    }


def interval_check(a, by_id, state, unknown_intervals):
    end_id, start_id = a["observed_contact_event_id"], a["carry_evidence_event_id"]
    if start_id is None:
        return {
            "kind": "POINT_OBSERVATION",
            "state_ambiguous_within_interval": None,
            "unknown_lineup_intervals": [],
            "state_transition_event_ids": [],
        }
    start, end = by_id[start_id], by_id[end_id]
    lo, hi = raw_time(start), raw_time(end)
    if end["index"] != start["index"] + 1:
        raise ValueError("Corroborated carry does not use immediate next event")
    unknown = [
        x
        for x in unknown_intervals
        if x["match_id"] == a["match_id"]
        and Decimal(str(x["start_raw_time"])) <= hi
        and (x["end_raw_time"] is None or Decimal(str(x["end_raw_time"])) >= lo)
    ]
    transitions = [
        eid
        for eid in (start_id,)
        if state[eid]["score_before"] != state[eid]["score_after"]
        or state[eid]["manpower_before"] != state[eid]["manpower_after"]
    ]
    s0, s1 = (
        project_state(state[start_id], a["squad_id"]),
        project_state(state[end_id], a["squad_id"]),
    )
    keys = ("team_score", "opponent_score", "team_players", "opponent_players")
    same = all(s0[k] == s1[k] for k in keys)
    ambiguous = bool(
        unknown or transitions or not same or s0["unknown_squad_ids"] or s1["unknown_squad_ids"]
    )
    return {
        "kind": "CORROBORATED_CARRY_TIME_INTERVAL",
        "start_event_id": start_id,
        "end_event_id": end_id,
        "state_ambiguous_within_interval": ambiguous,
        "unknown_lineup_intervals": unknown,
        "state_transition_event_ids": transitions,
        "endpoint_prior_states_agree": same,
        "scope": "Observed event transitions and registered lineup/card state, not continuous physical player presence",
    }


def run(base):
    raw = base.parent / "IMPECT" / "IMPECT_DM_Candidate_2026-11-24" / "raw" / "data"
    rep, arr, sta = [
        base / "outputs" / name for name in ("representation_v0_1", "arrival_v0_1", "state_v0_1")
    ]
    output = base / "outputs" / "analysis_join_v0_1"
    output.mkdir(parents=True, exist_ok=True)
    if not read(arr / "arrival_summary.json")["passed"]:
        raise ValueError("Arrival trial accounting has not passed")
    state_audit = read(sta / "match_state_audit.json")
    if state_audit["issues"]:
        raise ValueError("Resolve match-state issues before analysis join")
    files = {
        k: gzip.open(output / (k + ".jsonl.gz"), "wt", encoding="utf-8")
        for k in (
            "state_at_anchor",
            "sensitivity_state_at_anchor",
            "shot_outcome",
            "parent_outcome",
            "sensitivity_parent_outcome",
        )
    }
    iterators = [groups(sta / "event_state.jsonl.gz")]
    for prefix in ("", "sensitivity_"):
        iterators.extend(
            [
                groups(rep / f"{prefix}event_assignment.jsonl.gz"),
                groups(rep / f"{prefix}parent_attack.jsonl.gz"),
                groups(arr / f"{prefix}arrival_anchor.jsonl.gz"),
                groups(arr / f"{prefix}parent_arrival.jsonl.gz"),
            ]
        )
    totals = Counter(
        {
            "shots": 0,
            "unique_shots": 0,
            "body_coarse_conflicts": 0,
            "intervals_with_state_ambiguity": 0,
            "anchor_state_unknown": 0,
        }
    )
    coverage, match_rows = Counter(), []
    all_shots, all_xg = set(), Decimal("0")
    for bundle in itertools.zip_longest(*iterators):
        if any(x is None for x in bundle) or len({x[0] for x in bundle}) != 1:
            raise ValueError("Saved-table match order mismatch")
        mid = bundle[0][0]
        events = read(raw / "events" / f"events_{mid}.json")
        by_id = {e["id"]: e for e in events}
        state = {x["event_id"]: x for x in bundle[0][1]}
        if set(state) != set(by_id):
            raise ValueError(f"Incomplete state join in match {mid}")
        kpis = defaultdict(list)
        psxg = defaultdict(list)
        for k in read(raw / "events_kpis" / f"events_kpis_{mid}.json"):
            if k["kpiId"] == 82:
                kpis[k["eventId"]].append(k)
            elif k["kpiId"] == 1401:
                psxg[k["eventId"]].append(k)
        shot_events = {eid: e for eid, e in by_id.items() if e["actionType"] == "SHOT"}
        if set(kpis) != set(shot_events) or any(len(v) != 1 for v in kpis.values()):
            raise ValueError(f"SHOT/KPI82 cardinality error in match {mid}")
        variants = {}
        match_counts = {"match_id": mid, "shots": len(shot_events)}
        for offset, prefix, label in ((1, "", "primary"), (5, "sensitivity_", "sensitivity")):
            assignments, parents, anchors, parent_arrivals = [
                x[1] for x in bundle[offset : offset + 4]
            ]
            amap = {x["event_id"]: x for x in assignments}
            pmap = {x["parent_id"]: x for x in parents}
            armap = {x["parent_id"]: x for x in parent_arrivals}
            anchor_map = {x["anchor_id"]: x for x in anchors}
            if set(pmap) != set(armap):
                raise ValueError("Parent/arrival join cardinality mismatch")
            variants[label] = (amap, pmap, armap, anchor_map)
            for a in anchors:
                eid = a["observed_contact_event_id"]
                if by_id[eid]["squadId"] != a["squad_id"]:
                    raise ValueError("Anchor event squad is not parent squad")
                projected = project_state(state[eid], a["squad_id"])
                interval = interval_check(
                    a, by_id, state, state_audit["unknown_manpower_intervals"]
                )
                row = {
                    "match_id": mid,
                    "anchor_id": a["anchor_id"],
                    "parent_id": a["parent_id"],
                    "chain_id": a["chain_id"],
                    "target": a["target"],
                    "is_first_in_parent": a["is_first_in_parent"],
                    "state_reference_event_id": eid,
                    "state_reference_index": by_id[eid]["index"],
                    "state_timing": "BEFORE_ANCHOR_EVENT",
                    "period_id": a["period_id"],
                    "period_elapsed_s": a["strict_period_elapsed_s"],
                    "regulation_clock_s": a["strict_regulation_clock_s"],
                    "state_before_contact": projected,
                    "carry_interval_state": interval,
                }
                write(files[prefix + "state_at_anchor"], row)
                totals[label + "_anchor_states"] += 1
                totals["intervals_with_state_ambiguity"] += (
                    interval["state_ambiguous_within_interval"] is True
                )
                totals["anchor_state_unknown"] += bool(projected["unknown_squad_ids"])
            for p in parents:
                pa = armap[p["parent_id"]]
                ft = anchor_map.get(pa["first_ft_anchor_id"])
                box = anchor_map.get(pa["first_box_anchor_id"])
                ft_index = ft["observed_contact_index"] if ft else None
                after = [
                    eid
                    for eid in p["shot_ids"]
                    if ft is not None and by_id[eid]["index"] >= ft_index
                ]
                before = [
                    eid
                    for eid in p["shot_ids"]
                    if ft is not None and by_id[eid]["index"] < ft_index
                ]
                xg = (
                    sum((Decimal(str(kpis[eid][0]["value"])) for eid in after), Decimal("0"))
                    if ft
                    else None
                )
                npxg = (
                    sum(
                        (
                            Decimal(str(kpis[eid][0]["value"]))
                            for eid in after
                            if by_id[eid]["action"] != "PENALTY_KICK"
                        ),
                        Decimal("0"),
                    )
                    if ft
                    else None
                )
                complete = ft is not None and not p["right_censored"]
                outcome_status = (
                    "NO_OBSERVED_FT_ANCHOR"
                    if ft is None
                    else "OBSERVED_SHOTS_CONTINUATION_UNKNOWN"
                    if after and not complete
                    else "OBSERVED_SHOTS_TO_RECORDED_END"
                    if after
                    else "NO_OBSERVED_SHOT_CONTINUATION_UNKNOWN"
                    if not complete
                    else "NO_SHOT_TO_RECORDED_END"
                )
                sqstate = (
                    project_state(state[ft["observed_contact_event_id"]], p["squad_id"])
                    if ft
                    else None
                )
                own_after_events = [
                    by_id[eid]
                    for eid in p["event_ids"]
                    if ft
                    and by_id[eid].get("squadId") == p["squad_id"]
                    and by_id[eid]["index"] >= ft_index
                ]
                phases = sorted(
                    {e["phase"] for e in own_after_events if e.get("phase") is not None}
                )
                row = {
                    "match_id": mid,
                    "parent_id": p["parent_id"],
                    "squad_id": p["squad_id"],
                    "first_ft_anchor_id": pa["first_ft_anchor_id"],
                    "first_box_anchor_id": pa["first_box_anchor_id"],
                    "all_parent_shot_ids": p["shot_ids"],
                    "shots_before_observed_ft_ids": before,
                    "shots_at_or_after_observed_ft_ids": after if ft else None,
                    "shots_at_ft_contact_ids": [
                        eid for eid in after if by_id[eid]["index"] == ft_index
                    ]
                    if ft
                    else None,
                    "shots_strictly_after_ft_contact_ids": [
                        eid for eid in after if by_id[eid]["index"] > ft_index
                    ]
                    if ft
                    else None,
                    "observed_xg_at_or_after_ft": float(xg) if xg is not None else None,
                    "observed_nonpenalty_xg_at_or_after_ft": float(npxg)
                    if npxg is not None
                    else None,
                    "xg_to_recorded_end_if_complete": float(xg) if complete else None,
                    "nonpenalty_xg_to_recorded_end_if_complete": float(npxg) if complete else None,
                    "box_observation": "OBSERVED"
                    if box
                    else "UNKNOWN_CONTINUATION"
                    if ft and p["right_censored"]
                    else "NOT_OBSERVED_TO_RECORDED_END"
                    if ft
                    else None,
                    "outcome_status": outcome_status,
                    "followup_to_recorded_end_complete": complete if ft else None,
                    "true_first_arrival_unknown_left_truncation": p["left_censored"],
                    "end_reason": p["end_reason"],
                    "right_censored": p["right_censored"],
                    "first_ft_source": pa["first_ft_source"],
                    "first_ft_phase": pa["first_ft_phase"],
                    "first_ft_has_set_piece_id": pa["first_ft_has_set_piece_id"],
                    "after_ft_observed_phases": phases,
                    "state_at_first_ft": sqstate,
                    "main_sample_eligibility": "UNFROZEN_NOT_A_MODEL_SAMPLE",
                }
                write(files[prefix + "parent_outcome"], row)
                totals[label + "_parents"] += 1
                totals[label + "_ft_parents"] += ft is not None
                totals[label + "_ft_followup_complete"] += complete
                totals[label + "_shots_before_ft"] += len(before)
                totals[label + "_shots_at_or_after_ft"] += len(after)
                totals[label + "_shot_at_first_ft"] += len(row["shots_at_ft_contact_ids"] or [])
                key = (
                    label,
                    mid,
                    p["squad_id"],
                    pa["first_ft_source"] or "NO_FT",
                    pa["first_ft_phase"] or "NO_FT",
                    str(pa["first_ft_has_set_piece_id"]),
                    sqstate["score_state"] if sqstate else "NO_FT",
                    str(sqstate["score_difference"]) if sqstate else "NO_FT",
                    str(sqstate["player_difference"]) if sqstate else "NO_FT",
                    p["left_censored"],
                    p["right_censored"],
                    outcome_status,
                )
                coverage[key] += 1
            match_counts[label + "_parents"] = len(parents)
            match_counts[label + "_anchors"] = len(anchors)
        for eid, e in shot_events.items():
            if eid in all_shots:
                raise ValueError("Repeated shot ID across matches")
            all_shots.add(eid)
            xg_row = kpis[eid][0]
            all_xg += Decimal(str(xg_row["value"]))
            body, ext = e.get("bodyPart"), e.get("bodyPartExtended")
            conflict = ("FOOT" if body and body.startswith("FOOT") else body) != ext
            totals["body_coarse_conflicts"] += conflict
            links = {}
            for label, (amap, pmap, armap, anchor_map) in variants.items():
                ass = amap[eid]
                p = pmap[ass["parent_id"]]
                pa = armap[p["parent_id"]]
                ft, box = (
                    anchor_map.get(pa["first_ft_anchor_id"]),
                    anchor_map.get(pa["first_box_anchor_id"]),
                )
                links[label] = {
                    "parent_id": p["parent_id"],
                    "chain_id": ass["chain_id"],
                    "first_ft_event_id": ft["observed_contact_event_id"] if ft else None,
                    "first_box_event_id": box["observed_contact_event_id"] if box else None,
                    "shot_is_at_or_after_first_ft": e["index"] >= ft["observed_contact_index"]
                    if ft
                    else None,
                    "shot_is_at_or_after_first_box": e["index"] >= box["observed_contact_index"]
                    if box
                    else None,
                    "parent_left_censored": p["left_censored"],
                    "parent_right_censored": p["right_censored"],
                    "first_ft_source": pa["first_ft_source"],
                }
            row = {
                "match_id": mid,
                "shot_id": eid,
                "index": e["index"],
                "period_id": e["periodId"],
                "squad_id": e["squadId"],
                "player_id": (e.get("player") or {}).get("id"),
                "xg_pre_shot": xg_row["value"],
                "xg_kpi_id": 82,
                "xg_source_row": xg_row,
                "postshot_xg_raw_rows": psxg.get(eid, []),
                "postshot_missing_policy": "SPARSE_RAW_ROWS_NOT_ZERO_FILLED",
                "is_penalty": e.get("action") == "PENALTY_KICK",
                "action": e.get("action"),
                "phase": e.get("phase"),
                "set_piece_raw": e.get("setPiece"),
                "start_raw_and_adjusted": e.get("start"),
                "end_raw_and_adjusted": e.get("end"),
                "shot_raw": e.get("shot"),
                "pressure": e.get("pressure"),
                "result_raw": e.get("result"),
                "body_part_raw": body,
                "body_part_extended_raw": ext,
                "body_coarse_conflict": conflict,
                "state_before_shot": project_state(state[eid], e["squadId"]),
                "representation_links": links,
            }
            write(files["shot_outcome"], row)
            totals["shots"] += 1
        match_rows.append(match_counts)
    for handle in files.values():
        handle.close()
    totals["unique_shots"] = len(all_shots)
    totals["matches"] = len(match_rows)
    header = [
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
        "parents",
    ]
    with (output / "coverage_by_match_team_source_phase_state.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for key, n in sorted(coverage.items()):
            writer.writerow([*key, n])
    summary = {
        "stage": "joined_anchor_state_shot_scaffold_before_feature_tokens",
        "totals": dict(totals),
        "unique_shot_xg_sum_accounting_only": str(all_xg),
        "passed_accounting": totals["shots"] == totals["unique_shots"] == 8069,
        "main_sample_eligibility": "UNFROZEN_NOT_A_MODEL_SAMPLE",
        "match_rows": match_rows,
        "rules": [
            "Prior state at event index, reprojected to parent/shot squad.",
            "Carry interval state checks include lineup uncertainty between endpoints even if no event falls inside.",
            "All 8069 shots occur once; two segmentation links do not duplicate xG facts.",
            "Shots at first FT contact separated from strictly later shots; no future event changes boundaries.",
            "Observed xG lower-bound facts separated from totals to a complete recorded ending.",
            "All parents including no-arrival/unknown retained; phase/id/source descriptors do not yet decide analytic eligibility.",
        ],
        "pending": [
            "Independent join regression/accounting",
            "Final phase/source/partial-observation sample policy",
            "Behavioral feature and token dictionary",
            "Development/validation and mining configuration freeze",
        ],
    }
    (output / "analysis_join_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"totals": dict(totals), "passed_accounting": summary["passed_accounting"]},
            ensure_ascii=False,
            indent=2,
        )
    )
    if not summary["passed_accounting"]:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[1])
    run(p.parse_args().base)
