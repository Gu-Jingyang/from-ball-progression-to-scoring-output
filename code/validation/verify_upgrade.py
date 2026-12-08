#!/usr/bin/env python3
"""Recompute the late-season scores, coverage and source linkage in the upgrade.

Standalone release audit, using standard Python and Pillow (part of the core lock).
The checks never import the fitted model implementations or load PyTorch.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import statistics
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/final_upgrade"
RUNTIME = ROOT / "code/runtime"
PIPE = RUNTIME / "Group/IMPECT_Project_实施"
BASE = RUNTIME / "output/football_value_redesign_2026-11-26"
OUTCOME = (
    RUNTIME
    / "output/outcome_causal_audit_2026-11-26/style_preshot_v2_outcomes/style_outcome_episode_ledger.jsonl.gz"
)
AXES = ("vertical_metres_per_100m", "infield_moves_per_100_actions")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path):
    open_file = gzip.open if path.name.endswith(".gz") else open
    with open_file(path, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def check(condition, what):
    if not condition:
        raise ValueError(what)


def close(actual, expected):
    if not math.isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"{actual} != {expected}")


def audit_temporal_example():
    """Trace one frozen path from the common-chain counts to two original events."""
    transfer = PIPE / "outputs/temporal_recheck_v1"
    protocol = read_json(PIPE / "configs/match_split_v1.json")
    early = set(protocol["development"]["match_ids"])
    later = set(protocol["validation"]["match_ids"])
    gate = read_json(transfer / "audit/temporal_acceptance_gate.json")
    check(
        not early.intersection(later) and len(early) == 216 and len(later) == 90,
        "whole-match time split",
    )
    check(
        gate["all_48_retained"]
        and not any(gate[k] for k in ("refit", "vocabulary_expansion", "winner_reselection")),
        "frozen transfer",
    )
    pattern = "coarse4:PS:c9af8beefa96edd4"
    population = table(transfer / "all48_readable_summary.csv")
    check(len({r["pattern_id"] for r in population}) == 48, "all frozen patterns")
    totals = next(r for r in population if r["pattern_id"] == pattern)
    matches = [
        r
        for r in records(transfer / "patterns/all48_per_match_support.jsonl.gz")
        if r["header_variant"] == "primary" and r["pattern_id"] == pattern
    ]
    result = {}
    for name, ids in [("development", early), ("validation", later)]:
        rows = [r for r in matches if r["cohort"] == name]
        check(
            {r["match_id"] for r in rows} == ids and len(rows) == len(ids), "one record per match"
        )
        n = sum(r["common_chain_denominator"] for r in rows)
        count = sum(r["constraints"]["primary"]["chain_count"] for r in rows)
        close(n, totals[name + "_denominator"])
        close(count, totals[name + "_chain_count"])
        result[name] = {
            "matches": len(ids),
            "matching_chains": count,
            "eligible_chains": n,
            "matches_with_path": sum(r["constraints"]["primary"]["chain_count"] > 0 for r in rows),
        }
    witness = next(
        r
        for r in records(transfer / "patterns/primary_parent_pattern_anchors.jsonl.gz")
        if r["pattern_id"] == pattern and r["completion_event_id"] == 4609292973
    )
    mid = witness["match_id"]
    check(mid == protocol["validation"]["match_ids"][0], "first later fixture")
    folder = RUNTIME / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data"
    match = next(r for r in read_json(folder / "matches/matches_743.json") if r["id"] == mid)
    teams = {r["id"]: r["name"] for r in read_json(folder / "squads/squads_743.json")}
    raw = {e["id"]: e for e in read_json(folder / f"events/events_{mid}.json")}
    actions = [raw[e] for e in witness["event_id_tuple"]]
    check(
        [r["actionType"] for r in actions] == ["PASS", "DRIBBLE"]
        and [r["index"] for r in actions] == witness["raw_index_tuple"],
        "first-match raw sequence",
    )
    first = next(r for r in matches if r["match_id"] == mid)
    result["first_later_match"] = {
        "match_id": mid,
        "date": match["scheduledDate"][:10],
        "teams": [teams[match["homeSquadId"]], teams[match["awaySquadId"]]],
        "matching_chains": first["constraints"]["primary"]["chain_count"],
        "eligible_chains": first["common_chain_denominator"],
        "example_squad": teams[witness["squad_id"]],
        "period": witness["period_id"],
        "raw_actions": [[r["id"], r["actionType"], r["gameTime"]["gameTime"]] for r in actions],
    }
    result["pattern"] = totals["token_path"]
    return result


def audit_axes():
    fld = RESULTS / "axes"
    rows = table(fld / "episode_coordinates.csv.gz")
    summary = read_json(fld / "axes_audit.json")
    by_id = {r["episode_id"]: r for r in rows}
    style_dir = BASE / "style_preshot_v2"
    check(len(by_id) == len(rows) == 14112, "unique assigned processes")
    assignment = {r["episode_id"]: r for r in records(style_dir / "episode_assignments.jsonl.gz")}
    check(len(assignment) == 23102, "all arrival denominator")
    check(
        set(by_id) == {k for k, v in assignment.items() if v["cluster_label"] is not None},
        "mapped vs qualified episode IDs",
    )
    for f in records(style_dir / "all_geometry_features.jsonl.gz"):
        r = by_id[f["episode_id"]]
        a = assignment[f["episode_id"]]
        v = f["features"]
        close(r[AXES[0]], 100 * (v["forward_distance_share"] - v["backward_distance_share"]))
        close(r[AXES[1]], 100 * v["wide_to_inside_share"])
        check(
            int(r["cluster"]) == a["cluster_label"]
            and int(r["n_actions"]) == a["action_count"]
            and r["split"] == a["split"],
            "frozen row linkage",
        )
    by_team = defaultdict(list)
    by_cluster = defaultdict(list)
    for r in rows:
        for ss in ("season", r["split"]):
            by_team[ss, r["squad_id"]].append(r)
            by_cluster[ss, r["cluster"]].append(r)
    for filename, key, groups in [
        ("all18_coordinates.csv", "squad_id", by_team),
        ("cluster_signatures.csv", "cluster", by_cluster),
    ]:
        reported = table(fld / filename)
        check(len(reported) == len(groups), filename)
        for r in reported:
            g = groups[r["split"], r[key]]
            close(len(g), r["assigned"])
            close(len({a["match_id"] for a in g}), r["matches"])
            for axis in AXES:
                close(statistics.mean(float(a[axis]) for a in g), r[axis + "_mean"])
    total_actions = sum(int(r["n_actions"]) for r in rows)
    close(total_actions, summary["verification"]["raw_actions_checked"])
    return {
        "all_arrivals": len(assignment),
        "mapped": len(rows),
        "source_actions": total_actions,
        "group_means_reconciled": len(by_team) + len(by_cluster),
    }


def audit_route_states(fld, team_cells, sizes):
    registry = read_json(
        PIPE / "outputs/joint_pattern_freeze_v2/evidence/display_pattern_registry.json"
    )
    patterns = {r["pattern_id"] for r in registry["patterns"]}
    outcomes = {
        r["episode_id"]: r for r in records(OUTCOME) if r["style_group"] in ("C0", "C1", "C2")
    }
    status = {r["episode_id"]: r for r in records(fld / "route_status_by_episode.jsonl.gz")}
    check(
        len(patterns) == 48 and set(outcomes) == set(status),
        "route ledger assigned-entry population",
    )
    old = {
        (r["episode_id"], r["pattern_id"])
        for r in records(BASE / "football_mechanisms_v3/all48_episode_preshot_link_ledger.jsonl.gz")
        if r["episode_id"] in outcomes and r["valid_for_first_shot_profile"]
    }
    later_witnesses = set()
    for r in records(
        PIPE
        / "outputs/temporal_recheck_v1/patterns/excluded_known_run_positive_lower_bounds.jsonl.gz"
    ):
        origin = status.get(r["episode_id"])
        if (
            origin is None
            or r["header_variant"] != "primary"
            or r["constraint"] not in ("primary", "unordered")
        ):
            continue
        if (
            origin["first_shot_index"] is None
            or r["completion_raw_index"] < origin["first_shot_index"]
        ):
            later_witnesses.add((r["episode_id"], r["pattern_id"]))
    witnessed = {
        (eid, pid) for eid, row in status.items() for pid in row["observed_present_pattern_ids"]
    }
    check(
        witnessed == old | later_witnesses,
        "present pairs vs original primary matches and independent known-run archive",
    )

    unknown_slots = Counter()
    for r in records(PIPE / "outputs/preprocessing_v1/token_transactions.jsonl.gz"):
        row = status.get(r["episode_id"])
        if row is not None and r["header_variant"] == "primary":
            cut = row["first_shot_index"]
            unknown_slots[r["episode_id"]] += sum(
                token == "UNK" and (cut is None or idx < cut)
                for idx, token in zip(
                    r["original_raw_indices"], r["ordered_token_ids_with_barriers"]
                )
            )

    restored = list(records(fld / "restored_route_witnesses.jsonl.gz"))
    check(
        {(r["episode_id"], r["pattern_id"]) for r in restored} == witnessed - old
        and len(restored) == len(witnessed - old),
        "all restored witness IDs",
    )
    by_game = defaultdict(list)
    for row in restored:
        by_game[row["match_id"]].append(row)
    raw_dir = RUNTIME / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"
    for mid, rows in by_game.items():
        events = read_json(raw_dir / f"events_{mid}.json")
        for row in rows:
            first, last = (events[i] for i in row["raw_indices"])
            check(
                [first["id"], last["id"]] == row["event_ids"]
                and first["index"] < last["index"]
                and first["squadId"] == last["squadId"] == row["squad_id"]
                and first["periodId"] == last["periodId"]
                and all(e["actionType"] in ("PASS", "DRIBBLE") for e in (first, last)),
                "restored path raw source",
            )
            if row["first_shot_index"] is not None:
                shot = events[row["first_shot_index"]]
                check(
                    last["index"] < shot["index"]
                    and shot["actionType"] == "SHOT"
                    and shot["id"] == row["first_shot_id"],
                    "restored route precedes original first shot",
                )

    # Accumulate from episodes rather than summing overlapping route support.
    counts = defaultdict(lambda: [0, 0, 0.0])
    matches = defaultdict(set)
    for eid, row in status.items():
        source = outcomes[eid]
        check(
            row["first_shot_id"] == source["first_shot_id"]
            and row["style"] == source["style_group"]
            and row["squad_id"] == source["squad_id"]
            and row["split"] == source["split"],
            "route endpoint linkage",
        )
        close(row["unknown_or_oov_slots_in_prefix"], unknown_slots[eid])
        check(
            row["prefix_fully_observable"] == (not row["unknown_reasons"])
            and (not unknown_slots[eid] or not row["prefix_fully_observable"]),
            "unknown evidence cannot establish absence",
        )
        positive = set(row["observed_present_pattern_ids"])
        check(
            positive <= patterns and len(positive) == len(row["observed_present_pattern_ids"]),
            "frozen IDs only",
        )
        groups = (str(row["squad_id"]), row["split"], "season")
        for pid in patterns:
            state = (
                "present"
                if pid in positive
                else "absent"
                if row["prefix_fully_observable"]
                else "unknown"
            )
            for group in groups:
                key = (group, row["style"], pid)
                bin_counts = counts[key, state]
                bin_counts[0] += 1
                bin_counts[1] += source["first_shot_np"]
                bin_counts[2] += source["first_shot_npxg"]
                if state == "present":
                    matches[key].add(row["match_id"])
    league_cells = table(fld / "league_48_patterns_by_style_and_split.csv")
    expected = {
        (group, style, pid)
        for group in (*{s for s, _ in sizes}, "development", "validation", "season")
        for style in ("C0", "C1", "C2")
        for pid in patterns
    }
    checked = set()
    outcome_states = defaultdict(Counter)
    for r in team_cells + league_cells:
        group = r.get("squad_id", r.get("split"))
        key = (group, r["style"], r["pattern_id"])
        check(key in expected and key not in checked, "registered team and league route grids")
        checked.add(key)
        n = int(r["assigned_arrivals"])
        if "squad_id" in r:
            close(n, sizes[group, r["style"]])
        close(n, sum(counts[key, k][0] for k in ("present", "absent", "unknown")))
        close(r["coverage"], counts[key, "present"][0] / n)
        close(r["present_matches"], len(matches[key]))
        for state in ("present", "absent", "unknown"):
            arrivals, shots, xg = counts[key, state]
            outcome_states[group][state] += arrivals
            for suffix, val in [
                ("arrivals", arrivals),
                ("first_shots", shots),
                ("first_npxg_sum", xg),
            ]:
                close(r[f"{state}_{suffix}"], val)
            for suffix, num, den in [
                ("first_shots_per100", 100 * shots, arrivals),
                ("first_npxg_per100", 100 * xg, arrivals),
                ("npxg_per_first_shot", xg, shots),
            ]:
                value = r[f"{state}_{suffix}"]
                if den:
                    close(value, num / den)
                else:
                    check(value == "", "undefined rate should be blank")
    check(checked == expected, "all expected route rows")
    summary = read_json(fld / "route_observability_audit.json")
    for group in ("development", "validation", "season"):
        for state in ("present", "absent", "unknown"):
            close(outcome_states[group][state], summary[group][state + "_pairs"])
    return {
        "team_cells": len(team_cells),
        "split_style_cells": len(league_cells),
        "season_pairs_by_state": dict(outcome_states["season"]),
        "restored_pairs_verified_in_raw_matches": len(restored),
        "raw_witness_matches": len(by_game),
    }


def audit_league():
    fld = RESULTS / "league"
    contrasts = table(fld / "all54_context_contrasts.csv")
    patterns = table(fld / "all18_48_patterns_by_style.csv")
    cards = table(fld / "club_scorecards_18.csv")
    cases = read_json(fld / "paired_real_event_cases.json")
    sizes = {(r["squad_id"], r["style"]): int(r["all_assigned_style"]) for r in contrasts}
    check(
        len(sizes) == len(contrasts) == 54
        and len({r["squad_id"] for r in cards}) == len(cards) == 18,
        "coverage by team/style",
    )
    joint = []
    pointwise = []
    for r in contrasts:
        close(
            float(r["observed_first_shots_per100"]),
            100 * int(r["observed_first_shots"]) / int(r["supported_style"]),
        )
        for prefix in ("observed", "reference"):
            close(
                r[prefix + "_npxg_per100"],
                float(r[prefix + "_first_shots_per100"]) * float(r[prefix + "_npxg_per_shot"]),
            )
        close(
            r["first_npxg_per100_delta"],
            float(r["quality_component_per100"]) + float(r["frequency_component_per100"]),
        )
        for col in ("shot_rate_delta_pp", "quality_delta", "first_npxg_per100_delta"):
            for desc, arr in [("simultaneous", joint), ("pointwise", pointwise)]:
                lo, hi = [float(r[f"{col}_{desc}_{k}"]) for k in ("lo", "hi")]
                check(lo <= hi, "interval flipped")
                if not lo <= 0 <= hi:
                    arr.append((int(r["squad_id"]), r["style"], col))
    check(
        len({(r["squad_id"], r["style"], r["pattern_id"]) for r in patterns})
        == len(patterns)
        == 2592,
        "pattern coverage",
    )
    three_state = audit_route_states(fld, patterns, sizes)
    audit = read_json(fld / "acceptance_and_sources.json")
    m = audit["multiplicity"]
    check(
        sorted(joint) == sorted(map(tuple, m["joint_excludes_zero"]))
        and sorted(pointwise) == sorted(map(tuple, m["pointwise_excludes_zero"])),
        "published simultaneous and pointwise intervals",
    )
    by_squad = defaultdict(list)
    for r in cases:
        by_squad[r["squad_id"]].append(r)
    check(
        len(by_squad) == 18 and all(len(pair) == 2 for pair in by_squad.values()),
        "paired evidence for every club",
    )
    for pair in by_squad.values():
        a, b = pair
        check(
            a["context"] == b["context"]
            and a["route_id"] == b["route_id"]
            and a["contains_pre_shot_route"]
            and b["contains_pre_shot_route"],
            "pair layer",
        )
        check(sum(r["first_shot"] is not None for r in pair) == 1, "pair endpoint")
    geometry = read_json(fld / "darmstadt_supported_shot_geometry.json")
    shot_rows = table(fld / "darmstadt_all_target_and_weighted_reference_shots.csv")
    for label, summary_key in (("Darmstadt", "target"), ("other17", "other17_same_context_mix")):
        subset = [r for r in shot_rows if r["sample"] == label]
        described = geometry[summary_key]
        weights = [float(r["weight"]) for r in subset]
        close(len(subset), described["raw_shots"])
        close(sum(weights), described["sum_shot_weights"])
        for field, output in (
            ("shot_distance", "mean_distance_m"),
            ("npxg", "mean_npxg"),
            ("box", "box_weighted_share"),
        ):
            observed = sum(w * float(r[field]) for r, w in zip(subset, weights)) / sum(weights)
            close(observed, described[output])
    return {
        "teams": len(cards),
        "Darmstadt_C0_shot_geometry_rows": len(shot_rows),
        "team_styles": len(sizes),
        "matched": sum(int(r["supported_style"]) for r in contrasts),
        "pattern_cells": len(patterns),
        "three_state_route_outcomes": three_state,
        "real_cases": len(cases),
        "pointwise_excludes_zero": len(pointwise),
        "joint_excludes_zero": joint,
    }


def avg_precision(prob, truth):
    # Tied scores enter the ranked list at the same threshold (average precision).
    ordered = sorted(zip(prob, truth), reverse=True)
    pos = seen = 0
    area = 0.0
    i = 0
    while i < len(ordered):
        p = ordered[i][0]
        j = i
        while j < len(ordered) and ordered[j][0] == p:
            j += 1
        gain = sum(y for _, y in ordered[i:j])
        pos += gain
        seen += j - i
        area += gain * pos / seen
        i = j
    return area / sum(truth)


def audit_landmark():
    fld = RESULTS / "landmark"
    pred = table(fld / "later_predictions.csv")
    score = table(fld / "baseline_comparison.csv")
    summary = read_json(fld / "summary.json")
    truth = [int(r["later_first_nonpenalty_shot"]) for r in pred]
    source = {r["episode_id"]: r for r in records(OUTCOME)}
    check(
        len({r["episode_id"] for r in pred}) == len(pred) == summary["n_later"],
        "unique landmark rows",
    )
    for r, y in zip(pred, truth):
        original = source[r["episode_id"]]
        check(
            original["split"] == "validation"
            and original["complete"]
            and not original["penalty_anchor"]
            and int(original["first_shot_np"]) == y,
            "landmark subsequent first shot",
        )
        check(
            int(r["matching_ordered_patterns"]) <= int(r["matching_order_free_patterns"]),
            "matching order vs same contents",
        )
    briers = {}
    for row in score:
        model = row["method"]
        p = [float(r[model]) for r in pred]
        check(all(0 < x < 1 for x in p), "forecast probability")
        briers[model] = statistics.mean((v - y) ** 2 for v, y in zip(p, truth))
        ll = -statistics.mean(math.log(v if y else 1 - v) for v, y in zip(p, truth))
        close(briers[model], row["brier"])
        close(ll, row["log_loss"])
        close(avg_precision(p, truth), row["average_precision"])
    diff = (
        briers["context_plus_same24_unordered_and_ordered"]
        - briers["context_plus_same24_unordered"]
    )
    close(
        diff, summary["brier_differences_lower_better"]["added_order_beyond_same_tokens"]["point"]
    )
    close(sum(truth), summary["n_first_shots_later"])
    return {
        "later_processes": len(pred),
        "first_shots": sum(truth),
        "models_scored": len(score),
        "order_incremental_brier_change": diff,
    }


def audit_transport():
    fld = RESULTS / "transport"
    summary = read_json(fld / "summary.json")
    rank = table(fld / "retrieval_per_match.csv")
    zone = table(fld / "zone_weights.csv")
    peers = table(fld / "club_spatial_peers.csv")
    by = defaultdict(list)
    for r in rank:
        place = int(r["own_club_rank"])
        check(
            1 <= place <= 18 and (place == 1) == (r["team"] == r["closest_club"]), "rank first id"
        )
        by[r["method"]].append(place)
    check(
        len({(r["team"], r["match_id"], r["method"]) for r in rank}) == len(rank) == 540,
        "unique retrieval units",
    )
    check(set(by) == set(summary["scores"]), "retrieval methods")
    top = {}
    for method, rr in by.items():
        check(len(rr) == 180, "team-match denominator")
        z = summary["scores"][method]
        top[method] = sum(v == 1 for v in rr)
        close(top[method], z["top1_count"])
        close(sum(v <= 3 for v in rr), z["top3_count"])
        close(statistics.mean(1 / v for v in rr), z["mean_reciprocal_rank"])
        close(statistics.mean(rr), z["mean_rank"])
    zones = defaultdict(list)
    for r in zone:
        zones[r["team"], r["period"]].append(float(r["share"]))
    check(len(zones) == 36, "18 team spatial distributions in both periods")
    for values in zones.values():
        check(len(values) == 24 and min(values) >= 0, "spatial zones")
        close(sum(values), 1)
    close(len(peers), 18)
    close(
        sum(int(r["own_development_rank"]) == 1 for r in peers),
        summary["aggregate_10_match_own_top1"],
    )
    close(
        sum(int(r["own_development_rank"]) <= 3 for r in peers),
        summary["aggregate_10_match_own_top3"],
    )
    return {
        "later_team_matches": 180,
        "top1_counts": top,
        "clubs_mapped": len(peers),
        "normalized_pitch_grids": len(zones),
    }


def audit_coverage():
    folder = RESULTS / "coverage"
    summary = read_json(folder / "coverage_audit.json")
    outcomes = {r["episode_id"]: r for r in records(OUTCOME)}
    bench = BASE / "team_style_benchmark_v3"
    supported = {
        r["episode_id"]: r["supported"] for r in records(bench / "primary_support_ledger.jsonl.gz")
    }
    check(
        set(supported)
        == {eid for eid, r in outcomes.items() if r["style_group"] in ("C0", "C1", "C2")},
        "assigned entry IDs in support ledger",
    )
    source_shots = {
        r["shot_id"]: r for r in records(PIPE / "outputs/analysis_join_v0_1/shot_outcome.jsonl.gz")
    }
    shot_ids = set()
    groups, reasons, totals = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for eid, r in outcomes.items():
        complete = r["complete"] and not r["penalty_anchor"]
        matched = supported.get(eid, False)
        selected = (
            "unassigned" if eid not in supported else "matched_k3" if matched else "unsupported_k3"
        )
        if complete and r["first_shot_np"]:
            shotid = r["first_shot_id"]
            shot = source_shots[shotid]
            check(
                shotid not in shot_ids
                and r["squad_id"] == shot["squad_id"]
                and r["match_id"] == shot["match_id"]
                and not shot["is_penalty"],
                "unique first-shot link to correct match and team",
            )
            close(shot["xg_pre_shot"], r["first_shot_npxg"])
            shot_ids.add(shotid)
        for sid in ("", str(r["squad_id"])):
            t = totals[sid]
            t["all_arrivals"] += 1
            t["penalty_anchor"] += r["penalty_anchor"]
            t["incomplete_np"] += not r["complete"] and not r["penalty_anchor"]
            t["complete_np"] += complete
            t["all_assigned"] += eid in supported
            t["all_primary_matched"] += matched
            t["complete_primary_matched"] += matched and complete
            t["interrupted_matched_first_shot_observed"] += (
                matched and not complete and r["first_shot_np"]
            )
            if complete:
                group_counts = [groups[sid, selected], groups[sid, "all_complete_np"]]
                if selected == "unassigned":
                    group_counts.append(reasons[sid, r["original_style_status"]])
                for g in group_counts:
                    g.update(
                        {
                            "arrivals": 1,
                            "first_np_shots": int(r["first_shot_np"]),
                            "first_npxg": r["first_shot_npxg"],
                            "first_np_goals": int(r["first_shot_np_goal"]),
                        }
                    )
    accounting = table(folder / "all_arrival_accounting.csv")
    check(
        len(accounting) == len(totals) and {r["squad_id"] for r in accounting} == set(totals),
        "club coverage population",
    )
    for row in accounting:
        for field, expected in totals[row["squad_id"]].items():
            close(row[field], expected)
    for filename, by, group_col in [
        ("entry_threat_by_team.csv", groups, "coverage_group"),
        ("unassigned_reasons_by_team.csv", reasons, "reason"),
    ]:
        seen = set()
        for row in table(folder / filename):
            key = (row["squad_id"], row[group_col])
            tallies = by[key]
            check(key not in seen and key[0] in totals, "unique coverage cell")
            seen.add(key)
            for field in ("arrivals", "first_np_shots", "first_npxg", "first_np_goals"):
                close(row[field], tallies[field])
            if by is groups:
                total = groups[row["squad_id"], "all_complete_np"]
                for field, suffix in [
                    ("arrivals", "arrivals"),
                    ("first_np_shots", "first_shots"),
                    ("first_npxg", "first_npxg"),
                ]:
                    close(row["share_complete_" + suffix], tallies[field] / total[field])
        check(seen == set(by), "every observed coverage cell present")
    close(len(shot_ids), summary["validated_unique_first_shot_ids"])
    key = ("", "all_complete_np")
    for name, summary_name in [
        ("first_np_shots", "league_complete_first_shots"),
        ("first_npxg", "league_complete_first_npxg"),
    ]:
        for key_name, count in summary[summary_name].items():
            close(groups["", key_name][name], count)
    close(
        summary["share_first_shots_outside_primary"],
        1 - groups["", "matched_k3"]["first_np_shots"] / groups[key]["first_np_shots"],
    )
    close(
        summary["share_first_npxg_outside_primary"],
        1 - groups["", "matched_k3"]["first_npxg"] / groups[key]["first_npxg"],
    )

    sensitivity = {r["branch"]: r for r in table(folder / "darmstadt_pressure_decomposition.csv")}
    additions = {r["episode_id"]: r for r in table(folder / "darmstadt_added_targets.csv")}
    primary_ids = {
        eid
        for eid, r in outcomes.items()
        if supported.get(eid) and r["squad_id"] == 36 and r["style_group"] == "C0"
    }
    check(
        not primary_ids.intersection(additions),
        "new pressure-free entries distinct from fixed target cohort",
    )
    archived = {
        r["branch"]: r
        for r in read_json(bench / "all18_style_context_benchmarks.json")
        if r["style"] == "C0" and r["squad_id"] == 36
    }
    for kind, ids in [
        ("six_fields_primary", primary_ids),
        ("five_fields_same_primary_targets", primary_ids),
        ("five_fields_added_targets", set(additions)),
        ("five_fields_all_supported", set(additions) | primary_ids),
    ]:
        row = sensitivity[kind]
        close(row["arrivals"], len(ids))
        close(row["shots"], sum(outcomes[e]["first_shot_np"] for e in ids))
        close(row["first_npxg"], sum(outcomes[e]["first_shot_npxg"] for e in ids))
        close(
            row["quality_delta"],
            float(row["first_npxg"]) / float(row["shots"])
            - float(row["expected_npxg"]) / float(row["expected_shots"]),
        )
    for eid, row in additions.items():
        source = outcomes[eid]
        check(
            source["squad_id"] == 36
            and source["style_group"] == "C0"
            and row["first_shot_id"]
            == (str(source["first_shot_id"]) if source["first_shot_id"] else ""),
            "added-target shot IDs",
        )
    for branch, code in [
        ("primary", "six_fields_primary"),
        ("without_pressure", "five_fields_all_supported"),
    ]:
        close(archived[branch]["quality_delta"], sensitivity[code]["quality_delta"])
    for measure in ("shots", "first_npxg", "expected_shots", "expected_npxg"):
        close(
            sensitivity["five_fields_all_supported"][measure],
            float(sensitivity["five_fields_added_targets"][measure])
            + float(sensitivity["five_fields_same_primary_targets"][measure]),
        )
    return {
        "clubs": len(totals) - 1,
        "all_entries": len(outcomes),
        "complete_nonpenalty_entries": groups[key]["arrivals"],
        "unique_first_shots": len(shot_ids),
        "complete_first_npxg": summary["league_complete_first_npxg"]["all_complete_np"],
        "darmstadt_fixed_and_added": [len(primary_ids), len(additions)],
    }


def audit_modern():
    fld = RESULTS / "modern"
    metrics = table(fld / "metrics.csv")
    pred = table(fld / "later_predictions.csv")
    by_match = table(fld / "match_mse.csv")
    match_mae = {int(r["match_id"]): r for r in table(fld / "match_mae.csv")}
    source = BASE / "decision_pilot/fixed_all_initial_anchors"
    split = read_json(PIPE / "configs/match_split_v1.json")
    early = set(split["development"]["match_ids"])
    later = set(split["validation"]["match_ids"])
    anchors = {r["episode_id"]: r for r in records(source / "initial_anchor_ledger.jsonl.gz")}
    horizons = [
        r
        for r in records(source / "fixed_horizon_ledger.jsonl.gz")
        if r["observation_complete"] and r["horizon_seconds"] == 20
    ]
    actual = {r["episode_id"]: r for r in horizons if r["match_id"] in later}
    training = [
        r["own_nonpenalty_xg"] - r["opponent_nonpenalty_xg"]
        for r in horizons
        if r["match_id"] in early
    ]
    summary = read_json(fld / "summary.json")
    check(
        not early & later and len(training) == summary["population"]["development"]["decisions"],
        "training-only target denominator",
    )
    constants = {"median": statistics.median(training), "mean": statistics.mean(training)}
    for key, value in constants.items():
        close(value, summary["development_constants"][key])
        for r in pred:
            close(value, r[key])
    check(
        {r["episode_id"] for r in pred} == set(actual) and len(pred) == len(actual),
        "TabM fixed-window complete cohort",
    )
    truth = []
    for r in pred:
        rr = actual[r["episode_id"]]
        close(r["forward"], anchors[r["episode_id"]]["treatment"])
        close(rr["own_nonpenalty_xg"] - rr["opponent_nonpenalty_xg"], r["net_npxg_20s"])
        truth.append(float(r["net_npxg_20s"]))
    stats = {}
    maes = {}
    mean_y = statistics.mean(truth)
    sst = sum((v - mean_y) ** 2 for v in truth)
    m_lookup = {int(r["match_id"]): r for r in by_match}
    for row in metrics:
        m = row["model"]
        p = [float(r[m]) for r in pred]
        err = [fit - y for fit, y in zip(p, truth)]
        squared = [e * e for e in err]
        mse = statistics.mean(squared)
        stats[m] = mse
        close(row["mse"], mse)
        maes[m] = statistics.mean(abs(e) for e in err)
        close(row["mae"], maes[m])
        close(row["r2"], 1 - sum(squared) / sst)
        bb = defaultdict(list)
        for r, se in zip(pred, squared):
            bb[int(r["match_id"])].append(se)
        check(set(bb) == set(m_lookup), "match-by-match MSE scope")
        for mid, v in bb.items():
            close(m_lookup[mid][m], statistics.mean(v))
            close(len(v), m_lookup[mid]["decisions"])
            close(match_mae[mid][m], statistics.mean(math.sqrt(se) for se in v))
    for row in metrics:
        name = row["model"]
        close(row["mse_minus_ridge"], stats[name] - stats["ridge"])
        close(row["mse_minus_mean"], stats[name] - stats["mean"])
        close(row["mae_minus_median"], maes[name] - maes["median"])
    for row in table(fld / "mae_by_observed_outcome.csv"):
        by_sign = {
            "nonzero": lambda v: v != 0,
            "zero": lambda v: v == 0,
            "positive": lambda v: v > 0,
            "negative": lambda v: v < 0,
        }
        errors = [
            abs(float(r[row["model"]]) - v)
            for r, v in zip(pred, truth)
            if by_sign[row["outcome"]](v)
        ]
        close(row["decisions"], len(errors))
        close(row["mae"], statistics.mean(errors))
    check(
        summary["metric_references"] == {"mse": "mean", "mae": "median"}
        and min(stats, key=stats.get) == "mean"
        and min(maes, key=maes.get) == "median",
        "loss-specific baseline rankings",
    )
    return {
        "development_decisions": len(training),
        "development_constants": constants,
        "later_decisions": len(actual),
        "later_matches": len(m_lookup),
        "MSE": stats,
        "MAE": maes,
    }


def audit_style_feasibility():
    folder = RESULTS / "style_feasibility"
    summary = read_json(folder / "feasibility.json")
    events = table(folder / "development_episode_features.csv.gz")
    windows = table(folder / "development_team_15minute_networks.csv.gz")
    early = set(read_json(PIPE / "configs/match_split_v1.json")["development"]["match_ids"])
    source = {
        r["episode_id"]: r
        for r in records(BASE / "style_preshot_v2/episode_assignments.jsonl.gz")
        if r["match_id"] in early
    }
    check(
        len(events) == len(source) == len({r["episode_id"] for r in events})
        and {r["episode_id"] for r in events} == set(source),
        "development-only style ledger population",
    )
    for row in events:
        original = source[row["episode_id"]]
        check(
            int(row["match_id"]) == original["match_id"]
            and int(row["squad_id"]) == original["squad_id"]
            and int(row["actions"]) == original["action_count"]
            and row["status"] == original["status"]
            and row["k3"]
            == ("" if original["cluster_label"] is None else str(original["cluster_label"])),
            "original label, action count and fixture",
        )
        pass_components = (
            "strict_edges",
            "strict_outside_same_chain_window",
            "receiver_unknown_or_conflict",
            "observed_opponent",
            "observed_teammate_regain",
        )
        close(row["passes"], sum(int(row[c]) for c in pass_components))
        check(
            0
            <= int(row["rapid_short_pairs"])
            <= int(row["consecutive_strict_short_pairs"])
            <= int(row["consecutive_strict_pass_pairs"]),
            "nested observed pass-pair counts",
        )
    fixtures = {
        r["id"]: {r["homeSquadId"], r["awaySquadId"]}
        for r in read_json(
            RUNTIME
            / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/matches/matches_743.json"
        )
        if r["id"] in early
    }
    expected = {
        (mid, s, p, t) for mid in early for s in fixtures[mid] for p in (1, 2) for t in (0, 15, 30)
    }
    actual = {
        (int(r["match_id"]), int(r["squad_id"]), int(r["period"]), int(r["start_minute_in_half"]))
        for r in windows
    }
    check(
        actual == expected and len(windows) == len(expected),
        "every development team, half, and 15-minute window included exactly once",
    )
    for r in events + windows:
        has_cc = bool(r["directed_cc"])
        has_entropy = bool(r["receiver_entropy_bits"])
        check(
            has_cc == (int(r["cc_defined_nodes"]) > 0)
            and int(r["triangle_observed"]) == int(has_cc and float(r["directed_cc"]) > 0),
            "defined coefficients and triangles",
        )
        if has_cc:
            check(0 <= float(r["directed_cc"]) <= 1, "directed network coefficient")
        check(
            has_entropy == (int(r["strict_edges"]) >= 10 and int(r["senders_ge3_strict"]) >= 2),
            "conditional entropy eligibility",
        )
        if has_entropy:
            check(
                0 <= float(r["receiver_entropy_bits"]) <= math.log2(int(r["nodes"])),
                "conditional entropy in bits",
            )

    def common_metrics(rows, published):
        meters = {
            "n": len(rows),
            "cc_defined": sum(bool(r["directed_cc"]) for r in rows),
            "with_triangle": sum(int(r["triangle_observed"]) for r in rows),
            "entropy_eligible": sum(bool(r["receiver_entropy_bits"]) for r in rows),
            "median_strict": statistics.median(int(r["strict_edges"]) for r in rows),
        }
        for key, value in meters.items():
            close(value, published[key])
        return meters

    episode = common_metrics(events, summary["episode_groups"]["all_development_arrivals"])
    window = common_metrics(windows, summary["window_groups"]["all"])
    close(
        sum(float(r["gap_seconds"]) > 0 for r in windows),
        summary["window_groups"]["all"]["with_any_recorded_video_gap"],
    )
    ptypes = summary["first_arrival_pass_coverage_by_action"].values()
    close(sum(p["passes"] for p in ptypes), sum(int(r["passes"]) for r in events))
    close(
        sum(p["strict_named_receptions"] for p in ptypes),
        sum(int(r["all_strict_passes"]) for r in events),
    )
    same_length = {}
    for label in ("0", "1", "2"):
        group = [r for r in events if r["k3"] == label]
        common_metrics(group, summary["episode_groups"]["C" + label])
        four = [r for r in group if int(r["actions"]) == 4]
        quoted = summary["episode_groups"]["C" + label + "_exact_four_actions"]
        same_length["C" + label] = {
            "arrivals": len(four),
            "with_short_pair": sum(int(r["rapid_short_pairs"]) > 0 for r in four),
            "with_opposite_wing_switch": sum(
                int(r["opposite_wing_30m_attempts"]) > 0 for r in four
            ),
        }
        for key, field in [
            ("arrivals", "n"),
            ("with_short_pair", "episodes_with_fast_short_pair"),
            ("with_opposite_wing_switch", "episodes_with_switch_attempt"),
        ]:
            close(same_length["C" + label][key], quoted[field])
    raw_folder = RUNTIME / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"
    for example in summary["examples"]["quick_chain"]:
        raw = {
            e["id"]: e
            for e in read_json(raw_folder / ("events_" + str(example["match_id"]) + ".json"))
        }
        a, b, c, d = [raw[id_] for id_ in example["event_ids"]]
        check(
            [a["actionType"], b["actionType"], c["actionType"], d["actionType"]]
            == ["PASS", "RECEPTION", "PASS", "RECEPTION"]
            and d["index"] - a["index"] == 3
            and a["index"] < b["index"] < c["index"] < d["index"]
            and a["squadId"] == d["squadId"] == source[example["episode_id"]]["squad_id"]
            and a["action"] == c["action"] == "LOW_PASS"
            and max(a["pass"]["distance"], c["pass"]["distance"]) <= 15,
            "recorded adjacent short ground passes",
        )
        check(
            a["pass"]["receiver"]["playerId"] == b["player"]["id"] == c["player"]["id"]
            and c["pass"]["receiver"]["playerId"] == d["player"]["id"],
            "named receiver identity",
        )
        close(
            c["gameTime"]["gameTimeInSec"] - b["gameTime"]["gameTimeInSec"], example["wait_seconds"]
        )
    return {
        "matches": len(early),
        "development_episodes": episode,
        "team_windows": window,
        "same_four_actions": same_length,
        "raw_short_pass_examples_verified": len(summary["examples"]["quick_chain"]),
    }


def audit_media():
    fld = RESULTS / "media"
    steps = table(fld / "all18_season_waterfall.csv")
    clubs = table(
        ROOT
        / "code/runtime/output/outcome_causal_audit_2026-11-26/team_season_decomposition_nonpenalty_arrival.csv"
    )
    source = {r["squad_id"]: r for r in clubs}
    cols = [
        ("season_npxg_difference", 1),
        ("attack_nonpenalty_goals_minus_xg", 1),
        ("defense_nonpenalty_goals_conceded_minus_xga", -1),
        ("penalty_goal_difference", 1),
        ("own_goal_difference", 1),
    ]
    totals = Counter()
    for r in steps:
        s = r["squad_id"]
        idx = int(r["stage"]) - 1
        col, sign = cols[idx]
        close(r["start_total"], totals[s])
        v = sign * float(source[s][col])
        close(r["contribution"], v)
        totals[s] += v
        close(r["end_total"], totals[s])
    check(len(steps) == 90 and len(totals) == 18, "season scope")
    err = max(abs(v - int(source[s]["goal_difference"])) for s, v in totals.items())
    close(err, 0)
    anim = read_json(fld / "media_audit.json")["animation"]
    traces = anim["traces"]
    check(
        len(traces) == 2 and traces[0]["club_id"] == traces[1]["club_id"], "same-club paired clips"
    )
    for t in traces:
        check(
            [e["event_index"] for e in t["events"]]
            == sorted(set(e["event_index"] for e in t["events"])),
            "raw clip order",
        )
    with Image.open(ROOT / "results/media/heidenheim_low_cross_comparison.gif") as im:
        durations = []
        for i in range(im.n_frames):
            im.seek(i)
            durations.append(im.info["duration"])
        check(
            durations == anim["frame_duration_ms"] and im.size == (1440, 820), "animation readback"
        )
    return {
        "season_goal_differences": 18,
        "max_arithmetic_error": err,
        "animation_frames": len(durations),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "checks/final_upgrade_acceptance.json")
    args = parser.parse_args()
    checks = {}
    errors = {}
    for key, fn in [
        ("temporal_example", audit_temporal_example),
        ("axes", audit_axes),
        ("style_feasibility", audit_style_feasibility),
        ("coverage", audit_coverage),
        ("league", audit_league),
        ("landmark", audit_landmark),
        ("transport", audit_transport),
        ("modern", audit_modern),
        ("media", audit_media),
    ]:
        try:
            checks[key] = fn()
        except (
            ValueError,
            AssertionError,
            OSError,
            KeyError,
            IndexError,
            ZeroDivisionError,
        ) as exc:
            errors[key] = str(exc)
    result = {
        "status": "FAIL" if errors else "PASS",
        "scope": "Independent arithmetic and source/episode joins using frozen results and stored predictions. No model retraining.",
        "checks": checks,
        "errors": errors,
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
