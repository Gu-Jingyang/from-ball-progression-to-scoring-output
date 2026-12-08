"""Independent arithmetic and linkage acceptance; no model fitting or re-selection."""

from pathlib import Path
from collections import defaultdict
import gzip
import json
import math

PACKAGE = Path(__file__).resolve().parents[2]
ROOT = PACKAGE / "code/runtime"
BASE = ROOT / "output/football_value_redesign_2026-11-26"
CHECKS = PACKAGE / "checks"
CHECKS.mkdir(exist_ok=True)


def read(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def load(path):
    return json.loads(path.read_text())


def close(a, b, label, tolerance=1e-9):
    assert math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance), (label, a, b)


def mean(values):
    values = list(values)
    return sum(values) / len(values)


anchors = {
    r["episode_id"]: r
    for r in read(BASE / "decision_pilot/fixed_all_initial_anchors/initial_anchor_ledger.jsonl.gz")
}
fixed = {
    (r["episode_id"], r["horizon_seconds"]): r
    for r in read(BASE / "decision_pilot/fixed_all_initial_anchors/fixed_horizon_ledger.jsonl.gz")
}
oof = read(BASE / "team_context_v3/crossfitted_episode_ledger.jsonl.gz")
res = load(BASE / "team_context_v3/results.json")
assert len(oof) == len({(r["episode_id"], r["horizon_seconds"]) for r in oof}) == 6784
checks = {"initial_anchors": len(anchors), "oof_observations": len(oof), "horizons": {}}
for horizon in (20, 15):
    rr = [r for r in oof if r["horizon_seconds"] == horizon]
    folds_by_match = defaultdict(set)
    for r in rr:
        eid = r["episode_id"]
        source = fixed[eid, horizon]
        assert source["observation_complete"]
        assert r["treatment"] == anchors[eid]["treatment"]
        assert r["match_id"] == anchors[eid]["match_id"]
        folds_by_match[r["match_id"]].add(r["fold"])
        z, e = r["treatment"], r["propensity_oof"]
        assert r["common_support"] == (0.1 <= e <= 0.9)
        for outcome in ("own_nonpenalty_xg", "net_nonpenalty_xg"):
            y = r[outcome]
            close(y, source[outcome], "fixed-outcome membership")
            m0, m1 = r[outcome + "_m0_oof"], r[outcome + "_m1_oof"]
            phi = m1 - m0 + z / e * (y - m1) - (1 - z) / (1 - e) * (y - m0)
            close(phi, r[outcome + "_AIPW_score"], "independent AIPW score")
    assert all(len(folds) == 1 for folds in folds_by_match.values())
    kept = [r for r in rr if r["common_support"]]
    h = res["horizons"][str(horizon)]
    assert len(rr) == h["n_observable"] and len(kept) == h["n_common_support"]
    for outcome in ("own_nonpenalty_xg", "net_nonpenalty_xg"):
        estimate = 100 * mean(r[outcome + "_AIPW_score"] for r in kept)
        close(estimate, h["outcomes"][outcome]["AIPW_ATE_per100"], "overall AIPW estimate")
    checks["horizons"][str(horizon)] = {
        "observable": len(rr),
        "common_support": len(kept),
        "whole_match_fold_disjoint": True,
    }

contexts = read(BASE / "team_style_benchmark_v3/context_outcome_ledger.jsonl.gz")
outcomes = {
    r["episode_id"]: r
    for r in read(
        ROOT
        / "output/outcome_causal_audit_2026-11-26/style_preshot_v2_outcomes/style_outcome_episode_ledger.jsonl.gz"
    )
}
labels = {r["episode_id"]: r for r in read(BASE / "style_preshot_v2/episode_assignments.jsonl.gz")}
assert len(contexts) == len({r["episode_id"] for r in contexts}) == 14112
for r in contexts:
    source = outcomes[r["episode_id"]]
    assert (
        r["style"] == "C" + str(labels[r["episode_id"]]["cluster_label"]) == source["style_group"]
    )
    assert source["first_shot_assessable"] and not source["penalty_anchor"]
    assert r["shot"] == source["first_shot_np"]
    close(r["npxg"], source["first_shot_npxg"], "first-shot outcome linkage")
benchmarks = load(BASE / "team_style_benchmark_v3/all18_style_context_benchmarks.json")
protocol = load(BASE / "team_style_benchmark_v3/protocol_before_outcome_join.json")
benchmark_checks = 0
for branch in protocol["sensitivity"]:
    fields = branch["fields"]
    cells = defaultdict(list)
    for r in contexts:
        cells[(r["style"], tuple(r[f] for f in fields))].append(r)
    for b in (r for r in benchmarks if r["branch"] == branch["name"]):
        team, style = b["squad_id"], b["style"]
        own = [r for r in contexts if r["squad_id"] == team and r["style"] == style]
        own_cells = defaultdict(list)
        for r in own:
            own_cells[tuple(r[f] for f in fields)].append(r)
        matched, exp_shots, exp_xg = [], 0.0, 0.0
        for key, target in own_cells.items():
            reference = [r for r in cells[style, key] if r["squad_id"] != team]
            if (
                len(reference) < branch["min_reference_arrivals"]
                or len({r["match_id"] for r in reference}) < 8
                or len({r["squad_id"] for r in reference}) < 4
            ):
                continue
            matched.extend(target)
            exp_shots += len(target) * mean(r["shot"] for r in reference)
            exp_xg += len(target) * mean(r["npxg"] for r in reference)
        n = len(matched)
        assert len(own) == b["all_style_arrivals"]
        close(n / len(own), b["supported_fraction"], "support fraction")
        if not n:
            assert b["support_status"] == "NO_SUPPORT"
            continue
        close(n, b["matched_arrivals"], "matched denominator")
        obs_shots = sum(r["shot"] for r in matched)
        obs_xg = sum(r["npxg"] for r in matched)
        close(obs_shots / n, b["observed_first_shot_rate"], "observed shot rate")
        close(exp_shots / n, b["benchmark_first_shot_rate"], "standardized shot rate")
        close(100 * obs_xg / n, b["observed_first_npxg_per100"], "observed yield")
        close(100 * exp_xg / n, b["benchmark_first_npxg_per100"], "standardized yield")
        close(
            b["shot_frequency_component_per100"] + b["shot_quality_component_per100"],
            b["first_npxg_per100_delta"],
            "exact quantity-quality accounting",
        )
        benchmark_checks += 1
checks["style_context"] = {
    "frozen_labels_linked": len(contexts),
    "all_branches_recomputed": benchmark_checks,
    "own_team_excluded": True,
    "matched_denominators_equal": True,
}

cross = read(BASE / "football_mechanisms_v3/C2_cross_type_all_entry_ledger.jsonl.gz")
cross_profile = load(BASE / "football_mechanisms_v3/C2_cross_type_all_entry_profile.json")
assert len(cross) == len({r["episode_id"] for r in cross}) == 3689
for r in cross:
    assert outcomes[r["episode_id"]]["style_group"] == "C2"
    lo, hi = r["observed_low_cross_count"] > 0, r["observed_high_cross_count"] > 0
    group = (
        "BOTH" if lo and hi else ("LOW_ONLY" if lo else ("HIGH_ONLY" if hi else "NEITHER_RECORDED"))
    )
    assert group == r["observed_preshot_cross_group"]
    source = outcomes[r["episode_id"]]
    assert r["first_shot_np"] == source["first_shot_np"]
    close(r["first_shot_npxg"], source["first_shot_npxg"], "cross group first-shot linkage")
for p in cross_profile:
    rr = [
        r
        for r in cross
        if (p["squad_id"] == "league" or str(r["squad_id"]) == p["squad_id"])
        and (p["split"] == "season" or r["split"] == p["split"])
        and r["observed_preshot_cross_group"] == p["observed_preshot_cross_group"]
    ]
    assert len(rr) == p["entries"]
    assert sum(r["first_shot_np"] for r in rr) == p["first_np_shots"]
    close(sum(r["first_shot_npxg"] for r in rr), p["first_npxg"], "cross group xG total")
    assert sum(r["first_np_box_foot_shot"] for r in rr) == p["first_np_box_foot_shots"]
checks["cross_type_mechanism"] = {
    "all_C2_entries": len(cross),
    "mutually_exclusive_groups": 4,
    "profile_rows_recomputed": len(cross_profile),
    "all_first_shot_results_known": all(r["first_shot_assessable"] for r in cross),
    "causal_comparison": False,
}

season = load(
    ROOT
    / "output/outcome_causal_audit_2026-11-26/team_season_decomposition_nonpenalty_arrival.json"
)
assert len(season) == 18
accounting = []
for r in season:
    parts = [
        r["season_npxg_difference"],
        r["attack_nonpenalty_goals_minus_xg"],
        -r["defense_nonpenalty_goals_conceded_minus_xga"],
        r["penalty_goal_difference"],
        r["own_goal_difference"],
    ]
    close(sum(parts), r["goal_difference"], "season goal difference accounting")
    close(
        r["complete_nonpenalty_anchor_shots_per100"]
        * r["complete_nonpenalty_anchor_mean_npxg_per_shot"],
        r["complete_nonpenalty_anchor_npxg_per100"],
        "quantity times quality",
    )
    accounting.append(
        {
            "squad_id": r["squad_id"],
            "team_name": r["team_name"],
            "points": r["points"],
            "actual_goal_difference": r["goal_difference"],
            "nonpenalty_chance_balance": parts[0],
            "own_finishing_residual": parts[1],
            "opponent_finishing_residual_contribution": parts[2],
            "penalty_goal_balance": parts[3],
            "own_goal_balance": parts[4],
            "identity_error": sum(parts) - r["goal_difference"],
        }
    )
(CHECKS / "season_result_bridge_v3.recomputed.json").write_text(
    json.dumps(
        {
            "identity": "GD = (NPxG-NPxGA)+(NPG-NPxG)-(NPGA-NPxGA)+penaltyGD+ownGoalGD",
            "interpretation": "exact descriptive goal accounting; does not turn residuals into player ability or recover match-by-match points",
            "teams": accounting,
        },
        ensure_ascii=False,
        indent=2,
    )
    + "\n"
)
checks["season_accounting"] = {
    "teams": len(season),
    "quantity_quality_identity": True,
    "goal_difference_identity": True,
}
checks["status"] = "PASS"
checks["scope"] = (
    "independent arithmetic, denominators, frozen-label/outcome linkage and whole-match fold assignment; not identification assumptions or representation uncertainty"
)
(CHECKS / "independent_football_value_v3_acceptance.json").write_text(
    json.dumps(checks, ensure_ascii=False, indent=2) + "\n"
)
print(json.dumps(checks, ensure_ascii=False, indent=2))
