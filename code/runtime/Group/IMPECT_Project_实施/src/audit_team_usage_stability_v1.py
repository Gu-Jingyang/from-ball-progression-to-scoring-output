#!/usr/bin/env python3
"""Independent reconstruction of the post hoc team-usage stability supplement.

The production module is deliberately neither imported nor called. All saved
original points/cells and every leave-one-match-out estimate are reconstructed;
bootstrap quantiles are checked for a predeclared diagnostic panel.
"""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
SOURCE = BASE / "outputs/opportunity_state_v1"
OUT = BASE / "outputs/team_usage_stability_v1"
CELL_ORDER = list(
    itertools.product(("behind", "level", "ahead"), ("0_30", "30_60", "60_plus"), (False, True))
)
DENOMINATORS = {
    "observed_use_lower_bound": "direct_standardization_observed_use",
    "whole_episode_known": "direct_standardization_whole_episode_known",
}
# Fixed panel, independent of new interval magnitudes: the four predeclared
# report examples, both denominator definitions, plus named support diagnostics.
FOCUS_TEAMS = {"Bayer 04 Leverkusen", "1. FC Heidenheim 1846"}
REPRESENTATIVE_TEAMS = {"1. FC Köln", "Borussia Dortmund", "FC Bayern München"}
FOCUS_ALIASES = {"PS-C02", "PS-C06"}
REPRESENTATIVE_ALIASES = {"AP-F01", "PS-F02", "PS-C11"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    checks = Counter()
    max_error = 0.0

    def require(ok, label):
        if not bool(ok):
            raise AssertionError(label)
        checks[label] += 1

    def close(actual, expected, label, tolerance=1e-9):
        nonlocal max_error
        a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        require(a.shape == b.shape, label + "_shape")
        error = float(np.max(np.abs(a - b))) if a.size else 0.0
        max_error = max(max_error, error)
        require(np.allclose(a, b, atol=tolerance, rtol=1e-10), label)

    bindings = load(OUT / "source_bindings.json")
    initial = {relative: sha(BASE / relative) for relative in bindings}
    require(initial == bindings, "all_original_input_hashes_match")
    protocol = load(OUT / "analysis_protocol.json")
    require(
        protocol["positive_weight_sensitivity"]["seed"] == 2026112512,
        "positive_seed_fixed_before_audit",
    )
    require(protocol["no_p_values_no_ranking_no_winner_filter"], "no_winner_filter_protocol")

    original = records(SOURCE / "all18_teams_all48_usage.jsonl.gz")
    originals = {(r["split"], r["squad_id"], r["pattern_id"]): r for r in original}
    arrivals = records(SOURCE / "all_main_arrival_portraits.jsonl.gz")
    completions = records(SOURCE / "first_completion_opportunity_ledger.jsonl.gz")
    results = records(OUT / "all18_all48_stability.jsonl.gz")
    result_index = {(r["split"], r["cohort"], r["squad_id"], r["pattern_id"]): r for r in results}
    delete_rows = records(OUT / "all_leave_one_match_out_estimates.jsonl.gz")
    delete_index = {
        (r["split"], r["cohort"], r["squad_id"], r["removed_match_id"]): r for r in delete_rows
    }
    support_rows = load(OUT / "support_retention_by_team_cohort.json")
    support_index = {(r["split"], r["cohort"], r["squad_id"]): r for r in support_rows}
    split_config = load(BASE / "configs/match_split_v1.json")
    registry = load(
        BASE / "outputs/joint_pattern_freeze_v2/evidence/display_pattern_registry.json"
    )["patterns"]
    pattern_order = [r["pattern_id"] for r in registry]
    pattern_index = {p: i for i, p in enumerate(pattern_order)}
    alias = {
        r["pattern_id"]: ("AP" if r["method"] == "apriori" else "PS")
        + ("-F" if r["representation"] == "fine6" else "-C")
        + f"{r['frozen_display_rank']:02d}"
        for r in registry
    }
    teams = sorted({r["squad_id"] for r in arrivals})
    team_names = {r["squad_id"]: r["team_name"] for r in arrivals}
    expected = set(
        itertools.product(("development", "validation"), DENOMINATORS, teams, pattern_order)
    )
    require(
        len(results) == len(result_index) == 3456 and set(result_index) == expected,
        "all_3456_unique_combinations_retained",
    )
    require(len(originals) == len(original) == 1728, "all_original_1728_rows_unique")
    require(len(support_index) == len(support_rows) == 72, "all_72_support_rows_unique")
    require(len(teams) == 18 and len(pattern_order) == 48, "all_teams_patterns_retained")
    positives = defaultdict(set)
    for r in completions:
        positives[r["split"], r["episode_id"]].add(r["pattern_id"])
    ordinary = np.load(SOURCE / "whole_match_bootstrap_weights.npz")
    saved_positive = np.load(OUT / "positive_whole_match_weights.npz")
    rng = np.random.default_rng(2026112512)
    numerical_panel = []
    support_ranges = defaultdict(list)
    eligible_count = 0
    for split in ("development", "validation"):
        mids = split_config[split]["match_ids"]
        mi = {m: i for i, m in enumerate(mids)}
        eps = [r for r in arrivals if r["split"] == split]
        require(
            len(eps) == (16266 if split == "development" else 6836),
            "original_arrival_denominator_unchanged",
        )
        require(len({r["episode_id"] for r in eps}) == len(eps), "unique_arrivals")
        weight = ordinary[split].astype(float)
        require(weight.shape == (1000, len(mids)), "ordinary_weight_dimensions")
        require(np.all(weight.sum(axis=1) == len(mids)), "ordinary_whole_match_draw_totals")
        exp_weight = rng.exponential(size=(1000, len(mids)))
        exp_weight = exp_weight / exp_weight.mean(axis=1)[:, None]
        close(saved_positive[split], exp_weight, "full_positive_weight_seed_reconstruction", 1e-13)
        require(np.all(exp_weight > 0), "positive_whole_match_weights_strictly_positive")
        for cohort, original_field in DENOMINATORS.items():
            # Independent event aggregation, indexed by match and cell first.
            # Each arrival contributes one denominator and at most one positive
            # to each pattern, regardless of multiple matching completions.
            counts = defaultdict(lambda: np.zeros((len(mids), 18, 49), dtype=np.int64))
            for r in eps:
                if r["state"]["manpower_group"] != "11v11":
                    continue
                if cohort == "whole_episode_known" and not r["whole_episode_absence_determinable"]:
                    continue
                c = CELL_ORDER.index(
                    (r["state"]["score_state"], r["state"]["time_band"], r["state"]["is_home"])
                )
                dest = counts[r["squad_id"]][mi[r["match_id"]], c]
                dest[0] += 1
                for pid in positives[split, r["episode_id"]]:
                    dest[pattern_index[pid] + 1] += 1
            league = sum(counts.values())
            for team in teams:
                a, b = counts[team], league - counts[team]
                old0 = originals[split, team, pattern_order[0]][original_field]
                fixed = [i for i, c in enumerate(old0["cells"]) if c["included_common_support"]]
                ref = np.asarray([old0["cells"][i]["weight"] for i in fixed])
                require(np.isclose(ref.sum(), 1), "fixed_original_weights_sum_to_one")
                at, bt = a.sum(axis=0), b.sum(axis=0)
                # Verify common support from reconstructed original arrivals.
                require(
                    fixed == list(np.flatnonzero((at[:, 0] > 0) & (bt[:, 0] > 0))),
                    "original_common_support_reconstructed",
                )
                point_a = (at[fixed, 1:] / at[fixed, 0, None] * ref[:, None]).sum(axis=0) * 100
                point_b = (bt[fixed, 1:] / bt[fixed, 0, None] * ref[:, None]).sum(axis=0) * 100
                point = point_a - point_b
                # Full ordinary support diagnostic uses the same match draw in
                # both arms, rather than separate team/comparator resampling.
                ad = weight @ a[:, fixed, 0]
                bd = weight @ b[:, fixed, 0]
                valid = np.logical_and(ad > 0, bd > 0).all(axis=1)
                supp = support_index[split, cohort, team]
                require(
                    supp["ordinary_valid_replicates"] == int(valid.sum()),
                    "all_support_valid_counts",
                )
                require(
                    supp["ordinary_invalid_match_draw_ids"] == np.flatnonzero(~valid).tolist(),
                    "all_invalid_draw_indices",
                )
                require(
                    supp["ordinary_support_fragile_below95pct"] == bool(valid.mean() < 0.95),
                    "all_support_fragility_labels",
                )
                support_ranges[split + "/" + cohort].append(float(valid.mean()))
                # Reconstruct every deletion directly by subtracting one
                # complete match from both arms and never reselecting cells.
                remaining_a = at[None, fixed, :] - a[:, fixed, :]
                remaining_b = bt[None, fixed, :] - b[:, fixed, :]
                deletion_valid = ((remaining_a[:, :, 0] > 0) & (remaining_b[:, :, 0] > 0)).all(
                    axis=1
                )
                lost = [m for m, yes in zip(mids, deletion_valid) if not yes]
                require(
                    supp["leave_one_out_lost_support_match_ids"] == lost,
                    "all_lomo_support_loss_ids",
                )
                deletion_a = (
                    remaining_a[deletion_valid, :, 1:]
                    / remaining_a[deletion_valid, :, 0, None]
                    * ref[None, :, None]
                ).sum(axis=1) * 100
                deletion_b = (
                    remaining_b[deletion_valid, :, 1:]
                    / remaining_b[deletion_valid, :, 0, None]
                    * ref[None, :, None]
                ).sum(axis=1) * 100
                deletion_d = deletion_a - deletion_b
                deletion_by_match = {
                    m: v for m, v in zip(np.asarray(mids)[deletion_valid], deletion_d)
                }
                for mid, yes in zip(mids, deletion_valid):
                    saved = delete_index[split, cohort, team, mid]
                    require(
                        saved["valid_fixed_common_support"] == bool(yes), "all_lomo_validity_flags"
                    )
                    require(saved["pattern_order"] == pattern_order, "all_lomo_pattern_order")
                    if yes:
                        close(
                            saved["difference_percentage_points"],
                            deletion_by_match[mid],
                            "all_lomo_48_differences",
                        )
                    else:
                        require(
                            saved["difference_percentage_points"] is None,
                            "invalid_lomo_never_imputed",
                        )
                for pi, pid in enumerate(pattern_order):
                    old = originals[split, team, pid][original_field]
                    new = result_index[split, cohort, team, pid]
                    require(new["alias"] == alias[pid], "all_aliases_original_registry")
                    for ci, old_cell in enumerate(old["cells"]):
                        require(
                            (old_cell["score_state"], old_cell["time_band"], old_cell["is_home"])
                            == CELL_ORDER[ci],
                            "all_original_cell_labels",
                        )
                        require(
                            (
                                old_cell["team_arrivals"],
                                old_cell["other_arrivals"],
                                old_cell["team_positives"],
                                old_cell["other_positives"],
                            )
                            == (
                                int(at[ci, 0]),
                                int(bt[ci, 0]),
                                int(at[ci, pi + 1]),
                                int(bt[ci, pi + 1]),
                            ),
                            "all_original_cell_counts",
                        )
                        require(
                            old_cell["weight"] == old0["cells"][ci]["weight"]
                            and old_cell["included_common_support"]
                            == old0["cells"][ci]["included_common_support"],
                            "all_patterns_same_fixed_support_weights",
                        )
                    require(
                        new["original_eligible"] == old["descriptive_interpretation_eligible"],
                        "original_eligibility_retained",
                    )
                    if new["original_eligible"]:
                        eligible_count += 1
                        close(
                            [
                                new["team_standardized_use_per100"],
                                new["other17_standardized_use_per100"],
                                new["difference_percentage_points"],
                            ],
                            [point_a[pi], point_b[pi], point[pi]],
                            "all_original_standardized_points",
                        )
                        close(
                            [
                                old["team_standardized_use_per100"],
                                old["other17_standardized_use_per100"],
                                old["difference_percentage_points"],
                            ],
                            [point_a[pi], point_b[pi], point[pi]],
                            "original_point_source_agreement",
                        )
                    else:
                        require(
                            all(
                                new[k] is None
                                for k in (
                                    "difference_percentage_points",
                                    "ordinary_conditional_valid_q025_q975_pp",
                                    "positive_weight_sensitivity_range95_pp",
                                )
                            ),
                            "ineligible_rows_remain_uninterpreted",
                        )
                    require(
                        new["ordinary_valid_replicates"] == int(valid.sum())
                        and new["ordinary_total_replicates"] == 1000
                        and new["ordinary_valid_fraction"] == float(valid.mean()),
                        "all_row_ordinary_validity",
                    )
                    require(
                        new["ordinary_percentile_ci95_pp"] is None if not valid.all() else True,
                        "no_unconditional_CI_for_invalid_draws",
                    )
                    expected_status = (
                        "ORIGINAL_COHORT_INELIGIBLE"
                        if not new["original_eligible"]
                        else (
                            "ORDINARY_PERCENTILE_ALL_DRAWS_VALID"
                            if valid.all()
                            else "CONDITIONAL_VALID_DRAW_QUANTILES_ONLY"
                        )
                    )
                    require(
                        new["ordinary_interval_status"] == expected_status, "all_interval_labels"
                    )
                    require(
                        new["positive_weight_interval_is_not_replacement_CI"]
                        and new["not_simultaneous_not_causal_not_team_ranking"],
                        "all_interpretation_restrictions",
                    )
                    require(
                        new["leave_one_out_total"] == len(mids)
                        and new["leave_one_out_valid"] == int(deletion_valid.sum())
                        and new["leave_one_out_lost_support_match_ids"] == lost,
                        "all_lomo_summary_counts",
                    )
                    if new["original_eligible"]:
                        d = deletion_d[:, pi]
                        close(
                            new["leave_one_out_difference_min_max_pp"],
                            [d.min(), d.max()],
                            "all_lomo_ranges",
                        )
                        close(
                            new["leave_one_out_max_abs_change_pp"],
                            np.max(np.abs(d - point[pi])),
                            "all_lomo_max_influence",
                        )
                        require(
                            new["leave_one_out_direction_retained_among_valid"]
                            == bool(np.all(np.sign(d) == np.sign(point[pi]))),
                            "all_lomo_direction_flags",
                        )
                    panel = (team_names[team] in FOCUS_TEAMS and alias[pid] in FOCUS_ALIASES) or (
                        team_names[team] in REPRESENTATIVE_TEAMS
                        and alias[pid] in REPRESENTATIVE_ALIASES
                    )
                    if not panel or not new["original_eligible"]:
                        continue
                    # Independent scalar-pattern arithmetic for saved quantiles.
                    qa = (weight[valid] @ a[:, fixed, pi + 1] / ad[valid] * ref).sum(axis=1) * 100
                    qb = (weight[valid] @ b[:, fixed, pi + 1] / bd[valid] * ref).sum(axis=1) * 100
                    da = exp_weight @ a[:, fixed, 0]
                    db = exp_weight @ b[:, fixed, 0]
                    pa = (exp_weight @ a[:, fixed, pi + 1] / da * ref).sum(axis=1) * 100
                    pb = (exp_weight @ b[:, fixed, pi + 1] / db * ref).sum(axis=1) * 100
                    for field, values in (
                        ("ordinary_conditional_valid_q025_q975_pp", qa - qb),
                        ("ordinary_team_conditional_q025_q975_per100", qa),
                        ("ordinary_other17_conditional_q025_q975_per100", qb),
                        ("positive_weight_sensitivity_range95_pp", pa - pb),
                        ("positive_weight_team_range95_per100", pa),
                        ("positive_weight_other17_range95_per100", pb),
                    ):
                        close(new[field], np.percentile(values, [2.5, 97.5]), "panel_" + field)
                    numerical_panel.append(
                        {
                            "split": split,
                            "cohort": cohort,
                            "team_name": team_names[team],
                            "alias": alias[pid],
                            "ordinary_valid": int(valid.sum()),
                        }
                    )
    expected_deletions = (216 + 90) * 2 * 18
    require(
        len(delete_rows) == len(delete_index) == expected_deletions,
        "all_11016_deletion_rows_retained",
    )
    final = {relative: sha(BASE / relative) for relative in bindings}
    require(final == initial == bindings, "protected_input_hashes_unchanged_after_audit")
    summary = load(OUT / "analysis_summary.json")
    require(
        summary["code_sha256"] == sha(BASE / "src/analyze_team_usage_stability_v1.py"),
        "production_script_hash",
    )
    require(
        summary["protocol_sha256"] == sha(OUT / "analysis_protocol.json"),
        "production_protocol_hash",
    )
    result = {
        "status": "PASS",
        "audit": "Independent reconstruction; production module not imported",
        "rows": 3456,
        "eligible_rows": eligible_count,
        "checks": dict(checks),
        "check_total": sum(checks.values()),
        "maximum_numerical_absolute_error": max_error,
        "quantile_panel_rows": len(numerical_panel),
        "quantile_panel": numerical_panel,
        "full_lomo_rows_checked": len(delete_rows),
        "protected_input_hashes_checked": len(bindings),
        "support_ranges": {k: [min(v), max(v)] for k, v in support_ranges.items()},
        "boundaries": [
            "All original points/cell counts, every ordinary validity mask, positive weight matrix and all LOMO values were independently reconstructed.",
            "Bootstrap output quantiles independently recomputed for the fixed 52-row panel rather than all 3456 rows.",
            "This verifies saved arithmetic and labels; it does not assert nominal confidence coverage or repair sparse observed support.",
            "Paired match weights preserve both teams within a fixture, but do not model residual repeated-team or opponent dependence across fixtures.",
            "All rows retain conditional interval language; no route superiority, causal effect, complete style or simultaneous inference is established.",
        ],
        "source_bindings": initial,
        "audit_code_sha256": sha(Path(__file__)),
    }
    (OUT / "independent_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "status",
                    "rows",
                    "check_total",
                    "quantile_panel_rows",
                    "full_lomo_rows_checked",
                    "maximum_numerical_absolute_error",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
