#!/usr/bin/env python3
"""Post hoc uncertainty and match influence for frozen team usage estimates.

No model fitting, mining, vocabulary expansion, cell reselection, or opportunity
outcome selection. Every original team x pattern x split and both denominator
definitions are retained. The ordinary bootstrap reuses the saved paired whole-
match draws. Positive match weights are a separate sensitivity analysis, never
a replacement confidence interval when ordinary resampling loses support.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
SOURCE = BASE / "outputs/opportunity_state_v1"
DEFAULT_OUT = BASE / "outputs/team_usage_stability_v1"
REPS = 1000
POSITIVE_SEED = 2026112512
COHORTS = {
    "observed_use_lower_bound": "direct_standardization_observed_use",
    "whole_episode_known": "direct_standardization_whole_episode_known",
}
CELLS = list(
    itertools.product(("behind", "level", "ahead"), ("0_30", "30_60", "60_plus"), (False, True))
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def save_rows(path, data):
    with Path(path).open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as handle:
            for row in data:
                handle.write(
                    (
                        json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                        + "\n"
                    ).encode()
                )


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cell(row):
    state = row["state"]
    return state["score_state"], state["time_band"], state["is_home"]


def protocol():
    return {
        "version": "team_usage_stability_v1",
        "specified_date": "2026-11-25",
        "status": "POST_HOC_SUPPLEMENT_AFTER_ALL_PRIOR_90_MATCH_RESULTS",
        "question": "Are the already reported standardized team use differences sensitive to whole-match perturbations and individual fixtures?",
        "all_18_teams_all_48_patterns_both_splits_both_denominators": True,
        "point_estimand": "original each-team-vs-other17 score x minute x home/away standardized observed use; 11v11",
        "common_cells": "fixed to each original split/team/cohort table; no support reselection in any replicate",
        "reference_weights": "fixed to original saved common-cell league weights; not reestimated in resampling",
        "ordinary": {
            "replicates": REPS,
            "draws": "reuse original whole_match_bootstrap_weights.npz and original split match order",
            "unit": "one whole match, same weight for both teams and all descendants and both comparator arms",
            "valid": "every original positive-weight cell has positive team AND other17 denominator",
            "invalid": "undefined; never impute zero or drop/reweight cells",
            "quantiles": "2.5/97.5 percentiles conditional on valid replicates; not an unconditional confidence interval if any draws invalid",
            "conventional_percentile_ci95": "provided only if all 1000 replicates valid and original cohort eligible; finite-sample coverage not guaranteed",
            "fragility_flag": "fewer than 95% valid draws; descriptive flag, not a coverage theorem",
        },
        "positive_weight_sensitivity": {
            "replicates": REPS,
            "seed": POSITIVE_SEED,
            "weights": "independent Exp(1) by whole match, row-normalized to mean 1; shared across all teams/patterns/cohorts",
            "support": "all original matches positive; fixed observed common support is preserved",
            "interpretation": "95% positive-weight perturbation range conditional on the observed support; NOT a substitute frequentist CI or a significance test",
        },
        "leave_one_match_out": {
            "universe": "all matches in the original split, remove both teams and all descendants together",
            "support_and_weights": "fixed; undefined deletions retained as loss-of-support cases",
            "outputs": "all deletion estimates, valid count, lost-support match IDs, range, maximum absolute point change and direction retention",
        },
        "minimum_cohort": "reuse original descriptive_interpretation_eligible; no new outcome or interval based selection",
        "no_p_values_no_ranking_no_winner_filter": True,
        "illustrative_rows_fixed_before_new_results": {
            "split": "validation",
            "teams": ["Bayer 04 Leverkusen", "1. FC Heidenheim 1846"],
            "patterns": ["PS-C02", "PS-C06"],
            "reason": "already discussed examples, not selected on new intervals",
        },
        "limits": [
            "matches treated as exchangeable within split; repeated teams and opponent-level dependence beyond a fixture are not modelled",
            "conditional on original observed common cells and original league reference; not uncertainty about an unobserved target population",
            "observed use lower bound remains selectively incomplete; bootstrap does not repair observation gaps",
            "all intervals are marginal descriptive outputs, not simultaneous evidence across 3456 comparisons",
            "no causal route benefit, tactic ranking, full-team-style or training-effect claim",
        ],
    }


def get_counts(episodes, positives, teams, patterns, mids, known):
    """Team x match x cell counts, with one positive indicator per episode."""
    tindex, mindex = {t: i for i, t in enumerate(teams)}, {m: i for i, m in enumerate(mids)}
    cindex = {c: i for i, c in enumerate(CELLS)}
    den = np.zeros((len(teams), len(mids), len(CELLS)), dtype=np.int64)
    num = np.zeros((*den.shape, len(patterns)), dtype=np.int64)
    for row in episodes:
        if row["state"]["manpower_group"] != "11v11" or (
            known and not row["whole_episode_absence_determinable"]
        ):
            continue
        t, m, c = tindex[row["squad_id"]], mindex[row["match_id"]], cindex[cell(row)]
        den[t, m, c] += 1
        eid = row["episode_id"]
        for p, pid in enumerate(patterns):
            num[t, m, c, p] += eid in positives[pid]
    assert (num <= den[..., None]).all()
    return den, num


def weighted_counts(weights, den, num):
    """Avoid dense products for a team's many zero fixture rows."""
    used = np.any(den > 0, axis=1)
    w = weights[:, used]
    bd = w @ den[used]
    bn = (w @ num[used].reshape(int(used.sum()), -1)).reshape(
        len(weights), den.shape[1], num.shape[2]
    )
    return bd, bn


def standardized_arrays(da, na, db, nb, weights):
    """Return valid replicate IDs and all-pattern rates on fixed common cells."""
    valid = np.all(da > 0, axis=1) & np.all(db > 0, axis=1)
    ar = np.einsum("rcp,c->rp", na[valid] / da[valid, :, None], weights) * 100
    br = np.einsum("rcp,c->rp", nb[valid] / db[valid, :, None], weights) * 100
    return valid, ar, br, ar - br


def q95(values):
    return np.quantile(values, [0.025, 0.975], axis=0).T if len(values) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    spec = protocol()
    protocol_path = out / "analysis_protocol.json"
    if protocol_path.exists():
        assert read(protocol_path) == spec, "Protocol differs from saved supplement"
    else:
        write(protocol_path, spec)
    sources = [
        SOURCE / name
        for name in (
            "all_main_arrival_portraits.jsonl.gz",
            "first_completion_opportunity_ledger.jsonl.gz",
            "all18_teams_all48_usage.jsonl.gz",
            "whole_match_bootstrap_weights.npz",
            "execution_contract.json",
        )
    ]
    sources += [
        BASE / "configs/match_split_v1.json",
        BASE / "outputs/joint_pattern_freeze_v2/evidence/display_pattern_registry.json",
    ]
    before = {str(p.relative_to(BASE)): digest(p) for p in sources}
    write(out / "source_bindings.json", before)
    legacy = list(rows(SOURCE / "all18_teams_all48_usage.jsonl.gz"))
    episodes = list(rows(SOURCE / "all_main_arrival_portraits.jsonl.gz"))
    completions = list(rows(SOURCE / "first_completion_opportunity_ledger.jsonl.gz"))
    registry = read(sources[-1])["patterns"]
    patterns = [r["pattern_id"] for r in registry]
    meta = {r["pattern_id"]: r for r in registry}
    alias = {
        r["pattern_id"]: ("AP" if r["method"] == "apriori" else "PS")
        + ("-F" if r["representation"] == "fine6" else "-C")
        + f"{r['frozen_display_rank']:02d}"
        for r in registry
    }
    teams = sorted({r["squad_id"] for r in legacy})
    names = {r["squad_id"]: r["team_name"] for r in legacy}
    old = {(r["split"], r["squad_id"], r["pattern_id"]): r for r in legacy}
    assert len(legacy) == len(old) == 2 * 18 * 48 and len(patterns) == 48 and len(teams) == 18
    split_cfg = read(BASE / "configs/match_split_v1.json")
    source_weights = np.load(SOURCE / "whole_match_bootstrap_weights.npz")
    rng = np.random.default_rng(POSITIVE_SEED)
    results, deletions, positive_weights_saved = [], [], {}
    checks = Counter()
    support_rows = []
    for split in ("development", "validation"):
        eps = [r for r in episodes if r["split"] == split]
        assert len(eps) == (16266 if split == "development" else 6836)
        assert len({r["episode_id"] for r in eps}) == len(eps)
        mids = split_cfg[split]["match_ids"]
        positives = {p: set() for p in patterns}
        for r in completions:
            if r["split"] == split:
                positives[r["pattern_id"]].add(r["episode_id"])
        w = source_weights[split].astype(np.float64)
        assert w.shape == (REPS, len(mids)) and np.all(w.sum(axis=1) == len(mids))
        positive_w = rng.exponential(1.0, size=w.shape)
        positive_w /= positive_w.mean(axis=1, keepdims=True)
        assert (positive_w > 0).all()
        positive_weights_saved[split] = positive_w
        for cohort, original_field in COHORTS.items():
            den, num = get_counts(
                eps, positives, teams, patterns, mids, known=cohort == "whole_episode_known"
            )
            league_den, league_num = den.sum(axis=0), num.sum(axis=0)
            league_d, league_n = weighted_counts(w, league_den, league_num)
            pos_league_d, pos_league_n = weighted_counts(positive_w, league_den, league_num)
            for ti, team in enumerate(teams):
                first = old[split, team, patterns[0]][original_field]
                indices = [i for i, c in enumerate(first["cells"]) if c["included_common_support"]]
                cw = np.array([first["cells"][i]["weight"] for i in indices])
                assert len(cw) > 0 and abs(cw.sum() - 1) < 1e-12
                for i, c in enumerate(first["cells"]):
                    assert CELLS[i] == (c["score_state"], c["time_band"], c["is_home"])
                da, na = den[ti].sum(axis=0), num[ti].sum(axis=0)
                db, nb = league_den.sum(axis=0) - da, league_num.sum(axis=0) - na
                point_a = np.einsum("cp,c->p", na[indices] / da[indices, None], cw) * 100
                point_b = np.einsum("cp,c->p", nb[indices] / db[indices, None], cw) * 100
                point = point_a - point_b
                bd, bn = weighted_counts(w, den[ti], num[ti])
                pd, pn = weighted_counts(positive_w, den[ti], num[ti])
                valid, ba, bb, diff = standardized_arrays(
                    bd[:, indices],
                    bn[:, indices],
                    (league_d - bd)[:, indices],
                    (league_n - bn)[:, indices],
                    cw,
                )
                pvalid, pa, pb, pdiff = standardized_arrays(
                    pd[:, indices],
                    pn[:, indices],
                    (pos_league_d - pd)[:, indices],
                    (pos_league_n - pn)[:, indices],
                    cw,
                )
                assert pvalid.all()
                qa, qb, qd, pqa, pqb, pqd = map(q95, (ba, bb, diff, pa, pb, pdiff))
                ld_a = da[None, :] - den[ti]
                ld_b = db[None, :] - (league_den - den[ti])
                ln_a = na[None, :, :] - num[ti]
                ln_b = nb[None, :, :] - (league_num - num[ti])
                lvalid, la, lb, ldiff = standardized_arrays(
                    ld_a[:, indices], ln_a[:, indices], ld_b[:, indices], ln_b[:, indices], cw
                )
                lost = [m for m, v in zip(mids, lvalid) if not v]
                support_rows.append(
                    {
                        "split": split,
                        "cohort": cohort,
                        "squad_id": team,
                        "team_name": names[team],
                        "shared_cells": len(indices),
                        "reference_coverage": first["reference_coverage"],
                        "ordinary_valid_replicates": int(valid.sum()),
                        "ordinary_total_replicates": REPS,
                        "ordinary_invalid_match_draw_ids": np.flatnonzero(~valid).tolist(),
                        "ordinary_support_fragile_below95pct": bool(valid.mean() < 0.95),
                        "leave_one_out_lost_support_match_ids": lost,
                        "fixed_cells": [first["cells"][i] for i in indices],
                    }
                )
                lfull = np.full((len(mids), len(patterns)), np.nan)
                lfull[lvalid] = ldiff
                for mi, mid in enumerate(mids):
                    deletions.append(
                        {
                            "split": split,
                            "cohort": cohort,
                            "squad_id": team,
                            "removed_match_id": mid,
                            "valid_fixed_common_support": bool(lvalid[mi]),
                            "pattern_order": patterns,
                            "difference_percentage_points": lfull[mi].tolist()
                            if lvalid[mi]
                            else None,
                        }
                    )
                for pi, pid in enumerate(patterns):
                    original = old[split, team, pid][original_field]
                    assert original["shared_cell_count"] == len(indices)
                    for c, saved in zip(original["cells"], first["cells"]):
                        assert (
                            c["weight"] == saved["weight"]
                            and c["included_common_support"] == saved["included_common_support"]
                        )
                    for ci, c in enumerate(original["cells"]):
                        assert c["team_arrivals"] == int(da[ci]) and c["other_arrivals"] == int(
                            db[ci]
                        )
                        assert c["team_positives"] == int(na[ci, pi]) and c[
                            "other_positives"
                        ] == int(nb[ci, pi])
                        checks["original_cell_counts_reproduced"] += 1
                    eligible = original["descriptive_interpretation_eligible"]
                    if eligible:
                        assert abs(point[pi] - original["difference_percentage_points"]) < 1e-10
                        assert abs(point_a[pi] - original["team_standardized_use_per100"]) < 1e-10
                        assert (
                            abs(point_b[pi] - original["other17_standardized_use_per100"]) < 1e-10
                        )
                    checks["original_point_estimate_reproduced"] += 1

                    def qs(q):
                        return q[pi].tolist() if q is not None and eligible else None

                    lvalues = ldiff[:, pi]
                    changed = np.abs(lvalues - point[pi])
                    influence_order = np.argsort(-changed, kind="stable")
                    vmids = np.array(mids)[lvalid]
                    top = (
                        [
                            {
                                "removed_match_id": int(vmids[i]),
                                "difference_pp": float(lvalues[i]),
                                "change_from_full_pp": float(lvalues[i] - point[pi]),
                            }
                            for i in influence_order[:3]
                        ]
                        if eligible
                        else []
                    )
                    status = (
                        "ORIGINAL_COHORT_INELIGIBLE"
                        if not eligible
                        else "ORDINARY_PERCENTILE_ALL_DRAWS_VALID"
                        if valid.all()
                        else "CONDITIONAL_VALID_DRAW_QUANTILES_ONLY"
                    )
                    results.append(
                        {
                            "split": split,
                            "cohort": cohort,
                            "squad_id": team,
                            "team_name": names[team],
                            "pattern_id": pid,
                            "alias": alias[pid],
                            "method": meta[pid]["method"],
                            "representation": meta[pid]["representation"],
                            "interpretation_class": meta[pid]["interpretation_class"],
                            "token_strings": meta[pid]["token_strings"],
                            "original_eligible": eligible,
                            "team_common_arrivals": original["team_common_arrivals"],
                            "team_common_matches": original["team_common_matches"],
                            "reference_coverage": original["reference_coverage"],
                            "team_coverage": original["team_coverage"],
                            "fixed_shared_cell_count": len(indices),
                            "team_standardized_use_per100": original[
                                "team_standardized_use_per100"
                            ],
                            "other17_standardized_use_per100": original[
                                "other17_standardized_use_per100"
                            ],
                            "difference_percentage_points": original[
                                "difference_percentage_points"
                            ],
                            "ordinary_total_replicates": REPS,
                            "ordinary_valid_replicates": int(valid.sum()),
                            "ordinary_valid_fraction": float(valid.mean()),
                            "ordinary_interval_status": status,
                            "ordinary_conditional_valid_q025_q975_pp": qs(qd),
                            "ordinary_percentile_ci95_pp": qs(qd) if valid.all() else None,
                            "ordinary_team_conditional_q025_q975_per100": qs(qa),
                            "ordinary_other17_conditional_q025_q975_per100": qs(qb),
                            "support_fragile_below95pct": bool(valid.mean() < 0.95),
                            "positive_weight_sensitivity_range95_pp": qs(pqd),
                            "positive_weight_team_range95_per100": qs(pqa),
                            "positive_weight_other17_range95_per100": qs(pqb),
                            "positive_weight_interval_is_not_replacement_CI": True,
                            "leave_one_out_total": len(mids),
                            "leave_one_out_valid": int(lvalid.sum()),
                            "leave_one_out_lost_support_match_ids": lost,
                            "leave_one_out_difference_min_max_pp": [
                                float(lvalues.min()),
                                float(lvalues.max()),
                            ]
                            if len(lvalues) and eligible
                            else None,
                            "leave_one_out_max_abs_change_pp": float(changed.max())
                            if len(changed) and eligible
                            else None,
                            "leave_one_out_direction_retained_among_valid": bool(
                                np.all(np.sign(lvalues) == np.sign(point[pi]))
                            )
                            if len(lvalues) and eligible
                            else None,
                            "most_influential_valid_deletions": top,
                            "not_simultaneous_not_causal_not_team_ranking": True,
                        }
                    )
                print(
                    f"stability {split} {cohort} {names[team]}: ordinary valid {int(valid.sum())}/{REPS}; LOMO {int(lvalid.sum())}/{len(mids)}",
                    flush=True,
                )
    np.savez_compressed(out / "positive_whole_match_weights.npz", **positive_weights_saved)
    save_rows(out / "all18_all48_stability.jsonl.gz", results)
    save_rows(out / "all_leave_one_match_out_estimates.jsonl.gz", deletions)
    write(out / "support_retention_by_team_cohort.json", support_rows)
    fields = [
        "split",
        "cohort",
        "squad_id",
        "team_name",
        "alias",
        "pattern_id",
        "method",
        "representation",
        "team_common_arrivals",
        "team_common_matches",
        "reference_coverage",
        "difference_percentage_points",
        "ordinary_valid_replicates",
        "ordinary_valid_fraction",
        "ordinary_interval_status",
        "ordinary_percentile_ci95_pp",
        "ordinary_conditional_valid_q025_q975_pp",
        "positive_weight_sensitivity_range95_pp",
        "leave_one_out_valid",
        "leave_one_out_difference_min_max_pp",
        "leave_one_out_max_abs_change_pp",
        "leave_one_out_direction_retained_among_valid",
    ]
    with (out / "all18_all48_stability.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow(
                {
                    k: json.dumps(row[k], ensure_ascii=False)
                    if isinstance(row[k], (list, dict))
                    else row[k]
                    for k in fields
                }
            )
    after = {str(p.relative_to(BASE)): digest(p) for p in sources}
    assert before == after
    assert len(results) == 2 * 2 * 18 * 48
    focus = [
        r
        for r in results
        if r["split"] == "validation"
        and r["cohort"] == "observed_use_lower_bound"
        and r["alias"] in ("PS-C02", "PS-C06")
        and r["team_name"] in spec["illustrative_rows_fixed_before_new_results"]["teams"]
    ]
    summary = {
        "status": "PASS",
        "supplement_status": spec["status"],
        "rows": len(results),
        "unique_patterns": len(patterns),
        "teams": len(teams),
        "splits": ["development", "validation"],
        "main_arrival_denominators": {"development": 16266, "validation": 6836},
        "original_points_and_all_cell_counts_reproduced": dict(checks),
        "protected_inputs_unchanged": before == after,
        "protocol_sha256": digest(protocol_path),
        "code_sha256": digest(Path(__file__)),
        "ordinary_interval_status_counts": dict(
            Counter(r["ordinary_interval_status"] for r in results)
        ),
        "support_retention_range_by_split_cohort": {
            f"{s}/{c}": [
                min(
                    r["ordinary_valid_fraction"]
                    for r in results
                    if r["split"] == s and r["cohort"] == c
                ),
                max(
                    r["ordinary_valid_fraction"]
                    for r in results
                    if r["split"] == s and r["cohort"] == c
                ),
            ]
            for s in ("development", "validation")
            for c in COHORTS
        },
        "preselected_examples": focus,
        "no_model_refit_no_patterns_selected_no_denominators_changed": True,
    }
    write(out / "analysis_summary.json", summary)
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "status",
                    "rows",
                    "ordinary_interval_status_counts",
                    "support_retention_range_by_split_cohort",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
