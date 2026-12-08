"""Shared-initial-decision observational comparison, with held-out-match nuisances.

The effect estimates are causal candidates under stated identification assumptions.
Neither cross-fitting nor excellent measured balance observes missing football options.
"""

from pathlib import Path
from collections import Counter
import csv
import gzip
import hashlib
import json
import time
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
ROOT = BASE.parents[1]
SOURCE = BASE / "decision_pilot/fixed_all_initial_anchors"
OLDPROTO = json.loads((BASE / "decision_pilot/protocol.json").read_text())
NUM, CAT = OLDPROTO["numeric_covariates"], OLDPROTO["categorical_covariates"]


def jl(p):
    with gzip.open(p, "rt") as f:
        return [json.loads(x) for x in f]


def save(name, x):
    (OUT / name).write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def csvsave(name, rows):
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open("w") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)


anchors = jl(SOURCE / "initial_anchor_ledger.jsonl.gz")
assert len(anchors) == 3531 == len({r["episode_id"] for r in anchors})
protocol = {
    "date": "2026-11-26",
    "status": "specified after reading covariate distributions, before this script reads fixed-window outcomes",
    "population": "3531 identifiable 11v11 first-FT ground-pass initial decisions, not selected on natural episode completeness or reception",
    "treatment": "FORWARD vs LATERAL at same recorded initial action START",
    "horizons": {
        "primary_seconds": 20,
        "sensitivity_seconds": 15,
        "selection": "both always reported, no result-driven window choice",
    },
    "outcomes": ["own_nonpenalty_xg", "net_nonpenalty_xg"],
    "observability": "only each fixed window observation_complete; unknown outcomes not zero-filled",
    "numeric_covariates": NUM,
    "categorical_covariates": CAT,
    "covariate_timing": "start context and reconstructed prior game state; provider pressure/distance are at-event descriptors, not independently confirmed pre-execution measures",
    "excluded": [
        "full realized process class",
        "action endpoint",
        "receipt result",
        "whole path duration",
        "later geometry",
        "shot quality",
        "final score",
    ],
    "cross_fit": {
        "folds": 5,
        "group": "whole match, GroupKFold",
        "transform": "numeric median imputer+indicator and scaler, categorical onehot unknown preserved; fit on training fold only",
    },
    "propensity": {
        "model": "L2 logistic",
        "C": 1,
        "max_iter": 1000,
        "tol": 1e-7,
        "common_support": [0.10, 0.90],
    },
    "outcome_advanced": {
        "model": "treatment-specific HistGradientBoostingRegressor",
        "loss": "squared_error",
        "max_iter": 120,
        "learning_rate": 0.05,
        "max_leaf_nodes": 8,
        "max_depth": 3,
        "min_samples_leaf": 50,
        "l2_regularization": 10,
        "early_stopping": False,
        "random_state": 23,
        "own_nonnegative_prediction": "clip own xG predictions at0 before evaluation and AIPW; net unclipped",
    },
    "prediction_baselines": [
        "training mean",
        "ridge alpha10 using same context plus actual action",
    ],
    "effect_baselines": [
        "raw observed difference",
        "original full-cohort overlap-weighted ATO baseline",
        "crossfitted propensity IPW Hajek ATE baseline",
    ],
    "advanced_effect": "AIPW average effect over fixed-window observed common-support initial cohort, using OOF e and treatment-specific OOF m0,m1",
    "estimand_caution": "Original overlap weighting targets ATO; AIPW here targets ATE in the retained cohort. Their differences are not predictive/model wins. IPW ATE is supplied for a same-population comparison.",
    "subgroups": {
        "all18teams": "report every team, do not select by effect",
        "pressure": "LOW_0_20 / MEDIUM_30_40 / HIGH_50_80 from all observed raw values",
        "lanes": "WING(left/right wing) vs INNER(center+halfspaces)",
        "score": "level/leading/trailing; marginal comparisons, not a joint grid",
        "origin": "both provider source categories; marginal comparisons",
    },
    "subgroup_support_gate": {
        "minimum_n": 80,
        "minimum_each_action_n": 30,
        "minimum_matches": 15,
        "minimum_each_action_positive_own_outcomes": 5,
        "minimum_IPW_ESS_each": 20,
        "subgroup_model": "pooled crossfitted nuisance functions with team/context covariates, no separate per-team fitted model",
        "positive_outcome_gate_interpretation": "precision/outcome-sparsity audit, not treatment positivity",
        "local_balance_audit": "report unweighted and IPW-weighted max absolute SMD in each predefined subgroup; never use it to select positive effects",
    },
    "uncertainty": {
        "method": "1000 whole-match bootstrap multiplicity weights applied to fixed OOF AIPW scores, ratio by subgroup counts",
        "seed": 2026112613,
        "nuisance_refit": False,
        "interpretation": "conditional score bootstrap; not full retraining or model-selection uncertainty; all rows within a match move together",
    },
    "bias_threshold": "report absolute additive residual bias per100 needed to erase point estimate and to move a sign-supported interval to0; descriptive scale only, not a formal omitted-confounder robustness value",
    "causal_assumptions": [
        "both choices actually executable in comparable recorded states",
        "no important unmeasured common causes after adjustment",
        "action consistency",
        "positivity/common support",
        "adequate models/observability",
        "no relevant interference beyond captured state",
    ],
    "known_unmeasured": [
        "off-ball receivers and available lanes",
        "full defensive block",
        "body orientation",
        "player execution ability and coach instruction",
    ],
    "confirmatory_status": "new post hoc extension, original90 already used; no new untouched holdout",
    "no_hyperparameter_search": True,
    "inputs_sha256": {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            SOURCE / "initial_anchor_ledger.jsonl.gz",
            SOURCE / "fixed_horizon_ledger.jsonl.gz",
        ]
    },
}
save("protocol_before_fit.json", protocol)
fixed = jl(SOURCE / "fixed_horizon_ledger.jsonl.gz")
allx = np.array([[r[k] for k in NUM + CAT] for r in anchors], dtype=object)
allz = np.array([r["treatment"] for r in anchors])
allmatch = np.array([r["match_id"] for r in anchors])
old = json.loads((SOURCE / "fixed_horizon_results.json").read_text())
teamrows = json.loads(
    (
        ROOT
        / "output/outcome_causal_audit_2026-11-26/team_season_decomposition_nonpenalty_arrival.json"
    ).read_text()
)
teamnames = {str(r["squad_id"]): r["team_name"] for r in teamrows}


def preprocessor():
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                list(range(len(NUM))),
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(range(len(NUM), len(NUM) + len(CAT))),
            ),
        ],
        sparse_threshold=0,
    )


def hgb():
    return HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=120,
        learning_rate=0.05,
        max_leaf_nodes=8,
        max_depth=3,
        min_samples_leaf=50,
        l2_regularization=10,
        early_stopping=False,
        random_state=23,
    )


def metrics(y, p):
    return {
        "MSE": float(mean_squared_error(y, p)),
        "MAE": float(mean_absolute_error(y, p)),
        "R2": float(r2_score(y, p)),
    }


def smd(x, z, w):
    means = []
    vars = []
    for t in (0, 1):
        xx = x[z == t]
        ww = w[z == t]
        means.append(np.average(xx, axis=0, weights=ww))
        vars.append(xx.var(axis=0))
    den = np.sqrt((vars[0] + vars[1]) / 2)
    values = np.divide(means[1] - means[0], den, out=np.zeros_like(den), where=den > 1e-12)
    return {
        "max_abs_SMD": float(abs(values).max()),
        "encoded_features_SMD_above_point1": int((abs(values) > 0.1).sum()),
    }


summary = {
    "protocol": "protocol_before_fit.json",
    "n_initial_anchors": len(anchors),
    "horizons": {},
    "models_selected_using_outcomes": False,
}
subgroup_rows = []
prediction_rows = []
ledger = []
bootrows = []
start = time.monotonic()
for horizon in (20, 15):
    wrows = sorted(
        [r for r in fixed if r["horizon_seconds"] == horizon], key=lambda r: r["row_index"]
    )
    assert [r["row_index"] for r in wrows] == list(range(len(anchors)))
    original_ids = np.flatnonzero([r["observation_complete"] for r in wrows])
    rr = [anchors[i] for i in original_ids]
    xx = allx[original_ids]
    z = allz[original_ids]
    match = allmatch[original_ids]
    yy = {k: np.array([wrows[i][k] for i in original_ids], float) for k in protocol["outcomes"]}
    n = len(rr)
    foldids = np.full(n, -1, int)
    e = np.zeros(n)
    prediction = {
        k: {
            "training_mean": np.zeros(n),
            "ridge_context_plus_action": np.zeros(n),
            "HGB_tlearner_context_plus_action": np.zeros(n),
            "m0": np.zeros(n),
            "m1": np.zeros(n),
        }
        for k in yy
    }
    fold_metrics = []
    foldchecks = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=5).split(xx, z, match)):
        assert not set(match[tr]) & set(match[te])
        pre = preprocessor()
        xtr = pre.fit_transform(xx[tr])
        xte = pre.transform(xx[te])
        foldids[te] = fold
        prop = LogisticRegression(C=1, max_iter=1000, tol=1e-7).fit(xtr, z[tr])
        e[te] = prop.predict_proba(xte)[:, 1]
        foldchecks.append(
            {
                "fold": fold,
                "train_n": len(tr),
                "test_n": len(te),
                "train_matches": len(set(match[tr])),
                "test_matches": len(set(match[te])),
                "match_overlap": 0,
                "encoded_features": xtr.shape[1],
            }
        )
        for key, y in yy.items():
            pred = prediction[key]
            pred["training_mean"][te] = y[tr].mean()
            ridge = Ridge(alpha=10).fit(np.column_stack([xtr, z[tr]]), y[tr])
            rp = ridge.predict(np.column_stack([xte, z[te]]))
            if key == "own_nonpenalty_xg":
                rp = np.maximum(rp, 0)
            pred["ridge_context_plus_action"][te] = rp
            for t in (0, 1):
                tm = hgb().fit(xtr[z[tr] == t], y[tr][z[tr] == t])
                tp = tm.predict(xte)
                if key == "own_nonpenalty_xg":
                    tp = np.maximum(tp, 0)
                pred["m" + str(t)][te] = tp
            pred["HGB_tlearner_context_plus_action"][te] = np.where(
                z[te] == 1, pred["m1"][te], pred["m0"][te]
            )
            for name in (
                "training_mean",
                "ridge_context_plus_action",
                "HGB_tlearner_context_plus_action",
            ):
                fold_metrics.append(
                    {
                        "horizon_seconds": horizon,
                        "outcome": key,
                        "fold": fold,
                        "model": name,
                        "n": len(te),
                        **metrics(y[te], pred[name][te]),
                    }
                )
    assert (foldids >= 0).all()
    keep = (e >= 0.1) & (e <= 0.9)
    xr = preprocessor().fit_transform(xx)
    overlap = np.where(z == 1, 1 - e, e) * keep
    ipw = np.where(z == 1, 1 / e, 1 / (1 - e)) * keep
    balance = {
        "unweighted": smd(xr, z, np.ones(n)),
        "crossfitted_overlap": smd(xr, z, overlap),
        "crossfitted_ipw": smd(xr, z, ipw),
    }
    phi = {}
    outcome_summary = {}
    for key, y in yy.items():
        p = prediction[key]
        phi[key] = p["m1"] - p["m0"] + z / e * (y - p["m1"]) - (1 - z) / (1 - e) * (y - p["m0"])
        for name in (
            "training_mean",
            "ridge_context_plus_action",
            "HGB_tlearner_context_plus_action",
        ):
            prediction_rows.append(
                {
                    "horizon_seconds": horizon,
                    "outcome": key,
                    "model": name,
                    "n": n,
                    **metrics(y, p[name]),
                }
            )
        raw = float(y[z == 1].mean() - y[z == 0].mean())
        ato = float(
            np.average(y[z == 1], weights=overlap[z == 1])
            - np.average(y[z == 0], weights=overlap[z == 0])
        )
        hajek = float(
            np.average(y[z == 1], weights=ipw[z == 1]) - np.average(y[z == 0], weights=ipw[z == 0])
        )
        outcome_summary[key] = {
            "raw_observed_difference_per100": raw * 100,
            "crossfitted_overlap_ATO_per100": ato * 100,
            "IPW_Hajek_ATE_per100": hajek * 100,
            "AIPW_ATE_per100": float(phi[key][keep].mean() * 100),
            "prediction_metrics": {
                name: metrics(y, p[name])
                for name in (
                    "training_mean",
                    "ridge_context_plus_action",
                    "HGB_tlearner_context_plus_action",
                )
            },
        }
    # Marginal subgroup definitions were fixed before reading outcomes above.
    masks = [("overall", "all", "All retained initial contexts", np.ones(n, bool))]
    for sid in sorted(teamnames, key=int):
        masks.append(("team", sid, teamnames[sid], np.array([r["team"] == sid for r in rr])))
    pressure = np.array([float(r["pressure"]) for r in rr])
    masks.extend(
        [
            ("pressure", "LOW_0_20", "Pressure0–20", pressure <= 20),
            ("pressure", "MEDIUM_30_40", "Pressure30–40", (pressure >= 30) & (pressure <= 40)),
            ("pressure", "HIGH_50_80", "Pressure50–80", pressure >= 50),
        ]
    )
    wing = np.array([r["start_lane"] in ("LEFT_WING", "RIGHT_WING") for r in rr])
    masks.extend(
        [
            ("lane", "WING", "Wide origin", wing),
            ("lane", "INNER", "Centre and halfspace origin", ~wing),
        ]
    )
    for state in ("level", "leading", "trailing"):
        masks.append(("score", state, state, np.array([r["score_state"] == state for r in rr])))
    for source in ("OBSERVED_PROGRESSION_FROM_OUTSIDE", "RESTART_ORIGIN_CONTINUATION"):
        masks.append(("source", source, source, np.array([r["source"] == source for r in rr])))
    matches = np.unique(match)
    gindex = np.searchsorted(matches, match)
    rng = np.random.default_rng(2026112613)
    multiplicities = np.stack(
        [
            np.bincount(rng.integers(0, len(matches), len(matches)), minlength=len(matches))
            for _ in range(1000)
        ]
    )
    sample_weights = multiplicities[:, gindex]
    for family, code, label, mask in masks:
        raw_mask = mask.copy()
        mask = mask & keep
        sizes = [int((mask & (z == t)).sum()) for t in (0, 1)]
        pos = [int((mask & (z == t) & (yy["own_nonpenalty_xg"] > 0)).sum()) for t in (0, 1)]
        ess = [
            float(ipw[mask & (z == t)].sum() ** 2 / np.square(ipw[mask & (z == t)]).sum())
            if sizes[t]
            else 0
            for t in (0, 1)
        ]
        reasons = []
        if mask.sum() < 80:
            reasons.append("N_LT80")
        if min(sizes) < 30:
            reasons.append("ACTION_N_LT30")
        if len(set(match[mask])) < 15:
            reasons.append("MATCHES_LT15")
        if min(pos) < 5:
            reasons.append("POSITIVE_OWN_EVENTS_LT5")
        if min(ess) < 20:
            reasons.append("IPW_ESS_LT20")
        support = (
            "SUPPORTED_FOR_EXPLORATORY_ESTIMATE"
            if not reasons
            else "LIMITED_SUPPORT_NO_LOCAL_EFFECT_CLAIM"
        )
        local_balance = {
            "unweighted": smd(xr[mask], z[mask], np.ones(int(mask.sum()))),
            "ipw": smd(xr[mask], z[mask], ipw[mask]),
        }
        denom = sample_weights[:, mask].sum(axis=1)
        for key, y in yy.items():
            sc = phi[key][mask]
            point = float(sc.mean())
            draw = np.divide(
                sample_weights[:, mask] @ sc, denom, out=np.full(1000, np.nan), where=denom > 0
            )
            valid = draw[np.isfinite(draw)]
            ci = np.quantile(valid, [0.025, 0.975])
            values = []
            for t in (0, 1):
                a = mask & (z == t)
                values.append(float(np.average(y[a], weights=ipw[a])) if a.any() else None)
            row = {
                "horizon_seconds": horizon,
                "family": family,
                "code": code,
                "label": label,
                "outcome": key,
                "n_complete_before_support": int(raw_mask.sum()),
                "n_common_support": int(mask.sum()),
                "n_LATERAL": sizes[0],
                "n_FORWARD": sizes[1],
                "matches": len(set(match[mask])),
                "positive_own_outcomes_LATERAL": pos[0],
                "positive_own_outcomes_FORWARD": pos[1],
                "IPW_ESS_LATERAL": ess[0],
                "IPW_ESS_FORWARD": ess[1],
                "unweighted_local_max_abs_SMD": local_balance["unweighted"]["max_abs_SMD"],
                "IPW_local_max_abs_SMD": local_balance["ipw"]["max_abs_SMD"],
                "IPW_local_features_SMD_gt_point1": local_balance["ipw"][
                    "encoded_features_SMD_above_point1"
                ],
                "propensity_min": float(e[mask].min()),
                "propensity_max": float(e[mask].max()),
                "raw_outcome_variance": float(y[mask].var()),
                "AIPW_ATE_per100": 100 * point,
                "CI_low_per100": 100 * float(ci[0]),
                "CI_high_per100": 100 * float(ci[1]),
                "IPW_Hajek_ATE_per100": 100 * (values[1] - values[0]),
                "support_status": support,
                "support_reasons": "|".join(reasons),
                "support_gate_caution": "POSITIVE_OWN_EVENTS_LT5 audits precision/outcome sparsity, not treatment positivity",
                "valid_score_bootstrap": len(valid),
                "absolute_bias_per100_to_erase_point": 100 * abs(point),
                "absolute_bias_per100_to_move_sign_supported_interval_to0": 100
                * max(0, float(ci[0]) if point > 0 else -float(ci[1])),
                "interpretation": "pooled-model subgroup conditional comparison; no claim of identified tactical effect",
            }
            row["local_balance_status"] = (
                "RESIDUAL_MEASURED_IMBALANCE"
                if row["IPW_local_max_abs_SMD"] > 0.1
                else "NO_LARGE_MEASURED_IMBALANCE_AT_POINT1_RULE"
            )
            row["effect_claim_readiness"] = "EXPLORATORY_NOT_CAUSALLY_VALIDATED"
            subgroup_rows.append(row)
            if family == "overall":
                outcome_summary[key]["score_bootstrap_95_CI_per100"] = [
                    100 * float(ci[0]),
                    100 * float(ci[1]),
                ]
                for b, value in enumerate(valid):
                    bootrows.append(
                        {
                            "horizon_seconds": horizon,
                            "outcome": key,
                            "replicate": b,
                            "AIPW_ATE_per100": 100 * float(value),
                        }
                    )
    for i, r in enumerate(rr):
        ledger.append(
            {
                "episode_id": r["episode_id"],
                "match_id": r["match_id"],
                "team": r["team"],
                "horizon_seconds": horizon,
                "treatment": int(z[i]),
                "fold": int(foldids[i]),
                "propensity_oof": float(e[i]),
                "common_support": bool(keep[i]),
                "pressure_group": "LOW_0_20"
                if pressure[i] <= 20
                else ("MEDIUM_30_40" if pressure[i] <= 40 else "HIGH_50_80"),
                "lane_group": "WING" if wing[i] else "INNER",
                **{key: float(y[i]) for key, y in yy.items()},
                **{key + "_m0_oof": float(prediction[key]["m0"][i]) for key in yy},
                **{key + "_m1_oof": float(prediction[key]["m1"][i]) for key in yy},
                **{key + "_AIPW_score": float(phi[key][i]) for key in yy},
            }
        )
    summary["horizons"][str(horizon)] = {
        "n_observable": n,
        "n_common_support": int(keep.sum()),
        "n_trimmed": int((~keep).sum()),
        "matches": len(matches),
        "fold_checks": foldchecks,
        "propensity_min_max": [float(e.min()), float(e.max())],
        "balance": balance,
        "outcomes": outcome_summary,
        "original_full_cohort_overlap_baseline": old["horizons"][str(horizon)]["overlap_weighted"],
        "uncertainty": "1000 match-resamples of fixed OOF scores; no nuisance refit or model-selection uncertainty",
    }
    csvsave(f"fold_metrics_{horizon}s.csv", fold_metrics)
    print("finished horizon", horizon, "n", n, flush=True)
with gzip.open(OUT / "crossfitted_episode_ledger.jsonl.gz", "wt") as f:
    for r in ledger:
        f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
csvsave("all_subgroup_effects.csv", subgroup_rows)
save("all_subgroup_effects.json", subgroup_rows)
csvsave("prediction_baseline_comparison.csv", prediction_rows)
csvsave("overall_score_bootstrap.csv", bootrows)
summary["runtime_seconds"] = time.monotonic() - start
summary["all_team_codes_reported"] = sorted(
    {r["code"] for r in subgroup_rows if r["family"] == "team"}, key=int
)
summary["subgroup_count_per_horizon_outcome"] = len(subgroup_rows) // 4
save("results.json", summary)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
