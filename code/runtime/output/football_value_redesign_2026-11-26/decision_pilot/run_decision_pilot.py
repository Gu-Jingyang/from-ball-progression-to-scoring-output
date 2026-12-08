# Resolve portable paths before importing local analysis modules.
# ruff: noqa: E402
#!/usr/bin/env python3
"""Post hoc first-FT initial-action comparison with a shared time origin.
All outputs outside Group; no original frozen assets are changed.
"""

from pathlib import Path
import json
import gzip
import sys
import hashlib
import collections
import datetime
import math
import csv
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from scipy import sparse

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
P = ROOT / "Group/IMPECT_Project_实施/outputs"
sys.path.insert(0, str(ROOT / "Group/IMPECT_Project_实施/src"))
from build_behavior_tokens import semantic_token


def read(p):
    with gzip.open(p, "rt") as f:
        for item_record in f:
            yield json.loads(item_record)


def dump(n, v):
    (OUT / n).write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1024 * 1024), b""):
            h.update(c)
    return h.hexdigest()


NUM = ["x", "y", "abs_y", "x2", "y2", "pressure", "minute", "score_difference", "player_difference"]
CAT = [
    "team",
    "opponent",
    "is_home",
    "score_state",
    "distance_to_opponent",
    "source",
    "observation_relation",
    "phase",
    "period",
    "restart_origin",
    "player_position",
    "start_lane",
]
protocol = {
    "status": "predeclared_after_schema_and_treatment_screening_before_outcome_join",
    "date": "2026-11-26",
    "design": "post hoc shared-initial-decision observational comparison",
    "population": "original primary main eligible first-FT episodes, first anchor PASS with actual start FINAL_THIRD (not OPPONENT_BOX), LOW_PASS/DIAGONAL_PASS, complete original episode window, geometric FORWARD or LATERAL; 11 v 11 only",
    "treatment": "FORWARD ground pass at first-FT action START; reference LATERAL ground pass at same origin",
    "not_selected_by": [
        "receipt success",
        "end position",
        "later action",
        "shot",
        "xG",
        "model fit",
    ],
    "time_origin": "first_ft_event START for both groups; no path-completion survivor selection",
    "outcomes": [
        "any strictly later SHOT in original complete episode",
        "observed nonpenalty xG summed within original complete episode",
        "nonpenalty SHOT count",
    ],
    "followup": "Original episode stopping rule; no fixed duration extension. Windows are treatment-dependent process ends; interpretable as episode productivity, not a fixed-time rate.",
    "numeric_covariates": NUM,
    "categorical_covariates": CAT,
    "covariate_timing": "anchor START context and prior reconstructed state only. Pressure and nearest defender distance are provider at-event descriptors, not independently verified pre-execution measurements.",
    "excluded_covariates": [
        "pass endpoint",
        "actual reception",
        "pass success",
        "subsequent geometry",
        "remaining duration",
        "cluster label from whole episode",
        "xG or shot outcome",
        "final score",
    ],
    "propensity": "L2 logistic C=1, standardize numeric; one-hot categoricals with unknown preserved; no propensity outcome-driven tuning",
    "primary_overlap": "propensity [0.10,0.90], FORWARD weight 1-e and LATERAL weight e, normalized within group",
    "sensitivity_overlap_bounds": [[0.05, 0.95], [0.0, 1.0]],
    "balance": "absolute standardized mean differences of encoded covariates, maximum and count >0.1; ESS by group",
    "uncertainty": "200 full-match cluster bootstrap replicates, shared resample for both sides; propensity refitted and trim reapplied, percentile2.5/97.5; seed2026112603",
    "classification_comparison": "5-fold grouped-by-match CV context-only vs same context+initial forward action, fixed C=1; Brier/log loss/AUC; no full-episode features",
    "causal_interpretation_conditions": [
        "consistency of the action intervention",
        "actual availability of both actions in comparable states",
        "no unmeasured confounding after adjustment",
        "sufficient overlap and adequate model specification",
        "no relevant interference",
    ],
    "known_missing_confounders": [
        "full passing options and off-ball runs",
        "precise defensive block and all defenders positions",
        "body orientation and tactical instruction",
        "player ability and receiver run geometry",
    ],
    "interpretation": "conditional outcome association and causal-oriented diagnostic pilot; does not identify a proven tactical causal effect; not a confirmation study or untouched test set",
    "selection_disclosure": "Completeness restriction is post-action observability selection. Report losses by initial action and do not generalize to unknown/incomplete windows.",
}
dump("protocol.json", protocol)
episodes = list(read(P / "preprocessing_v1/episode_first_ft.jsonl.gz"))
primary = [
    e
    for e in episodes
    if e["representation_variant"] == "primary" and e["main_observation_eligible"]
]
complete_anchors = {
    e["first_ft_event_id"]: e
    for e in primary
    if e["first_ft_anchor_action_type"] == "PASS" and e["window_followup_complete"]
}
actions = {
    a["event_id"]: a
    for a in read(P / "representation_v0_1/standard_action.jsonl.gz")
    if a["event_id"] in complete_anchors
    and a["action"] in ("LOW_PASS", "DIAGONAL_PASS")
    and (a["start_raw_and_adjusted"] or {}).get("pitchPosition") == "FINAL_THIRD"
}
results = {
    r["episode_id"]: r
    for r in read(P / "preprocessing_v1/episode_result.jsonl.gz")
    if r["representation_variant"] == "primary"
}
rows = []
exclusions = collections.Counter()
count_all = collections.Counter()
for ep in primary:
    if ep["first_ft_anchor_action_type"] != "PASS":
        exclusions["anchor_not_PASS"] += 1
        continue
    if not ep["window_followup_complete"]:
        exclusions["incomplete_window_PASS"] += 1
        continue
    a = actions.get(ep["first_ft_event_id"])
    if a is None:
        exclusions["not_final_third_ground_pass"] += 1
        continue
    sm = semantic_token(a)
    if sm["direction"] not in ("FORWARD", "LATERAL"):
        exclusions["not_FORWARD_or_LATERAL"] += 1
        continue
    state = ep["state_at_first_ft"]
    if state["team_players"] != 11 or state["opponent_players"] != 11:
        exclusions["not_11v11"] += 1
        continue
    st = a["start_raw_and_adjusted"]
    xy = st["adjCoordinates"]
    x = float(xy["x"])
    y = float(xy["y"])
    res = results[ep["episode_id"]]
    assert res["followup_complete_to_window_end"] and res["nonpenalty_xg_if_complete"] is not None
    assert not res["shots_at_anchor_ids"]
    row = dict(
        episode_id=ep["episode_id"],
        parent_id=ep["parent_id"],
        match_id=ep["match_id"],
        event_id=ep["first_ft_event_id"],
        split=ep["split"],
        treatment=int(sm["direction"] == "FORWARD"),
        direction=sm["direction"],
        x=x,
        y=y,
        abs_y=abs(y),
        x2=x * x,
        y2=y * y,
        pressure=a["pressure"],
        minute=ep["first_ft_strict_regulation_clock_s"] / 60,
        score_difference=state["score_difference"],
        player_difference=state["player_difference"],
        team=str(ep["squad_id"]),
        opponent=str(state["opponent_id"]),
        is_home=str(state["is_home"]),
        score_state=state["score_state"],
        distance_to_opponent=str(a["distance_to_opponent"]),
        source=ep["first_ft_source"],
        observation_relation=ep["first_ft_observation_relation"],
        phase=ep["first_ft_phase"],
        period=str(ep["period_id"]),
        restart_origin=str(ep["restart_origin"]),
        player_position=str((a.get("player") or {}).get("position")),
        start_lane=str(st.get("lane")),
        shot=int(bool(res["shots_strictly_after_anchor_ids"])),
        nonpenalty_xg=float(res["nonpenalty_xg_if_complete"]),
        nonpenalty_shot_count=int(res["observed_nonpenalty_shot_count"]),
        shot_count=int(res["observed_shot_count"]),
        pass_link_status=(a.get("pass_contact_link") or {}).get("status", "UNKNOWN"),
    )
    rows.append(row)
assert len(set(r["parent_id"] for r in rows)) == len(rows)
with gzip.open(OUT / "analysis_ledger.jsonl.gz", "wt") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
Xraw = np.array([[r[k] for k in NUM + CAT] for r in rows], dtype=object)
pre = ColumnTransformer(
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
        ("cat", OneHotEncoder(handle_unknown="ignore"), list(range(len(NUM), len(NUM) + len(CAT)))),
    ],
    sparse_threshold=1.0,
)
X = pre.fit_transform(Xraw)
names = pre.get_feature_names_out()
z = np.array([r["treatment"] for r in rows])
groups = np.array([r["match_id"] for r in rows])
Y = np.array([[r[k] for k in ["shot", "nonpenalty_xg", "nonpenalty_shot_count"]] for r in rows])
splits = np.array([r["split"] for r in rows])
matches = np.unique(groups)


def fit_prop(X, z, sw=None):
    model = LogisticRegression(C=1, max_iter=1000, solver="lbfgs", tol=1e-7)
    model.fit(X, z, sample_weight=sw)
    return model.predict_proba(X)[:, 1]


e = fit_prop(X, z)


def stats(e, sw=None, lo=0.1, hi=0.9, mask=None):
    if sw is None:
        sw = np.ones(len(z))
    if mask is None:
        mask = np.ones(len(z), dtype=bool)
    keep = (e >= lo) & (e <= hi) & mask & (sw > 0)
    w = np.where(z == 1, 1 - e, e) * sw * keep
    means = []
    ess = []
    n = []
    m = []
    for t in (0, 1):
        a = (z == t) & keep
        ww = w[a]
        if ww.sum() == 0:
            return None
        means.append((ww[:, None] * Y[a]).sum(0) / ww.sum())
        ess.append(float(ww.sum() ** 2 / (ww @ ww)))
        n.append(int(a.sum()))
        m.append(int(len(np.unique(groups[a]))))
    return {
        "reference_LATERAL": dict(
            zip(["shot", "nonpenalty_xg", "nonpenalty_shot_count"], means[0].tolist())
        ),
        "FORWARD": dict(zip(["shot", "nonpenalty_xg", "nonpenalty_shot_count"], means[1].tolist())),
        "difference_FORWARD_minus_LATERAL": dict(
            zip(["shot", "nonpenalty_xg", "nonpenalty_shot_count"], (means[1] - means[0]).tolist())
        ),
        "kept_n_LATERAL_FORWARD": n,
        "kept_matches_LATERAL_FORWARD": m,
        "ess_LATERAL_FORWARD": ess,
        "weights": w,
    }


def public(s):
    return {k: v for k, v in s.items() if k != "weights"}


def balance(w):
    means = []
    var = []
    for t in (0, 1):
        ix = z == t
        xx = X[ix]
        ww = w[ix]
        mu = np.asarray(xx.multiply(ww[:, None]).sum(0)).ravel() / ww.sum()
        means.append(mu)
        var.append(np.asarray(xx.power(2).mean(0)).ravel() - np.asarray(xx.mean(0)).ravel() ** 2)
    denom = np.sqrt((var[0] + var[1]) / 2)
    d = np.divide(means[1] - means[0], denom, out=np.zeros(len(denom)), where=denom > 1e-12)
    return d


s = stats(e)
baseline = balance(np.ones(len(z)))
adjusted = balance(s["weights"])
with open(OUT / "covariate_balance.csv", "w") as f:
    wr = csv.writer(f)
    wr.writerow(["feature", "unweighted_SMD", "overlap_weighted_SMD"])
    wr.writerows(zip(names, baseline, adjusted))
summary = {
    "protocol_sha256": sha(OUT / "protocol.json"),
    "cohort": {
        "primary_main_episodes": len(primary),
        "excluded": dict(exclusions),
        "eligible": len(rows),
        "eligible_matches": len(matches),
        "by_split_direction": dict(
            collections.Counter(r["split"] + "_" + r["direction"] for r in rows)
        ),
        "pass_link_status_by_direction": {
            d: dict(collections.Counter(r["pass_link_status"] for r in rows if r["direction"] == d))
            for d in ("FORWARD", "LATERAL")
        },
    },
    "raw": {},
    "overlap_primary": public(s),
    "overlap_sensitivity": {},
    "by_split": {},
    "propensity": {
        "min_max": [float(e.min()), float(e.max())],
        "quantiles_by_group": {
            str(t): np.quantile(e[z == t], [0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1]).tolist()
            for t in (0, 1)
        },
        "encoded_features": len(names),
    },
    "balance": {
        "unweighted_max_abs_smd": float(abs(baseline).max()),
        "weighted_max_abs_smd": float(abs(adjusted).max()),
        "unweighted_above_point1": int((abs(baseline) > 0.1).sum()),
        "weighted_above_point1": int((abs(adjusted) > 0.1).sum()),
    },
}
for t, d in [(0, "LATERAL"), (1, "FORWARD")]:
    a = z == t
    summary["raw"][d] = {
        "n": int(a.sum()),
        "matches": int(len(np.unique(groups[a]))),
        "shot_rate": float(Y[a, 0].mean()),
        "nonpenalty_xg_per100": float(Y[a, 1].mean() * 100),
        "nonpenalty_shots_per100": float(Y[a, 2].mean() * 100),
    }
summary["raw"]["difference_FORWARD_minus_LATERAL"] = {
    "shot": float(Y[z == 1, 0].mean() - Y[z == 0, 0].mean()),
    "nonpenalty_xg": float(Y[z == 1, 1].mean() - Y[z == 0, 1].mean()),
    "nonpenalty_shot_count": float(Y[z == 1, 2].mean() - Y[z == 0, 2].mean()),
}
for lo, hi in ((0.05, 0.95), (0, 1)):
    summary["overlap_sensitivity"][str((lo, hi))] = public(stats(e, lo=lo, hi=hi))
for split in ("development", "validation"):
    summary["by_split"][split] = public(stats(e, mask=splits == split))
# Predictive increment: preprocessing refitted inside each grouped fold, outcome untouched.
cv = []
preds = np.zeros((len(rows), 2))
fold_id = np.zeros(len(rows), int)
for fold, (tr, te) in enumerate(GroupKFold(n_splits=5).split(Xraw, z, groups)):
    pp = ColumnTransformer(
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
                OneHotEncoder(handle_unknown="ignore"),
                list(range(len(NUM), len(NUM) + len(CAT))),
            ),
        ],
        sparse_threshold=1.0,
    )
    a = pp.fit_transform(Xraw[tr])
    b = pp.transform(Xraw[te])
    fold_id[te] = fold
    for j in (0, 1):
        aa = a if j == 0 else sparse.hstack([a, z[tr, None]], format="csr")
        bb = b if j == 0 else sparse.hstack([b, z[te, None]], format="csr")
        model = LogisticRegression(C=1, max_iter=1000, solver="lbfgs", tol=1e-7).fit(aa, Y[tr, 0])
        preds[te, j] = model.predict_proba(bb)[:, 1]
        cv.append(
            {
                "fold": fold,
                "model": ["context_only", "context_plus_initial_direction"][j],
                "n_test": len(te),
                "matches_test": len(np.unique(groups[te])),
                "Brier": float(brier_score_loss(Y[te, 0], preds[te, j])),
                "log_loss": float(log_loss(Y[te, 0], preds[te, j])),
                "AUC": float(roc_auc_score(Y[te, 0], preds[te, j])),
            }
        )
summary["classification"] = {
    "fold_metrics": cv,
    "pooled": {
        ["context_only", "context_plus_initial_direction"][j]: {
            "Brier": float(brier_score_loss(Y[:, 0], preds[:, j])),
            "log_loss": float(log_loss(Y[:, 0], preds[:, j])),
            "AUC": float(roc_auc_score(Y[:, 0], preds[:, j])),
        }
        for j in (0, 1)
    },
    "interpretation": "held-out-match incremental prediction; not treatment effect estimation",
}
# Whole-match resampling with propensity refitted. Repeated matches represented by sample weights.
rng = np.random.default_rng(2026112603)
boot = []
gindex = np.searchsorted(matches, groups)
for b in range(200):
    counts = np.bincount(rng.integers(0, len(matches), len(matches)), minlength=len(matches))
    sw = counts[gindex].astype(float)
    try:
        eb = fit_prop(X, z, sw)
        sb = stats(eb, sw)
        if sb is None:
            raise ValueError("empty weighted group")
        diff = sb["difference_FORWARD_minus_LATERAL"]
        boot.append(
            {
                "replicate": b,
                **diff,
                "n_matches_unique": int((counts > 0).sum()),
                "ess_LATERAL": sb["ess_LATERAL_FORWARD"][0],
                "ess_FORWARD": sb["ess_LATERAL_FORWARD"][1],
            }
        )
    except Exception as ex:
        boot.append({"replicate": b, "error": str(ex)})
    if (b + 1) % 25 == 0:
        print("bootstrap", b + 1, flush=True)
with open(OUT / "match_bootstrap.csv", "w") as f:
    keys = sorted(set().union(*(r.keys() for r in boot)))
    w = csv.DictWriter(f, keys)
    w.writeheader()
    w.writerows(boot)
valid = [r for r in boot if "error" not in r]
summary["bootstrap"] = {
    "attempted": 200,
    "valid": len(valid),
    "intervals": {
        k: np.quantile([r[k] for r in valid], [0.025, 0.975]).tolist()
        for k in ["shot", "nonpenalty_xg", "nonpenalty_shot_count"]
    },
}
# Verify event-level provider context independently for all selected first-action records, and disclose incomplete selection.
rawdir = ROOT / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"
by_match = collections.defaultdict(list)
for r in rows:
    by_match[r["match_id"]].append(r)
checks = 0
fails = []
for mid, rr in by_match.items():
    raw = {r["id"]: r for r in json.load(open(rawdir / f"events_{mid}.json"))}
    for r in rr:
        a = raw[r["event_id"]]
        for k, val in [
            ("pressure", r["pressure"]),
            ("distanceToOpponent", r["distance_to_opponent"]),
        ]:
            checks += 1
            if a.get(k) != val:
                fails.append([r["event_id"], k, a.get(k), val])
summary["raw_anchor_context_verification"] = {
    "checks": checks,
    "failed": fails,
    "all_selected_anchor_events_verified": not fails,
}
# Action-specific observation completeness: scan pass anchors without outcomes.
pass_ep = {
    ep["first_ft_event_id"]: ep for ep in primary if ep["first_ft_anchor_action_type"] == "PASS"
}
selection = collections.defaultdict(collections.Counter)
for a in read(P / "representation_v0_1/standard_action.jsonl.gz"):
    if (
        a["event_id"] not in pass_ep
        or a["action"] not in ("LOW_PASS", "DIAGONAL_PASS")
        or (a["start_raw_and_adjusted"] or {}).get("pitchPosition") != "FINAL_THIRD"
    ):
        continue
    sm = semantic_token(a)
    if sm["direction"] not in ("FORWARD", "LATERAL"):
        continue
    ep = pass_ep[a["event_id"]]
    state = ep["state_at_first_ft"]
    if state["team_players"] != 11 or state["opponent_players"] != 11:
        continue
    selection[sm["direction"]]["complete" if ep["window_followup_complete"] else "incomplete"] += 1
summary["observation_selection_by_initial_direction"] = {k: dict(v) for k, v in selection.items()}
summary["interpretation_gate"] = {
    "max_balance_above_point1": bool(abs(adjusted).max() > 0.1),
    "minimum_ESS_below100": bool(min(s["ess_LATERAL_FORWARD"]) < 100),
    "causal_effect_identified": False,
    "reason": "important action-availability, defensive block, player/receiver and coaching confounding unobserved; observational outcome differences require these assumptions",
}
np.savez_compressed(
    OUT / "model_vectors.npz",
    propensity=e,
    treatment=z,
    outcomes=Y,
    match_id=groups,
    cv_probability=preds,
    fold_id=fold_id,
)
dump("results.json", summary)
dump(
    "source_bindings.json",
    {
        str(p.relative_to(ROOT)): sha(p)
        for p in [
            P / "preprocessing_v1/episode_first_ft.jsonl.gz",
            P / "preprocessing_v1/episode_result.jsonl.gz",
            P / "representation_v0_1/standard_action.jsonl.gz",
        ]
    },
)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
