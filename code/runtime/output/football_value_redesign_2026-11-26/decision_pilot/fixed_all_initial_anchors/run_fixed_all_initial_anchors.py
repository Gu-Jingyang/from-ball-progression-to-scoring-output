# Resolve portable paths before importing local analysis modules.
# ruff: noqa: E402
#!/usr/bin/env python3
from pathlib import Path
import gzip
import json
import collections
import hashlib
import csv
from decimal import Decimal
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
P = ROOT / "Group/IMPECT_Project_实施/outputs"
RAW = ROOT / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"


def read(p):
    with gzip.open(p, "rt") as f:
        for item_record in f:
            yield json.loads(item_record)


def dump(n, v):
    (OUT / n).write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False))


proto = json.load(open(OUT.parent / "protocol.json"))
NUM = proto["numeric_covariates"]
CAT = proto["categorical_covariates"]
protocol = {
    "date": "2026-11-26",
    "status": "additional predeclared windows before fixed-horizon outcome extraction",
    "cohort": "all 3531 identifiable first-FT initial-action anchors, including 44 originally natural-incomplete; no selection on natural episode completeness, turnover, next action, reception, or deadball",
    "horizons_seconds": [15, 20],
    "clock": "exact Decimal gameTimeInSec -10000*(periodId-1); same half only; raw index strictly after anchor and elapsed time>0, <=H",
    "outcomes": [
        "own nonpenalty SHOT count",
        "own nonpenalty xG",
        "opponent nonpenalty SHOT count",
        "opponent nonpenalty xG",
        "own minus opponent nonpenalty xG",
    ],
    "deadballs": "clock continues; do not stop or exclude at turnover, foul, out, or restart",
    "unknown": "if period observed endpoint<t0+H mark HALF_TAIL_INSUFFICIENT; if any recorded NO_VIDEO interval intersects (t0,t0+H] mark VIDEO_GAP_INTERSECTS; do not zero-fill unknown outcome",
    "weights": "same prespecified covariates and logistic settings, refitted on all3531 initial anchors without outcomes; overlap weights [0.1,0.9] applied to each fixed-window fully observed subset; disclose subset balance and ESS",
    "bootstrap": "200 whole-match resamples with propensity refit on all3531 initial anchors; both fixed horizons use same resamples, no outcome-driven horizon selection",
    "role": "post hoc sensitivity estimates different estimands than natural episode window; conditional observational associations, not identified causal effects",
    "pressure_caution": "provider at-event pressure/distance are not independently verified pre-execution confounders",
}
dump("fixed_horizon_protocol.json", protocol)
# Rebuild initial-action eligibility before looking at any fixed-window result.
import sys

sys.path.insert(0, str(ROOT / "Group/IMPECT_Project_实施/src"))
from build_behavior_tokens import semantic_token

primary = [
    ep
    for ep in read(P / "preprocessing_v1/episode_first_ft.jsonl.gz")
    if ep["representation_variant"] == "primary" and ep["main_observation_eligible"]
]
pass_episodes = {
    ep["first_ft_event_id"]: ep for ep in primary if ep["first_ft_anchor_action_type"] == "PASS"
}
actions = {
    a["event_id"]: a
    for a in read(P / "representation_v0_1/standard_action.jsonl.gz")
    if a["event_id"] in pass_episodes
    and a["action"] in ("LOW_PASS", "DIAGONAL_PASS")
    and (a["start_raw_and_adjusted"] or {}).get("pitchPosition") == "FINAL_THIRD"
}
rows = []
excluded = collections.Counter()
for ep in primary:
    if ep["first_ft_anchor_action_type"] != "PASS":
        excluded["not_PASS"] += 1
        continue
    a = actions.get(ep["first_ft_event_id"])
    if a is None:
        excluded["not_final_third_ground_pass"] += 1
        continue
    sm = semantic_token(a)
    if sm["direction"] not in ("FORWARD", "LATERAL"):
        excluded["not_FORWARD_or_LATERAL"] += 1
        continue
    state = ep["state_at_first_ft"]
    if state["team_players"] != 11 or state["opponent_players"] != 11:
        excluded["not_11v11"] += 1
        continue
    st = a["start_raw_and_adjusted"]
    xy = st["adjCoordinates"]
    x = float(xy["x"])
    y = float(xy["y"])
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
        natural_window_complete=ep["window_followup_complete"],
        natural_window_end_reason=ep["window_end_reason"],
        pass_link_status=(a.get("pass_contact_link") or {}).get("status", "UNKNOWN"),
    )
    rows.append(row)
assert len(rows) == 3531 and len(set(r["parent_id"] for r in rows)) == 3531
old_rows = list(read(OUT.parent / "analysis_ledger.jsonl.gz"))
by_episode = {r["episode_id"]: r for r in rows}
for old in old_rows:
    new = by_episode[old["episode_id"]]
    assert all(old[k] == new[k] for k in NUM + CAT + ["match_id", "event_id", "treatment"])
assert sum(not r["natural_window_complete"] for r in rows) == 44
with gzip.open(OUT / "initial_anchor_ledger.jsonl.gz", "wt") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
dump(
    "initial_cohort_audit.json",
    {
        "primary_main": len(primary),
        "excluded_without_using_natural_completeness": dict(excluded),
        "initial_eligible": len(rows),
        "natural_complete": sum(r["natural_window_complete"] for r in rows),
        "natural_incomplete_added": sum(not r["natural_window_complete"] for r in rows),
        "by_direction_and_natural_completeness": dict(
            collections.Counter(
                r["direction"] + "_" + str(r["natural_window_complete"]) for r in rows
            )
        ),
        "old3487_covariates_unchanged": True,
    },
)
shot_registry = {r["shot_id"]: r for r in read(P / "analysis_join_v0_1/shot_outcome.jsonl.gz")}
by_match = collections.defaultdict(list)
for i, r in enumerate(rows):
    by_match[r["match_id"]].append((i, r))
fixed = []
anchor_checks = 0
errors = []
for mid, rr in by_match.items():
    raw = json.load(open(RAW / f"events_{mid}.json"))
    byid = {r["id"]: r for r in raw}
    byperiod = collections.defaultdict(list)
    for r in raw:
        if r["periodId"] in [1, 2]:
            byperiod[r["periodId"]].append(r)
    for i, r in rr:
        a = byid[r["event_id"]]
        p = a["periodId"]
        t = Decimal(str(a["gameTime"]["gameTimeInSec"])) - Decimal(10000) * (p - 1)
        periodrows = byperiod[p]
        end = max(
            Decimal(str(s["gameTime"]["gameTimeInSec"])) - Decimal(10000) * (p - 1)
            for s in periodrows
        )
        assert (
            a["squadId"] == int(r["team"])
            and a["actionType"] == "PASS"
            and a["pressure"] == r["pressure"]
            and a["distanceToOpponent"] == r["distance_to_opponent"]
        )
        anchor_checks += 1
        for H in (15, 20):
            stop = t + H
            gaps = []
            for s in periodrows:
                if s["actionType"] != "NO_VIDEO":
                    continue
                gs = Decimal(str(s["gameTime"]["gameTimeInSec"])) - Decimal(10000) * (p - 1)
                ge = gs + Decimal(str(s.get("duration") or 0))
                if gs <= stop and ge > t:
                    gaps.append(s["id"])
            flags = []
            if end < stop:
                flags.append("HALF_TAIL_INSUFFICIENT")
            if gaps:
                flags.append("VIDEO_GAP_INTERSECTS")
            own = []
            opp = []
            for s in periodrows:
                if s["actionType"] != "SHOT" or s["index"] <= a["index"]:
                    continue
                st = Decimal(str(s["gameTime"]["gameTimeInSec"])) - Decimal(10000) * (p - 1)
                if not (t < st <= stop):
                    continue
                sr = shot_registry[s["id"]]
                if sr["is_penalty"]:
                    continue
                (own if s["squadId"] == int(r["team"]) else opp).append(sr)
            ox = sum(s["xg_pre_shot"] for s in own)
            px = sum(s["xg_pre_shot"] for s in opp)
            fixed.append(
                {
                    "row_index": i,
                    "episode_id": r["episode_id"],
                    "match_id": mid,
                    "direction": r["direction"],
                    "horizon_seconds": H,
                    "period_id": p,
                    "anchor_period_elapsed_decimal": str(t),
                    "stop_period_elapsed_decimal": str(stop),
                    "period_last_observed_elapsed_decimal": str(end),
                    "observation_complete": not flags,
                    "unknown_reasons": flags,
                    "video_gap_ids": gaps,
                    "observed_own_shot_ids": [s["shot_id"] for s in own],
                    "observed_opponent_shot_ids": [s["shot_id"] for s in opp],
                    "own_shot_count": len(own) if not flags else None,
                    "own_nonpenalty_xg": ox if not flags else None,
                    "opponent_shot_count": len(opp) if not flags else None,
                    "opponent_nonpenalty_xg": px if not flags else None,
                    "net_nonpenalty_xg": ox - px if not flags else None,
                }
            )
with gzip.open(OUT / "fixed_horizon_ledger.jsonl.gz", "wt") as f:
    for r in fixed:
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
z = np.array([r["treatment"] for r in rows])
groups = np.array([r["match_id"] for r in rows])
matches = np.unique(groups)
gindex = np.searchsorted(matches, groups)
KEYS = [
    "own_shot_count",
    "own_nonpenalty_xg",
    "opponent_shot_count",
    "opponent_nonpenalty_xg",
    "net_nonpenalty_xg",
]
Ys = {}
masks = {}
for H in (15, 20):
    data = sorted([r for r in fixed if r["horizon_seconds"] == H], key=lambda r: r["row_index"])
    assert [r["row_index"] for r in data] == list(range(len(rows)))
    masks[H] = np.array([r["observation_complete"] for r in data])
    Ys[H] = np.array([[r[k] if r[k] is not None else np.nan for k in KEYS] for r in data])


def fit(sw=None):
    m = LogisticRegression(C=1, max_iter=1000, solver="lbfgs", tol=1e-7).fit(X, z, sample_weight=sw)
    return m.predict_proba(X)[:, 1]


def estimate(e, H, sw=None):
    if sw is None:
        sw = np.ones(len(rows))
    mask = masks[H] & (e >= 0.1) & (e <= 0.9) & (sw > 0)
    w = np.where(z == 1, 1 - e, e) * sw * mask
    av = []
    ess = []
    counts = []
    for t in (0, 1):
        a = mask & (z == t)
        ww = w[a]
        av.append((ww[:, None] * Ys[H][a]).sum(0) / ww.sum())
        ess.append(float(ww.sum() ** 2 / (ww @ ww)))
        counts.append(int(a.sum()))
    return {
        "LATERAL": dict(zip(KEYS, av[0].tolist())),
        "FORWARD": dict(zip(KEYS, av[1].tolist())),
        "difference_FORWARD_minus_LATERAL": dict(zip(KEYS, (av[1] - av[0]).tolist())),
        "ESS_LATERAL_FORWARD": ess,
        "n_LATERAL_FORWARD": counts,
        "weights": w,
    }


def pub(s):
    return {k: v for k, v in s.items() if k != "weights"}


e = fit()
summary = {
    "protocol": "fixed_horizon_protocol.json",
    "all_anchors": len(rows),
    "cohort_deathball_turnover_selection": False,
    "horizons": {},
    "initial_anchor_raw_verification": {"anchors": anchor_checks, "errors": errors},
    "natural_episode_completeness_used_as_filter": False,
}
for H in (15, 20):
    data = [r for r in fixed if r["horizon_seconds"] == H]
    s = estimate(e, H)
    balance = []
    for t in (0, 1):
        ix = z == t
        ww = s["weights"][ix]
        xx = X[ix]
        mu = np.asarray(xx.multiply(ww[:, None]).sum(0)).ravel() / ww.sum()
        var = np.asarray(xx.power(2).mean(0)).ravel() - np.asarray(xx.mean(0)).ravel() ** 2
        balance.append((mu, var))
    den = np.sqrt((balance[0][1] + balance[1][1]) / 2)
    sm = np.divide(balance[1][0] - balance[0][0], den, out=np.zeros(len(den)), where=den > 1e-12)
    raw = {}
    for t, d in ((0, "LATERAL"), (1, "FORWARD")):
        a = (z == t) & masks[H]
        raw[d] = {"n": int(a.sum()), **dict(zip(KEYS, np.nanmean(Ys[H][a], axis=0).tolist()))}
    summary["horizons"][str(H)] = {
        "observability": {
            d: dict(
                collections.Counter(
                    "COMPLETE" if r["observation_complete"] else "+".join(r["unknown_reasons"])
                    for r in data
                    if r["direction"] == d
                )
            )
            for d in ["LATERAL", "FORWARD"]
        },
        "raw": raw,
        "overlap_weighted": pub(s),
        "max_abs_SMD": float(abs(sm).max()),
        "features_abs_SMD_above_point1": int((abs(sm) > 0.1).sum()),
    }
rng = np.random.default_rng(2026112603)
boots = []
for b in range(200):
    counts = np.bincount(rng.integers(0, len(matches), len(matches)), minlength=len(matches))
    sw = counts[gindex].astype(float)
    eb = fit(sw)
    for H in (15, 20):
        boots.append(
            {
                "replicate": b,
                "horizon": H,
                **estimate(eb, H, sw)["difference_FORWARD_minus_LATERAL"],
            }
        )
    if (b + 1) % 25 == 0:
        print("fixed bootstrap", b + 1, flush=True)
for H in (15, 20):
    summary["horizons"][str(H)]["match_bootstrap_200_intervals"] = {
        k: np.quantile([r[k] for r in boots if r["horizon"] == H], [0.025, 0.975]).tolist()
        for k in KEYS
    }
with open(OUT / "fixed_horizon_bootstrap.csv", "w") as f:
    w = csv.DictWriter(f, list(boots[0]))
    w.writeheader()
    w.writerows(boots)
dump("fixed_horizon_results.json", summary)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

old = json.load(open(OUT.parent / "fixed_horizon_results.json"))
comparison = {
    "design_change": "Remove natural episode-complete selection before fixed-horizon analysis; initial cohort3487->3531. Original pilot preserved. No natural outcomes are imputed for added44.",
    "initial_anchors_old": old["all_anchors"],
    "initial_anchors_new": len(rows),
    "horizons": {},
}
for H in ("15", "20"):
    a = old["horizons"][H]
    b = summary["horizons"][H]
    comparison["horizons"][H] = {
        "old": {
            "observability": a["observability"],
            "overlap_weighted": a["overlap_weighted"],
            "max_abs_SMD": a["max_abs_SMD"],
            "bootstrap": a["match_bootstrap_200_intervals"],
        },
        "all_initial_anchors": {
            "observability": b["observability"],
            "overlap_weighted": b["overlap_weighted"],
            "max_abs_SMD": b["max_abs_SMD"],
            "bootstrap": b["match_bootstrap_200_intervals"],
        },
    }
dump("old_new_comparison.json", comparison)
