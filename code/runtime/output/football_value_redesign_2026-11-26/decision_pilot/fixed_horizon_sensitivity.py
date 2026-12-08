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
ROOT = OUT.parents[2]
P = ROOT / "Group/IMPECT_Project_实施/outputs"
RAW = ROOT / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"


def read(p):
    with gzip.open(p, "rt") as f:
        for item_record in f:
            yield json.loads(item_record)


def dump(n, v):
    (OUT / n).write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False))


proto = json.load(open(OUT / "protocol.json"))
NUM = proto["numeric_covariates"]
CAT = proto["categorical_covariates"]
protocol = {
    "date": "2026-11-26",
    "status": "additional predeclared windows before fixed-horizon outcome extraction",
    "cohort": "same 3487 first-FT initial-action anchors; no selection on turnover, next action, reception, or deadball",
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
    "weights": "original shared-origin propensity fitted all3487 without outcomes; apply overlap weights to each fully observed horizon subset; disclose subset balance and ESS",
    "bootstrap": "200 whole-match resamples with propensity refit on full initial-action cohort; both fixed horizons use same resamples, no outcome-driven horizon selection",
    "role": "post hoc sensitivity estimates different estimands than natural episode window; conditional observational associations, not identified causal effects",
    "pressure_caution": "provider at-event pressure/distance are not independently verified pre-execution confounders",
}
dump("fixed_horizon_protocol.json", protocol)
rows = list(read(OUT / "analysis_ledger.jsonl.gz"))
episode_result = {
    r["episode_id"]: r
    for r in read(P / "preprocessing_v1/episode_result.jsonl.gz")
    if r["representation_variant"] == "primary"
}
shot_registry = {r["shot_id"]: r for r in read(P / "analysis_join_v0_1/shot_outcome.jsonl.gz")}
by_match = collections.defaultdict(list)
for i, r in enumerate(rows):
    by_match[r["match_id"]].append((i, r))
fixed = []
mechanisms = []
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
        # Endpoints and strict links are mechanisms only, never adjustment variables.
        result = episode_result[r["episode_id"]]
        shots = [shot_registry[s] for s in result["window_nonpenalty_shot_ids"]]
        mechanisms.append(
            {
                "episode_id": r["episode_id"],
                "direction": r["direction"],
                "endpoint_depth": (a.get("end") or {}).get("pitchPosition"),
                "nonpenalty_shots": len(shots),
                "box_shots": sum(
                    (s.get("start_raw_and_adjusted") or {}).get("pitchPosition") == "OPPONENT_BOX"
                    for s in shots
                ),
                "outside_shots": sum(
                    (s.get("start_raw_and_adjusted") or {}).get("pitchPosition") != "OPPONENT_BOX"
                    for s in shots
                ),
                "nonpenalty_xg": sum(s["xg_pre_shot"] for s in shots),
            }
        )
        if abs(mechanisms[-1]["nonpenalty_xg"] - r["nonpenalty_xg"]) > 1e-10:
            errors.append(r["episode_id"])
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
mechanism_by_episode = {m["episode_id"]: m for m in mechanisms}
assert len(mechanism_by_episode) == len(rows)
mechanisms = [mechanism_by_episode[r["episode_id"]] for r in rows]
assert [m["episode_id"] for m in mechanisms] == [r["episode_id"] for r in rows]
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
    "natural_episode_mechanisms": {},
    "natural_episode_outcome_registry_check": {"anchors": anchor_checks, "errors": errors},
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
for t, d in ((0, "LATERAL"), (1, "FORWARD")):
    ix = np.array([r["direction"] == d for r in mechanisms])
    mm = [r for r in mechanisms if r["direction"] == d]
    ww = np.where(z == 1, 1 - e, e)[ix]
    nps = np.array([r["nonpenalty_shots"] for r in mm])
    xg = np.array([r["nonpenalty_xg"] for r in mm])
    box = np.array([r["box_shots"] for r in mm])
    endpoint = collections.Counter(r["endpoint_depth"] for r in mm)
    summary["natural_episode_mechanisms"][d] = {
        "n": len(mm),
        "supplied_endpoint_depth": dict(endpoint),
        "weighted_xg_per_nonpenalty_shot": float(ww @ xg / (ww @ nps)),
        "weighted_share_shots_inside_box": float(ww @ box / (ww @ nps)),
        "observed_nonpenalty_shots": int(nps.sum()),
        "observed_box_shots": int(box.sum()),
        "observed_nonpenalty_xg": float(xg.sum()),
        "interpretation": "outcome/mediator decomposition, not pre-treatment controls. Supplied endpoint is not confirmed receipt.",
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
