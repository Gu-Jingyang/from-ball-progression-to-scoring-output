"""Recalculate decision outputs and check every fixed window against raw events."""

from pathlib import Path
from decimal import Decimal
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import sys
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
PILOT = BASE / "decision_pilot"
ALL_INITIAL = "--all-initial" in sys.argv
FIXED = PILOT / "fixed_all_initial_anchors" if ALL_INITIAL else PILOT
RAW = ROOT / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"
SHOTS = ROOT / "Group/IMPECT_Project_实施/outputs/analysis_join_v0_1/shot_outcome.jsonl.gz"


def read_rows(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


rows = (
    read_rows(FIXED / "initial_anchor_ledger.jsonl.gz")
    if ALL_INITIAL
    else read_rows(PILOT / "analysis_ledger.jsonl.gz")
)
windows = read_rows(FIXED / "fixed_horizon_ledger.jsonl.gz")
shots = {s["shot_id"]: s for s in read_rows(SHOTS)}
natural = json.loads((PILOT / "results.json").read_text())
reported = json.loads((FIXED / "fixed_horizon_results.json").read_text())
if ALL_INITIAL:
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, OneHotEncoder

    protocol = json.loads((PILOT / "protocol.json").read_text())
    numeric, categorical = protocol["numeric_covariates"], protocol["categorical_covariates"]
    xraw = np.array([[r[k] for k in numeric + categorical] for r in rows], dtype=object)
    transform = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                list(range(len(numeric))),
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                list(range(len(numeric), len(numeric) + len(categorical))),
            ),
        ],
        sparse_threshold=1.0,
    )
    x = transform.fit_transform(xraw)
    z = np.array([r["treatment"] for r in rows])
    e = (
        LogisticRegression(C=1, max_iter=1000, solver="lbfgs", tol=1e-7)
        .fit(x, z)
        .predict_proba(x)[:, 1]
    )
else:
    vectors = np.load(PILOT / "model_vectors.npz")
    e, z = vectors["propensity"], vectors["treatment"]
assert len(rows) == (3531 if ALL_INITIAL else 3487) == len(e) == len(z)
assert np.array_equal(z, [r["treatment"] for r in rows])
by_match = defaultdict(list)
for window in windows:
    by_match[window["match_id"]].append(window)
assert len(windows) == 2 * len(rows)
raw_checks = 0
all_fixed_shot_ids = set()
for mid, ww in by_match.items():
    events = json.loads((RAW / f"events_{mid}.json").read_text())
    event_map = {a["id"]: a for a in events}
    for window in ww:
        row = rows[window["row_index"]]
        assert row["episode_id"] == window["episode_id"]
        anchor = event_map[row["event_id"]]
        assert anchor["actionType"] == "PASS"
        assert anchor["squadId"] == int(row["team"])
        period = anchor["periodId"]
        t = Decimal(str(anchor["gameTime"]["gameTimeInSec"]))
        upper = t + window["horizon_seconds"]
        expected = {"own": [], "opponent": []}
        for a in events:
            if a["actionType"] != "SHOT" or a["periodId"] != period:
                continue
            if a["index"] <= anchor["index"] or shots[a["id"]]["is_penalty"]:
                continue
            if not t < Decimal(str(a["gameTime"]["gameTimeInSec"])) <= upper:
                continue
            group = "own" if a["squadId"] == anchor["squadId"] else "opponent"
            expected[group].append(a["id"])
        for group in ("own", "opponent"):
            assert expected[group] == window[f"observed_{group}_shot_ids"]
            all_fixed_shot_ids.update(expected[group])
            if window["observation_complete"]:
                assert window[f"{group}_shot_count"] == len(expected[group])
                expected_xg = sum(shots[s]["xg_pre_shot"] for s in expected[group])
                assert abs(window[f"{group}_nonpenalty_xg"] - expected_xg) < 1e-12
            else:
                assert window[f"{group}_shot_count"] is None
                assert window[f"{group}_nonpenalty_xg"] is None
        if window["observation_complete"]:
            assert not window["unknown_reasons"]
            assert (
                abs(
                    window["net_nonpenalty_xg"]
                    - window["own_nonpenalty_xg"]
                    + window["opponent_nonpenalty_xg"]
                )
                < 1e-12
            )
        else:
            assert window["unknown_reasons"]
            assert window["net_nonpenalty_xg"] is None
        raw_checks += 1

weights = np.where(z == 1, 1 - e, e)
keys = [
    "own_shot_count",
    "own_nonpenalty_xg",
    "opponent_shot_count",
    "opponent_nonpenalty_xg",
    "net_nonpenalty_xg",
]
recalculated = {}
for horizon in (15, 20):
    subset = sorted(
        [w for w in windows if w["horizon_seconds"] == horizon], key=lambda w: w["row_index"]
    )
    assert [w["row_index"] for w in subset] == list(range(len(rows)))
    complete = np.array([w["observation_complete"] for w in subset])
    result = reported["horizons"][str(horizon)]["overlap_weighted"]
    all_means = []
    for treatment, group in ((0, "LATERAL"), (1, "FORWARD")):
        ids = np.flatnonzero(complete & (z == treatment) & (e >= 0.1) & (e <= 0.9))
        w = weights[ids]
        values = np.array([[subset[i][k] for k in keys] for i in ids])
        means = (w[:, None] * values).sum(axis=0) / w.sum()
        all_means.append(means)
        assert len(ids) == result["n_LATERAL_FORWARD"][treatment]
        for key, value in zip(keys, means):
            assert abs(value - result[group][key]) < 1e-12
    for key, value in zip(keys, all_means[1] - all_means[0]):
        assert abs(value - result["difference_FORWARD_minus_LATERAL"][key]) < 1e-12
    recalculated[str(horizon)] = {
        "complete": int(complete.sum()),
        "delta_net_npxg_per100": float((all_means[1][-1] - all_means[0][-1]) * 100),
    }

if not ALL_INITIAL:
    for treatment, group in ((0, "reference_LATERAL"), (1, "FORWARD")):
        ids = np.flatnonzero(z == treatment)
        for key in ("shot", "nonpenalty_xg", "nonpenalty_shot_count"):
            value = np.average([rows[i][key] for i in ids], weights=weights[ids])
            assert abs(value - natural["overlap_primary"][group][key]) < 1e-12

with (FIXED / "fixed_horizon_bootstrap.csv").open() as f:
    boot = list(csv.DictReader(f))
for horizon in (15, 20):
    bh = [r for r in boot if int(r["horizon"]) == horizon]
    assert len(bh) == 200
    for key in keys:
        interval = np.quantile([float(r[key]) for r in bh], [0.025, 0.975])
        assert np.allclose(
            interval,
            reported["horizons"][str(horizon)]["match_bootstrap_200_intervals"][key],
            atol=1e-12,
            rtol=0,
        )

sources = [
    FIXED / n
    for n in (
        [
            "initial_anchor_ledger.jsonl.gz",
            "fixed_horizon_ledger.jsonl.gz",
            "fixed_horizon_results.json",
            "fixed_horizon_bootstrap.csv",
        ]
        if ALL_INITIAL
        else [
            "analysis_ledger.jsonl.gz",
            "results.json",
            "fixed_horizon_ledger.jsonl.gz",
            "fixed_horizon_results.json",
            "model_vectors.npz",
            "fixed_horizon_bootstrap.csv",
        ]
    )
]
result = {
    "status": "PASS",
    "scope": "Independent raw SHOT membership and arithmetic check; not causal identification",
    "initial_decisions": len(rows),
    "raw_matches": len(by_match),
    "raw_fixed_window_checks": raw_checks,
    "unique_shots_seen_in_any_fixed_window_including_unknown_windows": len(all_fixed_shot_ids),
    "natural_and_fixed_weighted_estimates_recalculated": not ALL_INITIAL,
    "fixed_weighted_estimates_recalculated": True,
    "natural_completeness_filter_removed": ALL_INITIAL,
    "fixed_bootstrap_intervals_recalculated": True,
    "fixed_horizons": recalculated,
    "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    "limits": [
        "Observability flag construction was inspected, not independently relabeled",
        "Overlapping decision windows must not be summed into season xG",
        "Measured covariate balance does not verify unmeasured confounders",
    ],
}
(
    BASE
    / (
        "independent_all_initial_decision_acceptance.json"
        if ALL_INITIAL
        else "independent_decision_acceptance.json"
    )
).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(result, ensure_ascii=False, indent=2))
