"""At the second recorded ball action, does order add evidence about a subsequent first shot?

One row per assessable opening pair. Only the first two recorded progression
moves enter the features. Compare all prespecified representations on identical
rows and the same outcome, including a frequency-matched-dictionary baseline.
"""

import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "code/runtime"
PIPE = RUNTIME / "Group/IMPECT_Project_实施/outputs"
OUT = ROOT / "results/final_upgrade/landmark"


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def coarse(token):
    form, direct, side1, depth1, side2, depth2 = token.split("|")
    return "|".join((form, direct, depth1, depth2))


def feature_views(first, second, state, patterns):
    observed = (first["raw_token"], second["raw_token"])
    both = {"fine6": observed, "coarse4": tuple(map(coarse, observed))}
    point = second["end_raw_and_adjusted"]["adjCoordinates"]
    # Last observed ball endpoint; reception/control is deliberately not inferred.
    common = {
        "last_x": point["x"] / 52.5,
        "last_abs_y": abs(point["y"]) / 34,
        "elapsed_pair_start_gap": (second["period_elapsed_s"] - first["period_elapsed_s"]) / 20,
        **{
            key: str(state[key])
            for key in (
                "phase",
                "score_state",
                "manpower_group",
                "start_lane",
                "start_depth",
                "time_band",
                "is_home",
            )
        },
    }
    ap = {}
    bag = {}
    seq = {}
    for p in patterns:
        pattern = tuple(p["token_strings"])
        obs = both[p["representation"]]
        key = p["pattern_id"]
        if p["method"] == "apriori":
            if set(pattern).issubset(obs):
                ap[key] = 1
        else:
            # Preserve multiplicity, so a repeated event family requires two actual actions.
            if sorted(pattern) == sorted(obs):
                bag[key] = 1
            if pattern == obs:
                seq[key] = 1
    return (
        [
            common,
            common | ap,
            common | bag,
            common | seq,
            common | bag | {"ORDER_" + k: v for k, v in seq.items()},
        ],
        len(seq),
        len(bag),
    )


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    patterns = json.loads(
        (PIPE / "joint_pattern_freeze_v2/evidence/display_pattern_registry.json").read_text()
    )["patterns"]
    assert len(patterns) == 48 and all(len(p["token_strings"]) == 2 for p in patterns)
    outcome = {
        r["episode_id"]: r
        for r in records(
            RUNTIME
            / "output/outcome_causal_audit_2026-11-26/style_preshot_v2_outcomes/style_outcome_episode_ledger.jsonl.gz"
        )
    }
    context = {
        r["episode_id"]: r["state"]
        for r in records(PIPE / "opportunity_state_v1/all_main_arrival_portraits.jsonl.gz")
    }
    shots = {
        r["shot_id"]: r["index"] for r in records(PIPE / "analysis_join_v0_1/shot_outcome.jsonl.gz")
    }
    actions = defaultdict(list)
    for t in records(PIPE / "preprocessing_v1/token_ledger.jsonl.gz"):
        if t["episode_id"] in outcome and t["episode_progression_ordinal"] in (1, 2):
            actions[t["episode_id"]].append(t)
    rows = []
    counts = Counter()
    match_ids = [set(), set()]
    for eid, o in sorted(outcome.items()):
        pair = sorted(actions[eid], key=lambda x: x["raw_index"])
        if o["penalty_anchor"] or not o["complete"] or not o["first_shot_assessable"]:
            reason = "penalty_or_incomplete"
        elif len(pair) != 2:
            reason = "fewer_than_two_actions"
        elif any(p["is_barrier"] or not p["raw_token"] or not p["chain_id"] for p in pair):
            reason = "unobserved_token_or_chain"
        elif pair[0]["chain_id"] != pair[1]["chain_id"]:
            reason = "different_local_chains"
        elif pair[0]["period_id"] != pair[1]["period_id"] or not (
            0 <= pair[1]["period_elapsed_s"] - pair[0]["period_elapsed_s"] <= 20
        ):
            reason = "clock_or_gap"
        elif o["first_shot_id"] is not None and shots[o["first_shot_id"]] <= pair[1]["raw_index"]:
            reason = "first_shot_already_occurred"
        else:
            reason = "included"
        counts[reason] += 1
        if reason != "included":
            continue
        f, order, bag = feature_views(*pair, context[eid], patterns)
        assert (
            order <= bag
            and all(p["episode_id"] == eid for p in pair)
            and pair[0]["raw_index"] < pair[1]["raw_index"]
        )
        rows.append((eid, o, f, order, bag, pair[0]["event_id"], pair[1]["event_id"]))
        match_ids[o["split"] == "validation"].add(o["match_id"])
    assert not match_ids[0] & match_ids[1] and len(outcome) == sum(counts.values()) == 23102
    dev = np.array([o["split"] == "development" for _, o, *_ in rows])
    y = np.array([int(o["first_shot_np"]) for _, o, *_ in rows])
    yt = y[~dev]
    pred = {"development_mean": np.full(yt.size, y[dev].mean())}
    labels = [
        "context",
        "context_plus_Apriori",
        "context_plus_same24_unordered",
        "context_plus_same24_ordered",
        "context_plus_same24_unordered_and_ordered",
    ]
    for j, label in enumerate(labels):
        feature = [row[2][j] for row in rows]
        vec = DictVectorizer()
        x = vec.fit_transform([v for v, keep in zip(feature, dev) if keep])
        test = vec.transform([v for v, keep in zip(feature, dev) if not keep])
        model = LogisticRegression(C=1, max_iter=1000, tol=1e-7, solver="lbfgs").fit(x, y[dev])
        pred[label] = model.predict_proba(test)[:, 1]
    later = [row for row, d in zip(rows, dev) if not d]
    mids = np.array([row[1]["match_id"] for row in later])
    unique, idx = np.unique(mids, return_inverse=True)
    weights = np.random.default_rng(2792).multinomial(
        len(unique), np.full(len(unique), 1 / len(unique)), size=2000
    )

    def compare(a, b):
        change = (pred[a] - yt) ** 2 - (pred[b] - yt) ** 2
        bymatch = np.bincount(idx, weights=change)
        total = np.bincount(idx)
        ci = np.quantile((weights @ bymatch) / (weights @ total), [0.025, 0.975])
        return {"point": float(change.mean()), "paired_match_95": ci.tolist()}

    scores = {
        name: {
            "brier": float(np.mean((p - yt) ** 2)),
            "log_loss": float(log_loss(yt, p)),
            "average_precision": float(average_precision_score(yt, p)),
        }
        for name, p in pred.items()
    }
    score_rows = [{"method": k, **v} for k, v in scores.items()]
    write_csv(OUT / "baseline_comparison.csv", score_rows)
    write_csv(
        OUT / "later_predictions.csv",
        [
            {
                "episode_id": row[0],
                "match_id": row[1]["match_id"],
                "first_action_id": row[5],
                "second_action_id": row[6],
                "later_first_nonpenalty_shot": int(yt[i]),
                "matching_ordered_patterns": row[3],
                "matching_order_free_patterns": row[4],
                **{k: float(v[i]) for k, v in pred.items()},
            }
            for i, row in enumerate(later)
        ],
    )
    contrasts = {
        "added_order_beyond_same_tokens": compare(labels[4], labels[2]),
        "ordered_vs_Apriori": compare(labels[3], labels[1]),
        "ordered_vs_context": compare(labels[3], labels[0]),
    }
    out = {
        "question": "After observing the opening two recorded actions, does a frozen order marker improve the forecast of a subsequent first non-penalty shot before the same arrival window ends?",
        "design": "One record at second action, first two consecutive progression slots of the same local chain within 20s, primary complete non-penalty arrivals with no first shot as of that anchor. No future receipt, final style or future action used in predictors. Full-process outcome use limited to label and known follow-up.",
        "reference": "216 development games fit vocabulary for covariates and fixed-budget logistic models; 90 later, reused in-season matches score identical rows. Each model C=1. Order-free control preserves matched items and repeated counts of the 24 frozen ordered candidates; combined model adds distinct order indicators on top. Shift in task vs original mining deliberate.",
        "population_counts": dict(counts),
        "n_development": int(dev.sum()),
        "n_later": int((~dev).sum()),
        "development_matches": len(match_ids[0]),
        "later_matches": len(match_ids[1]),
        "n_first_shots_later": int(yt.sum()),
        "later_at_least_one_frozen_ordered": sum(row[3] > 0 for row in later),
        "later_at_least_one_orderfree": sum(row[4] > 0 for row in later),
        "scores": scores,
        "brier_differences_lower_better": contrasts,
        "uncertainty": "2000 paired whole-match bootstraps on later games, fixed predictions. Descriptive usefulness of reviewing paths is distinct from incremental forecasting or a decision effect.",
    }
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
