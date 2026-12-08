# Resolve portable paths before importing local analysis modules.
# ruff: noqa: E402
#!/usr/bin/env python3
"""Exploratory geometry-based style clustering. Reads no shot/xG/goals/results.
First-SHOT-before-cutoff paths are retrospective initial-creation process objects, never pre-action treatments.
"""

# PORTABLE_RUNTIME_ROOT_V1
from pathlib import Path as _PortablePath


def _portable_runtime_root():
    for _candidate in _PortablePath(__file__).resolve().parents:
        if (_candidate / "Group/IMPECT_Project_实施").is_dir() and (_candidate / "output").is_dir():
            return _candidate
    raise FileNotFoundError("Cannot find packaged code/runtime containing Group and output")


_PORTABLE_RUNTIME_ROOT_TEXT = str(_portable_runtime_root())
import csv
import gzip
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

ROOT = Path(_PORTABLE_RUNTIME_ROOT_TEXT)
BASE = ROOT / "Group/IMPECT_Project_实施"
PRE = BASE / "outputs/preprocessing_v1"
OUT = ROOT / "output/football_value_redesign_2026-11-26/style_preshot_v2"


def rows(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def save(name, x):
    (OUT / name).write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def gzwrite(name, rs):
    with gzip.open(OUT / name, "wt", encoding="utf8") as f:
        for x in rs:
            f.write(
                json.dumps(x, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
            )


def csvwrite(name, rs):
    if not rs:
        return
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)


GROUPS = {
    "direction_geometry": [
        "forward_distance_share",
        "backward_distance_share",
        "lateral_distance_share",
        "mean_action_distance_m",
        "mean_abs_lateral_m",
    ],
    "depth_transition": [
        "ft_to_deeper_share",
        "ft_to_behind_share",
        "behind_to_ft_share",
        "box_to_outside_share",
        "box_endpoint_share",
        "depth_advance_share",
        "depth_retreat_share",
    ],
    "channel_transition": [
        "wide_to_inside_share",
        "inside_to_wide_share",
        "opposite_flank_share",
        "same_lane_share",
        "wing_start_share",
        "halfspace_start_share",
        "central_start_share",
    ],
    "supply_form": [
        "carry_share",
        "ground_share",
        "aerial_share",
        "low_cross_share",
        "high_cross_share",
        "header_share",
    ],
    "continuation": [
        "back_then_forward_share",
        "lateral_then_forward_share",
        "pass_then_carry_share",
        "carry_then_pass_share",
        "direction_change_share",
        "retreat_return_flag",
    ],
    "observed_tempo": ["log_median_progression_start_gap_s", "log_p75_progression_start_gap_s"],
}
COLS = [c for g in GROUPS.values() for c in g]
PROTOCOL = {
    "scope": "new posthoc exploratory model; Group frozen baseline remains unchanged",
    "object": "primary first-FT episode, only PASS/DRIBBLE strictly before first window SHOT; no-SHOT uses original window; arrival-at-SHOT separate",
    "outcomes_read_for_features_or_k": False,
    "source_fields": [
        "feature_table eligibility and legacy features",
        "behavior_action_ledger geometry, form, lane, depth, index, raw_time, chain",
        "original cluster labels only for comparison",
    ],
    "eligibility": "original main retained; new qualification independently checks prefix completeness and every included action geometry/form/5-lane/depth/local membership; >=2 actions and >=1 same-local consecutive pair; original qualification is audit metadata only",
    "single_action": "separate simple-action regime; not fake zero cluster input",
    "fit_matches": "original 216 development",
    "application_matches": "original 90; reused and exploratory, not new untouched holdout",
    "groups": GROUPS,
    "feature_group_weight": "equal 1/6; z population standardize on development then clip [-4,4], group multiply sqrt(1/(6*n_active_columns)); no action count or duration input",
    "candidate_k": [3, 4, 5, 6, 7],
    "kmeans": {"seed": 23, "n_init": 20, "algorithm": "lloyd", "max_iter": 300, "tol": 0.0001},
    "bootstrap": {
        "whole_match_draws": 12,
        "seed": 2026112601,
        "refit_same_frozen_transform": True,
        "sample_weight": "match multiplicity",
        "not_confidence_intervals": True,
    },
    "selection_rule": "Candidates with all clusters >=5% and median whole-match bootstrap ARI >=.75 and min ARI >=.5; choose smallest k within .02 silhouette of best qualified. If none qualifies, only exploratory numeric groups, no accepted football taxonomy.",
    "silhouette_sample": {"max_n": 2000, "seed": 2026112602},
    "descriptive_limit": "First-SHOT prehistory includes future supply endpoint geometry and observed tempo within the initial process; no post-first-SHOT actions. Not a pre-action treatment or causal/forecast feature. Supply endpoints do not confirm reception.",
    "tempo_definition": "Within same frozen local chain, differences between successive PASS/DRIBBLE recorded STARTs; not ball speed or player decision time",
    "no_bridge": "No consecutive relation or gap created across local chains",
    "source_file_hashes": {},
}


@dataclass
class PreshotFeatures:
    """Pre-shot model inputs and the assignments' full coverage cohort."""

    allmeta: dict
    eligible: dict
    prefix_status: dict
    prefix_reasons: dict
    first_shot: dict
    original_n: dict
    original_elig: dict
    episodes: dict
    features: dict
    examples: dict
    paircount: dict
    ids: dict[str, list[str]]
    x: dict[str, np.ndarray]


def prepare_features(base=BASE):
    """Construct the original 33 features; the shot index supplies a cutoff only."""
    pre = base / "outputs/preprocessing_v1"
    allmeta = {}
    eligible = {}
    prefix_status = {}
    prefix_reasons = {}
    first_shot = {}
    original_n = {}
    original_elig = {}
    for f in rows(pre / "feature_table.jsonl.gz"):
        if f["header_variant"] == "primary" and f["main_observation_eligible"]:
            allmeta[f["episode_id"]] = f
    shotindex = {
        r["shot_id"]: r["index"]
        for r in rows(base / "outputs/analysis_join_v0_1/shot_outcome.jsonl.gz")
    }
    episodes = {
        ep["episode_id"]: ep
        for ep in rows(pre / "episode_first_ft.jsonl.gz")
        if ep["episode_id"] in allmeta
    }
    allacts = defaultdict(list)
    for a in rows(pre / "behavior_action_ledger.jsonl.gz"):
        if a["header_variant"] == "primary" and a["episode_id"] in allmeta:
            allacts[a["episode_id"]].append(a)
    acts = {}
    allowed_lanes = {"LEFT_WING", "LEFT_HALF_SPACE", "CENTER", "RIGHT_HALF_SPACE", "RIGHT_WING"}
    for eid, f in allmeta.items():
        ep = episodes[eid]
        stop = min((shotindex[sid] for sid in ep["window_shot_ids"]), default=None)
        first_shot[eid] = stop
        aa = sorted(
            (a for a in allacts[eid] if stop is None or a["index"] < stop), key=lambda a: a["index"]
        )
        original_n[eid] = f["denominators"]["progression_actions"]
        original_elig[eid] = f["cluster_eligible"]
        n = len(aa)
        chains = defaultdict(list)
        for a in aa:
            chains[a["chain_id"]].append(a)
        pairs = sum(max(0, len(ch) - 1) for ch in chains.values())
        reasons = []
        if stop is None and not ep["window_followup_complete"]:
            reasons.append("INITIAL_WINDOW_END_INCOMPLETE")
        for a in aa:
            if a["geometry"] is None:
                reasons.append("UNKNOWN_PREFIX_GEOMETRY")
            if a["start_lane"] not in allowed_lanes or a["end_lane"] not in allowed_lanes:
                reasons.append("UNKNOWN_PREFIX_LANE")
            if a["start_depth_rank"] is None or a["end_depth_rank"] is None:
                reasons.append("UNKNOWN_PREFIX_DEPTH")
            if a["form"] not in {"carry", "ground", "aerial", "cross", "header"}:
                reasons.append("UNKNOWN_PREFIX_FORM")
            if a["chain_id"] is None:
                reasons.append("UNKNOWN_PREFIX_CHAIN_MEMBERSHIP")
        if ep["first_ft_anchor_action_type"] == "SHOT":
            status = "ARRIVAL_AT_SHOT"
        elif reasons:
            status = "INPUT_INCOMPLETE_OR_UNKNOWN"
        elif n == 0:
            status = "ZERO_ACTION_INITIAL_PROCESS"
        elif n == 1:
            status = "SIMPLE_ONE_ACTION_SEPARATE"
        elif pairs == 0:
            status = "MULTI_ACTION_BUT_NO_WITHIN_CHAIN_PAIR"
        else:
            status = "ASSIGNED_EXPLORATORY_GEOMETRY"
        prefix_status[eid] = status
        prefix_reasons[eid] = sorted(set(reasons))
        f["denominators"] = dict(f["denominators"])
        f["denominators"]["progression_actions"] = n
        f["denominators"]["candidate_consecutive_progression_pairs"] = pairs
        f["observed_span_s"] = max(
            (
                a["raw_time"]
                - (ep["first_ft_strict_period_elapsed_s"] + (10000 if ep["period_id"] == 2 else 0))
                for a in aa
            ),
            default=0.0,
        )
        if status == "ASSIGNED_EXPLORATORY_GEOMETRY":
            eligible[eid] = f
            acts[eid] = aa
    features = {}
    examples = {}
    paircount = {}
    for eid, aa in acts.items():
        aa.sort(key=lambda a: a["index"])
        n = len(aa)
        chains = defaultdict(list)
        for a in aa:
            chains[a["chain_id"]].append(a)
        # Pair consecutive progression actions within each local chain, never across chains.
        pairs = [(a, b) for ch in chains.values() for a, b in zip(ch, ch[1:])]
        pn = len(pairs)
        if not pn:
            raise AssertionError("Eligible no pair")
        ds = [float(a["geometry"]["displacement"]) for a in aa]
        dx = [float(a["geometry"]["dx"]) for a in aa]
        dy = [float(a["geometry"]["dy"]) for a in aa]
        dist = sum(ds)
        dirs = [a["geometry"]["direction"] for a in aa]
        gaps = [float(b["raw_time"] - a["raw_time"]) for a, b in pairs]
        assert min(gaps) > 0

        def avg(pred):
            return sum(pred(a) for a in aa) / n

        def pairavg(pred):
            return sum(pred(a, b) for a, b in pairs) / pn

        def side(item_record):
            return (
                "L"
                if item_record.startswith("LEFT_")
                else "R"
                if item_record.startswith("RIGHT_")
                else "C"
            )

        def wing(item_record):
            return item_record in {"LEFT_WING", "RIGHT_WING"}

        def inside(item_record):
            return item_record in {"LEFT_HALF_SPACE", "CENTER", "RIGHT_HALF_SPACE"}

        retreatreturn = False
        for ch in chains.values():
            retreat = False
            for a in ch:
                if a["start_depth_rank"] >= 3 and a["end_depth_rank"] < 3:
                    retreat = True
                if retreat and a["start_depth_rank"] < 3 and a["end_depth_rank"] >= 3:
                    retreatreturn = True
        # Distance shares use total endpoint displacement. Form/zone shares use all actions.
        # Depth ranks: own box=0, first third=1, middle=2, final third=3, opponent box=4.
        v = {
            "forward_distance_share": sum(max(0, d) for d in dx) / dist if dist else 0.0,
            "backward_distance_share": sum(max(0, -d) for d in dx) / dist if dist else 0.0,
            "lateral_distance_share": sum(abs(d) for d in dy) / dist if dist else 0.0,
            "mean_action_distance_m": sum(ds) / n,
            "mean_abs_lateral_m": sum(abs(d) for d in dy) / n,
            "ft_to_deeper_share": avg(
                lambda a: a["start_depth_rank"] == 3 and a["end_depth_rank"] == 4
            ),
            "ft_to_behind_share": avg(lambda a: a["start_depth_rank"] >= 3 and a["end_depth_rank"] < 3),
            "behind_to_ft_share": avg(lambda a: a["start_depth_rank"] < 3 and a["end_depth_rank"] >= 3),
            "box_to_outside_share": avg(
                lambda a: a["start_depth_rank"] == 4 and a["end_depth_rank"] < 4
            ),
            "box_endpoint_share": avg(lambda a: a["end_depth_rank"] == 4),
            "depth_advance_share": avg(lambda a: a["end_depth_rank"] > a["start_depth_rank"]),
            "depth_retreat_share": avg(lambda a: a["end_depth_rank"] < a["start_depth_rank"]),
            "wide_to_inside_share": avg(lambda a: wing(a["start_lane"]) and inside(a["end_lane"])),
            "inside_to_wide_share": avg(lambda a: inside(a["start_lane"]) and wing(a["end_lane"])),
            "opposite_flank_share": avg(
                lambda a: {side(a["start_lane"]), side(a["end_lane"])} == {"L", "R"}
            ),
            "same_lane_share": avg(lambda a: a["start_lane"] == a["end_lane"]),
            "wing_start_share": avg(lambda a: wing(a["start_lane"])),
            "halfspace_start_share": avg(
                lambda a: a["start_lane"] in {"LEFT_HALF_SPACE", "RIGHT_HALF_SPACE"}
            ),
            "central_start_share": avg(lambda a: a["start_lane"] == "CENTER"),
            "carry_share": avg(lambda a: a["form"] == "carry"),
            "ground_share": avg(lambda a: a["form"] == "ground"),
            "aerial_share": avg(lambda a: a["form"] == "aerial"),
            "low_cross_share": avg(lambda a: a["raw_action"] == "LOW_CROSS"),
            "high_cross_share": avg(lambda a: a["raw_action"] == "HIGH_CROSS"),
            "header_share": avg(lambda a: a["form"] == "header"),
            "back_then_forward_share": pairavg(
                lambda a, b: (
                    a["geometry"]["direction"] == "BACKWARD" and b["geometry"]["direction"] == "FORWARD"
                )
            ),
            "lateral_then_forward_share": pairavg(
                lambda a, b: (
                    a["geometry"]["direction"] == "LATERAL" and b["geometry"]["direction"] == "FORWARD"
                )
            ),
            "pass_then_carry_share": pairavg(
                lambda a, b: a["action_type"] == "PASS" and b["action_type"] == "DRIBBLE"
            ),
            "carry_then_pass_share": pairavg(
                lambda a, b: a["action_type"] == "DRIBBLE" and b["action_type"] == "PASS"
            ),
            "direction_change_share": pairavg(
                lambda a, b: a["geometry"]["direction"] != b["geometry"]["direction"]
            ),
            "retreat_return_flag": float(retreatreturn),
            "log_median_progression_start_gap_s": math.log1p(float(np.median(gaps))),
            "log_p75_progression_start_gap_s": math.log1p(float(np.quantile(gaps, 0.75))),
        }
        assert set(v) == set(COLS)
        features[eid] = v
        paircount[eid] = pn
        examples[eid] = [
            {
                "event_id": a["event_id"],
                "index": a["index"],
                "chain_id": a["chain_id"],
                "raw_time": a["raw_time"],
                "action": a["raw_action"],
                "form": a["form"],
                "direction": a["geometry"]["direction"],
                "start_lane": a["start_lane"],
                "end_lane": a["end_lane"],
                "start_depth": a["start_zone"],
                "end_depth": a["end_zone"],
                "start_xy": a["start"]["adjCoordinates"],
                "end_xy": a["end"]["adjCoordinates"],
            }
            for a in aa
        ]
    ids = {
        s: sorted(eid for eid, f in eligible.items() if f["split"] == s)
        for s in ["development", "validation"]
    }
    x = {s: np.array([[features[eid][c] for c in COLS] for eid in ids[s]], dtype=float) for s in ids}
    return PreshotFeatures(
        allmeta=allmeta,
        eligible=eligible,
        prefix_status=prefix_status,
        prefix_reasons=prefix_reasons,
        first_shot=first_shot,
        original_n=original_n,
        original_elig=original_elig,
        episodes=episodes,
        features=features,
        examples=examples,
        paircount=paircount,
        ids=ids,
        x=x,
    )


def fit_transform(data):
    """Fit scaling on development entries and apply it unchanged to later matches."""
    x, ids = data.x, data.ids
    mu = x["development"].mean(0)
    sd = x["development"].std(0)
    active = sd > 1e-12
    sd[~active] = 1.0
    factors = np.zeros(len(COLS))
    for group, cs in GROUPS.items():
        ii = [COLS.index(c) for c in cs if active[COLS.index(c)]]
        for i in ii:
            factors[i] = math.sqrt(1 / (len(GROUPS) * len(ii)))
    z = {s: np.clip((a - mu) / sd, -4, 4) * factors for s, a in x.items()}
    return z, {
        "columns": COLS,
        "mean": mu.tolist(),
        "std": sd.tolist(),
        "active": active.tolist(),
        "factors": factors.tolist(),
        "dev_n": len(ids["development"]),
        "app_n": len(ids["validation"]),
    }


def new_kmeans(k):
    return KMeans(
        n_clusters=k, random_state=23, n_init=20, algorithm="lloyd", max_iter=300, tol=1e-4
    )


def assignment_rows(data, labels, selected, display, old=None):
    """Include unassigned entries so downstream coverage keeps the same denominator."""
    old = old or {}
    assign = []
    posmaps = {s: {eid: i for i, eid in enumerate(data.ids[s])} for s in data.ids}
    for eid, f in sorted(data.allmeta.items()):
        status = data.prefix_status[eid]
        a = {
            "episode_id": eid,
            "parent_id": f["parent_id"],
            "match_id": f["match_id"],
            "squad_id": f["squad_id"],
            "split": f["split"],
            "status": status,
            "reasons": data.prefix_reasons[eid],
            "action_count": f["denominators"]["progression_actions"],
            "original_full_episode_action_count": data.original_n[eid],
            "original_cluster_eligible": data.original_elig[eid],
            "first_shot_index": data.first_shot[eid],
            "shot_at_arrival": data.episodes[eid]["first_ft_anchor_action_type"] == "SHOT",
            "legacy_k2": old.get(eid),
            "selected_qualified_k": selected,
            "display_k": display,
            "cluster_label": None,
            "all_candidate_labels": {},
        }
        if eid in data.features:
            pos = posmaps[f["split"]][eid]
            a["cluster_label"] = int(labels[display][f["split"]][pos])
            a["all_candidate_labels"] = {str(k): int(labels[k][f["split"]][pos]) for k in labels}
        assign.append(a)
    return assign


def main():
    """Run the original candidate search and its historical comparison."""
    OUT.mkdir(exist_ok=True)
    for p in [
        PRE / "feature_table.jsonl.gz",
        PRE / "behavior_action_ledger.jsonl.gz",
        PRE / "episode_first_ft.jsonl.gz",
        BASE / "outputs/analysis_join_v0_1/shot_outcome.jsonl.gz",
    ]:
        PROTOCOL["source_file_hashes"][str(p.relative_to(ROOT))] = hashlib.sha256(
            p.read_bytes()
        ).hexdigest()
    save("protocol_before_fit.json", PROTOCOL)
    data = prepare_features()
    eligible, features, examples = data.eligible, data.features, data.examples
    paircount, ids, x = data.paircount, data.ids, data.x
    z, transform = fit_transform(data)
    mu, sd = np.array(transform["mean"]), np.array(transform["std"])
    save("fitted_transform.json", transform)
    gzwrite(
        "all_geometry_features.jsonl.gz",
        (
            {
                "episode_id": eid,
                "match_id": eligible[eid]["match_id"],
                "squad_id": eligible[eid]["squad_id"],
                "split": eligible[eid]["split"],
                "features": features[eid],
                "action_count_descriptor_only": eligible[eid]["denominators"]["progression_actions"],
                "observed_span_s_descriptor_only": eligible[eid]["observed_span_s"],
                "same_local_pair_count": paircount[eid],
            }
            for s in ids
            for eid in ids[s]
        ),
    )
    mid = np.array([eligible[eid]["match_id"] for eid in ids["development"]])
    matches = np.unique(mid)
    midx = {m: i for i, m in enumerate(matches)}
    mi = np.array([midx[m] for m in mid])
    rng = np.random.default_rng(2026112601)
    draws = rng.integers(0, len(matches), size=(12, len(matches)))
    ws = np.array([np.bincount(d, minlength=len(matches))[mi] for d in draws])
    np.savez_compressed(OUT / "bootstrap_match_weights.npz", matches=matches, draws=draws)
    rr = np.random.default_rng(2026112602)
    sample = np.sort(rr.choice(len(mid), min(2000, len(mid)), replace=False))
    models = {}
    labels = {}
    evals = []
    boot = []
    with threadpool_limits(limits=1):
        for k in [3, 4, 5, 6, 7]:
            t = time.monotonic()
            model = new_kmeans(k).fit(z["development"])
            lab = model.labels_
            pred = model.predict(z["validation"])
            labels[k] = {"development": lab, "validation": pred}
            counts = np.bincount(lab, minlength=k)
            sil = float(silhouette_score(z["development"][sample], lab[sample]))
            aris = []
            for b, w in enumerate(ws):
                bm = KMeans(
                    n_clusters=k,
                    random_state=2300 + b,
                    n_init=5,
                    algorithm="lloyd",
                    max_iter=300,
                    tol=1e-4,
                ).fit(z["development"], sample_weight=w)
                ari = float(adjusted_rand_score(lab, bm.predict(z["development"])))
                aris.append(ari)
                boot.append({"k": k, "replicate": b, "ARI_all_dev": ari})
            models[k] = model
            evals.append(
                {
                    "k": k,
                    "silhouette": sil,
                    "minimum_cluster_share": float(counts.min() / len(lab)),
                    "cluster_sizes": counts.tolist(),
                    "bootstrap_ARI_median": float(np.median(aris)),
                    "bootstrap_ARI_minimum": min(aris),
                    "bootstrap_ARI_maximum": max(aris),
                    "runtime_s": time.monotonic() - t,
                }
            )
            print(json.dumps(evals[-1]), flush=True)
    qualified = [
        e
        for e in evals
        if e["minimum_cluster_share"] >= 0.05
        and e["bootstrap_ARI_median"] >= 0.75
        and e["bootstrap_ARI_minimum"] >= 0.5
    ]
    selected = (
        min(
            (e for e in qualified if e["silhouette"] >= max(q["silhouette"] for q in qualified) - 0.02),
            key=lambda e: e["k"],
        )["k"]
        if qualified
        else None
    )
    # A numeric display candidate is reported even when no candidate qualifies; never accepted as a validated taxonomy.
    display = selected or max(evals, key=lambda e: e["silhouette"])["k"]
    old = {}
    for p in [
        BASE / "outputs/kmeans_development_v1/cluster_assignment_development.jsonl.gz",
        BASE / "outputs/temporal_recheck_v1/cluster/cluster_assignments_validation.jsonl.gz",
    ]:
        for a in rows(p):
            if a.get("header_variant") == "primary" and a.get("cluster_label") is not None:
                old[a["episode_id"]] = a["cluster_label"]
    comparison = []
    for s in ids:
        common = np.array([i for i, eid in enumerate(ids[s]) if eid in old])
        ol = np.array([old[ids[s][i]] for i in common])
        sample_common = common[: min(2000, len(common))]
        base_labels = np.array([old[ids[s][i]] for i in sample_common])
        comparison.append(
            {
                "split": s,
                "new_n": len(ids[s]),
                "original_baseline_available_n": len(common),
                "new_k": display,
                "ARI_vs_original_k2_on_common": float(
                    adjusted_rand_score(ol, labels[display][s][common])
                ),
                "original_k2_silhouette_in_new_feature_space": float(
                    silhouette_score(z[s][sample_common], base_labels)
                ),
            }
        )
    assign = assignment_rows(data, labels, selected, display, old)
    gzwrite("episode_assignments.jsonl.gz", assign)
    profiles = []
    cases = []
    for s in ids:
        lab = labels[display][s]
        for c in range(display):
            ii = np.flatnonzero(lab == c)
            raw = x[s][ii]
            squared = ((z[s][ii] - models[display].cluster_centers_[c]) ** 2).sum(1)
            order = ii[np.argsort(squared)[:3]]
            rawmean = raw.mean(0)
            zmean = (rawmean - mu) / sd
            top = np.argsort(abs(zmean))[::-1][:10]
            p = {
                "split": s,
                "cluster": c,
                "n": len(ii),
                "share_eligible": len(ii) / len(lab),
                "match_count": len({eligible[ids[s][j]]["match_id"] for j in ii}),
                "team_count": len({eligible[ids[s][j]]["squad_id"] for j in ii}),
                "raw_feature_means": dict(zip(COLS, map(float, rawmean))),
                "top_deviations_global_sd": [
                    {"feature": COLS[j], "z_mean": float(zmean[j]), "raw_mean": float(rawmean[j])}
                    for j in top
                ],
                "action_count_median_descriptor": float(
                    np.median([eligible[ids[s][j]]["denominators"]["progression_actions"] for j in ii])
                ),
                "action_count_mean_descriptor": float(
                    np.mean([eligible[ids[s][j]]["denominators"]["progression_actions"] for j in ii])
                ),
                "legacy_k2_counts": dict(
                    Counter(str(old.get(ids[s][j], "UNASSIGNED_OLD")) for j in ii)
                ),
            }
            profiles.append(p)
            for rank, j in enumerate(order):
                eid = ids[s][j]
                cases.append(
                    {
                        "split": s,
                        "cluster": c,
                        "representative_rank": rank + 1,
                        "episode_id": eid,
                        "match_id": eligible[eid]["match_id"],
                        "squad_id": eligible[eid]["squad_id"],
                        "features": features[eid],
                        "actions": examples[eid],
                    }
                )
    summary = {
        "selected_qualified_k": selected,
        "numeric_display_k": display,
        "qualification": "QUALIFIED_BY_PRESTATED_EXPLORATORY_RULE"
        if selected
        else "NONE_QUALIFIED_NO_ACCEPTED_TAXONOMY",
        "k_evaluations": evals,
        "original_baseline_comparison": comparison,
        "status_counts": {
            s: dict(Counter(a["status"] for a in assign if a["split"] == s)) for s in ids
        },
        "feature_count": len(COLS),
        "groups": GROUPS,
        "result_association_not_performed_by_this_script": True,
        "no_outcome_feature_reads": True,
    }
    save("model_selection_and_summary.json", summary)
    save("cluster_profiles.json", profiles)
    save("representative_paths.json", cases)
    save(
        "fitted_centroids.json",
        {
            "selected_qualified_k": selected,
            "numeric_display_k": display,
            "columns": COLS,
            "centroids": {str(k): m.cluster_centers_.tolist() for k, m in models.items()},
        },
    )
    csvwrite(
        "k_evaluations.csv", [{**e, "cluster_sizes": json.dumps(e["cluster_sizes"])} for e in evals]
    )
    csvwrite("bootstrap_stability.csv", boot)
    np.savez_compressed(
        OUT / "all_candidate_predictions.npz",
        **{f"{s}_k{k}": v[s] for k, v in labels.items() for s in ids},
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
