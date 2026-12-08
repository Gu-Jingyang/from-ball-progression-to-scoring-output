#!/usr/bin/env python3
"""Predict with frozen development transforms/centroids; never fit or select.

Only writes outputs/temporal_recheck_v1/cluster. Existing first-FT context is
used for coverage, not chance/state inference. Outcome tables are not read.
"""

from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def rows(p):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def save(p, obj):
    p.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def jsonl(p, data):
    with gzip.GzipFile(filename="", fileobj=p.open("wb"), mode="wb", mtime=0) as binary:
        for r in data:
            binary.write(
                (
                    json.dumps(r, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
                ).encode()
            )


def csv_save(p, data):
    if not data:
        return
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def stats(a):
    x = np.asarray([v for v in a if v is not None and np.isfinite(v)], float)
    return {
        "n": len(x),
        "mean": float(x.mean()) if len(x) else None,
        "median": float(np.median(x)) if len(x) else None,
        "p10": float(np.quantile(x, 0.1)) if len(x) else None,
        "p90": float(np.quantile(x, 0.9)) if len(x) else None,
    }


def spread(a):
    a = np.asarray(a, float)
    return {
        "n": len(a),
        "median": float(np.median(a)),
        "p025": float(np.quantile(a, 0.025)),
        "p975": float(np.quantile(a, 0.975)),
        "minimum": float(a.min()),
        "maximum": float(a.max()),
    }


def length_bin(n, bins):
    if n == 0:
        return "0"
    for lo, hi in bins:
        if n >= lo and (hi is None or n <= hi):
            return str(lo) if hi == lo else f"{lo}-{hi if hi is not None else '+'}"
    return "UNKNOWN"


def predict(x, model):
    indices = model["indices"]
    centers = np.asarray(model["centers"], float)
    distance = ((x[:, None, indices] - centers[None, :, :]) ** 2).sum(axis=2)
    label = distance.argmin(axis=1)
    ordered = np.sort(distance, axis=1)
    return label, distance[np.arange(len(x)), label], ordered[:, 1] - ordered[:, 0]


def missing_information(f):
    return (
        any(
            r.startswith("UNKNOWN_") or r == "NO_LOCAL_CHAIN_MEMBERSHIP"
            for r in f["cluster_ineligibility_reasons"]
        )
        or any(v > 0 for v in f.get("unknown_counts", {}).values())
        or any(
            v is None and f["applicability"].get(c) != "STRUCTURAL_NA"
            for c, v in f["features"].items()
        )
    )


def run(base):
    out = base / "outputs/temporal_recheck_v1/cluster"
    out.mkdir(parents=True, exist_ok=True)
    pre = base / "outputs/preprocessing_v1"
    dev = base / "outputs/kmeans_development_v1"
    joint = base / "outputs/joint_pattern_freeze_v2"
    source_names = [
        "configs/match_split_v1.json",
        "configs/development_experiments_v1.json",
        "outputs/preprocessing_v1/feature_transform.json",
        "outputs/preprocessing_v1/feature_table.jsonl.gz",
        "outputs/preprocessing_v1/feature_matrix.jsonl.gz",
        "outputs/preprocessing_v1/feature_model_samples.json",
        "outputs/preprocessing_v1/cluster_assignment_ledger.jsonl.gz",
        "outputs/preprocessing_v1/preprocessing_freeze_v1.json",
        "outputs/kmeans_development_v1/kmeans_parameter_freeze.json",
        "outputs/kmeans_development_v1/reference_models.json",
        "outputs/kmeans_development_v1/development_delivery_manifest.json",
        "outputs/kmeans_development_v1/candidate_labels.npz",
        "outputs/kmeans_development_v1/bootstrap_models.json",
        "outputs/kmeans_development_v1/sample_ids.json",
        "outputs/kmeans_development_v1/silhouette_sample_ids.json",
        "outputs/joint_pattern_freeze_v2/joint_pattern_interpretation_freeze_v2.json",
        "outputs/joint_pattern_freeze_v2/ready_for_temporal_recheck.json",
        "outputs/joint_pattern_freeze_v2/protocol_review/proposed_postfreeze_protocol_v2.json",
    ]
    before = {n: sha(base / n) for n in source_names}
    save(out / "source_hashes_before.json", before)
    checks = Counter()
    errors = []

    def check(name, ok, context=None):
        checks[name] += 1
        if not ok:
            errors.append({"check": name, "context": context})
            raise AssertionError((name, context))

    ready = load(joint / "ready_for_temporal_recheck.json")
    freeze = load(dev / "kmeans_parameter_freeze.json")
    protocol = load(joint / "protocol_review/proposed_postfreeze_protocol_v2.json")
    check("joint_ready", ready["ready"] and not ready["refit_or_reselection_allowed"])
    check(
        "joint_freeze_hash",
        sha(base.parent / ready["freeze"]["path_from_group"]) == ready["freeze"]["sha256"],
    )
    rootfreeze = load(joint / "joint_pattern_interpretation_freeze_v2.json")
    pbind = rootfreeze["temporal_and_opportunity_protocol"]
    check(
        "postfreeze_protocol_hash",
        before[
            "outputs/joint_pattern_freeze_v2/protocol_review/proposed_postfreeze_protocol_v2.json"
        ]
        == pbind["sha256"],
    )
    for n, digest in freeze["input_hashes"].items():
        check("frozen_input_sha256", sha(base / n) == digest, n)
    manifest = load(dev / "development_delivery_manifest.json")
    bound = {r["path_from_group"]: r for r in manifest["artifacts"]}
    for n in ["reference_models.json", "candidate_labels.npz", "bootstrap_models.json"]:
        p = dev / n
        r = bound[str(p.relative_to(base.parent))]
        check("development_model_artifact_sha256", sha(p) == r["sha256"], n)
    transform = load(pre / "feature_transform.json")
    columns = transform["columns"]
    clip = transform["z_clip_abs"]
    check(
        "transform_columns",
        columns == freeze["selected_model"]["columns"] and len(columns) == 36 and clip == 4,
    )
    check(
        "development_transform_only",
        transform["fit_split"] == "development" and transform["fit_variant"] == "primary",
    )
    cfg = load(base / "configs/development_experiments_v1.json")
    bins = cfg["kmeans"]["comparisons"]["comparable_length_bins"]
    split = load(base / "configs/match_split_v1.json")
    matches = {s: split[s]["match_ids"] for s in ["development", "validation"]}
    check(
        "whole_match_split",
        len(matches["development"]) == 216
        and len(matches["validation"]) == 90
        and not set(matches["development"]) & set(matches["validation"]),
    )
    model_samples = load(pre / "feature_model_samples.json")
    references = load(dev / "reference_models.json")
    models = {}
    for k in [2, 7]:
        for branch in ["full36", "without_scale34", "scale_only2"]:
            key = f"{branch}:k{k}"
            models[key] = references[key]
            check(
                "frozen_reference_model",
                models[key]["branch"] == branch and models[key]["k"] == k,
                key,
            )
    for key, n in [("full36:k2", "selected_model"), ("full36:k7", "secondary_diagnostic_model")]:
        check(
            "main_frozen_centers_exact",
            models[key]["centers"] == freeze[n]["centers"]
            and models[key]["seed"] == freeze[n]["seed"],
            key,
        )
    ledger = {r["episode_id"]: r for r in rows(pre / "cluster_assignment_ledger.jsonl.gz")}
    features = {r["episode_id"]: r for r in rows(pre / "feature_table.jsonl.gz")}
    matrix = {r["episode_id"]: r for r in rows(pre / "feature_matrix.jsonl.gz")}
    check("feature_ledger_ids", set(ledger) == set(features))
    check(
        "matrix_exact_eligibility",
        {i for i, r in ledger.items() if r["cluster_eligible"]} == set(matrix),
    )
    for r in ledger.values():
        check("untouched_preprocessing_labels", r["cluster_label"] is None, r["episode_id"])
        check(
            "no_original_whole_row_padding",
            r["whole_row_padding_applied"] is False,
            r["episode_id"],
        )
        check("split_match_membership", r["match_id"] in matches[r["split"]], r["episode_id"])
    clipping = []
    transformed = {}
    max_diff = 0.0
    clipped_records = []
    for eid, m in matrix.items():
        f = features[eid]
        item_record = ledger[eid]
        expected = []
        zs = []
        clipped_cols = []
        check(
            "eligibility_no_true_missing",
            item_record["main_observation_eligible"]
            and item_record["window_followup_complete"]
            and item_record["progression_action_count"] > 0
            and not missing_information(f),
            eid,
        )
        check(
            "feature_eligibility_reasons",
            f["cluster_eligible"] and not f["cluster_ineligibility_reasons"],
            eid,
        )
        for col in columns:
            st = transform["statistics"][col]
            val = f["features"][col]
            if val is None:
                check(
                    "structural_only_neutral_transform",
                    f["applicability"][col] == "STRUCTURAL_NA",
                    {"episode_id": eid, "column": col},
                )
            z = (
                0.0
                if val is None or not st["active"]
                else (val - st["mean"]) / st["population_std"]
            )
            zs.append(z)
            expected.append(max(-clip, min(clip, z)) * st["group_factor"] if st["active"] else 0.0)
            if abs(z) > clip:
                clipped_cols.append(col)
                clipped_records.append(
                    {
                        "episode_id": eid,
                        "parent_id": item_record["parent_id"],
                        "match_id": item_record["match_id"],
                        "split": item_record["split"],
                        "header_variant": item_record["header_variant"],
                        "column": col,
                        "raw_value": val,
                        "unclipped_z": z,
                        "clipped_z": max(-clip, min(clip, z)),
                        "observed": f["applicability"][col],
                    }
                )
        expected = np.asarray(expected, float)
        actual = np.asarray(m["model_input"], float)
        d = float(np.max(np.abs(expected - actual)))
        max_diff = max(max_diff, d)
        check(
            "matrix_recomputed_from_frozen_transform",
            np.allclose(expected, actual, rtol=1e-10, atol=1e-10),
            eid,
        )
        check(
            "structural_mask_preserved",
            m["structural_na_columns"] == item_record["structural_na_columns"],
            eid,
        )
        transformed[eid] = (expected, np.asarray(zs), clipped_cols)
    jsonl(out / "clipping_ledger.jsonl.gz", clipped_records)
    candidate_labels = np.load(dev / "candidate_labels.npz")
    bootstrap_models = load(dev / "bootstrap_models.json")
    cohort = {}
    assignment = []
    coverage = []
    reason_rows = []
    profiles = {}
    comparisons = []
    drift = []
    diagnostics = {}
    bootdraws = {}
    for variant in ["primary", "header_context"]:
        for s in ["development", "validation"]:
            key = f"{variant}:{s}"
            allrows = [
                r for r in ledger.values() if r["header_variant"] == variant and r["split"] == s
            ]
            main = [r for r in allrows if r["main_observation_eligible"]]
            ids = model_samples[key]
            check(
                "sample_ids_exact",
                len(ids) == len(set(ids))
                and set(ids) == {r["episode_id"] for r in main if r["cluster_eligible"]},
                key,
            )
            check(
                "parent_episode_one_to_one",
                len({r["parent_id"] for r in allrows}) == len(allrows),
                key,
            )
            check(
                "all_matches_retained", set(r["match_id"] for r in allrows) == set(matches[s]), key
            )
            x = np.asarray([transformed[i][0] for i in ids])
            z = np.asarray([transformed[i][1] for i in ids])
            pred = {k: predict(x, m) for k, m in models.items()}
            fs = [features[i] for i in ids]
            meta = [ledger[i] for i in ids]
            length = np.asarray([m["progression_action_count"] for m in meta])
            cohort[key] = {
                "allrows": allrows,
                "main": main,
                "ids": ids,
                "x": x,
                "z": z,
                "pred": pred,
                "meta": meta,
            }
            if key == "primary:development":
                check("development_id_order", ids == load(dev / "sample_ids.json"))
                for mk, model in models.items():
                    check(
                        "saved_development_labels_reproduced",
                        np.array_equal(pred[mk][0], candidate_labels[model["label_key"]]),
                        mk,
                    )
            main_by_match = Counter(r["match_id"] for r in main)
            counts = defaultdict(Counter)
            reasons = Counter()
            for r in allrows:
                f = features[r["episode_id"]]
                status = (
                    "ASSIGNED_FROZEN_MODEL"
                    if r["cluster_eligible"]
                    else r["cluster_assignment_status"]
                )
                dims = [
                    ("overall", "ALL"),
                    ("team", str(r["squad_id"])),
                    ("state_at_first_ft", r["score_state"] or "UNKNOWN"),
                    ("source", r["first_ft_source"] or "UNKNOWN"),
                    ("phase", r["first_ft_phase"] or "UNKNOWN"),
                    ("match", str(r["match_id"])),
                    ("match_team", f"{r['match_id']}:{r['squad_id']}"),
                    ("length", length_bin(r["progression_action_count"], bins)),
                    ("completeness", str(r["window_followup_complete"])),
                ]
                for dim, value in dims:
                    c = counts[(dim, value)]
                    c["descriptive"] += 1
                    c["main"] += r["main_observation_eligible"]
                    c["assigned"] += r["cluster_eligible"]
                    c["main_unassigned"] += (
                        r["main_observation_eligible"] and not r["cluster_eligible"]
                    )
                    c["one_action_main"] += (
                        r["main_observation_eligible"] and r["one_action_behavior"]
                    )
                    c["unknown_information_main"] += (
                        r["main_observation_eligible"] and r["unknown_feature_information"]
                    )
                    c["incomplete_main"] += (
                        r["main_observation_eligible"] and not r["window_followup_complete"]
                    )
                    c[status] += 1
                    for reason in r["eligibility_reasons"]:
                        reasons[(dim, value, reason)] += 1
            for (dim, value), c in sorted(counts.items()):
                coverage.append(
                    {
                        "cohort": key,
                        "dimension": dim,
                        "value": value,
                        "descriptive": c["descriptive"],
                        "main": c["main"],
                        "assigned": c["assigned"],
                        "main_unassigned": c["main_unassigned"],
                        "assigned_share_of_main": c["assigned"] / c["main"] if c["main"] else None,
                        "one_action_main": c["one_action_main"],
                        "unknown_information_main": c["unknown_information_main"],
                        "incomplete_main": c["incomplete_main"],
                        "no_behavior": c["NOT_ASSIGNABLE_NO_BEHAVIOR"],
                        "incomplete_window_status": c["NOT_ASSIGNABLE_INCOMPLETE_WINDOW"],
                        "missing_feature_status": c["NOT_ASSIGNABLE_MISSING_FEATURE_INFORMATION"],
                        "outside_main": c["OUTSIDE_MAIN_POPULATION"],
                    }
                )
            for (dim, value, reason), n in sorted(reasons.items()):
                reason_rows.append(
                    {
                        "cohort": key,
                        "dimension": dim,
                        "value": value,
                        "reason": reason,
                        "count": n,
                        "causes_overlap": True,
                    }
                )
            group_stats = {}
            for eligibility_name, rs in [
                ("assigned", [r for r in main if r["cluster_eligible"]]),
                ("unassigned", [r for r in main if not r["cluster_eligible"]]),
            ]:
                group_stats[eligibility_name] = {
                    "n": len(rs),
                    "distinct_matches": len({r["match_id"] for r in rs}),
                    "distinct_parents": len({r["parent_id"] for r in rs}),
                    "action_count": stats([r["progression_action_count"] for r in rs]),
                    "duration_s": stats([features[r["episode_id"]]["observed_span_s"] for r in rs]),
                    "raw_features": {
                        col: stats([features[r["episode_id"]]["features"][col] for r in rs])
                        for col in columns
                    },
                    "structural_na_count": sum(bool(r["structural_na_columns"]) for r in rs),
                    "unknown_information": sum(r["unknown_feature_information"] for r in rs),
                    "reason_counts": dict(
                        Counter(reason for r in rs for reason in r["eligibility_reasons"])
                    ),
                }
            rng = np.random.default_rng(protocol["temporal_reports"]["uncertainty"]["seed"])
            draws = rng.integers(0, len(matches[s]), size=(1000, len(matches[s])))
            multiplicity = np.stack([np.bincount(d, minlength=len(matches[s])) for d in draws])
            bootdraws[key] = draws.tolist()
            sampled_main = multiplicity @ np.asarray([main_by_match[mid] for mid in matches[s]])
            match_idx = {mid: j for j, mid in enumerate(matches[s])}
            for mk, model in models.items():
                labels, dist, margin = pred[mk]
                indices = model["indices"]
                centers = np.asarray(model["centers"])
                per_match = np.zeros((len(matches[s]), model["k"]), dtype=int)
                for r, c in zip(meta, labels):
                    per_match[match_idx[r["match_id"]], c] += 1
                sampled_counts = multiplicity @ per_match
                sampled_assigned = sampled_counts.sum(axis=1)
                model_profiles = []
                for c in range(model["k"]):
                    indexes = np.flatnonzero(labels == c)
                    cm = [meta[j] for j in indexes]
                    cf = [fs[j] for j in indexes]
                    model_profiles.append(
                        {
                            "cluster": c,
                            "n": len(indexes),
                            "share_of_assigned": len(indexes) / len(ids),
                            "share_of_all_main": len(indexes) / len(main),
                            "unique_matches": len({r["match_id"] for r in cm}),
                            "unique_parents": len({r["parent_id"] for r in cm}),
                            "share_of_main_match_bootstrap_95pct": [
                                float(v)
                                for v in np.quantile(
                                    sampled_counts[:, c] / sampled_main, [0.025, 0.975]
                                )
                            ],
                            "share_of_assigned_match_bootstrap_95pct": [
                                float(v)
                                for v in np.quantile(
                                    sampled_counts[:, c] / sampled_assigned, [0.025, 0.975]
                                )
                            ],
                            "action_count": stats([r["progression_action_count"] for r in cm]),
                            "observed_span_s": stats([f["observed_span_s"] for f in cf]),
                            "length_counts": dict(
                                Counter(length_bin(r["progression_action_count"], bins) for r in cm)
                            ),
                            "structural_na_n": sum(bool(r["structural_na_columns"]) for r in cm),
                            "team_counts": dict(Counter(r["team_name"] for r in cm)),
                            "state_counts_at_first_ft": dict(
                                Counter(r["score_state"] or "UNKNOWN" for r in cm)
                            ),
                            "phase_counts": dict(
                                Counter(r["first_ft_phase"] or "UNKNOWN" for r in cm)
                            ),
                            "source_counts": dict(
                                Counter(r["first_ft_source"] or "UNKNOWN" for r in cm)
                            ),
                            "features": {
                                col: stats([f["features"][col] for f in cf]) for col in columns
                            },
                            "denominators": {
                                d: stats([f["denominators"][d] for f in cf])
                                for d in fs[0]["denominators"]
                            },
                            "distance_to_frozen_centroid_squared": stats(dist[indexes]),
                            "frozen_margin_squared": stats(margin[indexes]),
                            "representative_episode_ids": [
                                ids[j]
                                for j in indexes[np.argsort(dist[indexes], kind="stable")[:2]]
                            ],
                            "boundary_episode_id": ids[indexes[np.argmin(margin[indexes])]]
                            if len(indexes)
                            else None,
                            "farthest_episode_id": ids[indexes[np.argmax(dist[indexes])]]
                            if len(indexes)
                            else None,
                        }
                    )
                by_length = []
                for binname in [length_bin(lo, bins) for lo, _ in bins]:
                    idx = np.asarray(
                        [
                            j
                            for j, r in enumerate(meta)
                            if length_bin(r["progression_action_count"], bins) == binname
                        ],
                        int,
                    )
                    non_scale = [j for j in indices if j not in transform["scale_only_indices"]]
                    part = x[idx][:, non_scale]
                    lab = labels[idx]
                    total_ss = (
                        float(((part - part.mean(axis=0)) ** 2).sum())
                        if len(idx) and non_scale
                        else 0.0
                    )
                    between_ss = (
                        sum(
                            len(sub) * float(((sub.mean(axis=0) - part.mean(axis=0)) ** 2).sum())
                            for c in range(model["k"])
                            if len(sub := part[lab == c])
                        )
                        if total_ss
                        else 0.0
                    )
                    by_length.append(
                        {
                            "length_bin": binname,
                            "n": len(idx),
                            "minimum_100_for_interpretation_met": len(idx) >= 100,
                            "cluster_counts": np.bincount(
                                labels[idx], minlength=model["k"]
                            ).tolist(),
                            "between_label_fraction_non_scale_variance": between_ss / total_ss
                            if total_ss
                            else None,
                            "non_scale_variance_note": "Descriptive variance of frozen labels within prespecified lengths; empirical group means are summaries, never replacement prediction centroids.",
                            "carry_share_by_cluster": {
                                str(c): stats(
                                    [
                                        fs[j]["features"]["carry_share"]
                                        for j in idx
                                        if labels[j] == c
                                    ]
                                )
                                for c in range(model["k"])
                            },
                            "non_scale_raw_features_by_cluster": {
                                str(c): {
                                    columns[j]: stats(
                                        [
                                            fs[i]["features"][columns[j]]
                                            for i in idx
                                            if labels[i] == c
                                        ]
                                    )
                                    for j in non_scale
                                }
                                for c in range(model["k"])
                            },
                            "ratio_denominators_by_cluster": {
                                str(c): {
                                    d: stats(
                                        [fs[j]["denominators"][d] for j in idx if labels[j] == c]
                                    )
                                    for d in fs[0]["denominators"]
                                }
                                for c in range(model["k"])
                            },
                            "structural_na_by_cluster": {
                                str(c): sum(
                                    bool(meta[j]["structural_na_columns"])
                                    for j in idx
                                    if labels[j] == c
                                )
                                for c in range(model["k"])
                            },
                        }
                    )
                groups = []
                for g, orig in transform["group_indices"].items():
                    local = [j for j, i in enumerate(indices) if i in orig]
                    if not local:
                        continue
                    own = ((x[:, indices][:, local] - centers[labels][:, local]) ** 2).sum()
                    # Fixed-center deviation from cohort mean: transfer diagnostic, not an ANOVA identity.
                    bt = (
                        (centers[labels][:, local] - x[:, indices][:, local].mean(axis=0)) ** 2
                    ).sum()
                    groups.append(
                        {
                            "group": g,
                            "dimensions": len(local),
                            "within_frozen_centroid_ss": float(own),
                            "fixed_center_between_proxy_ss": float(bt),
                        }
                    )
                ss = sum(g["fixed_center_between_proxy_ss"] for g in groups)
                for g in groups:
                    g["share_fixed_center_between_proxy_ss"] = (
                        g["fixed_center_between_proxy_ss"] / ss if ss else None
                    )
                sample_n = min(len(ids), cfg["kmeans"]["silhouette"]["maximum_sample"])
                sample = np.sort(
                    np.random.default_rng(cfg["kmeans"]["silhouette"]["sample_seed"]).choice(
                        len(ids), sample_n, replace=False
                    )
                )
                if key == "primary:development":
                    saved = load(dev / "silhouette_sample_ids.json")
                    lookup = {i: j for j, i in enumerate(ids)}
                    sample = np.asarray([lookup[i] for i in saved])
                sil = (
                    float(silhouette_score(x[sample][:, indices], labels[sample]))
                    if len(set(labels[sample])) > 1
                    else None
                )
                ensemble = []
                if variant == "primary":
                    for rep in range(50):
                        bkey = f"{model['branch']}:k{model['k']}:b{rep}"
                        if bkey in bootstrap_models:
                            bl, _, _ = predict(x, bootstrap_models[bkey])
                            ensemble.append(float(adjusted_rand_score(labels, bl)))
                profiles[f"{key}/{mk}"] = {
                    "profiles": model_profiles,
                    "length_strata": by_length,
                    "group_distances": groups,
                    "group_distance_note": "Fixed-centroid between proxy is a transfer diagnostic; not exact fitted-data variance decomposition. Profiles never update centroids.",
                    "silhouette": sil,
                    "silhouette_n": len(sample),
                    "silhouette_seed": 101,
                    "silhouette_episode_ids": [ids[j] for j in sample],
                    "frozen_development_bootstrap_ensemble_ari": spread(ensemble)
                    if ensemble
                    else None,
                    "ensemble_note": "Apply saved development bootstrap centroids without refitting. This is transfer assignment sensitivity, not new validation model stability.",
                }
                for j, r in enumerate(meta):
                    if s == "validation" and mk == "full36:k2":
                        m = {
                            k: v
                            for k, v in r.items()
                            if k not in ("label_status", "cluster_assignment_status")
                        }
                        m.update(
                            {
                                "cluster_label": int(labels[j]),
                                "cluster_label_k7_diagnostic": int(pred["full36:k7"][0][j]),
                                "without_scale34_k2_label": int(pred["without_scale34:k2"][0][j]),
                                "scale_only2_k2_label": int(pred["scale_only2:k2"][0][j]),
                                "cluster_assignment_status": "ASSIGNED_FROZEN_MODEL",
                                "label_status": "FROZEN_DEVELOPMENT_CENTROID_PREDICTION",
                                "model_label_key": model["label_key"],
                                "distance_squared_to_frozen_centroid": float(dist[j]),
                                "frozen_assignment_margin_squared": float(margin[j]),
                                "clipped_columns": transformed[r["episode_id"]][2],
                                "structural_na_neutral_transform_only": True,
                            }
                        )
                        assignment.append(m)
                # Full model counts for each actual match, including explicit zeros.
                for mid in matches[s]:
                    for c in range(model["k"]):
                        coverage.append(
                            {
                                "cohort": key,
                                "dimension": f"cluster_per_match/{mk}",
                                "value": f"{mid}:{c}",
                                "descriptive": None,
                                "main": main_by_match[mid],
                                "assigned": int(per_match[match_idx[mid], c]),
                                "main_unassigned": None,
                                "assigned_share_of_main": float(
                                    per_match[match_idx[mid], c] / main_by_match[mid]
                                )
                                if main_by_match[mid]
                                else None,
                                "one_action_main": None,
                                "unknown_information_main": None,
                                "incomplete_main": None,
                                "no_behavior": None,
                                "incomplete_window_status": None,
                                "missing_feature_status": None,
                                "outside_main": None,
                            }
                        )
            for k in [2, 7]:
                a = pred[f"full36:k{k}"][0]
                b = pred[f"without_scale34:k{k}"][0]
                c = pred[f"scale_only2:k{k}"][0]

                def tab(p, q):
                    return np.array(
                        [[int(((p == i) & (q == j)).sum()) for j in range(k)] for i in range(k)]
                    ).tolist()

                comparisons.append(
                    {
                        "cohort": key,
                        "k": k,
                        "full_vs_without_scale_ari": float(adjusted_rand_score(a, b)),
                        "full_vs_scale_only_ari": float(adjusted_rand_score(a, c)),
                        "without_scale_vs_scale_only_ari": float(adjusted_rand_score(b, c)),
                        "full_without_scale_contingency": tab(a, b),
                        "full_scale_only_contingency": tab(a, c),
                        "scale_dominance_flag": bool(adjusted_rand_score(a, c) >= 0.8),
                    }
                )
            diagnostics[key] = {
                "descriptive_episodes": len(allrows),
                "main_arrivals": len(main),
                "eligible_assigned": len(ids),
                "main_unassigned": len(main) - len(ids),
                "eligible_share_all_main": len(ids) / len(main),
                "distinct_matches": len(matches[s]),
                "distinct_main_parents": len({r["parent_id"] for r in main}),
                "distinct_assigned_parents": len({r["parent_id"] for r in meta}),
                "eligible_one_action": sum(r["one_action_behavior"] for r in meta),
                "any_clipped_episode_n": sum(bool(transformed[i][2]) for i in ids),
                "clipped_cell_n": int((np.abs(z) > clip).sum()),
                "clipped_cell_rate": float((np.abs(z) > clip).mean()),
                "selection_comparison": group_stats,
            }
            if s == "validation":
                for r in main:
                    if not r["cluster_eligible"]:
                        m = dict(r)
                        m.update(
                            {
                                "cluster_label": None,
                                "cluster_label_k7_diagnostic": None,
                                "without_scale34_k2_label": None,
                                "scale_only2_k2_label": None,
                                "label_status": "UNASSIGNED_ORIGINAL_ELIGIBILITY_PRESERVED",
                                "whole_row_padding_applied": False,
                            }
                        )
                        assignment.append(m)
    for variant in ["primary", "header_context"]:
        d = cohort[f"{variant}:development"]
        v = cohort[f"{variant}:validation"]
        for j, col in enumerate(columns):
            da = [
                features[i]["features"][col]
                for i in d["ids"]
                if features[i]["features"][col] is not None
            ]
            va = [
                features[i]["features"][col]
                for i in v["ids"]
                if features[i]["features"][col] is not None
            ]
            st = transform["statistics"][col]
            drift.append(
                {
                    "header_variant": variant,
                    "column": col,
                    "development_n_observed": len(da),
                    "validation_n_observed": len(va),
                    "development_mean": float(np.mean(da)) if da else None,
                    "validation_mean": float(np.mean(va)) if va else None,
                    "mean_difference_in_frozen_dev_std": float(
                        (np.mean(va) - np.mean(da)) / st["population_std"]
                    )
                    if da and va and st["active"]
                    else None,
                    "ks_statistic_observed_only": float(ks_2samp(da, va).statistic)
                    if da and va
                    else None,
                    "development_structural_na_n": len(d["ids"]) - len(da),
                    "validation_structural_na_n": len(v["ids"]) - len(va),
                    "development_clipped_n": int((np.abs(d["z"][:, j]) > clip).sum()),
                    "validation_clipped_n": int((np.abs(v["z"][:, j]) > clip).sum()),
                }
            )
    for mk, model in models.items():
        for variant in ["primary", "header_context"]:
            d = cohort[f"{variant}:development"]["pred"][mk]
            v = cohort[f"{variant}:validation"]["pred"][mk]
            dp = np.bincount(d[0], minlength=model["k"]) / len(d[0])
            vp = np.bincount(v[0], minlength=model["k"]) / len(v[0])
            diagnostics[f"transfer/{variant}/{mk}"] = {
                "development_counts": np.bincount(d[0], minlength=model["k"]).tolist(),
                "validation_counts": np.bincount(v[0], minlength=model["k"]).tolist(),
                "share_percentage_point_change": ((vp - dp) * 100).tolist(),
                "jensen_shannon_divergence_base2": float(jensenshannon(dp, vp, base=2) ** 2),
                "development_distance_squared": stats(d[1]),
                "validation_distance_squared": stats(v[1]),
                "validation_above_development_p95_distance_share": float(
                    (v[1] > np.quantile(d[1], 0.95)).mean()
                ),
                "validation_above_development_p99_distance_share": float(
                    (v[1] > np.quantile(d[1], 0.99)).mean()
                ),
                "thresholds_are_descriptive_only_no_row_excluded": True,
            }
    assignment.sort(key=lambda r: (r["match_id"], r["header_variant"], r["episode_id"]))
    expected = {
        r["episode_id"]
        for r in ledger.values()
        if r["split"] == "validation" and r["main_observation_eligible"]
    }
    check(
        "assignment_all_main_including_unassigned",
        set(r["episode_id"] for r in assignment) == expected and len(assignment) == len(expected),
    )
    check(
        "no_unknown_whole_row_imputation",
        all(r["cluster_label"] is None or r["cluster_eligible"] for r in assignment),
    )
    after = {n: sha(base / n) for n in source_names}
    check("inputs_hashes_unchanged", before == after)
    jsonl(out / "cluster_assignments_validation.jsonl.gz", assignment)
    csv_save(out / "coverage_by_dimension.csv", coverage)
    csv_save(out / "eligibility_reason_coverage.csv", reason_rows)
    csv_save(out / "feature_transfer_drift.csv", drift)
    save(out / "full_cluster_profiles.json", profiles)
    save(out / "representation_comparisons.json", comparisons)
    save(
        out / "bootstrap_match_index_draws.json",
        {
            "replicates": 1000,
            "seed": 20261126,
            "unit": "whole match, both teams and every descendant",
            "same_draws_across_models_and_header_variants": True,
            "development_match_ids": matches["development"],
            "validation_match_ids": matches["validation"],
            "development_draws": bootdraws["primary:development"],
            "validation_draws": bootdraws["primary:validation"],
        },
    )
    report = {
        "schema_version": "frozen_temporal_cluster_application_v1",
        "date": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "status": "PASS",
        "kmeans_fit_calls": 0,
        "transform_fit_calls": 0,
        "vocabulary_added": 0,
        "opportunity_tables_read": False,
        "state_inference_performed": False,
        "state_context_scope": "Existing frozen state_at_first_ft fields used only to disclose coverage; no outcome/state relationship tested.",
        "model_roles": {
            "full36:k2": "selected coarse descriptive behavior/process-scale baseline",
            "full36:k7": "frozen diagnostic only",
            "without_scale34": "saved development-centroid explanation control",
            "scale_only2": "saved development-centroid explanation control",
        },
        "models": {
            k: {"indices": m["indices"], "seed": m.get("seed"), "label_key": m.get("label_key")}
            for k, m in models.items()
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "native_threads": 1,
        },
        "matrix_reconstruction_max_absolute_difference": max_diff,
        "checks": dict(checks),
        "error_count": len(errors),
        "errors": errors,
        "cohorts_and_transfer": diagnostics,
        "source_sha256_before": before,
        "source_sha256_after": after,
        "script_sha256": sha(Path(__file__)),
        "interpretation_limits": [
            "No distinct tactical styles established; retain frozen descriptive names.",
            "No new k, seed, transform, eligibility or vocabulary selected from validation.",
            "No removal of clipping or zero-vector insertion. Structural NA uses only the pre-existing neutral per-column transform.",
            "Unknown and incomplete observations remain in all-main denominators; unassigned selection is not random.",
            "This season had historical exposure: fixed-protocol temporal replication, not pristine external validation.",
        ],
    }
    save(out / "cluster_report.json", report)
    p = diagnostics["primary:validation"]
    d = diagnostics["primary:development"]
    comp = next(r for r in comparisons if r["cohort"] == "primary:validation" and r["k"] == 2)
    k2 = profiles["primary:validation/full36:k2"]["profiles"]
    k7 = profiles["primary:validation/full36:k7"]["profiles"]
    md = [
        "# 冻结聚类在 90 场的固定应用复核",
        "",
        f"状态：PASS；90 场、{p['main_arrivals']:,} 个主到达／parent，{p['eligible_assigned']:,} 个可赋类，{p['main_unassigned']:,} 个未赋类（{100 * p['main_unassigned'] / p['main_arrivals']:.2f}%）。",
        "",
        "严格加载开发侧 36 维均值、标准差、组权重、列序和 ±4 截尾，逐条从原特征重算；既有矩阵最大绝对差为 "
        + str(max_diff)
        + "。开发侧保存的六组对照标签全部精确复现；没有 fit、补词、重新选 seed 或给未赋类样本补零。",
        "",
        "| k2 冻结行为层 | 90 场数量 | 占全部主到达 | 覆盖比赛 |",
        "|---|---:|---:|---:|",
    ]
    for r in k2:
        md.append(
            f"| {r['cluster']}：{freeze['decision']['cluster_names'][str(r['cluster'])]} | {r['n']:,} | {100 * r['share_of_all_main']:.2f}% | {r['unique_matches']} |"
        )
    md += [
        "",
        f"开发主到达 {d['main_arrivals']:,}、可赋类 {d['eligible_assigned']:,}，赋类覆盖 {100 * d['eligible_share_all_main']:.2f}%；90 场覆盖为 {100 * p['eligible_share_all_main']:.2f}%。未赋类的比赛、球队、原始比分情境、来源、阶段、长度、完整性、动作特征和重叠原因分别保留，不能把可赋类部分推广为全部进攻。",
        "",
        f"在相同 90 场可赋类样本上，full36 与去长度 34 维的 ARI={comp['full_vs_without_scale_ari']:.4f}；与仅长度 2 维的 ARI={comp['full_vs_scale_only_ari']:.4f}。这是原有固定对照的迁移结果，不证明踢法或战术优劣。完整画像保留所有 k2／k7 簇，以及相同长度分层、行为构成与结构性不适用分布。",
        "",
        "| k7 冻结诊断层 | 数量 | 覆盖比赛 |",
        "|---|---:|---:|",
    ]
    for r in k7:
        md.append(
            f"| {r['cluster']}：{freeze['decision']['secondary_diagnostic']['cluster_names'][str(r['cluster'])]} | {r['n']:,} | {r['unique_matches']} |"
        )
    md += [
        "",
        f"90 场主表示 {p['any_clipped_episode_n']:,} 个样本至少一列被截尾；{p['clipped_cell_n']:,} 个特征单元被截尾。阈值维持 ±4，未使用验证结果移除截尾或剔除远离质心的样本。漂移表披露原始均值变化、开发标准差单位变化、观测 KS 距离、结构性不适用与截尾率。",
        "",
        "所有比例区间使用协议 seed=20261126 的 1,000 次整场重抽样，同侧各模型／两种头球表示共用抽样。开发侧保存的 bootstrap 质心也只作固定预测敏感性，未在 90 场重新拟合。",
        "",
        "文件接口：`cluster_assignments_validation.jsonl.gz` 以 episode_id、parent_id、match_id、header_variant 为键；全部主分母保留，cluster_label 的 null 是原资格规则下未赋类。`full_cluster_profiles.json` 包含完整主／诊断／解释对照画像，`coverage_by_dimension.csv` 保留每场明确零计数。",
        "",
        "本模块未读取机会表，没有进行机会／state 关联、球队效果诊断或训练效果推断。下一阶段应在全部固定模式复核通过后使用冻结完成锚点开展。",
        "",
    ]
    (out / "冻结聚类90场应用报告_v1.md").write_text("\n".join(md), encoding="utf-8")
    outputs = [
        {
            "path_from_implementation": str(p.relative_to(base)),
            "bytes": p.stat().st_size,
            "sha256": sha(p),
        }
        for p in sorted(out.iterdir())
        if p.is_file() and p.name != "cluster_delivery_manifest.json"
    ]
    save(
        out / "cluster_delivery_manifest.json",
        {
            "status": "PASS",
            "source_hashes_unchanged": True,
            "artifacts": outputs,
            "script_sha256": sha(Path(__file__)),
        },
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "validation_primary": {k: v for k, v in p.items() if k != "selection_comparison"},
                "comparisons": comp,
                "matrix_max_diff": max_diff,
                "checks": sum(checks.values()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[1])
    with threadpool_limits(limits=1):
        run(parser.parse_args().base.resolve())
