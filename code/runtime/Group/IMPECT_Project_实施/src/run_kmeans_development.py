#!/usr/bin/env python3
"""Finite, development-only K-means grid and length/observability diagnostics.

Consumes the already weighted frozen matrix. No scaling, imputation, outcomes,
validation fitting, or rewriting of preprocessing labels occurs here.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import platform
import time
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import scipy
import sklearn
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score, pairwise_distances, silhouette_score
from sklearn.metrics.cluster import contingency_matrix
from threadpoolctl import threadpool_limits


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def development(row):
    return row.get("header_variant") == "primary" and row.get("split") == "development"


def stats(values):
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if not len(x):
        return {"n": 0, "mean": None, "median": None, "p10": None, "p90": None}
    return {
        "n": len(x),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "p10": float(np.quantile(x, 0.1)),
        "p90": float(np.quantile(x, 0.9)),
    }


def spread(values):
    x = np.asarray(values, dtype=float)
    return {
        "n": len(x),
        "median": float(np.median(x)),
        "p025": float(np.quantile(x, 0.025)),
        "p975": float(np.quantile(x, 0.975)),
        "minimum": float(x.min()),
        "maximum": float(x.max()),
    }


def csv_write(path, data):
    if not data:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def length_bin(n, bins):
    for lo, hi in bins:
        if n >= lo and (hi is None or n <= hi):
            return str(lo) if hi == lo else f"{lo}-{hi if hi is not None else '+'}"
    return "UNKNOWN"


def group_decomposition(x, labels, centers, indices, transform):
    mu = x.mean(axis=0)
    w = x - centers[labels]
    b = centers[labels] - mu
    total_between = float((b * b).sum())
    total_within = float((w * w).sum())
    result = []
    for group, original in transform["group_indices"].items():
        local = [j for j, i in enumerate(indices) if i in original]
        if not local:
            continue
        bs = float((b[:, local] ** 2).sum())
        ws = float((w[:, local] ** 2).sum())
        result.append(
            {
                "group": group,
                "active_dimensions": len(local),
                "between_ss": bs,
                "within_ss": ws,
                "share_of_between_ss": bs / total_between if total_between else None,
                "share_of_within_ss": ws / total_within if total_within else None,
                "between_fraction_of_group_total": bs / (bs + ws) if bs + ws else None,
            }
        )
    return result


def cluster_profiles(x, labels, centers, indices, features, meta, transform, main_n, bins):
    result = []
    all_columns = transform["columns"]
    for c in range(len(centers)):
        ids = np.flatnonzero(labels == c)
        fs = [features[i] for i in ids]
        ms = [meta[i] for i in ids]
        raw_profile = {}
        for col in all_columns:
            values = [f["features"].get(col) for f in fs]
            raw_profile[col] = stats(values)
            raw_profile[col]["structural_na_n"] = sum(
                f["applicability"].get(col) == "STRUCTURAL_NA" for f in fs
            )
            raw_profile[col]["applicability_counts"] = dict(
                Counter(f["applicability"].get(col, "UNKNOWN") for f in fs)
            )
        den = {
            key: stats([f["denominators"].get(key) for f in fs])
            for key in features[0]["denominators"]
        }
        group_distance = {}
        for group, original in transform["group_indices"].items():
            local = [j for j, i in enumerate(indices) if i in original]
            if local:
                group_distance[group] = {
                    "mean_squared_distance_to_own_center": float(
                        ((x[ids][:, local] - centers[c, local]) ** 2).sum(axis=1).mean()
                    ),
                    "center_distance_to_global_squared": float(
                        ((centers[c, local] - x[:, local].mean(axis=0)) ** 2).sum()
                    ),
                }
        result.append(
            {
                "cluster": c,
                "n": len(ids),
                "share_all_main_arrivals": len(ids) / main_n,
                "share_assigned": len(ids) / len(labels),
                "distinct_matches": len({m["match_id"] for m in ms}),
                "team_counts": dict(Counter(m["team_name"] for m in ms)),
                "state_counts": dict(Counter(m["score_state"] or "UNKNOWN" for m in ms)),
                "phase_counts": dict(Counter(m["first_ft_phase"] or "UNKNOWN" for m in ms)),
                "source_counts": dict(Counter(m["first_ft_source"] or "UNKNOWN" for m in ms)),
                "action_count": stats([m["progression_action_count"] for m in ms]),
                "duration_seconds": stats([f["observed_span_s"] for f in fs]),
                "length_bin_counts": dict(
                    Counter(length_bin(m["progression_action_count"], bins) for m in ms)
                ),
                "any_structural_na_n": sum(bool(m["structural_na_columns"]) for m in ms),
                "features": raw_profile,
                "denominators": den,
                "group_distances": group_distance,
            }
        )
    return result


def within_length(x, labels, lengths, bins, minimum):
    output = []
    for lo, hi in bins:
        selected = np.flatnonzero((lengths >= lo) & ((lengths <= hi) if hi is not None else True))
        if not len(selected):
            continue
        part, lab = x[selected], labels[selected]
        tss = float(((part - part.mean(axis=0)) ** 2).sum())
        bss = sum(
            len(z) * float(((z.mean(axis=0) - part.mean(axis=0)) ** 2).sum())
            for c in np.unique(lab)
            if len(z := part[lab == c])
        )
        output.append(
            {
                "bin": str(lo) if hi == lo else f"{lo}-{hi if hi is not None else '+'}",
                "n": len(selected),
                "interpretation_supported_n": len(selected) >= minimum,
                "cluster_counts": {
                    str(int(c)): int((lab == c).sum()) for c in range(int(labels.max()) + 1)
                },
                "between_cluster_fraction_non_scale_variance": bss / tss if tss else None,
                "warning": "Input-feature separation is descriptive and partly induced by clustering, not independent football validation.",
            }
        )
    return output


def pair_coassignment(reference, predicted, k):
    # Exact pair counts from k x k contingency, no all-N-squared allocation.
    table = contingency_matrix(reference, predicted, sparse=False).astype(float)
    sizes = table.sum(axis=1)
    result = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(k):
            if i == j:
                denom = sizes[i] * (sizes[i] - 1)
                result[i, j] = np.sum(table[i] * (table[i] - 1)) / denom if denom else np.nan
            else:
                result[i, j] = float(table[i] @ table[j]) / (sizes[i] * sizes[j])
    return result


def verify_inputs(base, names):
    freeze = read_json(base / "outputs/preprocessing_v1/preprocessing_freeze_v1.json")
    if (
        freeze["status"] != "preprocessing_complete_ready_for_development_models"
        or not freeze["independent_audit"]["passed"]
    ):
        raise RuntimeError("Preprocessing readiness absent")
    expected = {r["path"]: r["sha256"] for r in freeze["artifact_hashes"]}
    result = {}
    for name in names:
        path = base / name
        digest = sha(path)
        if digest != expected[name]:
            raise RuntimeError("Frozen input hash differs: " + name)
        result[name] = digest
    result["outputs/preprocessing_v1/preprocessing_freeze_v1.json"] = sha(
        base / "outputs/preprocessing_v1/preprocessing_freeze_v1.json"
    )
    return result


def run(base):
    started = time.monotonic()
    out = base / "outputs/kmeans_development_v1"
    out.mkdir(parents=True, exist_ok=True)
    protocol = read_json(base / "configs/development_experiments_v1.json")
    p = protocol["kmeans"]
    pre = base / "outputs/preprocessing_v1"
    inputs = ["configs/development_experiments_v1.json", "configs/match_split_v1.json"]
    inputs += [
        "outputs/preprocessing_v1/" + n
        for n in [
            "feature_matrix.jsonl.gz",
            "feature_table.jsonl.gz",
            "feature_transform.json",
            "feature_model_samples.json",
            "cluster_assignment_ledger.jsonl.gz",
        ]
    ]
    input_hashes = verify_inputs(base, inputs)
    transform = read_json(pre / "feature_transform.json")
    ids = read_json(pre / "feature_model_samples.json")["primary:development"]
    development_matches = read_json(base / "configs/match_split_v1.json")["development"][
        "match_ids"
    ]
    matrix = {r["episode_id"]: r for r in rows(pre / "feature_matrix.jsonl.gz") if development(r)}
    assert len(ids) == len(set(ids)) == len(matrix) == 14317 and set(ids) == set(matrix)
    x = np.asarray([matrix[i]["model_input"] for i in ids], dtype=np.float64)
    assert x.shape == (14317, 36) and np.isfinite(x).all()
    feature_map = {
        r["episode_id"]: r
        for r in rows(pre / "feature_table.jsonl.gz")
        if development(r) and r["main_observation_eligible"]
    }
    ledger = {
        r["episode_id"]: r
        for r in rows(pre / "cluster_assignment_ledger.jsonl.gz")
        if development(r) and r["main_observation_eligible"]
    }
    assert len(feature_map) == len(ledger) == 16266
    assert {i for i, r in ledger.items() if r["cluster_eligible"]} == set(ids)
    assert all(r["cluster_label"] is None for r in ledger.values())
    assert (
        set(r["match_id"] for r in matrix.values()) == set(development_matches)
        and len(development_matches) == 216
    )
    features, meta = [feature_map[i] for i in ids], [ledger[i] for i in ids]
    lengths = np.asarray([m["progression_action_count"] for m in meta])
    match_index = {mid: i for i, mid in enumerate(development_matches)}
    episode_match = np.asarray([match_index[m["match_id"]] for m in meta])
    cols = transform["columns"]
    branches = {
        "full36": list(range(36)),
        "without_scale34": transform["without_scale_indices"],
        "scale_only2": transform["scale_only_indices"],
    }
    silhouette_ids = np.sort(
        np.random.default_rng(p["silhouette"]["sample_seed"]).choice(
            len(ids), min(len(ids), p["silhouette"]["maximum_sample"]), replace=False
        )
    )
    save(out / "sample_ids.json", ids)
    save(out / "silhouette_sample_ids.json", [ids[i] for i in silhouette_ids])
    execution_contract = {
        "date": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "status": "declared_before_grid",
        "input_hashes": input_hashes,
        "runner_sha256": sha(Path(__file__)),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "native_threads": 1,
        },
        "scope": "primary development only; no episode_result/shot_outcome read, no validation analysis",
        "sample_counts": {"matches": 216, "main": 16266, "fit": 14317, "not_assignable": 1949},
        "transform": "Consume saved weighted matrix unchanged; no new scaling or feature fitting. Subset frozen indices only.",
        "candidate_eligibility": "all five seeds converge before max_iter, have k represented clusters and every cluster >=max(100,ceil(1%*14317))",
        "reference_seed": "lowest inertia among eligible seeds at k, then lower numeric seed; if no eligible seed keep lowest inertia with failure status",
        "finalists": "At most two k from full36 only, ranked by median silhouette across ALL five seeds, then smaller k. No cross-space silhouette selection.",
        "bootstrap": "For each selected k, full36 and without_scale34 each 50 whole-match resamples on identical original reference rows, fixed transform. Same match draws across branches/k. Scale-only stays diagnostic.",
        "coassignment": "Exact within-reference-cluster pair retention and between-reference-cluster pair merge rates via contingency counts, with empirical 2.5-97.5% resampling ranges; not a causal or parameter CI.",
        "representation_decision": "full36 remains planned main; no-scale is sensitivity, not automatically promoted by silhouette. A change requires explicit behavior/length/stability/raw-case justification without outcomes.",
        "post_grid_decision": "suggest k using preset stability/silhouette preference; require raw-case and length review before learned freeze; weak style findings can retain descriptive clustering.",
    }
    save(out / "execution_contract.json", execution_contract)
    labels_all, models_all, candidate_rows, references, aggregates = {}, {}, [], {}, []
    minimum = max(
        p["minimum_cluster_size"]["count"],
        math.ceil(p["minimum_cluster_size"]["fraction"] * len(ids)),
    )
    for branch, indices in branches.items():
        xb = np.ascontiguousarray(x[:, indices])
        distances = pairwise_distances(xb[silhouette_ids], metric="euclidean")
        np.fill_diagonal(distances, 0)
        for k in p["k_candidates"]:
            for seed in p["seeds"]:
                key = f"{branch}_k{k}_s{seed}"
                estimator = KMeans(
                    n_clusters=k,
                    init=p["init"],
                    n_init=p["n_init"],
                    max_iter=p["max_iter"],
                    tol=p["tol"],
                    random_state=seed,
                    algorithm="lloyd",
                )
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    labels = estimator.fit_predict(xb)
                counts = np.bincount(labels, minlength=k)
                converged = estimator.n_iter_ < p["max_iter"] and not any(
                    issubclass(w.category, ConvergenceWarning) for w in caught
                )
                sampled_labels = labels[silhouette_ids]
                score = (
                    float(silhouette_score(distances, sampled_labels, metric="precomputed"))
                    if 1 < len(set(sampled_labels)) < len(sampled_labels)
                    else None
                )
                eligible = bool(
                    converged
                    and len(set(labels)) == k
                    and counts.min() >= minimum
                    and score is not None
                )
                record = {
                    "branch": branch,
                    "dimensions": len(indices),
                    "k": k,
                    "seed": seed,
                    "silhouette": score,
                    "inertia": float(estimator.inertia_),
                    "iterations": int(estimator.n_iter_),
                    "converged": bool(converged),
                    "minimum_cluster_n": int(counts.min()),
                    "minimum_required_n": minimum,
                    "eligible": eligible,
                    "cluster_counts": counts.tolist(),
                    "warnings": [str(w.message) for w in caught],
                    "label_key": key,
                }
                candidate_rows.append(record)
                labels_all[key] = labels.astype(np.int16)
                models_all[key] = {
                    "branch": branch,
                    "k": k,
                    "seed": seed,
                    "indices": indices,
                    "columns": [cols[i] for i in indices],
                    "centers": estimator.cluster_centers_.tolist(),
                    "label_key": key,
                }
            selected = [r for r in candidate_rows if r["branch"] == branch and r["k"] == k]
            valid = [r for r in selected if r["eligible"]]
            reference = min(valid or selected, key=lambda r: (r["inertia"], r["seed"]))
            references[f"{branch}:k{k}"] = models_all[reference["label_key"]]
            seed_aris = [
                adjusted_rand_score(labels_all[a["label_key"]], labels_all[b["label_key"]])
                for a, b in itertools.combinations(selected, 2)
            ]
            aggregate = {
                "branch": branch,
                "k": k,
                "eligible_all_seeds": len(valid) == len(p["seeds"]),
                "eligible_seed_n": len(valid),
                "median_silhouette": float(
                    np.median([r["silhouette"] for r in selected if r["silhouette"] is not None])
                ),
                "minimum_cluster_across_seeds": min(r["minimum_cluster_n"] for r in selected),
                "median_seed_pair_ari": float(np.median(seed_aris)),
                "reference_seed": reference["seed"],
                "reference_label_key": reference["label_key"],
            }
            aggregates.append(aggregate)
            print(json.dumps({"stage": "grid", **aggregate}), flush=True)
        del distances
    save(out / "candidate_results.json", candidate_rows)
    csv_write(
        out / "candidate_results.csv",
        [
            {k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()}
            for row in candidate_rows
        ],
    )
    save(out / "candidate_models.json", models_all)
    save(out / "reference_models.json", references)
    save(out / "candidate_k_summary.json", aggregates)
    csv_write(out / "candidate_k_summary.csv", aggregates)
    np.savez_compressed(out / "candidate_labels.npz", **labels_all)
    qualified = sorted(
        [a for a in aggregates if a["branch"] == "full36" and a["eligible_all_seeds"]],
        key=lambda a: (-a["median_silhouette"], a["k"]),
    )
    finalists = [r["k"] for r in qualified[:2]]
    # Cases may start as soon as grid is available; this summary is finalized below.
    save(
        out / "run_summary.json",
        {"status": "grid_complete_bootstrap_running", "finalist_ks": finalists},
    )
    comparisons = []
    for k in p["k_candidates"]:
        a, b, c = [labels_all[references[f"{branch}:k{k}"]["label_key"]] for branch in branches]
        comparisons.append(
            {
                "k": k,
                "full_vs_no_scale_ari": float(adjusted_rand_score(a, b)),
                "full_vs_scale_only_ari": float(adjusted_rand_score(a, c)),
                "no_scale_vs_scale_only_ari": float(adjusted_rand_score(b, c)),
                "scale_dominance_flag": bool(adjusted_rand_score(a, c) >= 0.8),
                "full_no_scale_contingency": contingency_matrix(a, b).tolist(),
                "full_scale_contingency": contingency_matrix(a, c).tolist(),
            }
        )
    save(out / "representation_comparisons.json", comparisons)
    # Complete raw behavior profiles and length diagnostics, not xG-selected views.
    diagnostics = {}
    for k in finalists:
        for branch in branches:
            ref = references[f"{branch}:k{k}"]
            labels = labels_all[ref["label_key"]]
            indices = branches[branch]
            xb = x[:, indices]
            centers = np.asarray(ref["centers"])
            non_scale_indices = [i for i in indices if i not in transform["scale_only_indices"]]
            non_scale = x[:, non_scale_indices] if non_scale_indices else np.zeros((len(x), 0))
            diagnostics[f"{branch}:k{k}"] = {
                "branch": branch,
                "k": k,
                "profiles": cluster_profiles(
                    xb,
                    labels,
                    centers,
                    indices,
                    features,
                    meta,
                    transform,
                    len(ledger),
                    p["comparisons"]["comparable_length_bins"],
                ),
                "group_decomposition": group_decomposition(xb, labels, centers, indices, transform),
                "within_length": within_length(
                    non_scale,
                    labels,
                    lengths,
                    p["comparisons"]["comparable_length_bins"],
                    p["comparisons"]["minimum_episodes_per_length_bin"],
                ),
                "length_proxy_note": "NA applicability, composition denominators and ratio granularity remain potential proxies; within-length feature differences are not independent tactical evidence.",
            }
    save(out / "model_diagnostics.json", diagnostics)
    # Same 216 match draws are reused across all finalist representations.
    rng = np.random.default_rng(p["stability"]["seed"])
    draws = rng.integers(
        0,
        len(development_matches),
        size=(p["stability"]["replicates_per_finalist"], len(development_matches)),
    )
    save(
        out / "bootstrap_match_draws.json",
        [[development_matches[j] for j in draw] for draw in draws],
    )
    bootstrap, stability, bootstrap_models = {}, {}, {}
    for k in finalists:
        for branch in ["full36", "without_scale34"]:
            indices = branches[branch]
            xb = np.ascontiguousarray(x[:, indices])
            ref = references[f"{branch}:k{k}"]
            original = labels_all[ref["label_key"]]
            records, pair_rates = [], []
            for rep, draw in enumerate(draws):
                # Integer match multiplicity is equivalent to keeping all repeated
                # episode rows. Explicit rows also preserve k-means++ sampling.
                sampled = np.concatenate([np.flatnonzero(episode_match == j) for j in draw])
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model = KMeans(
                        n_clusters=k,
                        init=p["init"],
                        n_init=p["stability"]["n_init_per_replicate"],
                        max_iter=p["max_iter"],
                        tol=p["tol"],
                        random_state=p["stability"]["seed"] + rep,
                        algorithm="lloyd",
                    ).fit(xb[sampled])
                predicted = model.predict(xb)
                represented = len(set(predicted.tolist()))
                converged = (
                    model.n_iter_ < p["max_iter"]
                    and represented == k
                    and not any(issubclass(w.category, ConvergenceWarning) for w in caught)
                )
                pair_rates.append(pair_coassignment(original, predicted, k))
                records.append(
                    {
                        "replicate": rep,
                        "resampled_episode_n": len(sampled),
                        "unique_matches": len(set(draw.tolist())),
                        "ari": float(adjusted_rand_score(original, predicted)),
                        "iterations": int(model.n_iter_),
                        "converged": bool(converged),
                        "represented_clusters": represented,
                        "warnings": [str(w.message) for w in caught],
                        "predicted_label_counts_on_reference": np.bincount(
                            predicted, minlength=k
                        ).tolist(),
                    }
                )
                bootstrap_models[f"{branch}:k{k}:b{rep}"] = {
                    "indices": indices,
                    "centers": model.cluster_centers_.tolist(),
                }
            rates = np.asarray(pair_rates)
            key = f"{branch}:k{k}"
            bootstrap[key] = records
            stability[key] = {
                "ari": spread([r["ari"] for r in records]),
                "median_ari_at_least_06": float(np.median([r["ari"] for r in records]))
                >= p["stability"]["minimum_median_ari_for_stable_label"],
                "all_converged": all(r["converged"] for r in records),
                "coassignment_mean": rates.mean(axis=0).tolist(),
                "coassignment_p025": np.quantile(rates, 0.025, axis=0).tolist(),
                "coassignment_p975": np.quantile(rates, 0.975, axis=0).tolist(),
                "interpretation": "diagonal=original same-cluster pair retention; off-diagonal=original different-cluster pair merge rate; percentile ranges describe resampling variation, not a football effect CI",
            }
            print(
                json.dumps(
                    {"stage": "bootstrap", "branch": branch, "k": k, "ari": stability[key]["ari"]}
                ),
                flush=True,
            )
    save(out / "bootstrap_results.json", bootstrap)
    save(out / "bootstrap_models.json", bootstrap_models)
    save(out / "stability_summary.json", stability)
    stable = [
        a
        for a in qualified[:2]
        if stability[f"full36:k{a['k']}"]["median_ari_at_least_06"]
        and stability[f"full36:k{a['k']}"]["all_converged"]
    ]
    suggested_k = None
    if stable:
        best = max(a["median_silhouette"] for a in stable)
        suggested_k = min(a["k"] for a in stable if a["median_silhouette"] >= best - 0.02)
    summary = {
        "status": "development_grid_diagnostics_and_bootstrap_complete_pending_case_review",
        "finalist_ks": finalists,
        "suggested_k_by_numeric_rule": suggested_k,
        "main_representation_planned": "full36",
        "main_representation_selected": None,
        "main_k_selected": None,
        "sample_counts": execution_contract["sample_counts"],
        "candidate_fits": len(candidate_rows),
        "bootstrap_fits": sum(len(v) for v in bootstrap.values()),
        "elapsed_seconds": time.monotonic() - started,
        "no_outcome_or_validation_selection": True,
        "learned_parameter_freeze": "pending raw cases and length-proxy interpretation review",
        "input_hashes": input_hashes,
        "runner_sha256": sha(Path(__file__)),
    }
    save(out / "run_summary.json", summary)
    # Verify no fitting stage mutated its frozen inputs.
    assert all(sha(base / path) == digest for path, digest in input_hashes.items())
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.base.resolve())
