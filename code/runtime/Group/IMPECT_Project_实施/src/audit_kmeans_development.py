#!/usr/bin/env python3
"""Independent numerical replay of saved K-means development artifacts.

This auditor never imports the model runner and never refits a model. It checks
saved centers/labels against the frozen weighted input, and reconstructs the
finite selection and reporting calculations. Bootstrap prediction replay needs
saved bootstrap centers; absent centers are a disclosed verification limit.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        yield from (json.loads(line) for line in handle)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dev(row):
    return row.get("header_variant") == "primary" and row.get("split") == "development"


class Checks:
    def __init__(self):
        self.n = 0
        self.errors = []

    def test(self, ok, name, detail=None, count=1):
        self.n += count
        if not bool(ok):
            self.errors.append({"check": name, "detail": detail})

    def close(self, actual, expected, name, atol=1e-9, rtol=1e-8):
        a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        same = a.shape == b.shape and np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
        self.test(
            same,
            name,
            {"actual": a.tolist(), "expected": b.tolist()} if not same else None,
            count=max(1, a.size),
        )


def bin_name(n, bins):
    for lo, hi in bins:
        if n >= lo and (hi is None or n <= hi):
            return str(lo) if lo == hi else f"{lo}-{hi if hi is not None else '+'}"
    return "UNKNOWN"


def basic_stats(values):
    a = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if not len(a):
        return {"n": 0, "mean": None, "median": None, "p10": None, "p90": None}
    return {
        "n": len(a),
        "mean": a.mean(),
        "median": np.median(a),
        "p10": np.quantile(a, 0.1),
        "p90": np.quantile(a, 0.9),
    }


def check_stats(checks, actual, values, name):
    expected = basic_stats(values)
    for key, value in expected.items():
        if value is None:
            checks.test(actual.get(key) is None, name + ":" + key)
        else:
            checks.close(actual.get(key), value, name + ":" + key)


def coassignment(reference, predicted, k):
    table = np.zeros((k, k), dtype=np.int64)
    np.add.at(table, (reference, predicted), 1)
    sizes = np.bincount(reference, minlength=k)
    out = np.zeros((k, k), dtype=float)
    for a in range(k):
        for b in range(k):
            if a == b:
                den = sizes[a] * (sizes[a] - 1)
                out[a, b] = np.sum(table[a] * (table[a] - 1)) / den if den else np.nan
            else:
                out[a, b] = np.sum(table[a] * table[b]) / (sizes[a] * sizes[b])
    return out


def run(base):
    out = base / "outputs/kmeans_development_v1"
    audit = out / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    pre = base / "outputs/preprocessing_v1"
    c = Checks()
    limits = []
    contract = read(out / "execution_contract.json")
    protocol = read(base / "configs/development_experiments_v1.json")["kmeans"]
    transform = read(pre / "feature_transform.json")
    split = read(base / "configs/match_split_v1.json")["development"]["match_ids"]
    ids = read(out / "sample_ids.json")
    sample_ids = read(out / "silhouette_sample_ids.json")
    frozen_ids = read(pre / "feature_model_samples.json")["primary:development"]
    matrix = {r["episode_id"]: r for r in rows(pre / "feature_matrix.jsonl.gz") if dev(r)}
    features = {
        r["episode_id"]: r
        for r in rows(pre / "feature_table.jsonl.gz")
        if dev(r) and r["main_observation_eligible"]
    }
    ledger = {
        r["episode_id"]: r
        for r in rows(pre / "cluster_assignment_ledger.jsonl.gz")
        if dev(r) and r["main_observation_eligible"]
    }
    x = np.asarray([matrix[i]["model_input"] for i in ids], dtype=float)
    for name, expected in contract["input_hashes"].items():
        c.test(sha(base / name) == expected, "input_hash:" + name)
    c.test(
        ids == frozen_ids and len(ids) == len(set(ids)) == 14317, "frozen_ordered_primary_dev_ids"
    )
    c.test(set(ids) == set(matrix), "complete_primary_dev_matrix_ids")
    c.test(len(features) == len(ledger) == 16266, "main_observation_denominator")
    c.test(
        sum(not r["cluster_eligible"] for r in ledger.values()) == 1949, "unassigned_denominator"
    )
    c.test(
        all(r["cluster_label"] is None for r in ledger.values()), "preprocessing_labels_still_null"
    )
    c.test(
        set(r["match_id"] for r in matrix.values()) == set(split) and len(split) == 216,
        "development_only_matches",
    )
    c.test(x.shape == (14317, 36) and np.isfinite(x).all(), "weighted_matrix_shape_finite")
    cols = transform["columns"]
    expected_x = np.zeros_like(x)
    for j, col in enumerate(cols):
        stat = transform["statistics"][col]
        for i, eid in enumerate(ids):
            f = features[eid]
            value = f["features"][col]
            if value is None:
                c.test(
                    f["applicability"][col] == "STRUCTURAL_NA",
                    "only_structural_na_imputed:" + eid + ":" + col,
                )
                continue
            if stat["active"]:
                z = (value - stat["mean"]) / stat["population_std"]
                expected_x[i, j] = np.clip(z, -4, 4) * stat["group_factor"]
    c.close(x, expected_x, "unchanged_frozen_transform_all_entries", atol=1e-12, rtol=1e-12)
    branches = {
        "full36": list(range(36)),
        "without_scale34": transform["without_scale_indices"],
        "scale_only2": transform["scale_only_indices"],
    }
    c.test([len(v) for v in branches.values()] == [36, 34, 2], "branch_dimensions")
    expected_sample = np.sort(
        np.random.default_rng(protocol["silhouette"]["sample_seed"]).choice(
            len(ids), min(len(ids), protocol["silhouette"]["maximum_sample"]), replace=False
        )
    )
    c.test(sample_ids == [ids[i] for i in expected_sample], "fixed_shared_silhouette_sample")
    candidates = read(out / "candidate_results.json")
    models = read(out / "candidate_models.json")
    refs = read(out / "reference_models.json")
    aggregates = read(out / "candidate_k_summary.json")
    labels_file = np.load(out / "candidate_labels.npz")
    labels = {key: labels_file[key] for key in labels_file.files}
    all_keys = {
        f"{branch}_k{k}_s{seed}"
        for branch in branches
        for k in protocol["k_candidates"]
        for seed in protocol["seeds"]
    }
    c.test(
        set(labels) == set(models) == {r["label_key"] for r in candidates} == all_keys,
        "complete_105_candidate_grid",
    )
    minimum = max(
        protocol["minimum_cluster_size"]["count"],
        math.ceil(protocol["minimum_cluster_size"]["fraction"] * len(ids)),
    )
    replayed = {}
    for branch, indices in branches.items():
        xb = x[:, indices]
        distance_sample = cdist(xb[expected_sample], xb[expected_sample], metric="euclidean")
        np.fill_diagonal(distance_sample, 0)
        for row in [r for r in candidates if r["branch"] == branch]:
            key, k = row["label_key"], row["k"]
            model, lab = models[key], labels[key]
            centers = np.asarray(model["centers"])
            c.test(
                model["indices"] == indices and model["columns"] == [cols[j] for j in indices],
                "candidate_branch_columns:" + key,
            )
            c.test(
                lab.shape == (len(ids),) and centers.shape == (k, len(indices)),
                "candidate_shape:" + key,
            )
            d2 = cdist(xb, centers, metric="sqeuclidean")
            assigned_d2, nearest_d2 = d2[np.arange(len(ids)), lab], d2.min(axis=1)
            c.close(assigned_d2, nearest_d2, "nearest_saved_center:" + key, atol=1e-10, rtol=1e-10)
            c.close(row["inertia"], assigned_d2.sum(), "inertia:" + key)
            counts = np.bincount(lab, minlength=k)
            c.test(row["cluster_counts"] == counts.tolist(), "cluster_counts:" + key)
            score = float(
                silhouette_score(distance_sample, lab[expected_sample], metric="precomputed")
            )
            c.close(row["silhouette"], score, "silhouette:" + key, atol=1e-9, rtol=1e-8)
            eligible = (
                row["converged"]
                and len(set(lab)) == k
                and counts.min() >= minimum
                and score is not None
            )
            c.test(
                row["eligible"] == eligible and row["minimum_required_n"] == minimum,
                "eligibility:" + key,
            )
            c.test(
                row["converged"]
                == (row["iterations"] < protocol["max_iter"] and not row["warnings"]),
                "convergence_record:" + key,
            )
        del distance_sample
    for aggregate in aggregates:
        branch, k = aggregate["branch"], aggregate["k"]
        chosen = [r for r in candidates if r["branch"] == branch and r["k"] == k]
        valid = [r for r in chosen if r["eligible"]]
        reference = min(valid or chosen, key=lambda r: (r["inertia"], r["seed"]))
        ari = [
            adjusted_rand_score(labels[a["label_key"]], labels[b["label_key"]])
            for a, b in itertools.combinations(chosen, 2)
        ]
        median = float(np.median([r["silhouette"] for r in chosen if r["silhouette"] is not None]))
        c.close(aggregate["median_silhouette"], median, f"aggregate_silhouette:{branch}:k{k}")
        c.close(
            aggregate["median_seed_pair_ari"], np.median(ari), f"aggregate_seed_ari:{branch}:k{k}"
        )
        c.test(
            aggregate["eligible_all_seeds"] == (len(valid) == len(protocol["seeds"])),
            f"all_seed_gate:{branch}:k{k}",
        )
        c.test(
            aggregate["reference_label_key"] == reference["label_key"]
            and refs[f"{branch}:k{k}"] == models[reference["label_key"]],
            f"reference_minimum_inertia:{branch}:k{k}",
        )
        replayed[(branch, k)] = {
            "median_silhouette": median,
            "all_seeds": len(valid) == len(protocol["seeds"]),
        }
    qualified = sorted(
        [r for r in aggregates if r["branch"] == "full36" and r["eligible_all_seeds"]],
        key=lambda r: (-r["median_silhouette"], r["k"]),
    )
    finalists = [r["k"] for r in qualified[:2]]
    summary = read(out / "run_summary.json")
    c.test(summary["finalist_ks"] == finalists, "finalist_36_only_selection")
    for row in read(out / "representation_comparisons.json"):
        k = row["k"]
        labs = [labels[refs[f"{b}:k{k}"]["label_key"]] for b in branches]
        for field, a, b in [
            ("full_vs_no_scale_ari", 0, 1),
            ("full_vs_scale_only_ari", 0, 2),
            ("no_scale_vs_scale_only_ari", 1, 2),
        ]:
            c.close(
                row[field],
                adjusted_rand_score(labs[a], labs[b]),
                f"representation_ari:{field}:k{k}",
            )
        c.test(
            row["scale_dominance_flag"] == (adjusted_rand_score(labs[0], labs[2]) >= 0.8),
            f"scale_dominance_flag:k{k}",
        )
    diagnostics = read(out / "model_diagnostics.json")
    lengths = np.asarray([ledger[eid]["progression_action_count"] for eid in ids])
    bins = protocol["comparisons"]["comparable_length_bins"]
    c.test(
        set(diagnostics) == {f"{b}:k{k}" for b in branches for k in finalists},
        "complete_diagnostic_branches",
    )
    for name, diagnostic in diagnostics.items():
        branch, k = diagnostic["branch"], diagnostic["k"]
        indices = branches[branch]
        xb = x[:, indices]
        ref = refs[name]
        centers, lab = np.asarray(ref["centers"]), labels[ref["label_key"]]
        residual = xb - centers[lab]
        center_offset = centers[lab] - xb.mean(axis=0)
        total_w, total_b = np.sum(residual**2), np.sum(center_offset**2)
        for entry in diagnostic["group_decomposition"]:
            local = [
                j for j, i in enumerate(indices) if i in transform["group_indices"][entry["group"]]
            ]
            w, b = np.sum(residual[:, local] ** 2), np.sum(center_offset[:, local] ** 2)
            c.close(entry["within_ss"], w, name + ":group_within:" + entry["group"])
            c.close(entry["between_ss"], b, name + ":group_between:" + entry["group"])
            c.close(
                entry["share_of_within_ss"],
                w / total_w,
                name + ":group_within_share:" + entry["group"],
            )
            c.close(
                entry["share_of_between_ss"],
                b / total_b,
                name + ":group_between_share:" + entry["group"],
            )
        c.test(len(diagnostic["profiles"]) == k, name + ":all_cluster_profiles")
        for profile in diagnostic["profiles"]:
            cl = profile["cluster"]
            selected = np.flatnonzero(lab == cl)
            fs = [features[ids[i]] for i in selected]
            ms = [ledger[ids[i]] for i in selected]
            c.test(profile["n"] == len(selected), name + f":cluster_count:{cl}")
            c.close(
                profile["share_all_main_arrivals"],
                len(selected) / 16266,
                name + f":main_share:{cl}",
            )
            c.close(
                profile["share_assigned"], len(selected) / 14317, name + f":assigned_share:{cl}"
            )
            c.test(
                profile["distinct_matches"] == len({m["match_id"] for m in ms}),
                name + f":match_coverage:{cl}",
            )
            for field, key in [
                ("team_counts", "team_name"),
                ("state_counts", "score_state"),
                ("phase_counts", "first_ft_phase"),
                ("source_counts", "first_ft_source"),
            ]:
                c.test(
                    profile[field] == dict(Counter(m[key] or "UNKNOWN" for m in ms)),
                    name + f":{field}:{cl}",
                )
            check_stats(c, profile["action_count"], lengths[selected], name + f":length_stats:{cl}")
            check_stats(
                c,
                profile["duration_seconds"],
                [f["observed_span_s"] for f in fs],
                name + f":span_stats:{cl}",
            )
            c.test(
                profile["length_bin_counts"]
                == dict(Counter(bin_name(int(n), bins) for n in lengths[selected])),
                name + f":length_bins:{cl}",
            )
            for col in cols:
                actual = profile["features"][col]
                check_stats(
                    c,
                    actual,
                    [f["features"].get(col) for f in fs],
                    name + f":raw_feature_stats:{cl}:{col}",
                )
                c.test(
                    actual["structural_na_n"]
                    == sum(f["applicability"].get(col) == "STRUCTURAL_NA" for f in fs),
                    name + f":structural_na:{cl}:{col}",
                )
                c.test(
                    actual["applicability_counts"]
                    == dict(Counter(f["applicability"].get(col, "UNKNOWN") for f in fs)),
                    name + f":applicability:{cl}:{col}",
                )
            for den, entry in profile["denominators"].items():
                check_stats(
                    c,
                    entry,
                    [f["denominators"].get(den) for f in fs],
                    name + f":denominators:{cl}:{den}",
                )
        ns = [i for i in indices if i not in transform["scale_only_indices"]]
        for length_entry in diagnostic["within_length"]:
            selected = np.flatnonzero(
                np.asarray([bin_name(int(n), bins) == length_entry["bin"] for n in lengths])
            )
            c.test(
                length_entry["n"] == len(selected), name + ":within_length_n:" + length_entry["bin"]
            )
            for cl, count in length_entry["cluster_counts"].items():
                c.test(
                    count == int(np.sum(lab[selected] == int(cl))),
                    name + ":within_length_cluster:" + length_entry["bin"] + ":" + cl,
                )
            z, local_lab = x[selected][:, ns], lab[selected]
            total = np.sum((z - z.mean(axis=0)) ** 2)
            if total:
                within = sum(
                    np.sum((p - p.mean(axis=0)) ** 2)
                    for cl in np.unique(local_lab)
                    if len(p := z[local_lab == cl])
                )
                c.close(
                    length_entry["between_cluster_fraction_non_scale_variance"],
                    1 - within / total,
                    name + ":within_length_non_scale_fraction:" + length_entry["bin"],
                )
            else:
                c.test(
                    length_entry["between_cluster_fraction_non_scale_variance"] is None,
                    name + ":within_length_undefined:" + length_entry["bin"],
                )
    draws = read(out / "bootstrap_match_draws.json")
    expected_draw_indices = np.random.default_rng(protocol["stability"]["seed"]).integers(
        0, len(split), size=(protocol["stability"]["replicates_per_finalist"], len(split))
    )
    c.test(
        draws == [[split[j] for j in row] for row in expected_draw_indices],
        "bootstrap_fixed_shared_match_draws",
    )
    per_match = Counter(matrix[eid]["match_id"] for eid in ids)
    boot = read(out / "bootstrap_results.json")
    stability = read(out / "stability_summary.json")
    boot_model_path = out / "bootstrap_models.json"
    boot_models = read(boot_model_path) if boot_model_path.exists() else None
    if boot_models is None:
        limits.append(
            "Bootstrap centers/predicted labels were not saved; bootstrap ARI and coassignment cannot be independently replayed. Match draws, whole-match episode multiplicity and aggregate arithmetic are checked."
        )
    for name, records in boot.items():
        branch, ks = name.split(":k")
        k = int(ks)
        reference = labels[refs[name]["label_key"]]
        c.test(
            len(records) == len(draws) == protocol["stability"]["replicates_per_finalist"],
            name + ":50_bootstraps",
        )
        replay_rates = []
        for rep, row in enumerate(records):
            c.test(row["replicate"] == rep, name + f":replicate_number:{rep}")
            c.test(
                row["resampled_episode_n"] == sum(per_match[m] for m in draws[rep]),
                name + f":whole_match_episode_multiplicity:{rep}",
            )
            c.test(row["unique_matches"] == len(set(draws[rep])), name + f":unique_matches:{rep}")
            prediction_counts = row.get(
                "predicted_label_counts_on_reference", row.get("reference_cluster_counts")
            )
            c.test(sum(prediction_counts) == len(ids), name + f":all_original_reference_rows:{rep}")
            c.test(
                row["represented_clusters"] == k and not row["warnings"],
                name + f":no_degenerate_bootstrap_solution:{rep}",
            )
            if boot_models is not None:
                model = boot_models[f"{name}:b{rep}"]
                centers = np.asarray(model["centers"])
                c.test(model["indices"] == branches[branch], name + f":bootstrap_indices:{rep}")
                predicted = np.argmin(
                    cdist(x[:, branches[branch]], centers, metric="sqeuclidean"), axis=1
                )
                c.close(
                    row["ari"],
                    adjusted_rand_score(reference, predicted),
                    name + f":bootstrap_ari_replay:{rep}",
                )
                c.test(
                    prediction_counts == np.bincount(predicted, minlength=k).tolist(),
                    name + f":bootstrap_label_counts_replay:{rep}",
                )
                replay_rates.append(coassignment(reference, predicted, k))
        aris = np.asarray([row["ari"] for row in records])
        expected_spread = {
            "n": len(aris),
            "median": np.median(aris),
            "p025": np.quantile(aris, 0.025),
            "p975": np.quantile(aris, 0.975),
            "minimum": aris.min(),
            "maximum": aris.max(),
        }
        for key, value in expected_spread.items():
            c.close(stability[name]["ari"][key], value, name + ":ari_aggregate:" + key)
        c.test(
            stability[name]["median_ari_at_least_06"]
            == (np.median(aris) >= protocol["stability"]["minimum_median_ari_for_stable_label"]),
            name + ":stability_median_gate",
        )
        c.test(
            stability[name]["all_converged"] == all(row["converged"] for row in records),
            name + ":stability_convergence_gate",
        )
        if replay_rates:
            rate_array = np.asarray(replay_rates)
            c.close(
                stability[name]["coassignment_mean"],
                rate_array.mean(axis=0),
                name + ":coassignment_mean",
            )
            c.close(
                stability[name]["coassignment_p025"],
                np.quantile(rate_array, 0.025, axis=0),
                name + ":coassignment_p025",
            )
            c.close(
                stability[name]["coassignment_p975"],
                np.quantile(rate_array, 0.975, axis=0),
                name + ":coassignment_p975",
            )
    stable = [
        r
        for r in qualified[:2]
        if stability[f"full36:k{r['k']}"]["median_ari_at_least_06"]
        and stability[f"full36:k{r['k']}"]["all_converged"]
    ]
    best = max((r["median_silhouette"] for r in stable), default=None)
    suggested = (
        min((r["k"] for r in stable if r["median_silhouette"] >= best - 0.02), default=None)
        if best is not None
        else None
    )
    c.test(summary["suggested_k_by_numeric_rule"] == suggested, "numeric_k_preference_replay")
    c.test(summary["candidate_fits"] == len(candidates) == 105, "grid_fit_count")
    c.test(summary["bootstrap_fits"] == len(boot) * len(draws), "bootstrap_fit_count")
    report = {
        "auditor": str(Path(__file__).relative_to(base)),
        "auditor_sha256": sha(Path(__file__)),
        "scope": "Independent replay from frozen weighted primary-development matrix; mixed-side source files are filtered to development. No model refits, outcome reads or validation-side analyses.",
        "passed": not c.errors,
        "checks": c.n,
        "error_count": len(c.errors),
        "errors": c.errors,
        "verification_limits": limits,
        "candidate_grid": {
            "fits": len(candidates),
            "finalist_ks": finalists,
            "suggested_k": suggested,
        },
        "bootstrap_models_available": boot_models is not None,
        "input_hashes": contract["input_hashes"],
    }
    (audit / "independent_numerical_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    text = (
        "# K-means开发独立数值复核\n\n"
        + f"核对项：{c.n:,}；错误：{len(c.errors)}；通过：{not c.errors}。\n\n"
    )
    text += "复核范围：冻结输入与完整开发ID、逐元素转换、全部105个候选的最近质心赋类/惯量/固定样本轮廓、跨种子筛选、表示对照、全部候选主簇画像与组距离分解、同长度诊断、整场bootstrap抽样及数值选择规则。混合开发/验证的压缩源表读取后仅筛选开发行；没有重新拟合模型、读取机会结果或分析验证侧。\n\n"
    text += (
        "已保存bootstrap质心，全部重采样模型均独立重算原参照赋类、ARI和pair共分配摘要。\n\n"
        if boot_models is not None
        else "核验局限：未保存bootstrap质心/预测，无法独立重算其ARI和pair共分配；仅核对抽样与汇总算术。\n\n"
    )
    text += "数值一致性通过不等于足球解释成立；真实事件、边界/反例、长度代理和未赋类选择性仍须结合其他报告审阅。\n"
    if c.errors:
        text += "\n错误详见同目录JSON。\n"
    (audit / "independent_numerical_audit.md").write_text(text, encoding="utf-8")
    print(
        json.dumps(
            {"passed": not c.errors, "checks": c.n, "errors": len(c.errors), "limits": limits},
            ensure_ascii=False,
        )
    )
    if c.errors:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.base.resolve())
