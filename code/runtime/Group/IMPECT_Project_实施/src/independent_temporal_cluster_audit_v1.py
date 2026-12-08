#!/usr/bin/env python3
"""Recompute all validation vectors and frozen labels without production code."""

import ast
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs/temporal_recheck_v1/audit"
CLUSTER = BASE / "outputs/temporal_recheck_v1/cluster"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def main():
    errors, checks = [], Counter()

    def check(name, ok, context=None):
        checks[name] += 1
        if not ok:
            errors.append({"check": name, "context": context})
            if len(errors) > 30:
                raise ValueError(errors)

    split = load(BASE / "configs/match_split_v1.json")
    validation = set(split["validation"]["match_ids"])
    transform = load(BASE / "outputs/preprocessing_v1/feature_transform.json")
    frozen = load(BASE / "outputs/kmeans_development_v1/kmeans_parameter_freeze.json")
    models = load(BASE / "outputs/kmeans_development_v1/reference_models.json")
    report = load(CLUSTER / "cluster_report.json")
    assignments = list(rows(CLUSTER / "cluster_assignments_validation.jsonl.gz"))
    by_id = {r["episode_id"]: r for r in assignments}
    ledger = {
        r["episode_id"]: r
        for r in rows(BASE / "outputs/preprocessing_v1/cluster_assignment_ledger.jsonl.gz")
        if r["match_id"] in validation and r["main_observation_eligible"]
    }
    features = {
        r["episode_id"]: r
        for r in rows(BASE / "outputs/preprocessing_v1/feature_table.jsonl.gz")
        if r["match_id"] in validation and r["main_observation_eligible"]
    }
    matrix = {
        r["episode_id"]: r
        for r in rows(BASE / "outputs/preprocessing_v1/feature_matrix.jsonl.gz")
        if r["match_id"] in validation
    }
    check(
        "all_main_ids_including_null",
        len(by_id) == len(assignments) and set(by_id) == set(ledger) == set(features),
    )
    check("no_original_labels_mutated", all(r["cluster_label"] is None for r in ledger.values()))
    check(
        "frozen_primary_centroids",
        models["full36:k2"]["centers"] == frozen["selected_model"]["centers"],
    )
    check(
        "frozen_secondary_centroids",
        models["full36:k7"]["centers"] == frozen["secondary_diagnostic_model"]["centers"],
    )
    tree = ast.parse((BASE / "src/apply_temporal_clusters_v1.py").read_text())
    fitcalls = [
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in {"fit", "fit_predict", "fit_transform", "partial_fit"}
    ]
    check("no_fit_calls_in_application_code", not fitcalls)
    counts = defaultdict(Counter)
    max_vector_difference = 0.0
    for eid, original in ledger.items():
        assigned = by_id[eid]
        check(
            "original_eligibility_preserved",
            assigned["cluster_eligible"] == original["cluster_eligible"],
            eid,
        )
        check("not_whole_row_padded", assigned["whole_row_padding_applied"] is False, eid)
        variant = original["header_variant"]
        counts[variant]["main"] += 1
        counts[variant]["match:" + str(original["match_id"])] += 1
        if not original["cluster_eligible"]:
            check(
                "unassigned_null",
                assigned["cluster_label"] is None
                and assigned["cluster_label_k7_diagnostic"] is None,
                eid,
            )
            check("unassigned_not_in_matrix", eid not in matrix, eid)
            counts[variant]["null"] += 1
            continue
        check("eligible_present_in_matrix", eid in matrix, eid)
        f = features[eid]
        vector = []
        for column in transform["columns"]:
            st = transform["statistics"][column]
            raw = f["features"][column]
            check(
                "only_structural_na_neutralized",
                raw is not None or f["applicability"][column] == "STRUCTURAL_NA",
                eid + ":" + column,
            )
            z = 0 if raw is None or not st["active"] else (raw - st["mean"]) / st["population_std"]
            vector.append(
                max(-transform["z_clip_abs"], min(transform["z_clip_abs"], z)) * st["group_factor"]
                if st["active"]
                else 0
            )
        difference = max(abs(a - b) for a, b in zip(vector, matrix[eid]["model_input"]))
        max_vector_difference = max(max_vector_difference, difference)
        check("independent_vector_matches_saved_matrix", difference < 1e-12, eid)
        for key, field in [
            ("full36:k2", "cluster_label"),
            ("full36:k7", "cluster_label_k7_diagnostic"),
            ("without_scale34:k2", "without_scale34_k2_label"),
            ("scale_only2:k2", "scale_only2_k2_label"),
        ]:
            model = models[key]
            distances = [
                math.fsum((vector[j] - center[i]) ** 2 for i, j in enumerate(model["indices"]))
                for center in model["centers"]
            ]
            label = min(range(len(distances)), key=lambda c: (distances[c], c))
            check("independent_nearest_frozen_centroid", assigned[field] == label, eid + ":" + key)
            counts[variant][key + ":" + str(label)] += 1
            if key == "full36:k2":
                check(
                    "centroid_squared_distance",
                    abs(assigned["distance_squared_to_frozen_centroid"] - distances[label]) < 1e-10,
                    eid,
                )
    with (CLUSTER / "coverage_by_dimension.csv").open(encoding="utf-8-sig", newline="") as stream:
        coverage = list(csv.DictReader(stream))
    for variant in ("primary", "header_context"):
        cohort = variant + ":validation"
        c = counts[variant]
        check("all90_in_each_variant", sum(k.startswith("match:") for k in c) == 90, variant)
        d = report["cohorts_and_transfer"][cohort]
        check(
            "main_and_null_totals",
            d["main_arrivals"] == c["main"] and d["main_unassigned"] == c["null"],
            variant,
        )
        for r in coverage:
            if r["cohort"] != cohort or r["dimension"] != "cluster_per_match/full36:k2":
                continue
            mid, label = map(int, r["value"].split(":"))
            actual = sum(
                x["header_variant"] == variant
                and x["match_id"] == mid
                and x["cluster_label"] == label
                for x in assignments
            )
            check("explicit_per_match_cluster_count", int(r["assigned"]) == actual, r["value"])
    for path, digest in report["source_sha256_before"].items():
        check(
            "source_hash_unchanged",
            hashlib.sha256((BASE / path).read_bytes()).hexdigest()
            == digest
            == report["source_sha256_after"][path],
            path,
        )
    result = {
        "status": "FAIL" if errors else "PASS",
        "checks": dict(checks),
        "check_count": sum(checks.values()),
        "production_code_imported": False,
        "prediction_method": "Independent scalar frozen-transform calculation and math.fsum nearest centroid",
        "validation_main_rows": len(assignments),
        "validation_eligible_rows": len(matrix),
        "max_vector_absolute_difference": max_vector_difference,
        "cohort_counts": {k: dict(v) for k, v in counts.items()},
        "error_count": len(errors),
        "errors": errors,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "independent_cluster_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in {"cohort_counts", "checks"}},
            ensure_ascii=False,
            indent=2,
        )
    )
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
