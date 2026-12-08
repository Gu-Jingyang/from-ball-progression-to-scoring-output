#!/usr/bin/env python3
"""Read-only portable smoke of the delivered IMPECT research project.

After installation in Group/tools this locates Group without relying on cwd.
Default mode needs only Python's standard library and verifies all 1,235 pinned
provider files, numerical inheritance and the original chance-startup bindings.
--models additionally loads NumPy/scikit-learn, recomputes 64 frozen transforms
and centroid predictions, and invokes the unmodified original source gate in a
temporary directory. No fit, mining, vocabulary expansion or project writes.

This validates the current portable payload, not the old document-complete
delivery manifests. Historical process Markdown can intentionally be absent.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path, PurePosixPath
import sys
import tempfile

sys.dont_write_bytecode = True


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


class Smoke:
    def __init__(self, group):
        self.group = group.resolve()
        self.base = self.group / "IMPECT_Project_实施"
        self.checks = Counter()
        self.errors = []
        self.cache = {}
        self.summary = {}

    def check(self, category, condition, context=None):
        self.checks[category] += 1
        if not condition:
            self.errors.append({"check": category, "context": context})
        return condition

    def digest(self, path):
        path = path.resolve()
        if path not in self.cache:
            h = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1048576), b""):
                    h.update(block)
            self.cache[path] = h.hexdigest()
        return self.cache[path]

    def bind(self, path, expected, origin):
        path = path.resolve()
        if not self.check("dependency_within_group", path.is_relative_to(self.group), origin):
            return
        if not self.check("required_dependency_present", path.is_file(), str(path)):
            return
        self.check("exact_dependency_sha256", self.digest(path) == expected, origin)

    def provider(self):
        dataset = self.group / "IMPECT/IMPECT_DM_Candidate_2026-11-24"
        selected = read(dataset / "metadata/selected_paths.json")
        with (dataset / "metadata/download_manifest.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            manifest = list(csv.DictReader(f))
        by_path = {r["path"]: r for r in manifest}
        self.check(
            "provider_selected_1235", len(selected) == len(set(selected)) == len(manifest) == 1235
        )
        self.check("provider_manifest_exact_path_set", set(selected) == set(by_path))
        total = 0
        for relative in selected:
            rel = PurePosixPath(relative)
            if not self.check(
                "provider_safe_relative_path",
                not rel.is_absolute() and ".." not in rel.parts,
                relative,
            ):
                continue
            path = dataset / "raw" / relative
            self.bind(path, by_path[relative]["sha256"], "provider:" + relative)
            if path.is_file():
                total += path.stat().st_size
        self.summary["provider"] = {
            "files": len(selected),
            "bytes": total,
            "all_sha256_checked": True,
        }

    def chance_source_gate(self):
        """Mirror the original verifier's dependency graph, with no result writes."""
        b = self.base
        freeze = read(b / "outputs/preprocessing_v1/preprocessing_freeze_v1.json")
        expected = {(b / r["path"]).resolve(): r["sha256"] for r in freeze["artifact_hashes"]}
        expected.update(
            {(self.group / r["path"]).resolve(): r["sha256"] for r in freeze["audit_input_hashes"]}
        )
        old = read(b / "outputs/preprocessing_v1/sample_policy_input_manifest.json")
        expected.update({(b / p).resolve(): r["sha256"] for p, r in old.items()})
        state = read(b / "outputs/state_v0_1/match_state_audit.json")["output"]
        expected[(b / "outputs/state_v0_1/event_state.jsonl.gz").resolve()] = state["sha256"]
        needed = [
            "outputs/preprocessing_v1/episode_first_ft.jsonl.gz",
            "outputs/preprocessing_v1/episode_result.jsonl.gz",
            "outputs/preprocessing_v1/token_transactions.jsonl.gz",
            "outputs/representation_v0_1/standard_action.jsonl.gz",
            "outputs/analysis_join_v0_1/shot_outcome.jsonl.gz",
            "outputs/arrival_v0_1/arrival_anchor.jsonl.gz",
            "outputs/state_v0_1/event_state.jsonl.gz",
        ]
        for name in needed:
            path = (b / name).resolve()
            self.check("original_input_sha_declared", path in expected, name)
            if path in expected:
                self.bind(path, expected[path], name)
        joint = b / "outputs/joint_pattern_freeze_v2"
        frozen = read(joint / "joint_pattern_interpretation_freeze_v2.json")
        for record in [
            read(joint / "joint_pattern_delivery_manifest_v2.json")["acceptance"]["freeze"],
            frozen["registry"],
            frozen["temporal_and_opportunity_protocol"],
        ]:
            self.bind(
                self.group / record["path_from_group"], record["sha256"], record["path_from_group"]
            )
        gate = read(b / "outputs/temporal_recheck_v1/audit/temporal_acceptance_gate.json")
        self.check(
            "temporal_gate_pass",
            gate["status"] == "PASS"
            and gate["accepted_for_opportunity_state"]
            and gate["all_48_retained"],
        )
        self.check(
            "fixed_rules_unchanged",
            all(
                gate[k] is False
                for k in (
                    "refit",
                    "vocabulary_expansion",
                    "winner_reselection",
                    "segmentation_version_changed",
                    "development_denominator_changed",
                )
            ),
        )
        bindings = gate["artifacts"]
        verified = 0
        for record in bindings:
            path = self.group / record["path_from_group"]
            self.bind(path, record["sha256"], record["path_from_group"])
            verified += 1
            if path.name in {"pattern_artifact_manifest.json", "cluster_delivery_manifest.json"}:
                for r in read(path)["artifacts"]:
                    p = (
                        self.group / r["path_from_group"]
                        if "path_from_group" in r
                        else b / r["path_from_implementation"]
                    )
                    self.bind(p, r["sha256"], str(p.relative_to(self.group)))
                    verified += 1
        self.summary["original_chance_startup_gate"] = {
            "gate_bindings": len(bindings),
            "bindings_including_nested_manifests": verified,
            "all_required_result_markdown_preserved": True,
        }

    def retained_results(self):
        b = self.base
        split = read(b / "configs/match_split_v1.json")
        dev, val = split["development"]["match_ids"], split["validation"]["match_ids"]
        self.check(
            "fixed_match_split", len(dev) == 216 and len(val) == 90 and not set(dev) & set(val)
        )
        words = read(b / "configs/token_dictionary_v1.json")
        vocab = {r["token_id"]: r["token"] for r in words["vocabulary"]}
        self.check("frozen_841_words", len(vocab) == words["vocabulary_size"] == 841)
        token_summary = read(b / "outputs/preprocessing_v1/token_summary.json")
        self.bind(
            b / "configs/token_dictionary_v1.json",
            token_summary["dictionary_sha256"],
            "frozen token dictionary",
        )
        projection = read(b / "outputs/paired_mining_inputs_v1/fine_to_coarse_map.json")["rows"]
        self.check(
            "mapping_covers_all_frozen_words",
            len(projection) == 841 and {r["fine_token_id"] for r in projection} == set(vocab),
        )
        for r in projection:
            self.check(
                "coarse_projection_is_fixed",
                r["fine_token"] == vocab[r["fine_token_id"]]
                and r["coarse_token"]
                == "|".join(r["fine_token"].split("|")[i] for i in (0, 1, 3, 5)),
                r["fine_token_id"],
            )
        transform = read(b / "outputs/preprocessing_v1/feature_transform.json")
        self.check(
            "development_only_transform",
            transform["fit_split"] == "development"
            and transform["fit_variant"] == "primary"
            and transform["fit_episodes"] == 14317,
        )
        self.check(
            "frozen_transform_shape",
            len(transform["columns"]) == 36 and transform["z_clip_abs"] == 4,
        )
        models = read(b / "outputs/kmeans_development_v1/reference_models.json")
        freeze = read(b / "outputs/kmeans_development_v1/kmeans_parameter_freeze.json")
        self.check(
            "selected_baseline_not_reselected",
            freeze["decision"]["selected_k"] == 2
            and freeze["decision"]["secondary_diagnostic"]["k"] == 7,
        )
        for key in ("full36:k2", "full36:k7", "without_scale34:k2", "scale_only2:k2"):
            model = models[key]
            self.check(
                "frozen_centroids_valid",
                len(model["centers"]) == model["k"]
                and all(
                    len(c) == len(model["indices"]) and all(math.isfinite(x) for x in c)
                    for c in model["centers"]
                ),
                key,
            )
        registry = read(
            b / "outputs/joint_pattern_freeze_v2/evidence/display_pattern_registry.json"
        )["patterns"]
        ids = {r["pattern_id"] for r in registry}
        self.check(
            "all48_frozen_units",
            len(registry) == len(ids) == 48
            and Counter(r["method"] for r in registry) == {"apriori": 24, "prefixspan": 24},
        )
        self.check(
            "no_outcome_selection",
            all(
                r["keep_in_temporal_replication"] and r["outcomes_used_for_selection"] is False
                for r in registry
            ),
        )
        support = [
            r
            for r in rows(
                b / "outputs/temporal_recheck_v1/patterns/all48_support_comparisons.jsonl.gz"
            )
            if r["header_variant"] == "primary"
        ]
        self.check(
            "all48_temporal_results",
            len(support) == 48 and {r["pattern_id"] for r in support} == ids,
        )
        for r in support:
            v, d = (
                r["validation_metrics"][r["main_constraint"]],
                r["development_metrics"][r["main_constraint"]],
            )
            self.check(
                "unchanged_common_chain_denominators",
                v["chain_denominator"] == 6911
                and d["chain_denominator"] == 16759
                and v["main_arrival_denominator"] == 6836
                and d["main_arrival_denominator"] == 16266,
                r["pattern_id"],
            )
            self.check(
                "all48_not_winner_filtered",
                r["retained_regardless_of_support"] and v["match_count"] >= 61,
                r["pattern_id"],
            )
        family = [
            r
            for r in read(b / "outputs/temporal_recheck_v1/patterns/coarse_fine_consistency.json")[
                "families"
            ]
            if r["header_variant"] == "primary"
        ]
        self.check("12_coarse_families_retained", len(family) == 12)
        for r in family:
            self.check(
                "coarse_actual_fine_union_equal",
                r["coarse_direct"] == r["full_actual_fine_refinement_union"],
                r["coarse_pattern_id"],
            )
        assignments = [
            r
            for r in rows(
                b / "outputs/temporal_recheck_v1/cluster/cluster_assignments_validation.jsonl.gz"
            )
            if r["header_variant"] == "primary" and r["main_observation_eligible"]
        ]
        self.check(
            "main_arrivals_and_nulls_retained",
            len(assignments) == 6836
            and sum(r["cluster_label"] is None for r in assignments) == 851,
        )
        self.check(
            "all90_match_and_all7_cluster_coverage",
            {r["match_id"] for r in assignments} == set(val)
            and {
                r["cluster_label_k7_diagnostic"]
                for r in assignments
                if r["cluster_label"] is not None
            }
            == set(range(7)),
        )
        self.check(
            "no_whole_row_zero_padding",
            all(r["whole_row_padding_applied"] is False for r in assignments),
        )
        anchors = [
            r
            for r in rows(
                b / "outputs/temporal_recheck_v1/patterns/primary_parent_pattern_anchors.jsonl.gz"
            )
            if r["header_variant"] == "primary"
        ]
        self.check(
            "all48_parent_anchor_union",
            len(anchors) == 20925
            and len({r["parent_id"] for r in anchors}) == 2937
            and {r["pattern_id"] for r in anchors} == ids,
        )
        self.check(
            "unique_parent_pattern_anchor",
            len({(r["parent_id"], r["pattern_id"]) for r in anchors}) == len(anchors),
        )
        oov = next(
            r
            for r in read(b / "outputs/temporal_recheck_v1/patterns/OOV_summary.json")["rows"]
            if r["header_variant"] == "primary" and r["main_observation_eligible"]
        )
        self.check(
            "unknown_oov_preserved",
            oov["all_action_slots"] == 35223
            and oov["out_of_vocabulary_slots"] == 53
            and oov["barrier_slots"] == 637
            and oov["coarse_recovery_of_fine_OOV_forbidden"],
        )
        opportunity = list(
            rows(b / "outputs/opportunity_state_v1/all48_pattern_opportunity_summary.jsonl.gz")
        )
        for side in ("development", "validation"):
            cohort = [r for r in opportunity if r["split"] == side]
            self.check(
                "all48_opportunity_each_split",
                len(cohort) == 48 and {r["pattern_id"] for r in cohort} == ids,
                side,
            )
        self.check(
            "all48_finishing_null",
            all(
                r["goal_link_status"] == "NOT_AUDITED"
                and r["goals_per_completion"] is None
                and r["goals_minus_xg"] is None
                for r in opportunity
            ),
        )
        portraits = list(
            rows(b / "outputs/opportunity_state_v1/all18_team_arrival_portraits.jsonl.gz")
        )
        for side, n in (("development", 16266), ("validation", 6836)):
            rr = [r for r in portraits if r["split"] == side]
            self.check(
                "18teams_main_denominator_preserved",
                len(rr) == len({r["squad_id"] for r in rr}) == 18
                and sum(r["main_arrivals"] for r in rr) == n,
                side,
            )
        self.check(
            "team_finishing_null",
            all(
                r["goals"] is None
                and r["goals_minus_xg"] is None
                and r["goal_link_status"] == "NOT_AUDITED"
                for r in portraits
            ),
        )
        for name in (
            "all18_teams_all48_usage.jsonl.gz",
            "all18_teams_all48_opportunities.jsonl.gz",
        ):
            rr = list(rows(b / "outputs/opportunity_state_v1" / name))
            for side in ("development", "validation"):
                cohort = [r for r in rr if r["split"] == side]
                self.check(
                    "all18x48_cells_retained",
                    len(cohort) == len({(r["squad_id"], r["pattern_id"]) for r in cohort}) == 864
                    and {r["pattern_id"] for r in cohort} == ids,
                    name + ":" + side,
                )
        audits = [
            "outputs/temporal_recheck_v1/audit/independent_input_oracle_audit.json",
            "outputs/temporal_recheck_v1/audit/independent_cluster_audit.json",
            "outputs/temporal_recheck_v1/audit/independent_pattern_transfer_audit.json",
            "outputs/opportunity_state_v1/audit.json",
            "outputs/opportunity_state_v1/independent_review/final_opportunity_independent_audit.json",
            "outputs/opportunity_state_v1/independent_review/frozen_anchor_and_portrait_identity_audit.json",
            "outputs/football_diagnostics_v1/review/final_football_reporting_review.json",
        ]
        for name in audits:
            self.check("saved_independent_audit_pass", read(b / name)["status"] == "PASS", name)
        ready = read(b / "outputs/temporal_chance_delivery_v1/ready_for_reporting.json")
        self.check(
            "accepted_research_execution",
            ready["ready_for_research_reporting"]
            and ready["all48_patterns_retained"]
            and ready["all18_teams_retained"],
        )
        self.check(
            "no_refit_expansion_reselection",
            ready["refit"] is False
            and ready["vocabulary_expansion"] is False
            and ready["outcome_based_reselection"] is False,
        )
        self.check(
            "course_and_finishing_limits_retained",
            ready["course_submission_complete"] is False
            and ready["goals_finishing"]["status"] == "NOT_AUDITED",
        )
        self.summary["retention"] = {
            "matches": [216, 90],
            "frozen_words": len(vocab),
            "patterns": len(ids),
            "validation_main_arrivals": len(assignments),
            "unassigned_null": 851,
            "matched_parent_union": 2937,
            "teams": 18,
            "finishing": "NOT_AUDITED_NULL",
        }

    def models(self):
        import numpy as np
        import sklearn
        from sklearn.metrics import pairwise_distances_argmin_min

        b = self.base
        transform = read(b / "outputs/preprocessing_v1/feature_transform.json")
        models = read(b / "outputs/kmeans_development_v1/reference_models.json")
        sample = []
        for r in rows(b / "outputs/preprocessing_v1/feature_table.jsonl.gz"):
            if (
                r["header_variant"] == "primary"
                and r["split"] == "validation"
                and r["cluster_eligible"]
            ):
                sample.append(r)
                if len(sample) == 64:
                    break
        by_id = {r["episode_id"]: r for r in sample}
        saved_matrix = {}
        for r in rows(b / "outputs/preprocessing_v1/feature_matrix.jsonl.gz"):
            if r["episode_id"] in by_id:
                saved_matrix[r["episode_id"]] = r["model_input"]
                if len(saved_matrix) == len(sample):
                    break
        self.check("64_frozen_prediction_samples_present", len(saved_matrix) == len(sample) == 64)
        rebuilt = []
        for r in sample:
            v = []
            for col in transform["columns"]:
                stat, value = transform["statistics"][col], r["features"][col]
                if value is None:
                    self.check(
                        "only_structural_na_can_be_neutral",
                        r["applicability"][col] == "STRUCTURAL_NA",
                        r["episode_id"] + ":" + col,
                    )
                z = (
                    0.0
                    if value is None or not stat["active"]
                    else (value - stat["mean"]) / stat["population_std"]
                )
                v.append(max(-4, min(4, z)) * stat["group_factor"] if stat["active"] else 0.0)
            self.check(
                "frozen_transform_replay_equal",
                np.allclose(v, saved_matrix[r["episode_id"]], rtol=0, atol=1e-14),
                r["episode_id"],
            )
            rebuilt.append(v)
        assignment = {
            r["episode_id"]: r
            for r in rows(
                b / "outputs/temporal_recheck_v1/cluster/cluster_assignments_validation.jsonl.gz"
            )
            if r["episode_id"] in by_id
        }
        x = np.asarray(rebuilt, dtype=float)
        for key, field in (
            ("full36:k2", "cluster_label"),
            ("full36:k7", "cluster_label_k7_diagnostic"),
            ("without_scale34:k2", "without_scale34_k2_label"),
            ("scale_only2:k2", "scale_only2_k2_label"),
        ):
            model = models[key]
            xx, centers = x[:, model["indices"]], np.asarray(model["centers"], dtype=float)
            direct = ((xx[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
            labels, _ = pairwise_distances_argmin_min(xx, centers)
            self.check(
                "sklearn_and_direct_frozen_predictions_equal", np.array_equal(direct, labels), key
            )
            self.check(
                "saved_frozen_predictions_equal",
                all(
                    int(label) == assignment[r["episode_id"]][field]
                    for r, label in zip(sample, labels)
                ),
                key,
            )
        spec = importlib.util.spec_from_file_location(
            "portable_original_chance_gate", b / "src/analyze_opportunity_state_v1.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory(prefix="impect_chance_gate_") as tmp:
            module.verify_frozen_sources(
                Path(tmp), b / "outputs/temporal_recheck_v1/audit/temporal_acceptance_gate.json"
            )
            gate = read(Path(tmp) / "original_and_accepted_source_verification.json")
            self.check(
                "unmodified_original_source_gate_pass",
                gate["status"] == "PASS"
                and gate["validation_opportunity_rows_parsed_during_this_check"] is False,
            )
        self.summary["optional_models"] = {
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "sample_rows": len(sample),
            "frozen_models_predicted": 4,
            "fit_called": False,
            "original_source_gate": gate["status"],
            "original_source_gate_checks": gate["checks"],
            "temporary_gate_log_removed": True,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Group root; default follows this file after installation in Group/tools",
    )
    parser.add_argument(
        "--models",
        action="store_true",
        help="also check installed NumPy/sklearn and 64 frozen predictions; never fit",
    )
    args = parser.parse_args()
    smoke = Smoke(args.group)
    try:
        smoke.provider()
        smoke.chance_source_gate()
        smoke.retained_results()
        if args.models:
            smoke.models()
    except Exception as exc:
        smoke.errors.append(
            {"check": "execution_exception", "context": type(exc).__name__ + ": " + str(exc)}
        )
    print(
        json.dumps(
            {
                "status": "PASS" if not smoke.errors else "FAIL",
                "scope": "portable_payload_numerical_smoke_not_historical_document_complete_revalidation",
                "read_only_group": True,
                "no_refit_no_remining_no_vocab_expansion": True,
                "checks": dict(smoke.checks),
                "total_checks": sum(smoke.checks.values()),
                "errors": smoke.errors,
                "summary": smoke.summary,
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )
    return 1 if smoke.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
