#!/usr/bin/env python3
"""Verify immutable temporal/chance evidence and optionally seal a new delivery.

Default/--prepare never writes a final manifest or a ready gate. The explicit
--finalize mode is to be run only after the parent authorizes final sealing.
Historical manifests, gates, source modules and documents are never modified.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit
from zoneinfo import ZoneInfo

BASE = Path(__file__).resolve().parents[1]
GROUP = BASE.parent
PROJECT = GROUP.parent
OUT = BASE / "outputs/temporal_chance_delivery_v1"
TEMP = BASE / "outputs/temporal_recheck_v1"
OPP = BASE / "outputs/opportunity_state_v1"
FOOT = BASE / "outputs/football_diagnostics_v1"
JOINT = BASE / "outputs/joint_pattern_freeze_v2"
DOCS = [
    "当前进度.md",
    "IMPECT_Project_研究总纲.md",
    "项目文档/研究日志.md",
    "项目文档/项目要求对齐与自评.md",
    "README.md",
    "IMPECT_Project_实施/README.md",
]
IGNORE_PARTS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".venv", ".venv-models", "__MACOSX"}
PLANNED = [
    OUT / "delivery_manifest.json",
    OUT / "ready_for_reporting.json",
    OUT / "audit/delivery_acceptance.json",
    OUT / "audit/local_link_check.json",
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def bind(path):
    return {
        "path_from_group": str(path.relative_to(GROUP)),
        "sha256": sha(path),
        "bytes": path.stat().st_size,
    }


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def included(path):
    return (
        path.is_file()
        and not any(part in IGNORE_PARTS for part in path.parts)
        and path.suffix not in {".pyc", ".pyo"}
        and not path.name.startswith("._")
        and path.name != ".DS_Store"
    )


def resolve_binding(row, relative_root=None):
    if "path_from_group" in row:
        return GROUP / row["path_from_group"]
    if "path_from_implementation" in row:
        return BASE / row["path_from_implementation"]
    if "path_from_project" in row:
        return PROJECT / row["path_from_project"]
    if "path" in row and relative_root is not None:
        raw = Path(row["path"])
        if raw.is_absolute() or ".." in raw.parts:
            raise ValueError(f"Unsafe out-relative artifact: {raw}")
        return relative_root / raw
    raise ValueError(f"Unrecognized binding keys: {list(row)}")


class Review:
    def __init__(self, final):
        self.final = final
        self.errors, self.pending, self.receipts = [], [], []
        self.checks = Counter()

    def check(self, kind, condition, context=None, future=False):
        self.checks[kind] += 1
        if not condition:
            (self.pending if future and not self.final else self.errors).append(
                {"check": kind, "context": context}
            )
        return bool(condition)

    def exists(self, path, future=False):
        return self.check(
            "required_file_exists", path.is_file(), str(path.relative_to(GROUP)), future
        )

    def binding(self, row, relative_root=None, relocations=None, future=False):
        try:
            path = resolve_binding(row, relative_root)
            original = str(path.relative_to(GROUP))
            if relocations:
                path = GROUP / relocations.get(original, original)
        except (ValueError, TypeError) as exc:
            return self.check("recognized_binding_schema", False, str(exc), future)
        if not self.exists(path, future):
            return False
        ok = self.check(
            "sha256_exact", sha(path) == row["sha256"], str(path.relative_to(GROUP)), future
        )
        if "bytes" in row:
            ok = (
                self.check(
                    "byte_size_exact",
                    path.stat().st_size == row["bytes"],
                    str(path.relative_to(GROUP)),
                    future,
                )
                and ok
            )
        return ok

    def manifest(
        self,
        path,
        relocations=None,
        relative_root=None,
        expected_count=None,
        future=False,
        exact_inventory=False,
    ):
        if not self.exists(path, future):
            return None
        manifest = read(path)
        artifacts = manifest.get("artifacts", [])
        resolved_artifacts = [resolve_binding(row, relative_root) for row in artifacts]
        self.check(
            "manifest_artifact_paths_unique",
            len(resolved_artifacts) == len(set(resolved_artifacts)),
            str(path.relative_to(GROUP)),
            future,
        )
        if expected_count is not None:
            self.check(
                "manifest_artifact_count",
                len(artifacts) == expected_count,
                [str(path.relative_to(GROUP)), len(artifacts), expected_count],
                future,
            )
        for row in artifacts:
            self.binding(row, relative_root, relocations, future)
        if exact_inventory:
            actual = {p.resolve() for p in path.parent.rglob("*") if included(p) and p != path}
            listed = {
                resolve_binding(row, relative_root).resolve()
                for row in artifacts
                if included(resolve_binding(row, relative_root))
            }
            self.check(
                "module_manifest_covers_current_inventory",
                actual == listed,
                {
                    "manifest": str(path.relative_to(GROUP)),
                    "unbound": [str(p.relative_to(GROUP)) for p in sorted(actual - listed)],
                    "missing": [str(p.relative_to(GROUP)) for p in sorted(listed - actual)],
                },
                future,
            )
        receipt = {
            **bind(path),
            "artifacts_verified": len(artifacts),
            "document_relocations": relocations or {},
            "role": "historical_byte_evidence_only"
            if relocations is not None
            else "current_module_evidence",
        }
        self.receipts.append(receipt)
        return manifest

    def active_review(self, path, required_bindings, preexecution=False):
        if not self.exists(path, True):
            return None
        value = read(path)
        self.check(
            "active_review_status_PASS",
            value.get("status") == "PASS",
            str(path.relative_to(GROUP)),
            True,
        )
        self.check(
            "active_review_zero_errors",
            not value.get("errors")
            and value.get("error_count", 0) == 0
            and not value.get("blocking_items"),
            str(path.relative_to(GROUP)),
            True,
        )
        if preexecution:
            self.check(
                "preexecution_accepted_for_gated_execution",
                value.get("accepted_for_gated_execution") is True,
                str(path.relative_to(GROUP)),
                True,
            )
        bindings = value.get("bindings", {})
        for key, expected in required_bindings.items():
            row = bindings.get(key)
            if not self.check(
                "active_review_has_required_binding",
                isinstance(row, dict),
                [str(path.relative_to(GROUP)), key],
                True,
            ):
                continue
            self.check(
                "active_review_binds_current_path_not_snapshot",
                resolve_binding(row).resolve() == expected.resolve(),
                [key, row],
                True,
            )
            self.binding(row, future=True)
        for key, row in bindings.items():
            if key not in required_bindings and isinstance(row, dict) and "sha256" in row:
                self.binding(row, future=True)
        return value


def verify_history(review):
    plan_path = TEMP / "provenance/execution_plan.json"
    if not review.exists(plan_path):
        return
    plan = read(plan_path)
    for key in ("previous_joint_manifest", "postfreeze_protocol"):
        review.binding(plan[key])
    relocations = plan.get("previous_document_relocations", {})
    review.check(
        "six_previous_master_document_snapshots", set(relocations) == set(DOCS), relocations
    )
    joint_path = JOINT / "joint_pattern_delivery_manifest_v2.json"
    joint = review.manifest(joint_path, relocations=relocations, expected_count=55)
    if joint:
        previous = joint["previous_manifests"]
        review.check("five_inherited_manifests", len(previous) == 5, len(previous))
        total = 0
        for entry in previous:
            review.binding(entry)
            path = GROUP / entry["path_from_group"]
            old = review.manifest(
                path,
                relocations=entry.get("document_relocations", {}),
                expected_count=entry["artifacts_verified"],
            )
            total += len(old["artifacts"]) if old else 0
        review.check("inherited_historical_artifacts_233", total == 233, total)


def verify_temporal(review):
    gate_path = TEMP / "audit/temporal_acceptance_gate.json"
    gate = review.manifest(gate_path, expected_count=63)
    if gate:
        review.check(
            "temporal_gate_current_PASS",
            gate.get("status") == "PASS"
            and gate.get("accepted_for_opportunity_state") is True
            and gate.get("temporal_validation_performed") is True,
            gate.get("status"),
        )
        review.check(
            "temporal_gate_retains_all48_no_fit",
            gate.get("all_48_retained") is True
            and all(
                gate.get(k) is False
                for k in [
                    "refit",
                    "vocabulary_expansion",
                    "winner_reselection",
                    "segmentation_version_changed",
                    "development_denominator_changed",
                ]
            ),
            gate.get("all_48_retained"),
        )
    modules = [
        TEMP / "cluster/cluster_delivery_manifest.json",
        TEMP / "patterns/pattern_artifact_manifest.json",
        TEMP / "interpretation_notes/interpretation_artifact_manifest.json",
    ]
    for path in modules:
        manifest = review.manifest(path, exact_inventory=True)
        if path.parent.name == "cluster" and manifest:
            review.check(
                "cluster_current_PASS",
                manifest.get("status") == "PASS"
                and manifest.get("source_hashes_unchanged") is True,
                manifest.get("status"),
            )
            review.check(
                "cluster_script_current",
                manifest.get("script_sha256") == sha(BASE / "src/apply_temporal_clusters_v1.py"),
                manifest.get("script_sha256"),
            )
    cluster_sources = TEMP / "cluster/source_hashes_before.json"
    if review.exists(cluster_sources):
        for rel, expected in read(cluster_sources).items():
            review.binding({"path_from_implementation": rel, "sha256": expected})
    before_path, after_path = (
        TEMP / "patterns/source_hashes_before.json",
        TEMP / "patterns/source_hashes_after.json",
    )
    if review.exists(before_path) and review.exists(after_path):
        before, after = read(before_path), read(after_path)
        review.check("pattern_sources_before_after_equal", before == after)
        for row in before:
            review.binding(row)
    notes_path = TEMP / "interpretation_notes/interpretation_sources_unchanged.json"
    if review.exists(notes_path):
        for row in read(notes_path)["source_bindings"]:
            review.binding(row)


def verify_opportunity(review):
    manifest = review.manifest(OPP / "delivery_manifest.json", relative_root=OPP, future=True)
    if manifest:
        review.check(
            "opportunity_production_status_recognized",
            manifest.get("status") == "COMPLETE_PENDING_INDEPENDENT_REVIEW",
            manifest.get("status"),
            True,
        )
    pre = review.active_review(
        OPP / "independent_review/preexecution_review.json",
        {
            "author_script": BASE / "src/analyze_opportunity_state_v1.py",
            "contract": OPP / "execution_contract.json",
            "clarifications": OPP / "preexecution_clarifications.json",
            "temporal_gate": TEMP / "audit/temporal_acceptance_gate.json",
        },
        True,
    )
    post = review.active_review(
        OPP / "independent_review/final_opportunity_independent_audit.json",
        {
            "author_script": BASE / "src/analyze_opportunity_state_v1.py",
            "delivery_manifest": OPP / "delivery_manifest.json",
            "contract": OPP / "execution_contract.json",
            "clarifications": OPP / "preexecution_clarifications.json",
            "preexecution_review": OPP / "independent_review/preexecution_review.json",
            "source_bindings": OPP / "source_bindings_at_start.json",
            "auditor_script": OPP / "independent_review/audit_opportunity_outputs_v1.py",
        },
    )
    if post:
        review.check(
            "postreview_independent_no_import",
            post.get("independent_implementation_not_imported") is True
            and post.get("no_fitting_or_reselection") is True,
            post.get("status"),
            True,
        )
    bindings_path = OPP / "source_bindings_at_start.json"
    if review.exists(bindings_path, True):
        for row in read(bindings_path).get("sources", []):
            review.binding(row, future=True)
    binding_path = OPP / "execution_contract_binding.json"
    if review.exists(binding_path, True):
        value = read(binding_path)
        review.check(
            "execution_contract_script_fresh",
            value.get("script_sha256") == sha(BASE / "src/analyze_opportunity_state_v1.py"),
            None,
            True,
        )
        if (OPP / "execution_contract.json").is_file():
            review.check(
                "execution_contract_fresh",
                value.get("sha256") == sha(OPP / "execution_contract.json"),
                None,
                True,
            )
        if (OPP / "preexecution_clarifications.json").is_file():
            review.check(
                "execution_clarifications_fresh",
                value.get("preexecution_clarifications_sha256")
                == sha(OPP / "preexecution_clarifications.json"),
                None,
                True,
            )
    audit_path = OPP / "audit.json"
    if review.exists(audit_path, True):
        audit = read(audit_path)
        review.check(
            "opportunity_analysis_current_PASS",
            audit.get("status") == "PASS"
            and audit.get("analysis_performed") is True
            and audit.get("temporal_gate_passed_before_reading_chance") is True
            and audit.get("source_hashes_unchanged") is True,
            None,
            True,
        )
        review.check(
            "opportunity_all48x2_and_all18",
            audit.get("all48_rows_per_split") == {"development": 48, "validation": 48}
            and audit.get("all18x48_team_rows_per_split") == {"development": 864, "validation": 864}
            and audit.get("all18_teams_retained") is True,
            None,
            True,
        )
        review.check(
            "goals_finishing_still_not_audited_null",
            audit.get("goal_link_status") == "NOT_AUDITED"
            and audit.get("all_goal_fields_null") is True,
            None,
            True,
        )
        review.check(
            "opportunity_runner_fresh",
            audit.get("script_sha256") == sha(BASE / "src/analyze_opportunity_state_v1.py"),
            None,
            True,
        )
    ledger_path = OPP / "first_completion_opportunity_ledger.jsonl.gz"
    if (post and post.get("status") == "PASS") and review.exists(ledger_path, True):
        count = 0
        with gzip.open(ledger_path, "rt", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                review.check(
                    "each_completion_finishing_fields_null",
                    row.get("goals_per_completion") is None
                    and row.get("goals_minus_xg") is None
                    and row.get("goal_link_status") == "NOT_AUDITED",
                    count,
                    True,
                )
                count += 1
        review.check(
            "postreview_completion_count_fresh",
            count == post.get("first_parent_pattern_completions"),
            [count, post.get("first_parent_pattern_completions")],
            True,
        )
    supplemental_path = OPP / "independent_review/frozen_anchor_and_portrait_identity_audit.json"
    if review.exists(supplemental_path, True):
        supplemental = read(supplemental_path)
        review.check(
            "supplemental_fixed_identity_current_PASS",
            supplemental.get("status") == "PASS"
            and not supplemental.get("errors")
            and supplemental.get("error_count") == 0
            and supplemental.get("no_fitting_or_rule_selection") is True,
            None,
            True,
        )
        review.check(
            "supplemental_exact_fixed_cohorts",
            supplemental.get("fixed_anchor_rows_by_split")
            == {"development": 46465, "validation": 20925}
            and supplemental.get("all_arrival_rows_by_split")
            == {"development": 16266, "validation": 6836}
            and supplemental.get("unassigned_by_split") == {"development": 1949, "validation": 851},
            None,
            True,
        )
        expected_inputs = {
            TEMP / "patterns/development_primary_parent_pattern_anchors.jsonl.gz",
            TEMP / "patterns/primary_parent_pattern_anchors.jsonl.gz",
            OPP / "first_completion_opportunity_ledger.jsonl.gz",
            TEMP / "patterns/development_main_episode_observability.jsonl.gz",
            TEMP / "patterns/main_episode_observability.jsonl.gz",
            BASE / "outputs/kmeans_development_v1/cluster_assignment_development.jsonl.gz",
            TEMP / "cluster/cluster_assignments_validation.jsonl.gz",
            OPP / "all_main_arrival_portraits.jsonl.gz",
        }
        inputs = supplemental.get("inputs", [])
        review.check(
            "supplemental_all_fixed_inputs_bound",
            len(inputs) == len(expected_inputs)
            and {resolve_binding(row).resolve() for row in inputs}
            == {p.resolve() for p in expected_inputs},
            None,
            True,
        )
        for row in inputs:
            review.binding(row, future=True)
        review.binding(supplemental["producer_manifest"], future=True)
        review.check(
            "supplemental_current_auditor_source",
            supplemental.get("auditor_sha256")
            == sha(OPP / "independent_review/audit_frozen_join_identity_v1.py"),
            None,
            True,
        )
        correction = supplemental.get("reviewer_correction", {})
        review.binding(
            {
                "path_from_implementation": "outputs/opportunity_state_v1/independent_review/audit_frozen_join_identity_initial.py",
                "sha256": correction.get("initial_auditor_sha256"),
            },
            future=True,
        )
        review.binding(
            {
                "path_from_implementation": "outputs/opportunity_state_v1/independent_review/frozen_anchor_and_portrait_identity_initial_cohort_filter_check.json",
                "sha256": correction.get("preserved_initial_result_sha256"),
            },
            future=True,
        )
    explanation_path = OPP / "independent_review/独立复核说明_v1.md"
    if (
        review.exists(explanation_path, True)
        and (OPP / "independent_review/final_opportunity_independent_audit.json").is_file()
        and supplemental_path.is_file()
    ):
        explanation = explanation_path.read_text(encoding="utf-8")
        review.check(
            "independent_review_explanation_binds_both_current_audits",
            sha(OPP / "independent_review/final_opportunity_independent_audit.json") in explanation
            and sha(supplemental_path) in explanation,
            None,
            True,
        )
    return pre, post


def verify_football_reporting(review):
    required = [
        "reporting_plan.json",
        "diagnostic_summary.json",
        "all48_alias_registry.json",
        "90场机会与球队技术诊断报告_v1.md",
        "all18_arrival_opportunity.png",
        "all18_all24_ordered_usage.png",
    ]
    available = {name: review.exists(FOOT / name, True) for name in required}
    if available["reporting_plan.json"]:
        plan = read(FOOT / "reporting_plan.json")
        review.check(
            "football_reporting_all48_all18_prepared",
            plan.get("all48_and_all18") is True
            and plan.get("prepared_before_validation_chance_results_read_by_reporter") is True,
            None,
            True,
        )
    if available["diagnostic_summary.json"]:
        summary = read(FOOT / "diagnostic_summary.json")
        for rel, expected in summary.get("sources", {}).items():
            review.binding({"path_from_implementation": rel, "sha256": expected}, future=True)
        review.check(
            "football_reporting_finishing_null",
            summary.get("goals_finishing") == "NOT_AUDITED_NULL",
            None,
            True,
        )
        review.check(
            "football_reporting_all864_team_pattern_cells",
            summary.get("team_pattern_cells") == 864,
            None,
            True,
        )
    if available["all48_alias_registry.json"]:
        aliases = read(FOOT / "all48_alias_registry.json")
        registry = read(JOINT / "evidence/display_pattern_registry.json")["patterns"]
        review.check(
            "football_reporting_aliases_all48_same_registry_order",
            len(aliases) == 48
            and [r["pattern_id"] for r in aliases] == [r["pattern_id"] for r in registry],
            None,
            True,
        )
    qa_path = FOOT / "review/final_football_reporting_review.json"
    if review.exists(qa_path, True):
        qa = read(qa_path)
        review.check(
            "football_final_independent_QA_PASS",
            qa.get("status") == "PASS"
            and qa.get("numeric_checks") == 751
            and qa.get("numeric_errors") == 0
            and not qa.get("blocking_findings")
            and qa.get("production_mutations_by_review") is False,
            None,
            True,
        )
        manual = qa.get("manual_visual_and_semantic_checks", {})
        review.check(
            "football_final_visual_semantic_QA_all_true",
            bool(manual) and all(v is True for v in manual.values()),
            None,
            True,
        )
        expected = {
            "report_script": BASE / "src/report_football_diagnostics_v1.py",
            "report": FOOT / "90场机会与球队技术诊断报告_v1.md",
            "numeric_review": FOOT / "review/numeric_and_coverage_review.json",
            "opportunity_manifest": OPP / "delivery_manifest.json",
            "independent_opportunity_audit": OPP
            / "independent_review/final_opportunity_independent_audit.json",
        }
        bindings = qa.get("bindings", {})
        review.check(
            "football_final_QA_all_required_bindings", set(bindings) == set(expected), None, True
        )
        for key, path in expected.items():
            row = bindings.get(key, {})
            review.check(
                "football_final_QA_current_path",
                row.get("path") == str(path.relative_to(PROJECT)),
                key,
                True,
            )
            if review.exists(path, True):
                review.check(
                    "football_final_QA_binding_fresh", row.get("sha256") == sha(path), key, True
                )
        plot_names = {"all18_arrival_opportunity.png", "all18_all24_ordered_usage.png"}
        review.check(
            "football_final_QA_both_plots_bound", set(qa.get("plots", {})) == plot_names, None, True
        )
        for name in plot_names:
            path, row = FOOT / name, qa.get("plots", {}).get(name, {})
            if review.exists(path, True):
                review.check(
                    "football_final_QA_plot_fresh",
                    row.get("sha256") == sha(path) and row.get("bytes") == path.stat().st_size,
                    name,
                    True,
                )


def current_evidence_bindings():
    """Make critical active evidence explicit in the new gate, beyond inventory."""
    paths = {
        "opportunity_core_independent_audit": OPP
        / "independent_review/final_opportunity_independent_audit.json",
        "opportunity_frozen_identity_supplement": OPP
        / "independent_review/frozen_anchor_and_portrait_identity_audit.json",
        "opportunity_independent_review_explanation": OPP / "independent_review/独立复核说明_v1.md",
        "football_final_QA": FOOT / "review/final_football_reporting_review.json",
        "football_report": FOOT / "90场机会与球队技术诊断报告_v1.md",
        "temporal_report": TEMP / "90场固定协议时间复核报告_v1.md",
    }
    return {
        "active_reviews_and_reports": {key: bind(path) for key, path in paths.items()},
        "current_master_documents": [bind(GROUP / name) for name in DOCS],
    }


def preservation_proofs(review):
    """Recheck retention and fixed denominators; do not rank or refit anything."""
    summary = read(TEMP / "patterns/temporal_pattern_summary.json")
    registry = read(JOINT / "evidence/display_pattern_registry.json")["patterns"]
    expected_ids = {row["pattern_id"] for row in registry}
    with gzip.open(
        TEMP / "patterns/all48_support_comparisons.jsonl.gz", "rt", encoding="utf-8"
    ) as handle:
        supports = [json.loads(line) for line in handle]
    primary = [row for row in supports if row["header_variant"] == "primary"]
    review.check(
        "proof_all48_retained_with_no_outcome_reselection",
        len(expected_ids) == 48
        and len(primary) == 48
        and {r["pattern_id"] for r in primary} == expected_ids
        and all(r["retained_regardless_of_support"] is True for r in supports)
        and summary.get("unique_frozen_units") == 48
        and summary.get("no_refit_remining_or_reselection") is True
        and summary.get("dictionary_unchanged") is True
        and summary.get("outcome_or_xg_read_for_selection") is False,
        None,
    )
    fixed_denom_ok = all(
        all(
            m["chain_denominator"] == chains and m["main_arrival_denominator"] == arrivals
            for m in row[metric_key].values()
        )
        for row in primary
        for metric_key, chains, arrivals in [
            ("development_metrics", 16759, 16266),
            ("validation_metrics", 6911, 6836),
        ]
    )
    review.check("proof_all48_primary_denominators_unchanged", fixed_denom_ok, None)
    review.check(
        "proof_all48_development_matched_sets_exactly_reproduced",
        summary.get("primary_development_matched_sets_reproduced_all48") is True,
        None,
    )
    review.check(
        "proof_unknown_chain_lower_bounds_never_added_to_main_support",
        all(
            row.get("lower_bounds_excluded_from_main_support_and_anchors") is True
            for row in supports
        ),
        None,
    )
    with gzip.open(
        TEMP / "patterns/exhaustive_coarse_fine_refinements.jsonl.gz", "rt", encoding="utf-8"
    ) as handle:
        refinements = [json.loads(line) for line in handle]
    dev = [
        row
        for row in refinements
        if row["header_variant"] == "primary" and row["development_observed"]
    ]
    zero = [row for row in dev if row["validation_coverage"]["chain_count"] == 0]
    new = [
        row
        for row in refinements
        if row["header_variant"] == "primary" and row["new_to_development_descriptive_only"]
    ]
    review.check(
        "proof_negative_fine_refinement_branches_retained",
        len(dev) == 419
        and len(zero) == 99
        and all(row["development_coverage"]["chain_denominator"] == 16759 for row in dev),
        None,
    )
    review.check(
        "proof_new_refinements_descriptive_never_promoted",
        len(new) == 31 and all(row["promoted_to_main_list"] is False for row in refinements),
        None,
    )
    return {
        "all48_patterns_retained": True,
        "development_matches": 216,
        "validation_matches": 90,
        "development_primary_main_arrivals": 16266,
        "validation_primary_main_arrivals": 6836,
        "development_primary_common_chains": 16759,
        "validation_primary_common_chains": 6911,
        "development_unassigned_arrivals_retained_null": 1949,
        "validation_unassigned_arrivals_retained_null": 851,
        "development_fine_refinement_branches_primary": len(dev),
        "zero_validation_reproduction_branches_retained_primary": len(zero),
        "validation_only_fine_refinements_descriptive_not_promoted_primary": len(new),
        "unknown_chain_lower_bounds_excluded_from_main_support": True,
        "all48_development_matched_sets_exactly_reproduced": True,
        "refit": False,
        "vocabulary_expansion": False,
        "outcome_based_reselection": False,
        "development_denominator_changed": False,
        "evidence_basis": "All proof fields are required to pass current bound temporal and supplemental independent audits before sealing.",
    }


def markdown_files():
    files = [GROUP / name for name in DOCS]
    for root in (TEMP, OPP, FOOT, OUT):
        if root.exists():
            files += [
                p
                for p in root.rglob("*.md")
                if included(p)
                and "previous_documents" not in p.parts
                and "execution_attempts" not in p.parts
            ]
    return sorted(set(files))


def local_links(files, allow_planned=False):
    checked, broken, generated = [], [], []
    for path in files:
        if not path.is_file():
            broken.append(
                {
                    "source": str(path.relative_to(GROUP)),
                    "target": None,
                    "reason": "markdown_source_missing",
                }
            )
            continue
        text = re.sub(r"```.*?```|~~~.*?~~~", "", path.read_text(encoding="utf-8"), flags=re.S)
        # Standard inline Markdown file/image links; reference definitions below.
        targets = re.findall(
            r'!?\[[^\]\n]*\]\(\s*(<[^>]+>|[^\s)]+)(?:\s+["\'][^\n]*?["\'])?\s*\)', text
        )
        targets += re.findall(r"^\s*\[[^\]]+\]:\s*(<[^>]+>|\S+)", text, flags=re.M)
        for target in targets:
            raw = unquote(target.strip("<>"))
            parsed = urlsplit(raw)
            if not raw or raw.startswith("#") or parsed.scheme or parsed.netloc:
                continue
            raw_path = re.sub(r":\d+(?:-\d+)?$", "", parsed.path)
            if not raw_path:
                continue
            linked = Path(raw_path) if Path(raw_path).is_absolute() else path.parent / raw_path
            row = {
                "source": str(path.relative_to(GROUP)),
                "target": target,
                "resolved_path": str(linked.resolve()),
            }
            checked.append(row)
            if not linked.exists():
                if allow_planned and linked.resolve() in {p.resolve() for p in PLANNED}:
                    generated.append(row)
                else:
                    broken.append(row)
    return {
        "markdown_files_checked": len(files),
        "local_links_checked": len(checked),
        "broken_local_links": broken,
        "planned_finalizer_outputs": generated,
        "old_snapshot_internal_relative_links_excluded": True,
        "scope": "six_current_master_documents_and_current_round_markdown_images; targets checked for existence",
    }


def inventory():
    files = [GROUP / name for name in DOCS]
    for root in (TEMP, OPP, FOOT):
        files += [p for p in root.rglob("*") if included(p)]
    files += [
        p
        for p in (BASE / "src").glob("*.py")
        if re.search(r"temporal|opportunity|chance|football", p.name)
    ]
    files += [p for p in OUT.rglob("*") if included(p) and p.name != "delivery_manifest.json"]
    return sorted(set(files))


def validation(final=False):
    review = Review(final)
    verify_temporal(review)
    verify_history(review)
    pre, post = verify_opportunity(review)
    verify_football_reporting(review)
    proofs = preservation_proofs(review)
    for name in DOCS:
        review.exists(GROUP / name, True)
    links = local_links(markdown_files(), allow_planned=True)
    review.check(
        "current_local_markdown_links_exist",
        not links["broken_local_links"],
        links["broken_local_links"],
        True,
    )
    return review, links, pre, post, proofs


def verify_delivery():
    path = OUT / "delivery_manifest.json"
    if not path.is_file():
        raise SystemExit("No final delivery exists.")
    review, links, pre, post, proofs = validation(True)
    review.manifest(path)
    manifest = read(path)
    expected_evidence = current_evidence_bindings()
    accepted = read(OUT / "audit/delivery_acceptance.json")
    ready = read(OUT / "ready_for_reporting.json")
    for label, value in [("manifest", manifest), ("acceptance", accepted), ("ready", ready)]:
        review.check(
            "sealed_critical_evidence_bindings_fresh",
            value.get("current_evidence_bindings") == expected_evidence,
            label,
        )
        review.check(
            "sealed_retention_proof_fields_fresh", value.get("preservation_proofs") == proofs, label
        )
    current = {p.resolve() for p in inventory()}
    bound = {resolve_binding(row).resolve() for row in manifest["artifacts"]}
    review.check(
        "final_manifest_covers_current_round_inventory",
        current == bound,
        {
            "unbound": [str(p.relative_to(GROUP)) for p in sorted(current - bound)],
            "missing": [str(p.relative_to(GROUP)) for p in sorted(bound - current)],
        },
    )
    report = {
        "status": "PASS" if not review.errors else "FAIL",
        "checks": dict(review.checks),
        "errors": review.errors,
        "read_only_verification": True,
        "delivery_manifest_sha256": sha(path),
    }
    print(json.dumps(report, ensure_ascii=False))
    return 0 if not review.errors else 1


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument(
        "--finalize",
        action="store_true",
        help="Explicit authorized final sealing; never run before final human/parent acceptance.",
    )
    modes.add_argument(
        "--verify-delivery", action="store_true", help="Read-only verification after sealing."
    )
    args = parser.parse_args()
    if args.verify_delivery:
        raise SystemExit(verify_delivery())
    if (OUT / "delivery_manifest.json").exists() or (OUT / "ready_for_reporting.json").exists():
        raise SystemExit(
            "Delivery already sealed. Use --verify-delivery; version a new delivery instead of overwriting."
        )
    review, links, pre, post, proofs = validation(args.finalize)
    now = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
    result = {
        "schema_version": "temporal_chance_final_acceptance_prepare_v1",
        "time": now,
        "status": "FINAL_CHECKS_PASS_PENDING_SEAL"
        if args.finalize and not review.errors
        else "PREPARE_ONLY_ERRORS"
        if review.errors
        else "PREPARE_ONLY_PENDING_FINAL_INPUTS"
        if review.pending
        else "PREPARE_ONLY_READY_FOR_EXPLICIT_FINALIZATION",
        "finalization_requested": args.finalize,
        "checks": dict(review.checks),
        "check_count": sum(review.checks.values()),
        "errors": review.errors,
        "pending": review.pending,
        "verified_manifests": review.receipts,
        "preservation_proofs": proofs,
        "links": links,
        "historical_failed_attempt_policy": "All execution_attempts/*, including failed attempt01, are retained byte evidence only; never an active PASS",
        "old_snapshots_are_not_active_manifests": True,
        "no_original_manifests_gates_documents_or_production_modules_modified": True,
    }
    if not review.errors and not review.pending:
        result["current_evidence_bindings"] = current_evidence_bindings()
    if not args.finalize:
        save(OUT / "prepare_validation.json", result)
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "checks": result["check_count"],
                    "errors": len(review.errors),
                    "pending": len(review.pending),
                    "output": str(OUT / "prepare_validation.json"),
                },
                ensure_ascii=False,
            )
        )
        raise SystemExit(1 if review.errors else 0)
    if review.errors or review.pending:
        save(OUT / "failed_finalization_check.json", result)
        print(
            json.dumps(
                {
                    "status": "FINALIZATION_REJECTED",
                    "errors": review.errors,
                    "pending": review.pending,
                },
                ensure_ascii=False,
            )
        )
        raise SystemExit(1)
    # All required evidence and independent reviews now exist and bind current bytes.
    evidence_bindings = current_evidence_bindings()
    save(OUT / "audit/local_link_check.json", links)
    accepted = {
        **result,
        "schema_version": "temporal_chance_delivery_acceptance_v1",
        "status": "PASS",
        "temporal_validation_performed": True,
        "chance_state_analysis_performed": True,
        "descriptive_team_diagnostics_performed": True,
        "course_submission_complete": False,
        "goals_finishing": {
            "status": "NOT_AUDITED",
            "goals_per_completion": None,
            "goals_minus_xg": None,
        },
        "current_evidence_bindings": evidence_bindings,
        "independent_opportunity_review": bind(
            OPP / "independent_review/final_opportunity_independent_audit.json"
        ),
    }
    save(OUT / "audit/delivery_acceptance.json", accepted)
    ready = {
        "schema_version": "temporal_chance_reporting_readiness_v1",
        "date": now,
        "status": "RESEARCH_EXECUTION_ACCEPTED_COURSE_REPORTING_REMAINS",
        "ready_for_research_reporting": True,
        "temporal_validation_performed": True,
        "chance_state_analysis_performed": True,
        "descriptive_team_diagnostics_performed": True,
        "all48_patterns_retained": True,
        "all18_teams_retained": True,
        "current_evidence_bindings": evidence_bindings,
        "preservation_proofs": proofs,
        "refit": False,
        "vocabulary_expansion": False,
        "outcome_based_reselection": False,
        "course_submission_complete": False,
        "course_remaining": [
            "整合课程报告和展示，并据课程原要求完成提交检查",
            "课外方法资格与完整教学范围的证据确认仍须明确披露",
        ],
        "optional_unperformed_extension": "逐脚SHOT↔GOAL关联独立核验；本次不计算进球/终结效率",
        "goals_finishing": {
            "status": "NOT_AUDITED",
            "goals_per_completion": None,
            "goals_minus_xg": None,
        },
        "acceptance": bind(OUT / "audit/delivery_acceptance.json"),
        "delivery_manifest_path_from_group": str(
            (OUT / "delivery_manifest.json").relative_to(GROUP)
        ),
        "interpretation": "Fixed-protocol temporal replication and conditional descriptive associations; no causal training benefit or player decision-quality claim.",
    }
    save(OUT / "ready_for_reporting.json", ready)
    # Resolve planned outputs before sealing. The manifest itself is generated next.
    final_links = local_links(markdown_files(), allow_planned=True)
    assert not final_links["broken_local_links"]
    save(OUT / "audit/local_link_check.json", final_links)
    # Rebinding acceptance after the final link audit avoids a mutable nested receipt.
    accepted["links"] = final_links
    save(OUT / "audit/delivery_acceptance.json", accepted)
    ready["acceptance"] = bind(OUT / "audit/delivery_acceptance.json")
    save(OUT / "ready_for_reporting.json", ready)
    artifacts = [bind(path) for path in inventory()]
    manifest = {
        "schema_version": "temporal_chance_delivery_manifest_v1",
        "date": now,
        "status": "RESEARCH_EXECUTION_ACCEPTED_COURSE_REPORTING_REMAINS",
        "current_master_documents": DOCS,
        "active_temporal_gate": bind(TEMP / "audit/temporal_acceptance_gate.json"),
        "current_evidence_bindings": evidence_bindings,
        "preservation_proofs": proofs,
        "active_opportunity_production_manifest": bind(OPP / "delivery_manifest.json"),
        "active_independent_opportunity_review": bind(
            OPP / "independent_review/final_opportunity_independent_audit.json"
        ),
        "historical_stage_verification": review.receipts,
        "historical_artifacts_verified": 233,
        "previous_joint_artifacts_verified": 55,
        "all48_retained": True,
        "temporal_validation_performed": True,
        "chance_state_analysis_performed": True,
        "course_submission_complete": False,
        "goals_finishing": ready["goals_finishing"],
        "cache_files_excluded": True,
        "failed_attempts_retained_as_history_only": True,
        "ready": bind(OUT / "ready_for_reporting.json"),
        "acceptance": bind(OUT / "audit/delivery_acceptance.json"),
        "artifacts": artifacts,
    }
    save(OUT / "delivery_manifest.json", manifest)
    for row in artifacts:
        assert sha(GROUP / row["path_from_group"]) == row["sha256"], row["path_from_group"]
    assert not local_links(markdown_files())["broken_local_links"]
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "artifacts": len(artifacts),
                "manifest_sha256": sha(OUT / "delivery_manifest.json"),
                "ready": str(OUT / "ready_for_reporting.json"),
                "course_submission_complete": False,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
