#!/usr/bin/env python3
"""Validate the reviewed K-means delivery and bind its artifacts and current docs.

This checks saved results without fitting or changing preprocessing/model outputs.
The original case-export run_summary is reconstructed only if its exact saved
digest matches; the case export and its already reviewed digest stay unchanged.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote
from zoneinfo import ZoneInfo

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encode(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def main():
    base = Path(__file__).resolve().parents[1]
    group = base.parent
    out = base / "outputs/kmeans_development_v1"
    prep = base / "outputs/preprocessing_v1"
    target = out / "development_delivery_manifest.json"
    summary = read(out / "run_summary.json")
    freeze = read(out / "kmeans_parameter_freeze.json")
    cases = read(out / "cases/development_cases.json")
    audit = read(out / "audit/independent_numerical_audit.json")
    case_validation = read(out / "cases/case_export_validation.json")
    check_count = 0

    def check(condition, message):
        nonlocal check_count
        check_count += 1
        if not condition:
            raise AssertionError(message)

    check(
        summary["status"] == "development_kmeans_component_complete_and_frozen",
        "Component is not finalized",
    )
    check(audit["passed"] and audit["error_count"] == 0, "Independent numerical audit failed")
    check(
        case_validation["error_count"] == 0 and not case_validation["errors"],
        "Case export verification failed",
    )
    check(cases["summary"] == case_validation["summary"], "Case verification scope differs")
    check(
        summary["input_hashes"] == freeze["input_hashes"],
        "Freeze and execution input hashes differ",
    )
    for path, digest in freeze["input_hashes"].items():
        check(sha(base / path) == digest, f"Changed model input: {path}")
    bound = {
        "decision_sha256": base / "configs/kmeans_development_decision_v1.json",
        "numerical_audit_sha256": out / "audit/independent_numerical_audit.json",
        "case_review_sha256": out / "cases/interpretation_review.md",
        "case_export_validation_sha256": out / "cases/case_export_validation.json",
        "main_assignment_sha256": out / freeze["main_assignment_path"],
        "development_episode_ids_sha256": out / freeze["development_episode_ids_path"],
        "transform_sha256": out / freeze["transform_path"],
        "clipping_audit_sha256": out / freeze["clipping_audit_path"],
    }
    for key, path in bound.items():
        check(sha(path) == freeze[key], f"Changed frozen artifact: {key}")
    execution = read(out / "execution_contract.json")
    check(
        execution["runner_sha256"]
        == summary["runner_sha256"]
        == sha(base / "src/run_kmeans_development.py"),
        "Runner hash differs",
    )
    check(
        audit["auditor_sha256"] == sha(base / "src/audit_kmeans_development.py"),
        "Auditor hash differs",
    )
    check(
        sha(out / "provenance/preprocessing_freeze_used.json")
        == freeze["input_hashes"]["outputs/preprocessing_v1/preprocessing_freeze_v1.json"],
        "Preprocessing snapshot differs",
    )
    check(
        sha(out / "provenance/development_protocol_used.json")
        == freeze["input_hashes"]["configs/development_experiments_v1.json"],
        "Protocol snapshot differs",
    )

    # Preserve the exact execution-time metadata that the reviewed case export used.
    snapshot_path = out / "provenance/run_summary_at_case_export.json"
    if not snapshot_path.exists():
        snapshot = dict(summary)
        snapshot["status"] = (
            "development_grid_diagnostics_and_bootstrap_complete_pending_case_review"
        )
        snapshot["main_representation_selected"] = None
        snapshot["main_k_selected"] = None
        snapshot["learned_parameter_freeze"] = (
            "pending raw cases and length-proxy interpretation review"
        )
        snapshot.pop("interpretation_level", None)
        snapshot.pop("distinct_tactical_styles_established", None)
        snapshot_bytes = encode(snapshot)
        check(
            hashlib.sha256(snapshot_bytes).hexdigest() == cases["input_sha256"]["run_summary"],
            "Cannot reconstruct exact case-export summary",
        )
        snapshot_path.write_bytes(snapshot_bytes)
    check(
        sha(snapshot_path) == cases["input_sha256"]["run_summary"],
        "Case-export snapshot hash differs",
    )
    case_sources = {
        "sample_ids": out / "sample_ids.json",
        "labels": out / "candidate_labels.npz",
        "references": out / "reference_models.json",
        "run_summary": snapshot_path,
        "feature_matrix": prep / "feature_matrix.jsonl.gz",
        "feature_table": prep / "feature_table.jsonl.gz",
        "episodes": prep / "episode_first_ft.jsonl.gz",
        "transform": prep / "feature_transform.json",
        "standard_action": base / "outputs/representation_v0_1/standard_action.jsonl.gz",
        "event_assignment": base / "outputs/representation_v0_1/event_assignment.jsonl.gz",
    }
    check(set(case_sources) == set(cases["input_sha256"]), "Unmapped case source")
    for name, path in case_sources.items():
        check(sha(path) == cases["input_sha256"][name], f"Case source changed: {name}")

    references = read(out / "reference_models.json")
    check(references["full36:k2"] == freeze["selected_model"], "Selected center/config differs")
    check(
        references["full36:k7"] == freeze["secondary_diagnostic_model"],
        "Secondary center/config differs",
    )
    check(len(read(out / "candidate_results.json")) == 105, "Candidate count differs")
    check(
        sum(len(v) for v in read(out / "bootstrap_results.json").values()) == 200,
        "Bootstrap count differs",
    )
    ids = read(out / "sample_ids.json")
    check(len(ids) == len(set(ids)) == 14317, "Fitted IDs differ")
    with np.load(out / "candidate_labels.npz") as archive:
        primary = dict(zip(ids, archive[freeze["selected_model"]["label_key"]].tolist()))
        secondary = dict(
            zip(ids, archive[freeze["secondary_diagnostic_model"]["label_key"]].tolist())
        )
    ledger = list(rows(out / freeze["main_assignment_path"]))
    check(
        len(ledger) == len({r["episode_id"] for r in ledger}) == 16266,
        "Assignment ledger count/uniqueness differs",
    )
    check(
        Counter(r["cluster_label"] for r in ledger) == Counter({0: 10444, 1: 3873, None: 1949}),
        "Assignment counts differ",
    )
    check(len({r["match_id"] for r in ledger}) == 216, "Development match count differs")
    for r in ledger:
        eid = r["episode_id"]
        check(
            r["split"] == "development" and r["header_variant"] == "primary",
            "Non-development/primary assignment",
        )
        check(
            r["cluster_label"] == primary.get(eid)
            and r["secondary_k7_diagnostic_label"] == secondary.get(eid),
            f"Label mismatch: {eid}",
        )
        check(
            r["cluster_eligible"] == (eid in primary) and r["no_zero_padding"],
            f"Eligibility mismatch: {eid}",
        )

    # Independently verify all subgroup double-denominator usage rows.
    old_rows = {
        r["episode_id"]: r
        for r in rows(prep / "cluster_assignment_ledger.jsonl.gz")
        if r["split"] == "development"
        and r["header_variant"] == "primary"
        and r["main_observation_eligible"]
    }
    check(set(old_rows) == {r["episode_id"] for r in ledger}, "Original and new ledgers differ")
    expected = defaultdict(Counter)
    for r in ledger:
        old = old_rows[r["episode_id"]]
        check(old["cluster_label"] is None, "Preprocessing input label was overwritten")
        label = f"C{r['cluster_label']}" if r["cluster_label"] is not None else "UNASSIGNED"
        for key in [
            ("overall", "ALL"),
            ("team", old["team_name"]),
            ("state", old["score_state"] or "UNKNOWN"),
            ("phase", old["first_ft_phase"] or "UNKNOWN"),
            ("source", old["first_ft_source"] or "UNKNOWN"),
        ]:
            expected[key][label] += 1
    with (out / "cluster_usage_development.csv").open(encoding="utf-8-sig", newline="") as handle:
        usage = list(csv.DictReader(handle))
    check(len(usage) == len(expected) * 3, "Subgroup usage rows differ")
    check(
        len({(r["dimension"], r["value"], r["label"]) for r in usage}) == len(usage),
        "Duplicate usage row",
    )
    for r in usage:
        counts = expected[(r["dimension"], r["value"])]
        n, total = counts[r["label"]], sum(counts.values())
        assigned = total - counts["UNASSIGNED"]
        check(
            (int(r["n"]), int(r["all_main_in_stratum"]), int(r["assigned_in_stratum"]))
            == (n, total, assigned),
            "Usage numerator/denominator differs",
        )
        check(
            abs(float(r["share_all_main"]) - n / total) < 1e-12, "Total-denominator share differs"
        )
        check(
            r["share_assigned"] == ""
            if r["label"] == "UNASSIGNED"
            else abs(float(r["share_assigned"]) - n / assigned) < 1e-12,
            "Assigned-denominator share differs",
        )

    coverage_manifest = read(out / "coverage/coverage_artifact_manifest.json")
    figure_manifest = read(out / "figures/figure_manifest.json")
    check(
        sha(base / coverage_manifest["script"]["path"]) == coverage_manifest["script"]["sha256"],
        "Coverage script changed",
    )
    check(
        sha(base / "src/plot_kmeans_development.py") == figure_manifest["script_sha256"],
        "Plot script changed",
    )
    for entry in (
        coverage_manifest["artifacts"]
        + figure_manifest["artifacts"]
        + list(figure_manifest["source_inputs"].values())
    ):
        check(
            sha(base / entry["path"]) == entry["sha256"],
            f"Changed nested manifest artifact: {entry['path']}",
        )
    docs = [
        group / "README.md",
        group / "当前进度.md",
        group / "IMPECT_Project_研究总纲.md",
        base / "README.md",
        base / "开发实验协议_v1.md",
        group / "项目文档/研究日志.md",
        group / "项目文档/项目要求对齐与自评.md",
    ]
    markdown_files = docs + sorted(out.rglob("*.md"))
    for path in markdown_files:
        for link in re.findall(r"(?<!!)\[[^\]]+\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            link = unquote(link.strip("<> ").split("#", 1)[0])
            if not link or "://" in link or link.startswith("mailto:"):
                continue
            resolved = (path.parent / link).resolve()
            check(resolved == target or resolved.exists(), f"Broken local link in {path}: {link}")
    for path in out.rglob("*.json"):
        if path != target:
            read(path)
            check(True, f"JSON parsed: {path}")

    files = {p for p in out.rglob("*") if p.is_file() and p != target and p.name != ".DS_Store"}
    files.update(base.glob("src/*kmeans*.py"))
    files.update(
        [
            base / "configs/kmeans_development_decision_v1.json",
            base / "requirements-models.lock.txt",
        ]
    )
    files.update(docs)
    artifacts = [
        {"path_from_group": str(p.relative_to(group)), "bytes": p.stat().st_size, "sha256": sha(p)}
        for p in sorted(files)
    ]
    delivery = {
        "schema_version": "kmeans_development_delivery_v1",
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "status": "kmeans_development_delivered_not_three_method_complete",
        "validation": {
            "passed": True,
            "checks": check_count,
            "errors": [],
            "scope": "Saved hashes, labels, subgroup denominators, source snapshots, JSON and document links; no fitting or video truth",
        },
        "model_numerical_audit": {"checks": audit["checks"], "error_count": audit["error_count"]},
        "case_export_validation": {
            "checks": case_validation["checks"],
            "error_count": case_validation["error_count"],
        },
        "sample_counts": summary["sample_counts"],
        "case_summary_hash_mapping": {
            "original_input_key": "run_summary",
            "sha256": cases["input_sha256"]["run_summary"],
            "snapshot_path": str(snapshot_path.relative_to(out)),
            "current_summary_sha256": sha(out / "run_summary.json"),
            "reason": "Finalization changed only six status/selection metadata fields; exact original serialization retained as a snapshot.",
        },
        "preprocessing_input_hashes": freeze["input_hashes"],
        "excluded": [".venv-models/", "__pycache__/", "this self-referential manifest"],
        "artifacts": artifacts,
    }
    target.write_bytes(encode(delivery))
    print(
        json.dumps(
            {
                "passed": True,
                "checks": check_count,
                "artifacts": len(artifacts),
                "manifest": str(target),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
