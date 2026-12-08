#!/usr/bin/env python3
"""Freeze the delivered preprocessing only after the independent saved-table audit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def audited_paths(base, names):
    rep, arr, joins, pre = [
        base / "outputs" / part
        for part in (
            "representation_v0_1",
            "arrival_v0_1",
            "analysis_join_v0_1",
            "preprocessing_v1",
        )
    ]
    raw = base.parent / "IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data"
    special = {
        "standard": rep / "standard_action.jsonl.gz",
        "primary_assignments": rep / "event_assignment.jsonl.gz",
        "header_assignments": rep / "sensitivity_event_assignment.jsonl.gz",
        "primary_parents": rep / "parent_attack.jsonl.gz",
        "header_parents": rep / "sensitivity_parent_attack.jsonl.gz",
        "primary_anchors": arr / "arrival_anchor.jsonl.gz",
        "header_anchors": arr / "sensitivity_arrival_anchor.jsonl.gz",
        "primary_states": joins / "state_at_anchor.jsonl.gz",
        "header_states": joins / "sensitivity_state_at_anchor.jsonl.gz",
        "raw_matches": raw / "matches/matches_743.json",
    }
    result = {}
    for name in names:
        if name in special:
            path = special[name]
        elif name.startswith("raw_events:"):
            path = raw / "events" / ("events_" + name.split(":")[1] + ".json")
        elif name.startswith("raw_kpis:"):
            path = raw / "events_kpis" / ("events_kpis_" + name.split(":")[1] + ".json")
        elif (base / "configs" / name).exists():
            path = base / "configs" / name
        elif name.endswith(".json"):
            path = pre / name
        else:
            path = pre / (name + ".jsonl.gz")
        if not path.is_file():
            raise FileNotFoundError(path)
        result[name] = path
    return result


def freeze(base):
    audit_path = base / "audits/preprocessing_post_audit.json"
    audit = load(audit_path)
    if not audit["passed"] or audit["error_counts"] or audit["errors"]:
        raise RuntimeError("Independent preprocessing audit has not passed")
    paths = audited_paths(base, audit["input_snapshots"])
    for name, path in paths.items():
        expected = audit["input_snapshots"][name]
        if (
            path.stat().st_size != expected["bytes"]
            or path.stat().st_mtime_ns != expected["mtime_ns"]
        ):
            raise RuntimeError("Audit is stale: " + name)
    out = base / "outputs/preprocessing_v1"
    required = [
        "representation_coverage.csv",
        "preprocessing_coverage_summary.json",
        "preprocessing_trace_cases.json",
        "preprocessing_trace_cases.md",
    ]
    for name in required:
        if not (out / name).is_file():
            raise FileNotFoundError(out / name)
    # The revised representation also requires the independent per-action
    # contact-coverage audit and the full-population assignment eligibility audit.
    # Bind their source hashes, so an old PASS report or assignment table cannot
    # silently certify a newly rebuilt feature matrix.
    auxiliary_sources = {}
    contact_path = base / "audits/pass_coverage_by_action.json"
    contact = load(contact_path)
    if not contact.get("passed") or contact.get("errors"):
        raise RuntimeError("Per-action PASS coverage audit has not passed")
    for record in contact["sources"]:
        auxiliary_sources[Path(record["path"])] = record["sha256"]
    assignment_path = out / "cluster_assignment_summary.json"
    assignment = load(assignment_path)
    if assignment.get("status") != "PASS" or assignment.get("error_count"):
        raise RuntimeError("Full-population cluster eligibility audit has not passed")
    assignment_inputs = {
        "episodes": "episode_first_ft.jsonl.gz",
        "features": "feature_table.jsonl.gz",
        "matrix": "feature_matrix.jsonl.gz",
        "transform": "feature_transform.json",
    }
    for name, digest in assignment["source_sha256"].items():
        auxiliary_sources[out / assignment_inputs[name]] = digest
    depth_path = out / "depth_representation_summary.json"
    depth = load(depth_path)
    if not depth.get("passed") or depth.get("error_count"):
        raise RuntimeError("Longitudinal representation audit has not passed")
    depth_sources = load(out / depth["source_manifest"])
    depth_records = (
        list(depth_sources["sources"].values())
        + depth_sources["raw_event_sources"]
        + [depth_sources["report_script"]]
    )
    for record in depth_records:
        path = Path(record["path"])
        if path in auxiliary_sources and auxiliary_sources[path] != record["sha256"]:
            raise RuntimeError("Auxiliary audits certify different inputs: " + str(path))
        auxiliary_sources[path] = record["sha256"]
    for path, digest in auxiliary_sources.items():
        if sha(path) != digest:
            raise RuntimeError("Auxiliary preprocessing audit is stale: " + str(path))
    foundation = load(base / "configs/foundation_freeze.json")
    gates = {g["id"]: g["status"] for g in foundation["gates"]}
    if any(
        gates.get(key) != "passed"
        for key in ("G5_FEATURE_AND_TOKEN_BUILD", "G5C_ANALYTIC_SAMPLE_POLICY")
    ):
        raise RuntimeError("Preprocessing gates must reflect the passed independent audit")
    feature, token, sample = [
        load(out / name)
        for name in ("feature_summary.json", "token_summary.json", "sample_policy_summary.json")
    ]
    protocol = load(base / "configs/development_experiments_v1.json")
    if (
        protocol["association_and_sequence"]["primary_development_n"]
        != token["per_variant_split"]["primary:development"]["common_transactions"]
    ):
        raise RuntimeError("Experimental common denominator mismatch")
    # Hash every audited input, including raw events/KPIs, once. Match raw hashes
    # against the source-version manifest already established at foundation stage.
    source_manifest = {}
    with (base / "audits/foundation_raw_file_manifest.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        for row in csv.DictReader(handle):
            if row["expected_sha256"]:
                source_manifest[row["path"]] = row["expected_sha256"]
    raw_root = base.parent / "IMPECT/IMPECT_DM_Candidate_2026-11-24/raw"
    records, raw_verified = [], 0
    for name, path in paths.items():
        digest = sha(path)
        try:
            rel = path.relative_to(raw_root).as_posix()
        except ValueError:
            rel = None
        if rel is not None:
            if source_manifest.get(rel) != digest:
                raise RuntimeError("Raw input differs from fixed source manifest: " + rel)
            raw_verified += 1
        records.append(
            {
                "audit_name": name,
                "path": str(path.relative_to(base.parent)),
                "bytes": path.stat().st_size,
                "sha256": digest,
            }
        )
    artifact_paths = (
        set(base.glob("configs/*.json")) | set(base.glob("src/*.py")) | set(base.glob("*.md"))
    )
    artifact_paths |= set(out.iterdir()) | set(base.glob("audits/preprocessing_post_audit*"))
    artifact_paths |= set(base.glob("audits/pass_coverage_by_action*"))
    artifact_paths.add(base / "audits/foundation_raw_file_manifest.csv")
    artifacts = [
        {"path": str(path.relative_to(base)), "bytes": path.stat().st_size, "sha256": sha(path)}
        for path in sorted(artifact_paths)
        if path.is_file() and path.name != "preprocessing_freeze_v1.json"
    ]
    # Reading entry points live at Group level; keep this path base explicit and
    # separate from implementation artifacts when reorganizing documentation.
    group = base.parent
    document_paths = set(group.glob("*.md")) | set((group / "项目文档").glob("*.md"))
    document_paths |= {
        path
        for path in (group / "参考资料").rglob("*")
        if path.is_file() and path.suffix.lower() in {".md", ".bib", ".pdf"}
    }
    group_documents = [
        {"path": str(path.relative_to(group)), "bytes": path.stat().st_size, "sha256": sha(path)}
        for path in sorted(document_paths)
    ]
    # Detect a concurrent update even if it occurred during hashing.
    for name, path in paths.items():
        expected = audit["input_snapshots"][name]
        if (path.stat().st_size, path.stat().st_mtime_ns) != (
            expected["bytes"],
            expected["mtime_ns"],
        ):
            raise RuntimeError("Input changed while freezing: " + name)
    generated_at = datetime.now(ZoneInfo("Asia/Shanghai"))
    manifest = {
        "version": "1.1.0",
        "date": generated_at.date().isoformat(),
        "generated_at": generated_at.isoformat(),
        "status": "preprocessing_complete_ready_for_development_models",
        "dataset_commit": foundation["dataset_commit"],
        "independent_audit": {
            "path": "audits/preprocessing_post_audit.json",
            "sha256": sha(audit_path),
            "checks": audit["checks"],
            "errors": 0,
            "passed": True,
        },
        "raw_inputs_reverified_against_fixed_source_manifest": raw_verified,
        "split": {
            "development_matches": 216,
            "validation_matches": 90,
            "whole_match_inheritance": True,
        },
        "feature_count": feature["feature_count"],
        "vocabulary_size": token["vocabulary_size"],
        "feature_counts": feature["counts"],
        "token_counts": token["per_variant_split"],
        "revision": "Explicit start/end longitudinal regions and spans, per-action unresolved receiving coverage, full-population assignment eligibility ledger",
        "previous_baseline": "history/preprocessing_before_depth_2026-11-25; historical only, not current model input",
        "auxiliary_audits": {
            "pass_contact_coverage": {
                "path": str(contact_path.relative_to(base)),
                "sha256": sha(contact_path),
                "passed": True,
            },
            "cluster_eligibility": {
                "path": str(assignment_path.relative_to(base)),
                "sha256": sha(assignment_path),
                "checks": assignment["checks"],
                "passed": True,
            },
            "depth_representation": {
                "path": str(depth_path.relative_to(base)),
                "sha256": sha(depth_path),
                "checks": depth["checks"],
                "passed": True,
            },
        },
        "sample_summary_path": "outputs/preprocessing_v1/sample_policy_summary.json",
        "fit_scope": {
            "feature_transform": "primary-development cluster-eligible only",
            "token_vocabulary": "primary-development main-observation known in-chain progression only",
            "validation_and_header_variants": "same transformation and vocabulary; no refitting",
        },
        "denominators": "Main arrival observations, cluster-eligible episodes and common local-chain transactions are distinct. Empty/one chains remain common support units; partial unknown records remain in ledgers.",
        "scope": "No K-means model, frequent itemsets, sequential pattern results, opportunity comparisons or tactical ranking have been generated by this preprocessing pipeline.",
        "next": "Execute finite development experiments, then freeze selected parameters before temporal validation.",
        "remaining_course_requirement": "Confirm PrefixSpan beyond-lecture advanced-method eligibility from full course coverage before submission; not a preprocessing defect.",
        "audit_input_hashes": records,
        "artifact_hashes": artifacts,
        "group_document_hashes": group_documents,
        "group_document_path_base": "Group/",
        "manifest_policy": "Manifest excludes itself. Rebuilding compressed artifacts requires rerunning independent audit and regenerating this manifest. Earlier dated foundation reports are historical evidence, not current readiness gates.",
    }
    target = out / "preprocessing_freeze_v1.json"
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "audit_checks": audit["checks"],
                "audited_inputs_hashed": len(records),
                "fixed_source_raw_inputs_reverified": raw_verified,
                "artifact_hashes": len(artifacts),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[1])
    freeze(parser.parse_args().base.resolve())
