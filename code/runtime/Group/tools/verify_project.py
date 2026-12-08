#!/usr/bin/env python3
"""Read-only verification of the self-contained Group delivery; stdlib only."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "package_manifest.json"
ALLOWED_MD = {
    "IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/README.md",
    "IMPECT_Project_实施/outputs/temporal_recheck_v1/cluster/冻结聚类90场应用报告_v1.md",
    "IMPECT_Project_实施/outputs/temporal_recheck_v1/patterns/90场冻结模式复核简报_v1.md",
    "IMPECT_Project_实施/outputs/temporal_recheck_v1/patterns/结果解释与边界说明_v1.md",
}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def included(path):
    rel = path.relative_to(ROOT)
    return (
        path.is_file()
        and rel.as_posix() != MANIFEST
        and path.name != ".DS_Store"
        and not path.name.startswith("._")
        and not any(p in {".venv", ".venv-models", "__pycache__"} for p in rel.parts)
        and path.suffix not in {".pyc", ".pyo"}
    )


def verify(quick=False):
    manifest_path = ROOT / MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors, counts, cache = [], Counter(), {}

    def check(name, ok, detail=None):
        counts[name] += 1
        if not ok:
            errors.append({"check": name, "detail": detail})

    files = manifest["files"]
    expected_paths = {r["path"] for r in files}
    check("manifest_paths_unique", len(expected_paths) == len(files))
    for row in files:
        rel = Path(row["path"])
        valid = not rel.is_absolute() and ".." not in rel.parts
        check("safe_package_relative_path", valid, str(rel))
        if not valid:
            continue
        path = ROOT / rel
        check("file_present", path.is_file(), str(rel))
        check("no_file_symlink", not path.is_symlink(), str(rel))
        if not path.is_file() or path.is_symlink():
            continue
        check("exact_byte_size", path.stat().st_size == row["bytes"], str(rel))
        if not quick:
            cache[rel.as_posix()] = sha(path)
            check("exact_sha256", cache[rel.as_posix()] == row["sha256"], str(rel))
    actual_paths = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if included(p)}
    check(
        "whole_package_inventory",
        actual_paths == expected_paths,
        {
            "unlisted": sorted(actual_paths - expected_paths),
            "missing": sorted(expected_paths - actual_paths),
        },
    )
    links = [p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_symlink()]
    check("no_external_symlink_dependencies", not links, links)
    md = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*.md")}
    check("no_process_markdown", md == ALLOWED_MD, sorted(md))
    by_path = {r["path"]: r for r in files}
    raw = "IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/"
    source_manifest = ROOT / "IMPECT/IMPECT_DM_Candidate_2026-11-24/metadata/download_manifest.csv"
    with source_manifest.open(encoding="utf-8-sig", newline="") as handle:
        source_rows = list(csv.DictReader(handle))
    check("provider_source_count", len(source_rows) == 1235, len(source_rows))
    raw_bytes = 0
    for row in source_rows:
        rel = raw + row["path"]
        packaged = by_path.get(rel, {})
        check("provider_included_with_original_sha", packaged.get("sha256") == row["sha256"], rel)
        check(
            "provider_included_with_original_size", packaged.get("bytes") == int(row["bytes"]), rel
        )
        raw_bytes += int(row["bytes"])
    check("provider_original_bytes", raw_bytes == 3219236109, raw_bytes)
    old = ROOT / "IMPECT_Project_实施/outputs/temporal_chance_delivery_v1/delivery_manifest.json"
    old_manifest = json.loads(old.read_text(encoding="utf-8"))
    exclusions = {r["path"]: r for r in manifest["excluded_from_delivery"]}
    kept, archived = 0, 0
    for row in old_manifest["artifacts"]:
        rel = row["path_from_group"]
        if rel in by_path:
            kept += 1
            check(
                "latest_frozen_artifact_preserved",
                by_path[rel]["sha256"] == row["sha256"] and by_path[rel]["bytes"] == row["bytes"],
                rel,
            )
        else:
            archived += 1
            excluded = exclusions.get(rel, {})
            check(
                "excluded_old_document_declared",
                rel.endswith(".md")
                and excluded.get("sha256") == row["sha256"]
                and excluded.get("bytes") == row["bytes"],
                rel,
            )
    check("latest_frozen_161_accounted_for", kept + archived == 161)
    return {
        "status": "PASS" if not errors else "FAIL",
        "mode": "inventory_and_sizes_only" if quick else "all_files_sha256",
        "read_only": True,
        "files": len(files),
        "bytes": sum(r["bytes"] for r in files),
        "checks": dict(counts),
        "error_count": len(errors),
        "errors": errors,
        "provider_files": len(source_rows),
        "provider_bytes": raw_bytes,
        "latest_frozen_artifacts_preserved": kept,
        "latest_frozen_documents_explicitly_excluded": archived,
        "historical_document_deep_finalizers": "NOT_APPLICABLE_TO_DOCUMENT_FILTERED_DELIVERY",
        "manifest_sha256": sha(manifest_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick", action="store_true", help="Inventory/size check; skips file content hashes."
    )
    args = parser.parse_args()
    result = verify(args.quick)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
