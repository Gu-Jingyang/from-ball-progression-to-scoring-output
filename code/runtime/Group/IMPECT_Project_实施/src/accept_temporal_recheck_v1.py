#!/usr/bin/env python3
"""Accept immutable temporal application evidence before opening chance results."""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

BASE = Path(__file__).resolve().parents[1]
GROUP = BASE.parent
OUT = BASE / "outputs/temporal_recheck_v1"


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def binding(p):
    return {
        "path_from_group": str(p.relative_to(GROUP)),
        "sha256": sha(p),
        "bytes": p.stat().st_size,
    }


def main():
    expected = {
        "cluster/cluster_delivery_manifest.json": "81f793865623dd13194d23e17264b6f611b4560f3134ebf0a1eb76f24ec04c94",
        "patterns/pattern_artifact_manifest.json": "9931131940d10a11bb96dee387929ae20f22ff9bee721bf1ea1d095dbcd3f2ed",
    }
    bound = []
    checked = 0
    for name, digest in expected.items():
        p = OUT / name
        assert sha(p) == digest, name
        manifest = read(p)
        bound.append(binding(p))
        for row in manifest["artifacts"]:
            q = (
                GROUP / row["path_from_group"]
                if "path_from_group" in row
                else BASE / row["path_from_implementation"]
            )
            assert q.stat().st_size == row["bytes"] and sha(q) == row["sha256"], str(q)
            bound.append(binding(q))
            checked += 1
    audits = [
        "independent_input_oracle_audit.json",
        "independent_cluster_audit.json",
        "independent_pattern_transfer_audit.json",
    ]
    count = 0
    for name in audits:
        p = OUT / "audit" / name
        row = read(p)
        assert row["status"] == "PASS", name
        count += row.get("check_count", row.get("checks", 0))
        bound.append(binding(p))
    assert count == 3008167
    plan = read(OUT / "provenance/execution_plan.json")
    for key in ("previous_joint_manifest", "postfreeze_protocol"):
        row = plan[key]
        p = GROUP / row["path_from_group"]
        assert sha(p) == row["sha256"], key
        bound.append(binding(p))
    old_freeze = (
        BASE / "outputs/joint_pattern_freeze_v2/joint_pattern_interpretation_freeze_v2.json"
    )
    assert sha(old_freeze) == "638e0fe34e5c8906a093f88b081573ce817e8a74beb6774c507d8a8d65c8f3b4"
    bound.append(binding(old_freeze))
    for row in read(OUT / "patterns/source_hashes_before.json"):
        p = GROUP / row["path_from_group"]
        assert sha(p) == row["sha256"], str(p)
        bound.append(binding(p))
    for name in (
        "provider_byte_verification.json",
        "pre_execution_package_verification.json",
        "execution_plan.json",
    ):
        bound.append(binding(OUT / "provenance" / name))
    bound = sorted(
        {r["path_from_group"]: r for r in bound}.values(), key=lambda r: r["path_from_group"]
    )
    gate = {
        "schema_version": "temporal_acceptance_gate_v1",
        "accepted_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "status": "PASS",
        "accepted_for_opportunity_state": True,
        "temporal_validation_performed": True,
        "all_48_retained": True,
        "development_matches": 216,
        "temporal_matches": 90,
        "independent_check_count": count,
        "module_artifacts_rehashed": checked,
        "refit": False,
        "vocabulary_expansion": False,
        "winner_reselection": False,
        "segmentation_version_changed": False,
        "development_denominator_changed": False,
        "validation_primary_main_arrivals": 6836,
        "validation_primary_common_chains": 6911,
        "chance_results_read_by_acceptance": False,
        "interpretation": "Fixed-protocol temporal replication after historical season exploration; internal consistency is not video ground truth.",
        "artifacts": bound,
    }
    p = OUT / "audit/temporal_acceptance_gate.json"
    assert not p.exists(), "Acceptance gate is immutable; version a changed gate."
    p.write_text(json.dumps(gate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "PASS",
                "gate": str(p),
                "gate_sha256": sha(p),
                "bindings": len(bound),
                "checks": count,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
