#!/usr/bin/env python3
"""Read-only supplemental fixed-cohort/metadata identity audit.

Kept separate from the finalized core auditor and producer manifest to avoid
changing either reviewed implementation after numerical execution began.
"""

import gzip
import hashlib
import json
from pathlib import Path
from collections import Counter

BASE = Path(__file__).resolve().parents[3]
OUT = BASE / "outputs/opportunity_state_v1"
TEMP = BASE / "outputs/temporal_recheck_v1"


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


checks = Counter()
errors = []
inputs = []


def check(name, actual, expected, context=None):
    checks[name] += 1
    if actual != expected and len(errors) < 100:
        if isinstance(actual, set) and isinstance(expected, set):
            errors.append(
                {
                    "check": name,
                    "actual_count": len(actual),
                    "expected_count": len(expected),
                    "unexpected_count": len(actual - expected),
                    "missing_count": len(expected - actual),
                    "unexpected_examples": sorted(actual - expected)[:10],
                    "missing_examples": sorted(expected - actual)[:10],
                    "context": context,
                }
            )
        else:
            errors.append(
                {"check": name, "actual": actual, "expected": expected, "context": context}
            )


def consume(path):
    inputs.append({"path_from_implementation": str(path.relative_to(BASE)), "sha256": sha(path)})
    return rows(path)


anchors = {}
for filename in [
    "development_primary_parent_pattern_anchors.jsonl.gz",
    "primary_parent_pattern_anchors.jsonl.gz",
]:
    for a in consume(TEMP / "patterns" / filename):
        if a.get("header_variant", "primary") != "primary":
            continue
        key = (a["parent_id"], a["pattern_id"])
        check("frozen_anchor_key_unique", key not in anchors, True, key)
        anchors[key] = a
ledger = list(consume(OUT / "first_completion_opportunity_ledger.jsonl.gz"))
check(
    "exact_all_frozen_anchor_cohort",
    {(r["parent_id"], r["pattern_id"]) for r in ledger},
    set(anchors),
)
for r in ledger:
    key = (r["parent_id"], r["pattern_id"])
    a = anchors[key]
    for col in [
        "match_id",
        "squad_id",
        "episode_id",
        "transaction_id",
        "chain_id",
        "completion_event_id",
        "completion_raw_index",
        "method",
        "representation",
        "interpretation_class",
    ]:
        check("frozen_anchor_exact_" + col, r[col], a[col], key)
    check(
        "frozen_anchor_exact_raw_index_tuple",
        r["matched_raw_index_tuple"],
        a["raw_index_tuple"],
        key,
    )
    check(
        "frozen_anchor_exact_onset_tick",
        r["state"]["exact_period_elapsed_ticks"],
        a["completion_onset_ticks"],
        key,
    )

observability = {}
for filename in [
    "development_main_episode_observability.jsonl.gz",
    "main_episode_observability.jsonl.gz",
]:
    for r in consume(TEMP / "patterns" / filename):
        if r.get("header_variant", "primary") == "primary" and r["main_observation_eligible"]:
            observability[r["episode_id"]] = r
clusters = {}
for path in [
    BASE / "outputs/kmeans_development_v1/cluster_assignment_development.jsonl.gz",
    TEMP / "cluster/cluster_assignments_validation.jsonl.gz",
]:
    for r in consume(path):
        if r.get("header_variant", "primary") == "primary":
            clusters[r["episode_id"]] = r
portraits = list(consume(OUT / "all_main_arrival_portraits.jsonl.gz"))
check(
    "all_portraits_exact_fixed_observability_cohort",
    {r["episode_id"] for r in portraits},
    set(observability),
)
for r in portraits:
    eid = r["episode_id"]
    o = observability[eid]
    check(
        "portrait_frozen_cluster_label", r["cluster_label"], clusters[eid].get("cluster_label"), eid
    )
    for target, source in [
        ("whole_episode_absence_determinable", "episode_absence_fully_determinable"),
        ("at_least_one_common_intersection", "at_least_one_common_intersection"),
        ("has_barrier", "has_unknown_or_barrier"),
        ("has_OOV", "has_OOV"),
        ("OOV_slots", "OOV_slots"),
        ("has_incomplete_local", "has_incomplete_local_intersection"),
        ("original_intersections", "original_intersections"),
        ("common_intersections", "common_eligible_local_intersections"),
    ]:
        check("portrait_inherited_" + target, r[target], o[source], eid)

report = {
    "schema_version": "frozen_opportunity_join_identity_independent_review_v1",
    "status": "PASS" if not errors else "FAIL",
    "check_count": sum(checks.values()),
    "checks": dict(checks),
    "errors": errors,
    "error_count": len(errors),
    "fixed_anchor_rows_by_split": dict(Counter(r["split"] for r in ledger)),
    "all_arrival_rows_by_split": dict(Counter(r["split"] for r in portraits)),
    "unassigned_by_split": dict(
        Counter(r["split"] for r in portraits if r["cluster_label"] is None)
    ),
    "inputs": inputs,
    "auditor_sha256": sha(Path(__file__)),
    "producer_manifest": {
        "path_from_implementation": str((OUT / "delivery_manifest.json").relative_to(BASE)),
        "sha256": sha(OUT / "delivery_manifest.json"),
    },
    "reviewer_correction": {
        "initial_supplemental_status": "FAIL_ONE_AUDITOR_COHORT_FILTER_ASSERTION",
        "cause": "Auditor initially compared main portraits to all primary observability rows, including main-ineligible records. The core auditor had already independently confirmed exact main cohort against frozen episode eligibility.",
        "repair": "Apply existing main_observation_eligible flag to supplemental reference cohort. No production, sample, window, denominator or opportunity-value change.",
        "initial_auditor_sha256": sha(
            OUT / "independent_review/audit_frozen_join_identity_initial.py"
        ),
        "preserved_initial_result_sha256": sha(
            OUT
            / "independent_review/frozen_anchor_and_portrait_identity_initial_cohort_filter_check.json"
        ),
    },
    "no_fitting_or_rule_selection": True,
    "scope": "Exact fixed earliest anchor membership/metadata, inherited frozen cluster labels and pattern absence/OOV/barrier observability. No opportunity value selection.",
}
path = OUT / "independent_review/frozen_anchor_and_portrait_identity_audit.json"
path.write_text(
    json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
)
print(
    json.dumps(
        {"status": report["status"], "check_count": report["check_count"], "errors": errors[:5]},
        ensure_ascii=False,
        default=str,
    )
)
if errors:
    raise SystemExit(1)
