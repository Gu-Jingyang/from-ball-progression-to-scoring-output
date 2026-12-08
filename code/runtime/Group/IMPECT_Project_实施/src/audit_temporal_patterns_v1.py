#!/usr/bin/env python3
"""Compare production transfer to the independent raw-slot pair oracle."""

from collections import Counter, defaultdict
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
AUDIT = BASE / "outputs/temporal_recheck_v1/audit"
PAT = BASE / "outputs/temporal_recheck_v1/patterns"


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def rows(p):
    with gzip.open(p, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def main():
    checks = Counter()
    errors = []

    def check(name, ok, context=None):
        checks[name] += 1
        if not ok:
            errors.append({"check": name, "context": context})
            if len(errors) > 30:
                raise ValueError(errors)

    oracle = {
        (r["header_variant"], r["pattern_id"], r["constraint"]): r
        for r in rows(AUDIT / "independent_pattern_oracle.jsonl.gz")
    }
    validation = set(load(BASE / "configs/match_split_v1.json")["validation"]["match_ids"])
    registry = {
        r["pattern_id"]: r
        for r in load(
            BASE / "outputs/joint_pattern_freeze_v2/evidence/display_pattern_registry.json"
        )["patterns"]
    }
    projection = {
        r["fine_token_id"]: r["coarse_token_id"]
        for r in load(BASE / "outputs/paired_mining_inputs_v1/fine_to_coarse_map.json")["rows"]
    }
    tx = {
        r["transaction_id"]: r
        for r in rows(BASE / "outputs/preprocessing_v1/token_transactions.jsonl.gz")
        if r["match_id"] in validation and r["main_observation_eligible"]
    }
    slots = {}
    for r in rows(BASE / "outputs/preprocessing_v1/token_ledger.jsonl.gz"):
        if r["match_id"] not in validation or not r["main_observation_eligible"]:
            continue
        ticks = (
            Decimal(str(r["raw_clock"]["gameTimeInSec"])) - 10000 * (r["period_id"] - 1)
        ) * 10000
        slots[r["token_record_id"]] = {
            "ticks": int(ticks),
            "period": r["period_id"],
            "raw_index": r["raw_index"],
            "event_id": r["event_id"],
            "ordinal": r["chain_progression_ordinal"],
            "token": r["token_id"],
        }
    sets = {}
    for r in rows(PAT / "all48_matched_chain_sets.jsonl.gz"):
        for constraint, ids in r["matched_transaction_ids_by_constraint"].items():
            key = (r["header_variant"], r["pattern_id"], constraint)
            sets[key] = set(ids)
            check(
                "exact_matched_sets_against_independent_oracle",
                sets[key] == set(oracle[key]["matched_transaction_ids"]),
                key,
            )
            check("no_duplicate_support_ids", len(ids) == len(sets[key]), key)
    check("all_oracle_groups_present", set(sets) == set(oracle))
    seen = set()
    actual_occurrence_counts = Counter()
    for r in rows(PAT / "all_constraint_occurrences.jsonl.gz"):
        key = (r["header_variant"], r["pattern_id"], r["constraint"])
        p = registry[r["pattern_id"]]
        source = tx[r["transaction_id"]]
        positions = r["positions_zero_based"]
        ss = [slots[source["ordered_token_record_ids"][i]] for i in positions]
        tokens = [s["token"] for s in ss]
        if p["representation"] == "coarse4":
            tokens = [projection[t] for t in tokens]
        check(
            "occurrence_original_raw_identity",
            [s["raw_index"] for s in ss] == r["raw_index_tuple"]
            and [s["event_id"] for s in ss] == r["event_id_tuple"],
            key,
        )
        check(
            "distinct_ordered_original_slots",
            positions == sorted(set(positions)) and len(positions) == 2,
            key,
        )
        check("same_period", len({s["period"] for s in ss}) == 1, key)
        check("only_common_eligible_in_main", source["common_eligible"], key)
        if p["method"] == "prefixspan":
            gap, span = {
                "primary": (1, 200000),
                "gap0_span10": (0, 100000),
                "gap2_span20": (2, 200000),
            }[r["constraint"]]
            check("ordered_words_match_exactly", tokens == p["items"], key)
            check(
                "gap_span_with_original_ordinals",
                ss[1]["ordinal"] - ss[0]["ordinal"] - 1 <= gap
                and 0 <= ss[1]["ticks"] - ss[0]["ticks"] <= span,
                key,
            )
        else:
            check("unordered_set_correct", set(tokens) == set(p["items"]), key)
        signature = key + (r["transaction_id"], tuple(r["raw_index_tuple"]))
        check("occurrence_not_duplicated", signature not in seen, key)
        seen.add(signature)
        actual_occurrence_counts[key] += 1
    for key, expected in oracle.items():
        n = (
            expected["enumerated_pair_count"]
            if registry[key[1]]["method"] == "prefixspan"
            else expected["chain_count"]
        )
        check("complete_feasible_occurrence_enumeration", actual_occurrence_counts[key] == n, key)
    anchor_rows = list(rows(PAT / "primary_parent_pattern_anchors.jsonl.gz"))
    anchors = defaultdict(dict)
    for r in anchor_rows:
        key = (r["header_variant"], r["pattern_id"], r["constraint"])
        check("one_anchor_per_parent_pattern", r["parent_id"] not in anchors[key], key)
        anchors[key][r["parent_id"]] = r
        source = tx[r["transaction_id"]]
        check(
            "same_local_observation_bounds",
            r["local_event_ids"] == source["intersection_event_ids"],
            key,
        )
        check(
            "anchor_inside_saved_local_window",
            r["completion_raw_index"] in r["local_event_indices"]
            and r["completion_raw_index"] <= r["local_last_index"],
            key,
        )
    for key, expected in oracle.items():
        if key[2] not in ("primary", "unordered"):
            continue
        ee = {r["parent_id"]: r for r in expected["parent_anchors"]}
        check("all_parent_anchors_retained", set(ee) == set(anchors[key]), key)
        for parent, e in ee.items():
            r = anchors[key][parent]
            check(
                "earliest_completion_independent_oracle",
                r["completion_raw_index"] == e["completion_raw_index"]
                and r["completion_event_id"] == e["completion_event_id"]
                and r["raw_index_tuple"] == e["matched_raw_indices"],
                (key, parent),
            )
    comparisons = list(rows(PAT / "all48_support_comparisons.jsonl.gz"))
    check(
        "all48_by_both_variants_retained",
        len(comparisons) == 96
        and len({(r["header_variant"], r["pattern_id"]) for r in comparisons}) == 96,
    )
    for r in comparisons:
        for constraint, metric in r["validation_metrics"].items():
            key = (r["header_variant"], r["pattern_id"], constraint)
            e = oracle[key]
            for field in ("chain_count", "chain_denominator", "parent_count", "match_count"):
                check("reported_coverage_counts", metric[field] == e[field], (key, field))
            check(
                "all_main_usage_denominator",
                metric["main_arrival_denominator"] == e["main_episode_denominator"],
                key,
            )
            v = metric["chain_count"] / metric["chain_denominator"]
            d = r["development_metrics"][constraint]["chain_support"]
            check(
                "support_ratio_uses_distinct_cohort_denominators",
                abs(
                    r["support_comparison"][constraint]["validation_vs_development_support_ratio"]
                    - v / d
                )
                < 1e-12,
                key,
            )
    per_match = 0
    for r in rows(PAT / "all48_per_match_support.jsonl.gz"):
        if r["cohort"] != "validation":
            continue
        per_match += 1
        for constraint, metric in r["constraints"].items():
            key = (r["header_variant"], r["pattern_id"], constraint)
            hit = [tx[t] for t in sets[key] if tx[t]["match_id"] == r["match_id"]]
            check(
                "per_match_support_explicit_zeros",
                metric["chain_count"] == len(hit)
                and metric["parent_count"] == len({x["parent_id"] for x in hit}),
                (key, r["match_id"]),
            )
    check("all90_all48_per_match_rows", per_match == 90 * 48 * 2)
    families = load(PAT / "coarse_fine_consistency.json")["families"]
    branches = defaultdict(list)
    for r in rows(PAT / "exhaustive_coarse_fine_refinements.jsonl.gz"):
        branches[r["header_variant"], r["coarse_pattern_id"]].append(r)
    for f in families:
        k = f["header_variant"], f["coarse_pattern_id"]
        direct = sets[k + ("primary",)]
        union = set()
        old = set()
        new = set()
        multiplicity = Counter()
        for b in branches[k]:
            s = set(b["matched_transaction_ids"])
            union |= s
            multiplicity.update(s)
            (old if b["development_observed"] else new).update(s)
            check(
                "branch_projection_exact",
                [projection[t] for t in b["fine_items"]] == registry[k[1]]["items"],
                k,
            )
            check("branch_set_count", len(s) == b["validation_coverage"]["chain_count"], k)
            check("new_refinements_not_promoted", not b["promoted_to_main_list"], k)
        check("coarse_direct_equals_fine_set_union", direct == union, k)
        check(
            "old_new_union_not_sum",
            old | new == direct and len(old & new) == f["old_new_branch_overlap_chain_count"],
            k,
        )
        check(
            "repeated_branch_overlap_disclosed",
            sum(n > 1 for n in multiplicity.values()) == f["chains_with_multiple_fine_refinements"],
            k,
        )
    views = load(PAT / "all72_original_views.json")
    check(
        "all72_views_retained",
        len(views["entries"]) == 72 and len({r["pattern_id"] for r in views["entries"]}) == 48,
    )
    before = load(PAT / "source_hashes_before.json")
    after = load(PAT / "source_hashes_after.json")
    check("source_binding_lists_unchanged", before == after)
    for b in before:
        path = BASE.parent / b["path_from_group"]
        check(
            "source_hash_still_unchanged",
            hashlib.sha256(path.read_bytes()).hexdigest() == b["sha256"],
            b["path_from_group"],
        )
    result = {
        "status": "FAIL" if errors else "PASS",
        "check_count": sum(checks.values()),
        "checks": dict(checks),
        "oracle_groups": len(oracle),
        "unique_units": 48,
        "original_views": 72,
        "matched_set_and_all_feasible_pairs_verified": True,
        "earliest_parent_pattern_anchors_verified": len(anchor_rows),
        "coarse_families_verified": len(families),
        "production_matcher_imported": False,
        "opportunity_results_read": False,
        "error_count": len(errors),
        "errors": errors,
    }
    (AUDIT / "independent_pattern_transfer_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps({k: v for k, v in result.items() if k != "checks"}, ensure_ascii=False, indent=2)
    )
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
