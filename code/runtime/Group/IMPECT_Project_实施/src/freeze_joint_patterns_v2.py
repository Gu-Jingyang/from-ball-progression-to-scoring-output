#!/usr/bin/env python3
"""Bind existing development evidence; freeze interpretation before temporal use.

This reads development inputs and previously exported statistics only. It does
not mine, select on outcomes, refit, or read validation observations. Every
coarse refinement below is an exact description of an already frozen family's
occurrences, including rare refinements; it is not an additional discovery.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path
import shutil

BASE = Path(__file__).resolve().parents[1]
GROUP = BASE.parent
OLD = BASE / "outputs/sequence_development_v1"
INPUT = BASE / "outputs/paired_mining_inputs_v1"
OUT = BASE / "outputs/joint_pattern_freeze_v2"
DOCS = [
    "当前进度.md",
    "IMPECT_Project_研究总纲.md",
    "项目文档/研究日志.md",
    "项目文档/项目要求对齐与自评.md",
    "README.md",
    "IMPECT_Project_实施/README.md",
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_rows(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Fixed gzip metadata makes rerun comparison meaningful.
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle:
            for row in data:
                handle.write(
                    (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(path):
    return {"path_from_group": str(path.relative_to(GROUP)), "sha256": digest(path)}


def occurrence_positions(sequence, pattern, ordinals, ticks, gap=1, span=200000):
    """Keep every feasible state, preserving raw slots for gap and onset time."""
    states = [(i,) for i, token in enumerate(sequence) if token == pattern[0]]
    for token in pattern[1:]:
        states = [
            state + (i,)
            for state in states
            for i in range(state[-1] + 1, len(sequence))
            if sequence[i] == token
            and ordinals[i] - ordinals[state[-1]] - 1 <= gap
            and ticks[i] - ticks[state[0]] <= span
        ]
    return sorted(states, key=lambda x: (x[-1], x))


def choose_parent_anchors(occurrences, slots, context):
    """Earliest last raw index, then lexicographic complete raw-index tuple."""
    by_parent = {}
    for chain_index, positions in occurrences:
        s, c = slots[chain_index], context[chain_index]
        raw_tuple = tuple(s["raw_indices"][p] for p in positions)
        key = (raw_tuple[-1], raw_tuple)
        parent = c["parent_id"]
        row = {
            "transaction_id": c["transaction_id"],
            "episode_id": c["episode_id"],
            "parent_id": parent,
            "chain_id": c["chain_id"],
            "match_id": c["match_id"],
            "squad_id": c["squad_id"],
            "period_id": c["period_id"],
            "positions_zero_based": list(positions),
            "raw_index_tuple": list(raw_tuple),
            "completion_raw_index": raw_tuple[-1],
            "completion_event_id": s["event_ids"][positions[-1]],
            "completion_onset_ticks": s["period_elapsed_ticks"][positions[-1]],
            "completion_definition": "final_token_action_onset_not_physical_receipt",
        }
        if parent not in by_parent or key < by_parent[parent][0]:
            by_parent[parent] = (key, row)
    return [by_parent[p][1] for p in sorted(by_parent)]


def matcher_checks():
    # Independent brute product oracle on small binary strings. Unlike greedy
    # matching, this catches later-first-token solutions and repeated positions.
    checks = 0
    for n in range(6):
        for seq in product("AB", repeat=n):
            ordinals = [2 * i + 1 for i in range(n)]
            ticks = [i * i for i in range(n)]
            for size in (2, 3, 4):
                for pattern in product("AB", repeat=size):
                    for gap, span in ((0, 4), (1, 4), (2, 20), (1, 0)):
                        pools = [[i for i, value in enumerate(seq) if value == t] for t in pattern]
                        expected = [
                            p
                            for p in product(*pools)
                            if all(
                                a < b and ordinals[b] - ordinals[a] - 1 <= gap
                                for a, b in zip(p, p[1:])
                            )
                            and ticks[p[-1]] - ticks[p[0]] <= span
                        ]
                        assert occurrence_positions(
                            seq, pattern, ordinals, ticks, gap, span
                        ) == sorted(expected, key=lambda x: (x[-1], x))
                        checks += 1
    assert occurrence_positions(
        ["A", "X", "A", "B"], ["A", "B"], [1, 2, 3, 4], [0, 1, 2, 3], 0
    ) == [(2, 3)]
    assert occurrence_positions(["B", "A"], ["A", "B"], [1, 2], [10, 10]) == []
    assert occurrence_positions(["A", "B"], ["A", "B"], [1, 2], [0, 200000]) == [(0, 1)]
    assert occurrence_positions(["A", "B"], ["A", "B"], [1, 2], [0, 200001]) == []
    fake_context = [
        {
            "parent_id": "P",
            "transaction_id": f"T{i}",
            "episode_id": "E",
            "chain_id": f"L{i}",
            "match_id": 1,
            "squad_id": 1,
            "period_id": 1,
        }
        for i in range(2)
    ]
    fake_slots = [
        {"raw_indices": [3, 7, 8], "event_ids": [3, 7, 8], "period_elapsed_ticks": [0, 2, 3]},
        {"raw_indices": [9, 11], "event_ids": [9, 11], "period_elapsed_ticks": [4, 5]},
    ]
    anchors = choose_parent_anchors(
        [(1, (0, 1)), (0, (1, 2)), (0, (0, 2))], fake_slots, fake_context
    )
    assert len(anchors) == 1 and anchors[0]["raw_index_tuple"] == [3, 8]
    return {"exhaustive_brute_cases": checks, "additional_boundary_anchor_checks": 5, "errors": []}


def snapshot_previous_documents():
    prior = OUT / "provenance/previous_documents"
    for name in DOCS:
        path = prior / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(GROUP / name, path)


def coverage(indices, context, n):
    cs = [context[i] for i in sorted(indices)]
    return {
        "chain_count": len(indices),
        "chain_denominator": n,
        "chain_support": len(indices) / n,
        "parent_count": len({c["parent_id"] for c in cs}),
        "match_count": len({c["match_id"] for c in cs}),
        "block_counts": [sum(c["time_block"] == b for c in cs) for b in range(1, 5)],
    }


def table(headers, data):
    return "\n".join(
        ["|" + "|".join(headers) + "|", "|" + "|".join(["---"] * len(headers)) + "|"]
        + ["|" + "|".join(map(str, row)) + "|" for row in data]
    )


def main():
    snapshot_previous_documents()
    source_paths = [
        Path(__file__),
        INPUT / "common_action_slots.jsonl.gz",
        INPUT / "common_context.jsonl.gz",
        INPUT / "fine_to_coarse_map.json",
        INPUT / "vocabulary_snapshot.json",
        OLD / "comparison/selected_patterns.json",
        OLD / "order_evaluation/displayed_pattern_order_tests.json",
        OLD / "sequence_parameter_freeze.json",
        BASE / "configs/match_split_v1.json",
    ]
    seq = {rep: rows(INPUT / rep / "prefixspan_sequences.jsonl.gz") for rep in ("fine6", "coarse4")}
    source_paths += [INPUT / rep / "prefixspan_sequences.jsonl.gz" for rep in seq]
    slots = rows(INPUT / "common_action_slots.jsonl.gz")
    context = rows(INPUT / "common_context.jsonl.gz")
    n = len(context)
    assert n == 16759 and sum(len(r["sequence"]) for r in seq["fine6"]) == 70656
    ids = [c["transaction_id"] for c in context]
    assert len(set(ids)) == n
    assert [s["transaction_id"] for s in slots] == ids
    assert all([s["transaction_id"] for s in seq[r]] == ids for r in seq)
    vocab = read(INPUT / "vocabulary_snapshot.json")
    words = {r["token_id"]: r["token"] for k in ("fine", "coarse") for r in vocab[k]}
    projection = {
        r["fine_token_id"]: r["coarse_token_id"]
        for r in read(INPUT / "fine_to_coarse_map.json")["rows"]
    }
    selected_all = read(OLD / "comparison/selected_patterns.json")["patterns"]
    selected = [p for p in selected_all if p["view"] == "paired_granularity"]
    assert len(selected_all) == 72 and len(selected) == 48
    assert len({p["pattern_id"] for p in selected}) == 48
    selected_ids = {p["pattern_id"] for p in selected}
    ordered = {
        p["pattern_id"]: p
        for p in read(OLD / "order_evaluation/displayed_pattern_order_tests.json")["patterns"]
    }
    semantic_path = OUT / "raw_review/pattern_semantic_cards.json"
    semantic = read(semantic_path)
    assert (
        semantic["status"] == "PASS"
        and semantic["pattern_count"] == 24
        and not semantic["checks"]["failures"]
    )
    cards = {p["pattern_id"]: p for p in semantic["cards"]}
    source_paths.append(semantic_path)
    pairs = {}
    old_families = {}
    for rep in seq:
        path = OLD / f"comparison/s005/ordered_unordered_pairs_{rep}.jsonl.gz"
        pairs.update({p["pattern_id"]: p for p in rows(path)})
        source_paths.append(path)
    path = OLD / "comparison/s005/prefixspan_fine_coarse_families.jsonl.gz"
    old_families = {tuple(p["coarse_items"]): p for p in rows(path)}
    source_paths.append(path)
    multiset_path = OLD / "order_evaluation/real_full_multiset_alternatives.jsonl.gz"
    multiset_summary_path = OLD / "order_evaluation/order_evaluation_summary.json"
    source_paths += [multiset_path, multiset_summary_path]
    alternatives = rows(multiset_path)
    assert len(alternatives) == 479
    for rep in seq:
        grouped = [g for g in alternatives if g["representation"] == rep]
        assert all(g["variant_count"] >= 2 for g in grouped)
        for g in grouped:
            assert all(
                sorted(v["sequence"]) == g["full_multiset"] and len(v["sequence"]) == g["length"]
                for v in g["variants"]
            )
    write(
        OUT / "evidence/order_baseline_scope.json",
        {
            "unordered_ordered_pairs": [
                binding(OLD / f"comparison/s005/ordered_unordered_pairs_{rep}.jsonl.gz")
                for rep in seq
            ],
            "real_full_multiset_catalogue": binding(multiset_path),
            "catalogue_summary": read(multiset_summary_path)["multiset_summary"],
            "eligible_group_gate": {
                "total_group_chains": 20,
                "distinct_group_matches": 5,
                "not_a_minimum_for_every_variant": True,
            },
            "full_catalogue_definition": "Whole chain token multiset and length identical; actual order variants differ. Observational, not randomized or causal.",
            "raw_required_multiset_counterexamples": "Chain contains required pattern actions and multiplicities but fails primary matching; whole-chain composition/length need not be identical.",
            "shuffle_scope": "All24 existing displayed ordered units, 199 each within representation; all other candidate units NOT_TESTED.",
        },
    )
    fine_candidates = {
        tuple(p["items"]): p for p in rows(OLD / "prefixspan/fine6/s005/patterns.jsonl.gz")
    }
    source_paths.append(OLD / "prefixspan/fine6/s005/patterns.jsonl.gz")
    registry, matched_rows, anchor_rows, families, refinements = [], [], [], [], []
    checks = matcher_checks()
    membership_checks = 0
    for p in selected:
        rep, pid, items = p["representation"], p["pattern_id"], p["items"]
        occurrences = []
        if p["method"] == "apriori":
            actual = {i for i, row in enumerate(seq[rep]) if set(items).issubset(row["sequence"])}
            expected = set(p["matched_chain_indices"])
            metric = coverage(actual, context, n)
            label, name = "UNORDERED_ACTION_COMBINATION", "无序动作组合"
            order_evidence = None
            raw_evidence = {"required_for_ordered_claim": False, "ordered_claim_permitted": False}
            display = "fine_branch_combination" if rep == "fine6" else "coarse_family_combination"
        else:
            for i, row in enumerate(seq[rep]):
                s = slots[i]
                for pos in occurrence_positions(
                    row["sequence"],
                    items,
                    s["original_chain_action_ordinals"],
                    s["period_elapsed_ticks"],
                ):
                    occurrences.append((i, pos))
            actual = {i for i, _ in occurrences}
            expected = set(p["bounded"]["primary"]["matched_chain_indices"])
            assert {ids[i] for i in actual} == set(
                p["bounded"]["primary"]["matched_transaction_ids"]
            )
            metric = coverage(actual, context, n)
            assert (
                metric["chain_count"]
                == cards[pid]["primary_support_chain_count_independently_checked"]
            )
            test = ordered[pid]
            assert test["constraints"]["primary"]["observed_chain_count"] == len(actual)
            assert all(len(c["null_counts_199"]) == 199 for c in test["constraints"].values())
            assert test["constraints"]["primary"]["joint_q_le_005_and_positive"]
            assert len(cards[pid]["positive_case_ids_by_blocks_1_to_4"]) == 4
            assert len(cards[pid]["counterexample_case_ids"]) >= 1
            repeated = len(set(items)) < len(items)
            tight_pass = test["constraints"]["gap0_span10"]["joint_q_le_005_and_positive"]
            label = (
                "REPEATED_COARSE_ACTION_FAMILY"
                if repeated
                else "REPEATED_ONBALL_CONTINUATION_GAP_SENSITIVE"
                if not tight_pass
                else "REPEATED_ONBALL_CONTINUATION"
            )
            name = (
                "同类动作重复家族（允许间隔）"
                if repeated
                else "重复有球接续路径（间隔敏感）"
                if not tight_pass
                else "重复有球接续路径"
            )
            display = (
                "fine_spatial_branch" if rep == "fine6" else "coarse_family_with_full_refinements"
            )
            order_evidence = {
                "unordered_ordered_comparison": pairs[pid],
                "permutation_tests": test,
                "permutation_scope": "24 existing displayed ordered units only; exploratory after discovery",
                "significance_is_not_tactical_effectiveness": True,
            }
            raw_evidence = {
                "card_path_from_joint_output": "raw_review/pattern_semantic_cards.json",
                "positive_case_ids": cards[pid]["positive_case_ids_by_blocks_1_to_4"],
                "counterexample_case_ids": cards[pid]["counterexample_case_ids"],
                "all_instances_manually_reviewed": False,
            }
            for a in choose_parent_anchors(occurrences, slots, context):
                anchor_rows.append({"pattern_id": pid, "representation": rep, **a})
            if rep == "coarse4":
                by_fine = defaultdict(set)
                occurrence_counts = Counter()
                for i, pos in occurrences:
                    fine_tuple = tuple(seq["fine6"][i]["sequence"][at] for at in pos)
                    assert tuple(projection[t] for t in fine_tuple) == tuple(items)
                    by_fine[fine_tuple].add(i)
                    occurrence_counts[fine_tuple] += 1
                union = set().union(*by_fine.values())
                assert union == actual
                multiplicity = Counter(i for indices in by_fine.values() for i in indices)
                old_family = old_families[tuple(items)]
                available = [key for key in by_fine if key in fine_candidates]
                available_union = (
                    set().union(*(by_fine[k] for k in available)) if available else set()
                )
                assert len(available_union) == old_family["fine_branch_union"]["chain_count"]
                branches = []
                for fine_tuple, indices in sorted(
                    by_fine.items(), key=lambda kv: (-len(kv[1]), kv[0])
                ):
                    fine_candidate = fine_candidates.get(fine_tuple)
                    r = {
                        "coarse_pattern_id": pid,
                        "fine_items": list(fine_tuple),
                        "fine_token_strings": [words[t] for t in fine_tuple],
                        "coverage": coverage(indices, context, n),
                        "matched_chain_indices": sorted(indices),
                        "matched_transaction_ids": [ids[i] for i in sorted(indices)],
                        "occurrence_count_not_support": occurrence_counts[fine_tuple],
                        "existing_fine_candidate_id": fine_candidate["pattern_id"]
                        if fine_candidate
                        else None,
                        "existing_fine_primary_frequent": bool(
                            fine_candidate and fine_candidate["bounded"]["primary"]["frequent"]
                        ),
                        "frozen_main_display_branch": bool(
                            fine_candidate and fine_candidate["pattern_id"] in selected_ids
                        ),
                        "role": "exhaustive_descriptive_refinement_of_frozen_coarse_occurrences_not_new_selection",
                    }
                    refinements.append(r)
                    branches.append(
                        {
                            k: v
                            for k, v in r.items()
                            if k not in ("matched_chain_indices", "matched_transaction_ids")
                        }
                    )
                family = {
                    "pattern_id": pid,
                    "coarse_items": items,
                    "coarse_token_strings": p["token_strings"],
                    "display_rank": p["display_rank"],
                    "coarse_direct": metric,
                    "full_refinement_count": len(branches),
                    "full_refinement_union": coverage(union, context, n),
                    "chains_with_multiple_fine_refinements": coverage(
                        {i for i, m in multiplicity.items() if m >= 2}, context, n
                    ),
                    "available_v1_candidate_fine_branch_count": len(available),
                    "available_v1_candidate_fine_union": coverage(available_union, context, n),
                    "residual_outside_v1_available_fine_candidates": coverage(
                        actual - available_union, context, n
                    ),
                    "no_additive_branch_support": True,
                    "full_refinement_union_equals_direct": union == actual,
                    "branches": branches,
                }
                families.append(family)
        assert actual == expected, pid
        membership_checks += n
        assert metric["match_count"] >= 10 and all(c > 0 for c in metric["block_counts"])
        matched_rows.append(
            {
                "pattern_id": pid,
                "method": p["method"],
                "representation": rep,
                "constraint": p["constraint"],
                "matched_chain_indices": sorted(actual),
                "matched_transaction_ids": [ids[i] for i in sorted(actual)],
            }
        )
        registry.append(
            {
                "pattern_id": pid,
                "method": p["method"],
                "representation": rep,
                "frozen_display_rank": p["display_rank"],
                "items": items,
                "token_strings": p["token_strings"],
                "constraint": p["constraint"],
                "development_primary_or_set_coverage": metric,
                "interpretation_class": label,
                "interpretation_name_zh": name,
                "display_granularity": display,
                "keep_in_temporal_replication": True,
                "outcomes_used_for_selection": False,
                "order_evidence": order_evidence,
                "raw_semantic_evidence": raw_evidence,
                "football_name": cards[pid]["cautious_football_name"]
                if p["method"] == "prefixspan"
                else None,
            }
        )

    # Every candidate and every negative remains inspectable at every support.
    candidate_status = []
    archive_paths = []
    for method in ("apriori", "prefixspan"):
        filename = "itemsets.jsonl.gz" if method == "apriori" else "patterns.jsonl.gz"
        for rep in seq:
            for tag in ("s005", "s010", "s020"):
                path = OLD / method / rep / tag / filename
                archive_paths.append(binding(path))
                for p in rows(path):
                    primary = p if method == "apriori" else p["bounded"]["primary"]
                    frequent = method == "apriori" or primary["frequent"]
                    gate = primary["display_gate_eligible"]
                    reasons = []
                    if not frequent:
                        reasons.append("PRIMARY_SUPPORT_BELOW_EXISTING_CUTOFF")
                    if not gate:
                        reasons.append("EXISTING_MATCH_OR_BLOCK_DISPLAY_GATE_NOT_MET")
                    is_display = tag == "s005" and p["pattern_id"] in selected_ids
                    if not is_display and frequent and gate:
                        reasons.append(
                            "OUTSIDE_FIXED_RANK_REDUNDANCY_DISPLAY_BUDGET_NOT_A_QUALITY_FAILURE"
                        )
                    if tag != "s005":
                        reasons.append(
                            "OTHER_PREDECLARED_SUPPORT_SENSITIVITY_NOT_NEW_MAIN_SELECTION"
                        )
                    candidate_status.append(
                        {
                            "pattern_id": p["pattern_id"],
                            "method": method,
                            "representation": rep,
                            "support_tag": tag,
                            "support_threshold": p["support_threshold"],
                            "items": p["items"],
                            "primary_or_set_count": primary["chain_count"],
                            "primary_frequent": bool(frequent),
                            "display_gate": gate,
                            "frozen_main_display": is_display,
                            "non_display_or_failure_reasons": reasons,
                            "shuffle_status": "199_TESTED_MAIN_DISPLAY_ONLY"
                            if is_display and method == "prefixspan"
                            else "NOT_TESTED_NOT_A_NULL_RESULT",
                            "source": str(path.relative_to(OLD)),
                        }
                    )
    # Bind full prior candidate/rule/occurrence inventory, not only convenience status rows.
    prior_freeze = read(OLD / "sequence_parameter_freeze.json")
    for rec in prior_freeze["complete_candidate_artifacts"]:
        path = OLD / rec["path_from_sequence_output"]
        assert digest(path) == rec["sha256"]
    write(
        OUT / "evidence/full_candidate_archive_index.json",
        {
            "immutable_source": binding(OLD / "sequence_parameter_freeze.json"),
            "complete_candidate_artifacts": prior_freeze["complete_candidate_artifacts"],
            "all_candidate_status_rows": len(candidate_status),
            "limits": "Archive is all exported candidates above unbounded support in the predefined grid, not every mathematically possible infrequent sequence.",
        },
    )
    write_rows(OUT / "evidence/all_candidate_status.jsonl.gz", candidate_status)
    write_rows(
        OUT / "evidence/non_display_and_failed_candidates.jsonl.gz",
        [r for r in candidate_status if r["non_display_or_failure_reasons"]],
    )
    write_rows(OUT / "evidence/display_matched_chain_sets.jsonl.gz", matched_rows)
    write_rows(OUT / "evidence/development_first_completion_anchors.jsonl.gz", anchor_rows)
    write_rows(OUT / "evidence/exhaustive_display_coarse_fine_refinements.jsonl.gz", refinements)
    write(
        OUT / "evidence/display_coarse_families.json",
        {
            "families": families,
            "interpretation": "All actual fine tuples from every primary occurrence of the 12 frozen coarse display patterns; descriptive only. Chain-level unions, never support sums.",
        },
    )
    write(
        OUT / "evidence/display_pattern_registry.json",
        {
            "version": "2.0.0",
            "patterns": registry,
            "entries_in_original_views": 72,
            "unique_units": len(registry),
            "ordered_units": len(ordered),
            "interpretation_counts": dict(Counter(r["interpretation_class"] for r in registry)),
            "all_candidates_permutation_tested": False,
            "discovery_conditioning": "Display units were discovered/ranked in these development data. Null p/q are exploratory checks, not confirmatory selective-inference adjusted claims.",
        },
    )
    checks.update(
        {
            "exact_display_membership_checks": membership_checks,
            "display_units_verified": len(registry),
            "coarse_family_full_refinement_unions_verified": len(families),
            "development_only": True,
            "validation_observations_read": False,
            "no_denominator_changes": True,
            "no_matching_changes": True,
            "errors": [],
        }
    )
    write(OUT / "evidence/build_audit.json", checks)
    source_paths += [
        OUT / "protocol_review/proposed_postfreeze_protocol_v2.json",
        OUT / "repetition/repetition_summary.json",
        OUT / "repetition/repetition_audit.json",
    ]
    write(
        OUT / "provenance/joint_builder_sources.json",
        {"sources": [binding(p) for p in source_paths]},
    )
    opportunity_path = OUT / "protocol_review/proposed_postfreeze_protocol_v2.json"
    opportunity = read(opportunity_path)
    assert opportunity["validation_population"]["match_count"] == 90
    assert not opportunity["inspection_scope"]["validation_observations_read"]
    assert not opportunity["blocking_status"]["technical_protocol_blocker"]
    freeze = {
        "version": "2.0.0",
        "date": "2026-11-25",
        "status": "INTERPRETATION_AND_RULES_FROZEN_TEMPORAL_NOT_RUN",
        "scope": "Post-evidence interpretation, granularity, matching/display and opportunity protocol; no re-mining/resegmentation/reselection.",
        "post_evidence_interpretation_freeze_not_preregistration": True,
        "builder_sources": binding(OUT / "provenance/joint_builder_sources.json"),
        "order_baselines": binding(OUT / "evidence/order_baseline_scope.json"),
        "previous_development_freeze": binding(OLD / "sequence_parameter_freeze.json"),
        "input_freeze": binding(INPUT / "paired_input_freeze_v1.json"),
        "registry": binding(OUT / "evidence/display_pattern_registry.json"),
        "matching_sets": binding(OUT / "evidence/display_matched_chain_sets.jsonl.gz"),
        "development_first_anchors": binding(
            OUT / "evidence/development_first_completion_anchors.jsonl.gz"
        ),
        "coarse_refinements": binding(
            OUT / "evidence/exhaustive_display_coarse_fine_refinements.jsonl.gz"
        ),
        "full_candidates": binding(OUT / "evidence/full_candidate_archive_index.json"),
        "candidate_status": binding(OUT / "evidence/all_candidate_status.jsonl.gz"),
        "negative_and_non_display": binding(
            OUT / "evidence/non_display_and_failed_candidates.jsonl.gz"
        ),
        "raw_semantics": binding(semantic_path),
        "repetition_decomposition": binding(OUT / "repetition/repetition_summary.json"),
        "temporal_and_opportunity_protocol": binding(opportunity_path),
        "denominators": {
            "development_matches": 216,
            "main_episodes": 16266,
            "all_local_intersections": 18137,
            "common_chains": 16759,
            "common_parents": 15036,
            "common_actions": 70656,
            "previously_ineligible_local_intersections": 1378,
            "changes": 0,
        },
        "versions_unchanged": {
            "segmentation": "0.1.0",
            "sample_policy": "1.0.0",
            "token_preprocessing": "1.1.0",
        },
        "matching": opportunity["matching"],
        "display": {
            "all_original_units_retained": 48,
            "all_original_views_retained": 72,
            "apriori": "All24 unordered combinations only.",
            "fine_prefixspan": "All12 exact fine spatial branches, within corresponding coarse families where available.",
            "coarse_prefixspan": "All12 coarse families with exhaustive actual fine refinement catalog; no homogeneous-tactic claim.",
            "coarse_AA": "Two repeated-action families; no distinct-token order claim or tight consecutive-route claim.",
            "not_on_main_list": "Keep all original candidates and diagnostics. Descriptive rare refinements cannot be silently promoted to additional main units.",
            "branch_support": "Use matched-chain set unions/intersections; never sum overlapping branch supports.",
            "new_validation_refinement": "Record as descriptive other/new-to-development fine tuple under the fixed family; do not add it to main branch list.",
        },
        "interpretation": {
            "permitted": [
                "24无序动作组合",
                "21在主/紧约束均超打乱的重复有球接续",
                "1仅按主约束解释的间隔敏感接续",
                "2同类动作重复家族",
            ],
            "forbidden": [
                "有效战术套路",
                "供球方式优劣",
                "球员决策优劣",
                "教练意图或无球配合",
                "训练因果收益",
            ],
            "reason": "Frequency, shuffled order, temporal block coverage and illustrative raw context together support observed recurrence only.",
        },
        "temporal_validation_performed": False,
        "chance_state_analysis_performed": False,
        "goals_finishing_extension": "NOT_AUDITED_NULL_UNTIL_SHOT_GOAL_ASSOCIATION_VERIFIED",
        "course_complete": False,
        "next_execution": "Apply frozen rules/models to all existing 90 temporal matches; report all48 units and unchanged k2 baseline without refit/reselection.",
        "historical_holdout_limit": opportunity["validation_population"][
            "prior_exposure_disclosure"
        ],
    }
    write(OUT / "joint_pattern_interpretation_freeze_v2.json", freeze)
    generate_report(registry, families, semantic, candidate_status, checks)
    print(
        json.dumps(
            {
                "status": freeze["status"],
                "interpretation_counts": dict(Counter(r["interpretation_class"] for r in registry)),
                "families": len(families),
                "full_refinement_rows": len(refinements),
                "candidate_status_rows": len(candidate_status),
                "anchors": len(anchor_rows),
                "audit": checks,
            },
            ensure_ascii=False,
        )
    )


def generate_report(registry, families, semantic, candidates, checks):
    ps = [r for r in registry if r["method"] == "prefixspan"]
    coarse = [r for r in ps if r["representation"] == "coarse4"]
    fine = [r for r in ps if r["representation"] == "fine6"]
    report = """# 联合核验与模式解释冻结 v2

日期：2026-11-25。完成开发集联合核验，并冻结后续复核使用的模式、粒度、命名与机会统计协议；90场时间复核及机会分析尚未执行。交付是否通过以本目录`ready_for_temporal_recheck.json`为准。

## 实际决定

原48个去重展示单位（24 Apriori＋24 PrefixSpan；原视图共72条）全部保留。24个Apriori只称**无序动作组合**。24个序列中，12个细分支和10个非同词粗家族可称**重复有球接续路径**；其中“前场回传中场→中场横传”须附**间隔敏感**限定。两个粗同词横传序列单列为**同类动作重复家族（允许间隔）**，不证明不同动作的先后顺序，也不称紧邻连续横传套路。没有一个模式在本轮被证明是有效战术。

这是看完开发证据后的解释冻结，不是事前预注册。名单、原排名、匹配条件、输入和分母均不变。降级标签和紧约束阴性均保留进入90场复核，不因为解释变弱而删除。

## 联合证据与其限度

1. 无序集合→无约束有序→主约束有序逐层并列，重复模式另外保留重数要求。支持减少同时混合顺序、重数、间隔与时限筛选，不称纯顺序效应。同一链可以同时含两个相反方向，不能把支持相加。
2. 细粗各自12条冻结展示模式在各表示内完成199次打乱；同链共享原动作排列，时槽固定，按表示分别重算零参照。24条主约束均高于参照、联合BH q=.005；这是199次下的最小分辨率，不是p=0。它们是从同一开发集发现后筛查的模式，不能当校正了模式发现选择的确认性显著性。未对全部890个主序列候选逐个置换；其置换状态明确为NOT_TESTED。
3. 全24序列在四个54场开发时间块均出现。细分支每条170–194场、粗家族208–216场；不同比赛计数减少单场偶然的疑虑，但同队重复和比赛相关性仍在，尚不是时间外复现。
4. 每个序列四块各取一个原事件正例，再各取一个包含该模式所需动作及重数、但不满足主匹配的反例，以及一个仍符合主规则但反驳“直接/同球员完成”的语义反例。这些规则反例不要求整链组成与长度相同。全部原链主匹配集合独立重算；原始事件逐条核验覆盖所选病例，不冒充全体实例人工检查。
5. 全部12个粗展示家族从实际主匹配occurrence恢复所有细tuple（包含罕见分支），逐家族细分支链ID并集等于粗直接支持。原频繁细候选目录的残差单列；它不代表所有细变体都不存在。所有重叠用集合，不加支持。

频率高且超打乱是必要筛查，仍可能来自球路物理连续、传带动作自然衔接或情境惯性。原路径核验能保证解释没有违背事件，不能观察教练意图、完整无球跑动或防线站位。

## 24条序列的完整分级

"""
    report += table(
        ["表示/排名", "动作ID", "主链/比赛", "四块主链数", "主obs/null", "紧约束q", "冻结称谓"],
        [
            [
                f"{r['representation']} #{r['frozen_display_rank']}",
                "→".join(r["items"]),
                f"{r['development_primary_or_set_coverage']['chain_count']}/{r['development_primary_or_set_coverage']['match_count']}",
                "/".join(map(str, r["development_primary_or_set_coverage"]["block_counts"])),
                f"{r['order_evidence']['permutation_tests']['constraints']['primary']['observed_over_null_mean']:.2f}",
                f"{r['order_evidence']['permutation_tests']['constraints']['gap0_span10']['joint_family_bh_q']:.4f}",
                r["interpretation_name_zh"],
            ]
            for r in fine + coarse
        ],
    )
    report += """

紧约束同时改变gap与span，不能把变化只归因于某一项。C129→C129与C120→C120的主支持分别1104、1295，紧约束287、420，低于各自参照均值550.10、702.70；C095→C129主855、紧171，紧参照均值221.00。三条紧q均1；不抹去主约束真实匹配。

## 无序—有序的具体参照

T681/T382无序共现934链；T681→T382无约束604、主534；反向无约束649、主578。相反方向可在同一链内共存。T300/T450集合563＝该方向无约束563、主506：这条的无约束先后没有额外排除集合成员，主差别主要来自间隔筛查；不能把超打乱说成它相对集合提供了纯顺序净增益。

另有独立的**整链同组成、同长度真实异序参照**：细层180组、粗层299组；其中细11组、粗28组的整组总覆盖达到20链/5场。门槛针对整组，并非每个顺序变体都达到20链。它们与上述“包含所需动作及重数”的病例反例分开保存，用于展示真实数据确有其他排列；仍不是随机交换或因果顺序试验。完整目录见`../sequence_development_v1/order_evaluation/real_full_multiset_alternatives.jsonl.gz`，哈希和口径绑定于`evidence/order_baseline_scope.json`。

## 粗家族与细分支如何展示

细层保持原12个指定侧区分支用于空间解释；粗层保持原12个家族用于纵深/形式概括，并同时提供完整实际细化目录、已展示分支、其他分支及重叠。粗层不混成一个空间同质的战术。罕见细化是固定粗模式的描述，不是补做频繁挖掘，也不新增主模式预算。

"""
    report += table(
        [
            "粗家族",
            "粗主链",
            "全部实际细化数",
            "全部细化并集",
            "≥2细化重叠链",
            "既有细候选并集",
            "既有目录外残差",
        ],
        [
            [
                "→".join(f["coarse_items"]),
                f["coarse_direct"]["chain_count"],
                f["full_refinement_count"],
                f["full_refinement_union"]["chain_count"],
                f["chains_with_multiple_fine_refinements"]["chain_count"],
                f["available_v1_candidate_fine_union"]["chain_count"],
                f["residual_outside_v1_available_fine_candidates"]["chain_count"],
            ]
            for f in families
        ],
    )
    report += """

例如C062→C120粗直接1877链；旧可用细分支支持相加1830不是家族支持，正确并集1608，≥2旧分支重叠191，残差269。新增完整实际细化的并集才覆盖全部1877链；仍不能把分支支持加总。

粗化重复全部单列：656粗主模式中244个含重复token，均能观察到固有细重复与粗化诱发重复；其中51个还有单个occurrence内混合来源。全244重复模式链ID并集3356，58,267个occurrence是实例数，不是3356之外的新样本。两个展示横传重复家族也同时含两种来源，不能说都是粗化产物。详见[重复来源分解](repetition/粗化重复token来源分解_v2.md)。

## 原事件改变了什么解释

带球→传中允许夹一次地传且由不同球员完成，因此描述球队接续，不能一律写成某人连续带球起球。传→带未核验接收联接前也不能写成队友已确认接球。粗4/5是中场组织；粗11是回退中场再组织。前场到达后的链可以回退，并非每条都向禁区纵深推进。横向传带衔接很常见，不能仅靠顺序显著就命名套边、第三人或调动防线。

## 已冻结的后续统计口径

- 同一原local×既有episode窗口内匹配；主gap≤1、首末动作起点≤20秒，敏感性gap0/10秒和gap2/20秒。重复token占不同原动作槽，不压缩、不跨未知/边界。
- 每parent×pattern取最早合格的末动作raw index，平局取完整raw-index tuple字典序最小。锚点是末PASS/DRIBBLE的事件起点，并非真实传球完成或队友接收时刻。主机会窗口只到既有local/episode截止，不另加10秒窗；后续二点/重获另作扩展。
- at-anchor与strict-after分开；较早射门不能归因于未来完成的路径。完成时比分/分钟/人数从该事件before状态重建，不能复用首次FT状态。保留领先/持平/落后三态。
- BOX按本队合格触球/到达事实，动作端点不能代替确认到达。已在锚点前/时进入BOX的路径不进首次后续进入风险集；区分路径已编码BOX与真正后续到达。
- 一份唯一shot事实、多对多pattern-shot关系。机会数量、条件于射门的xG分布、非点球xG总量分开；不按不同供球类型的已确认接收率裁决优劣。
- 不完整follow-up保留已观察正事实，但完整总量为null；未知接收/OOV不是失败或零。各层分母和重叠完整披露。
- 机会比较保留完成位置、时刻及local剩余可观察时长。不同完成者的起点和观察时长不同，不能把更长观察对应的产出直接解释为更优供给；即使控制state仍是条件关联。
- 当前shot表没有已独立核验的SHOT↔GOAL映射；不能把SHOT SUCCESS当进球，也不能因SHOT后local截止漏掉随后GOAL而填0。进球/终结扩展暂为NOT_AUDITED/null，待单独关联核验；不阻塞路径时间复核。

详见[机器协议](protocol_review/proposed_postfreeze_protocol_v2.json)及[冻结文件](joint_pattern_interpretation_freeze_v2.json)。以上没有用xG或进球选模式。

## 保存与验收

"""
    report += f"原6份当前文档修改前快照保存在`provenance/previous_documents/`，原v1冻结/报告/manifest不覆写。完整12格候选、规则与occurrence由SHA256索引绑定；新状态账本{len(candidates):,}行保留未达主支持、未入固定展示预算与其他support敏感性，不把未测试写成阴性。\n\n"
    report += f"新增原事件{semantic['case_count']}病例/{semantic['unique_raw_match_count']}场/{semantic['checks']['total']:,}检查0错；主线程另对48展示单位独立重建{checks['exact_display_membership_checks']:,}次链归属核对，并完成{checks['exhaustive_brute_cases']:,}个穷举匹配对照及5个边界/锚点检查。重复来源独立核验另见对应审计。最终独立交付审阅与全部hash/本地链接验收保存在本目录audit及ready文件。\n\n"
    report += """## 是否可以开展复核

本轮验收通过后，可以按冻结协议开展既有90场的**固定规则时间复核**：应用现有字典、转换、质心及全部48模式，先报告支持保持、比赛/parent覆盖、粗细家族、敏感性、重叠、OOV和选择性缺失；不重新拟合、不补词、不重选模式、不因阴性删项。按比赛整体bootstrap 1000次，seed20261126，给95%百分位区间。该赛季过去已做过探索，必须披露此点，不能宣称从未接触的外部验证。

90场复核目前尚未执行；复核后再做首次合格完成后的机会/state和球队诊断。开发建模可以收口，完整课程提交仍包括复核、足球分析、文献/报告/展示与个人贡献；PrefixSpan的课外资格仍须完整教学范围证据。两项均不阻塞技术复核。
"""
    (OUT / "联合核验与模式解释冻结报告_v2.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
