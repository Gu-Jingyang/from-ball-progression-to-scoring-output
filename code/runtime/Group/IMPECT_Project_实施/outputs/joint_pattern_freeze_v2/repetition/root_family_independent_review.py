#!/usr/bin/env python3
"""Independent brute-combination acceptance of root's 12 displayed families."""

import collections
import gzip
import hashlib
import itertools
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
INP = BASE / "outputs/paired_mining_inputs_v1"
OLD = BASE / "outputs/sequence_development_v1"
ROOT = HERE.parent
checks = 0
errors = []


def read(p):
    return json.loads(p.read_text())


def lines(p):
    with gzip.open(p, "rt") as f:
        return [json.loads(line) for line in f]


def check(ok, message):
    global checks
    checks += 1
    if not ok:
        errors.append(message)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cov(indices, ctx):
    return {
        "chain_count": len(indices),
        "chain_denominator": 16759,
        "chain_support": len(indices) / 16759,
        "parent_count": len({ctx[i]["parent_id"] for i in indices}),
        "match_count": len({ctx[i]["match_id"] for i in indices}),
        "block_counts": [sum(ctx[i]["time_block"] == b for i in indices) for b in (1, 2, 3, 4)],
    }


def main():
    paths = [
        BASE / "src/freeze_joint_patterns_v2.py",
        ROOT / "evidence/display_coarse_families.json",
        ROOT / "evidence/exhaustive_display_coarse_fine_refinements.jsonl.gz",
        ROOT / "evidence/display_matched_chain_sets.jsonl.gz",
        INP / "fine6/prefixspan_sequences.jsonl.gz",
        INP / "coarse4/prefixspan_sequences.jsonl.gz",
        INP / "common_action_slots.jsonl.gz",
        INP / "common_context.jsonl.gz",
        INP / "fine_to_coarse_map.json",
        OLD / "prefixspan/fine6/s005/patterns.jsonl.gz",
        OLD / "comparison/s005/prefixspan_fine_coarse_families.jsonl.gz",
        HERE / "all_observed_fine_branches.jsonl.gz",
        HERE / "displayed_repeated_pattern_details.json",
        Path(__file__),
    ]
    before = {str(p.relative_to(BASE)): sha(p) for p in paths}
    family_list = read(paths[1])["families"]
    branch_rows = lines(paths[2])
    match_rows = lines(paths[3])
    fine, coarse, slots, ctx = (lines(p) for p in paths[4:8])
    projection = {r["fine_token_id"]: r["coarse_token_id"] for r in read(paths[8])["rows"]}
    fine_candidates = {tuple(r["items"]): r for r in lines(paths[9])}
    old_families = {tuple(r["coarse_items"]): r for r in lines(paths[10])}
    repeat_branches = {
        (r["coarse_pattern_id"], tuple(r["fine_items"])): r for r in lines(paths[11])
    }
    repeat_display = {r["pattern_id"]: r for r in read(paths[12])["patterns"]}
    check(len(family_list) == 12, "exactly 12 coarse families")
    check(
        len(match_rows) == len({r["pattern_id"] for r in match_rows}) == 48,
        "48 unique main display matched sets",
    )
    check(len(fine) == len(coarse) == len(slots) == len(ctx) == 16759, "original denominator")
    for i, (f, c, s, context) in enumerate(zip(fine, coarse, slots, ctx)):
        check(
            f["transaction_id"]
            == c["transaction_id"]
            == s["transaction_id"]
            == context["transaction_id"],
            f"source alignment {i}",
        )
        check([projection[t] for t in f["sequence"]] == c["sequence"], f"source projection {i}")
    matches = {r["pattern_id"]: r for r in match_rows}
    branch_groups = collections.defaultdict(dict)
    for r in branch_rows:
        key = tuple(r["fine_items"])
        pid = r["coarse_pattern_id"]
        check(key not in branch_groups[pid], "no duplicate exported branch")
        branch_groups[pid][key] = r
    summary = []
    checked_occurrences = 0
    for family in family_list:
        pid = family["pattern_id"]
        pat = tuple(family["coarse_items"])
        by_branch = collections.defaultdict(set)
        occurrence_counts = collections.Counter()
        direct = set()
        check(len(pat) == 2, f"all displayed patterns length two: {pid}")
        # Complete brute combinations are a separate algorithm from root's state
        # matcher and from the repetition agent's recursive matcher.
        for ci, row in enumerate(coarse):
            seq = row["sequence"]
            ords = slots[ci]["original_chain_action_ordinals"]
            ticks = slots[ci]["period_elapsed_ticks"]
            for pos in itertools.combinations(range(len(seq)), len(pat)):
                if tuple(seq[i] for i in pos) != pat:
                    continue
                if any(ords[b] - ords[a] - 1 > 1 for a, b in zip(pos, pos[1:])):
                    continue
                if ticks[pos[-1]] - ticks[pos[0]] > 200000:
                    continue
                ft = tuple(fine[ci]["sequence"][i] for i in pos)
                checked_occurrences += 1
                direct.add(ci)
                by_branch[ft].add(ci)
                occurrence_counts[ft] += 1
        exported = branch_groups[pid]
        check(set(exported) == set(by_branch), f"all exact observed fine branches: {pid}")
        check(len(by_branch) == family["full_refinement_count"], f"full branch count: {pid}")
        for ft, ids in by_branch.items():
            r = exported[ft]
            check(
                ids == set(r["matched_chain_indices"]), f"fine branch exact index set: {pid} {ft}"
            )
            check(
                {ctx[i]["transaction_id"] for i in ids} == set(r["matched_transaction_ids"]),
                f"fine branch exact ID set: {pid} {ft}",
            )
            check(
                occurrence_counts[ft] == r["occurrence_count_not_support"],
                f"fine branch exact occurrence count: {pid} {ft}",
            )
            check(cov(ids, ctx) == r["coverage"], f"fine branch all coverage metrics: {pid} {ft}")
            candidate = fine_candidates.get(ft)
            check(
                r["existing_fine_candidate_id"] == (candidate["pattern_id"] if candidate else None),
                f"old candidate association: {pid} {ft}",
            )
            check(
                r["existing_fine_primary_frequent"]
                == bool(candidate and candidate["bounded"]["primary"]["frequent"]),
                f"fine bounded status: {pid} {ft}",
            )
            if pid in repeat_display:
                prev = repeat_branches[(pid, ft)]
                check(
                    ids == set(prev["primary_matched_chain_indices"]),
                    f"prior independent repetition branch matches: {pid} {ft}",
                )
                check(
                    occurrence_counts[ft] == prev["primary_occurrence_count"],
                    f"prior repetition occurrence matches: {pid} {ft}",
                )
        full_union = set().union(*by_branch.values())
        available = [ft for ft in by_branch if ft in fine_candidates]
        available_union = set().union(*(by_branch[ft] for ft in available)) if available else set()
        overlap_counter = collections.Counter(ci for ids in by_branch.values() for ci in ids)
        overlap = {ci for ci, count in overlap_counter.items() if count >= 2}
        residual = direct - available_union
        check(full_union == direct, f"complete union equals direct: {pid}")
        check(
            set(matches[pid]["matched_chain_indices"]) == direct,
            f"display original index set: {pid}",
        )
        check(
            set(matches[pid]["matched_transaction_ids"])
            == {ctx[i]["transaction_id"] for i in direct},
            f"display original ID set: {pid}",
        )
        check(family["coarse_direct"] == cov(direct, ctx), f"direct coverage: {pid}")
        check(
            family["full_refinement_union"] == cov(full_union, ctx), f"full union coverage: {pid}"
        )
        check(
            family["chains_with_multiple_fine_refinements"] == cov(overlap, ctx),
            f"overlap coverage: {pid}",
        )
        check(
            family["available_v1_candidate_fine_union"] == cov(available_union, ctx),
            f"available union coverage: {pid}",
        )
        check(
            family["available_v1_candidate_fine_branch_count"] == len(available),
            f"available branch count: {pid}",
        )
        check(
            family["residual_outside_v1_available_fine_candidates"] == cov(residual, ctx),
            f"candidate residual coverage: {pid}",
        )
        check(
            len(available_union) == old_families[pat]["fine_branch_union"]["chain_count"],
            f"old candidate union consistency: {pid}",
        )
        check(
            family["no_additive_branch_support"] and family["full_refinement_union_equals_direct"],
            f"explicit nonadditive flags: {pid}",
        )
        embedded = {tuple(r["fine_items"]): r for r in family["branches"]}
        check(
            embedded
            == {
                ft: {
                    k: v
                    for k, v in exported[ft].items()
                    if k not in ("matched_chain_indices", "matched_transaction_ids")
                }
                for ft in by_branch
            },
            f"family embedded branch record consistency: {pid}",
        )
        if pid in repeat_display:
            d = repeat_display[pid]
            check(d["primary_chain_count"] == len(direct), f"repetition direct summary: {pid}")
            check(
                d["all_observed_exact_fine_branch_count"] == len(by_branch),
                f"repetition full branch count: {pid}",
            )
            check(
                d["fine_branch_support_sum_nonadditive"] == sum(map(len, by_branch.values())),
                f"repetition nonadditive sum: {pid}",
            )
            check(
                d["fine_branch_support_union"] == len(full_union),
                f"repetition union summary: {pid}",
            )
        summary.append(
            {
                "pattern_id": pid,
                "coarse_items": list(pat),
                "direct_original_chain_support": len(direct),
                "full_observed_fine_branch_count": len(by_branch),
                "full_fine_branch_union": len(full_union),
                "full_branch_support_sum_nonadditive_do_not_use_as_support": sum(
                    map(len, by_branch.values())
                ),
                "chains_matching_two_or_more_fine_branches": len(overlap),
                "old_available_fine_candidate_branch_count": len(available),
                "old_available_fine_candidate_union": len(available_union),
                "residual_outside_old_available": len(residual),
            }
        )
    check(
        len(branch_rows) == sum(r["full_observed_fine_branch_count"] for r in summary),
        "full exported row count is exhaustive",
    )
    after = {str(p.relative_to(BASE)): sha(p) for p in paths}
    check(before == after, "read-only sources unchanged")
    result = {
        "status": "PASS" if not errors else "FAIL",
        "checks": checks,
        "errors": errors,
        "independent_algorithm": "Brute itertools.combinations over all original positions in all16759 development chains for each of12 frozen coarse displays; original ordinal gaps<=1 and onset span<=200000 ticks.",
        "all_original_chain_membership_decisions": 12 * 16759,
        "all_primary_occurrences_independently_reconstructed": checked_occurrences,
        "family_count": len(summary),
        "fine_branch_rows": len(branch_rows),
        "family_summaries": summary,
        "source_sha256": before,
        "sources_unchanged_after_review": before == after,
        "code_static_review": {
            "root_family_support": "by_fine set of original indices; full union compared to directly matched original chains",
            "root_overlap": "Counter over branch-index incidences; multiple-branch chain set counted once",
            "root_residual": "direct minus union of original exact fine candidates; rare refinements descriptive only",
            "root_repetition": "Repeated IDs retained and tied to separate prior source decomposition; no summation as support",
            "no_outcome_or_validation_observations_read": True,
        },
    }
    (HERE / "root_family_independent_review.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "checks": checks,
                "errors": errors,
                "family_count": len(summary),
                "fine_branch_rows": len(branch_rows),
                "occurrences": checked_occurrences,
                "families": summary,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
