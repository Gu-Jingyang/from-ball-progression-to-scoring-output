#!/usr/bin/env python3
"""Four-cell development comparison, before shuffles or outcome analysis.

All pattern support sets refer to the frozen 16,759 original transactions.
This script selects only the preregistered budget/support and display rules.
"""

from __future__ import annotations

import bisect
import gzip
import hashlib
import io
import itertools
import json
import time
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

from build_paired_mining_inputs import provenance_name

BASE = Path(__file__).resolve().parents[1]
IN = BASE / "outputs/paired_mining_inputs_v1"
RUN = BASE / "outputs/sequence_development_v1"
OUT = RUN / "comparison"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def save_rows(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as binary:
        with gzip.GzipFile(filename="", mode="wb", fileobj=binary, mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="\n") as stream:
                for value in values:
                    stream.write(
                        json.dumps(
                            value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                        )
                        + "\n"
                    )


def bitset(values):
    value = 0
    for i in values:
        value |= 1 << i
    return value


def bitindices(bits):
    result = []
    while bits:
        low = bits & -bits
        result.append(low.bit_length() - 1)
        bits ^= low
    return result


def unite(bits_iter):
    value = 0
    for bits in bits_iter:
        value |= bits
    return value


def support_key(value):
    return f"s{int(Decimal(str(value)) * 1000):03d}"


def bounded_match(pattern, positions, ordinals, ticks, gap=1, span=200000):
    """Exhaustive feasible-path existence, retaining every possible first match.

    A greedy earliest-match-only search is invalid under max-gap constraints.
    Original progression ordinals, not raw context events, define the gap.
    """
    first_positions = positions.get(pattern[0], ())
    for start in first_positions:
        frontier = {start}
        for item in pattern[1:]:
            next_frontier = set()
            candidates = positions.get(item, ())
            for previous in frontier:
                lower = bisect.bisect_right(candidates, previous)
                for pos in candidates[lower:]:
                    if ordinals[pos] - ordinals[previous] - 1 > gap:
                        break
                    if ticks[pos] - ticks[start] > span:
                        break
                    next_frontier.add(pos)
            frontier = next_frontier
            if not frontier:
                break
        if frontier:
            return True
    return False


def matcher_tests():
    checks = 0
    for sequence in itertools.product(("a", "b"), repeat=5):
        positions = {item: [i for i, v in enumerate(sequence) if v == item] for item in ("a", "b")}
        for pattern in itertools.product(("a", "b"), repeat=3):
            for gap, span in ((0, 2), (1, 3), (2, 4)):
                expected = any(
                    tuple(sequence[i] for i in ids) == pattern
                    and all(b - a - 1 <= gap for a, b in zip(ids, ids[1:]))
                    and ids[-1] - ids[0] <= span
                    for ids in itertools.combinations(range(5), 3)
                )
                actual = bounded_match(
                    pattern, positions, list(range(5)), list(range(5)), gap, span
                )
                assert actual == expected
                checks += 1
    return {"status": "PASS", "exhaustive_bounded_match_checks": checks}


def main(input_dir: Path = IN, run_dir: Path = RUN):
    output_dir = run_dir / "comparison"
    started = time.perf_counter()
    protocol_path = BASE / "configs/paired_mining_comparison_v1.json"
    protocol = load(protocol_path)
    supports = protocol["candidate_grid"]["support"]
    n = protocol["scope"]["common_transactions"]
    assert n == 16759
    sources = [
        Path(__file__),
        protocol_path,
        input_dir / "paired_input_freeze_v1.json",
        input_dir / "common_context.jsonl.gz",
        input_dir / "common_action_slots.jsonl.gz",
        input_dir / "fine_to_coarse_map.json",
        input_dir / "vocabulary_snapshot.json",
    ]
    statuses = []
    summaries = {}
    for support in supports:
        for representation in ("fine6", "coarse4"):
            for method in ("apriori", "prefixspan"):
                p = run_dir / method / representation / support_key(support) / "summary.json"
                if not p.exists():
                    raise RuntimeError(f"Waiting for complete four-cell grid: missing {p}")
                sources.append(p)
                summary = load(p)
                status = str(summary["status"]).lower()
                complete = status == "complete"
                summaries[(support, representation, method)] = summary
                statuses.append(
                    {
                        "support": support,
                        "minimum_chain_count": int(
                            (Decimal(str(support)) * n).to_integral_value(rounding=ROUND_CEILING)
                        ),
                        "representation": representation,
                        "method": method,
                        "status": status,
                        "complete": complete,
                    }
                )

    def eligible(s, reps):
        return all(
            summaries[(s, r, m)]["status"].lower() == "complete"
            for r in reps
            for m in ("apriori", "prefixspan")
        )

    sfine = next((s for s in supports if eligible(s, ("fine6",))), None)
    sfour = next((s for s in supports if eligible(s, ("fine6", "coarse4"))), None)
    selected_supports = sorted({s for s in (sfine, sfour) if s is not None})
    assert selected_supports, (
        "No complete predefined threshold; report grid failure without partial comparisons."
    )

    context = rows(input_dir / "common_context.jsonl.gz")
    assert len(context) == n
    txids = [r["transaction_id"] for r in context]
    block_denoms = [sum(r["time_block"] == b for r in context) for b in range(1, 5)]
    parent_denom = len({r["parent_id"] for r in context})
    match_denom = len({r["match_id"] for r in context})
    vocab = load(input_dir / "vocabulary_snapshot.json")
    words = {r["token_id"]: r["token"] for key in ("fine", "coarse") for r in vocab[key]}
    projection = {
        r["fine_token_id"]: r["coarse_token_id"]
        for r in load(input_dir / "fine_to_coarse_map.json")["rows"]
    }
    slots = rows(input_dir / "common_action_slots.jsonl.gz")
    assert [r["transaction_id"] for r in slots] == txids
    sequences, inverted, position_indexes = {}, {}, {}
    for representation in ("fine6", "coarse4"):
        path = input_dir / representation / "prefixspan_sequences.jsonl.gz"
        sources.append(path)
        source_rows = rows(path)
        assert [r["transaction_id"] for r in source_rows] == txids
        sequences[representation] = [r["sequence"] for r in source_rows]
        inv = defaultdict(int)
        pos_indexes = []
        for i, sequence in enumerate(sequences[representation]):
            assert len(sequence) == len(slots[i]["period_elapsed_ticks"])
            positions = defaultdict(list)
            for j, item in enumerate(sequence):
                positions[item].append(j)
            for item in positions:
                inv[item] |= 1 << i
            pos_indexes.append(dict(positions))
        inverted[representation] = inv
        position_indexes[representation] = pos_indexes

    def unordered_bits(representation, pattern):
        result = (1 << n) - 1
        for item in set(pattern):
            result &= inverted[representation][item]
        return result

    direct_match_cache = {}

    def ordered_primary_bits(representation, pattern):
        key = (representation, tuple(pattern))
        if key not in direct_match_cache:
            candidates = unordered_bits(representation, pattern)
            result = 0
            for i in bitindices(candidates):
                if bounded_match(
                    pattern,
                    position_indexes[representation][i],
                    slots[i]["original_chain_action_ordinals"],
                    slots[i]["period_elapsed_ticks"],
                ):
                    result |= 1 << i
            direct_match_cache[key] = result
        return direct_match_cache[key]

    def coverage(bits):
        ids = bitindices(bits)
        blocks = [sum(context[i]["time_block"] == b for i in ids) for b in range(1, 5)]
        parents = len({context[i]["parent_id"] for i in ids})
        matches = len({context[i]["match_id"] for i in ids})
        return {
            "chain_count": len(ids),
            "chain_denominator": n,
            "chain_fraction": len(ids) / n,
            "parent_count": parents,
            "common_parent_denominator": parent_denom,
            "common_parent_fraction": parents / parent_denom,
            "match_count": matches,
            "match_denominator": match_denom,
            "match_fraction": matches / match_denom,
            "block_counts": blocks,
            "block_denominators": block_denoms,
            "block_fractions": [a / b for a, b in zip(blocks, block_denoms)],
        }

    data = {}
    for support in selected_supports:
        for representation in ("fine6", "coarse4"):
            for method in ("apriori", "prefixspan"):
                if not eligible(support, (representation,)):
                    continue
                path = (
                    run_dir
                    / method
                    / representation
                    / support_key(support)
                    / ("itemsets.jsonl.gz" if method == "apriori" else "patterns.jsonl.gz")
                )
                sources.append(path)
                data[(support, representation, method)] = rows(path)
    source_hashes = {provenance_name(p): sha(p) for p in sources}
    tests = matcher_tests()

    def measure(row, method):
        return row if method == "apriori" else row["bounded"]["primary"]

    def matches(row, method):
        return measure(row, method)["matched_chain_indices"]

    def qualifying(row, method):
        return method == "apriori" or bool(row["bounded"]["primary"]["frequent"])

    def gate(row, method):
        m = measure(row, method)
        counts = m["block_counts"]
        values = counts.values() if isinstance(counts, dict) else counts
        return m["match_count"] >= 10 and sum(c > 0 for c in values) >= 3

    def rank(row, method):
        m = measure(row, method)
        return (-m["match_count"], -m["chain_count"], -row["length"], tuple(row["token_strings"]))

    def select(support, representation, method):
        full = data[(support, representation, method)]
        qualified = [r for r in full if qualifying(r, method)]
        gated = [r for r in qualified if gate(r, method)]
        groups = defaultdict(list)
        for r in gated:
            groups[tuple(matches(r, method))].append(r)
        representatives, redundancies = [], []
        for support_ids, members in groups.items():
            members.sort(key=lambda r: (-r["length"], rank(r, method)))
            representative = members[0]
            representatives.append(representative)
            if len(members) > 1:
                redundancies.append(
                    {
                        "representative_pattern_id": representative["pattern_id"],
                        "group_pattern_ids": [r["pattern_id"] for r in members],
                        "lengths": [r["length"] for r in members],
                        "token_strings": [r["token_strings"] for r in members],
                        "matched_chain_count": len(support_ids),
                        "meaning": "Identical transaction support; differing orders/multiplicities remain in complete candidate files.",
                    }
                )
        representatives.sort(key=lambda r: rank(r, method))
        selected = representatives[: protocol["display"]["maximum_per_method_per_representation"]]
        stats = {
            "support": support,
            "representation": representation,
            "method": method,
            "support_basis": "unordered same-chain set"
            if method == "apriori"
            else "primary bounded order: gap<=1, span<=20s",
            "all_candidate_count": len(full),
            "qualifying_pattern_count": len(qualified),
            "display_gate_pattern_count": len(gated),
            "redundancy_group_count": len(redundancies),
            "representatives_after_gate_and_redundancy": len(representatives),
            "display_count": len(selected),
            "all_candidate_union": coverage(
                unite(bitset(r["matched_chain_indices"]) for r in full)
            ),
            "full_qualifying_pattern_union": coverage(
                unite(bitset(matches(r, method)) for r in qualified)
            ),
            "display_gate_pattern_union": coverage(
                unite(bitset(matches(r, method)) for r in gated)
            ),
            "equal_budget_display_union": coverage(
                unite(bitset(matches(r, method)) for r in selected)
            ),
            "full_candidate_length_counts": dict(
                sorted(Counter(r["length"] for r in full).items())
            ),
            "qualifying_length_counts": dict(
                sorted(Counter(r["length"] for r in qualified).items())
            ),
        }
        return selected, stats, redundancies

    displays, cell_stats, redundancy_rows = [], [], []
    for view, support, representations in (
        ("fine_primary", sfine, ("fine6",)),
        ("paired_granularity", sfour, ("fine6", "coarse4")),
    ):
        if support is None:
            continue
        for representation in representations:
            for method in ("apriori", "prefixspan"):
                selected, stats, redundancies = select(support, representation, method)
                stats["view"] = view
                cell_stats.append(stats)
                for place, row in enumerate(selected, 1):
                    displays.append(
                        {
                            "view": view,
                            "support": support,
                            "representation": representation,
                            "method": method,
                            "display_rank": place,
                            "constraint": "unordered" if method == "apriori" else "primary",
                            **row,
                        }
                    )
                redundancy_rows.extend(
                    {
                        "view": view,
                        "support": support,
                        "representation": representation,
                        "method": method,
                        **r,
                    }
                    for r in redundancies
                )

    order_summaries, family_summaries = [], []
    for support in selected_supports:
        minimum = int((Decimal(str(support)) * n).to_integral_value(rounding=ROUND_CEILING))
        destination = output_dir / support_key(support)
        for representation in ("fine6", "coarse4"):
            if (support, representation, "prefixspan") not in data:
                continue
            comparisons = []
            for row in data[(support, representation, "prefixspan")]:
                items = row["items"]
                raw_set = unordered_bits(representation, items)
                unordered_count = raw_set.bit_count()
                unconstrained = row["chain_count"]
                primary = row["bounded"]["primary"]["chain_count"]
                assert 0 <= primary <= unconstrained <= unordered_count
                distinct = len(items) == len(set(items))
                projected = [projection[i] for i in items] if representation == "fine6" else items
                projection_distinct = len(projected) == len(set(projected))
                comparisons.append(
                    {
                        "pattern_id": row["pattern_id"],
                        "items": items,
                        "token_strings": row["token_strings"],
                        "length": row["length"],
                        "distinct_tokens": distinct,
                        "coarse_projection": projected,
                        "coarse_projection_distinct": projection_distinct,
                        "clean_within_representation_pair": distinct,
                        "clean_cross_representation_pair": distinct and projection_distinct,
                        "intrinsic_repetition": not distinct,
                        "projection_induced_repetition": distinct and not projection_distinct,
                        "set_chain_count": unordered_count,
                        "unconstrained_order_chain_count": unconstrained,
                        "primary_bounded_chain_count": primary,
                        "chain_denominator": n,
                        "set_support": unordered_count / n,
                        "unconstrained_order_support": unconstrained / n,
                        "primary_bounded_support": primary / n,
                        "primary_frequent": primary >= minimum,
                        "ordered_to_set_ratio": unconstrained / unordered_count
                        if unordered_count
                        else None,
                        "bounded_to_set_ratio": primary / unordered_count
                        if unordered_count
                        else None,
                        "bounded_to_unconstrained_ratio": primary / unconstrained
                        if unconstrained
                        else None,
                        "interpretation": "Retention combines order, multiplicity if present, and timing/gap constraints; it is not a pure order or causal effect.",
                    }
                )
            save_rows(
                destination / f"ordered_unordered_pairs_{representation}.jsonl.gz", comparisons
            )
            order_summaries.append(
                {
                    "support": support,
                    "representation": representation,
                    "candidate_count": len(comparisons),
                    "distinct_token_candidates": sum(r["distinct_tokens"] for r in comparisons),
                    "intrinsic_repetition_candidates": sum(
                        r["intrinsic_repetition"] for r in comparisons
                    ),
                    "projection_induced_repetition_candidates": sum(
                        r["projection_induced_repetition"] for r in comparisons
                    ),
                    "clean_cross_representation_candidates": sum(
                        r["clean_cross_representation_pair"] for r in comparisons
                    ),
                }
            )

        if (support, "coarse4", "apriori") not in data:
            continue
        for method in ("apriori", "prefixspan"):
            fine_rows = data[(support, "fine6", method)]
            coarse_rows = data[(support, "coarse4", method)]

            def sort_items(values):
                return tuple(sorted(set(values), key=lambda x: words[x]))

            coarse_index = {tuple(r["items"]): r for r in coarse_rows}
            main_groups, collapse_groups = defaultdict(list), defaultdict(list)
            for row in fine_rows:
                projected = [projection[i] for i in row["items"]]
                family = sort_items(projected) if method == "apriori" else tuple(projected)
                if method == "apriori" and len(family) < row["length"]:
                    collapse_groups[family].append(row)
                else:
                    main_groups[family].append(row)
            keys = set(coarse_index) | set(main_groups) | set(collapse_groups)
            result_rows = []
            for key in sorted(keys, key=lambda k: (len(k), tuple(words[i] for i in k))):
                coarse_row = coarse_index.get(key)
                direct = (
                    unordered_bits("coarse4", key)
                    if method == "apriori"
                    else ordered_primary_bits("coarse4", key)
                )
                if coarse_row:
                    assert direct == bitset(matches(coarse_row, method)), (
                        method,
                        key,
                        "coarse direct support mismatch",
                    )
                branches = main_groups.get(key, [])
                branch_sets = [bitset(matches(r, method)) for r in branches]
                branch_union = unite(branch_sets)
                assert branch_union & ~direct == 0
                frequent_union = unite(
                    bits for r, bits in zip(branches, branch_sets) if qualifying(r, method)
                )
                counts = Counter(i for b in branch_sets for i in bitindices(b))
                overlap = bitset(i for i, count in counts.items() if count > 1)
                collapsed = collapse_groups.get(key, [])
                collapsed_union = unite(bitset(matches(r, method)) for r in collapsed)
                assert collapsed_union & ~direct == 0
                result_rows.append(
                    {
                        "representation": "fine6_to_coarse4",
                        "method": method,
                        "support": support,
                        "coarse_items": list(key),
                        "coarse_token_strings": [words[i] for i in key],
                        "coarse_length": len(key),
                        "coarse_candidate_pattern_id": coarse_row["pattern_id"]
                        if coarse_row
                        else None,
                        "constraint": "unordered" if method == "apriori" else "primary",
                        "coarse_direct": coverage(direct),
                        "available_same_length_fine_branch_count": len(branches),
                        "fine_branch_pattern_ids": [r["pattern_id"] for r in branches],
                        "fine_branch_count_sum_nonadditive": sum(
                            b.bit_count() for b in branch_sets
                        ),
                        "fine_branch_union": coverage(branch_union),
                        "fine_branch_overlap_at_least_two": coverage(overlap),
                        "fine_frequent_under_constraint_branch_union": coverage(frequent_union),
                        "residual_not_covered_by_available_same_length_fine_branches": coverage(
                            direct & ~branch_union
                        ),
                        "branch_union_fraction_of_direct": branch_union.bit_count()
                        / direct.bit_count()
                        if direct
                        else None,
                        "intrinsic_coarse_repetition": method == "prefixspan"
                        and len(key) != len(set(key)),
                        "projection_collapsed_longer_fine_count": len(collapsed),
                        "projection_collapsed_longer_fine_pattern_ids": [
                            r["pattern_id"] for r in collapsed
                        ],
                        "projection_collapsed_longer_fine_union_diagnostic_only": coverage(
                            collapsed_union
                        ),
                        "residual_caution": "Residual is exact uncovered support, not an exhaustive taxonomy of rare fine refinements; collapsed longer Apriori branches are diagnostic only.",
                    }
                )
            save_rows(destination / f"{method}_fine_coarse_families.jsonl.gz", result_rows)
            family_summaries.append(
                {
                    "support": support,
                    "method": method,
                    "family_count": len(result_rows),
                    "families_with_available_same_length_fine_branches": sum(
                        r["available_same_length_fine_branch_count"] > 0 for r in result_rows
                    ),
                    "families_with_positive_residual": sum(
                        r["residual_not_covered_by_available_same_length_fine_branches"][
                            "chain_count"
                        ]
                        > 0
                        for r in result_rows
                    ),
                    "families_with_collapsed_longer_fine_diagnostics": sum(
                        r["projection_collapsed_longer_fine_count"] > 0 for r in result_rows
                    ),
                    "direct_coarse_primary_support_recomputed": method == "prefixspan",
                }
            )
            print(json.dumps(family_summaries[-1]), flush=True)

    assert source_hashes == {provenance_name(p): sha(p) for p in sources}
    save(
        output_dir / "selected_patterns.json",
        {
            "version": "1.0.0",
            "views": ["fine_primary", "paired_granularity"],
            "rank_rule": protocol["display"]["ranking"],
            "redundancy_rule": protocol["display"]["redundancy"],
            "patterns": displays,
        },
    )
    save_rows(output_dir / "redundant_pattern_groups.jsonl.gz", redundancy_rows)
    save(
        output_dir / "comparison_summary.json",
        {
            "version": "1.0.0",
            "date": "2026-11-25",
            "status": "complete",
            "selected_fine_support": sfine,
            "selected_four_cell_support": sfour,
            "threshold_status": statuses,
            "cell_metrics": cell_stats,
            "order_comparison_summary": order_summaries,
            "family_summary": family_summaries,
            "display_entries_including_views": len(displays),
            "unique_displayed_prefixspan_patterns": len(
                {
                    (r["representation"], r["pattern_id"])
                    for r in displays
                    if r["method"] == "prefixspan"
                }
            ),
            "matcher_self_test": tests,
            "source_hashes": source_hashes,
            "elapsed_seconds": round(time.perf_counter() - started, 6),
            "shuffle_performed": False,
            "outcome_analysis_performed": False,
            "validation_analysis_performed": False,
            "interpretation_limit": "Descriptive candidate enumeration and granularity comparison only; greater support/coverage does not establish tactical quality or superiority.",
        },
    )
    print(
        json.dumps(
            {
                "selected_fine_support": sfine,
                "selected_four_cell_support": sfour,
                "display_entries": len(displays),
                "elapsed_seconds": round(time.perf_counter() - started, 3),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
