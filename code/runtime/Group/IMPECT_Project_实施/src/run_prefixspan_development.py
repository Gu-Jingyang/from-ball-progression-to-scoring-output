#!/usr/bin/env python3
"""Exact PrefixSpan on the immutable development inputs, then bounded matching.

Prefix projection keeps the earliest unconstrained end per chain, which dominates
later ends only for unconstrained subsequence growth. Bounded occurrences are
enumerated independently from all positions; no gap-based Apriori pruning is used.
No shot, xG, goals or validation observations are loaded.
"""

from __future__ import annotations

import bisect
from collections import Counter, defaultdict
from contextlib import contextmanager
from decimal import Decimal, ROUND_CEILING
import gzip
import hashlib
import io
import itertools
import json
from pathlib import Path
import time

BASE = Path(__file__).resolve().parents[1]
INPUT = BASE / "outputs/paired_mining_inputs_v1"
OUT = BASE / "outputs/sequence_development_v1/prefixspan"
CONSTRAINTS = {"primary": (1, 200000), "gap0_span10": (0, 100000), "gap2_span20": (2, 200000)}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


@contextmanager
def writer(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="\n") as text:
                yield lambda value: text.write(
                    json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                    + "\n"
                )


def enumerate_prefixes(sequences, minimum, max_length=4, budget=250000):
    """PrefixSpan with pseudo-projection and sequence-level, not occurrence support."""
    emitted, singleton, nodes = [], {}, 0
    overflow = False

    def grow(prefix, projected):
        nonlocal nodes, overflow
        children = defaultdict(list)
        for chain_index, start in projected:
            seen = set()
            for position in range(start, len(sequences[chain_index])):
                token = sequences[chain_index][position]
                if token not in seen:
                    children[token].append((chain_index, position + 1))
                    seen.add(token)
        for token in sorted(children):
            database = children[token]
            nodes += 1
            if len(database) < minimum:
                continue
            pattern = prefix + (token,)
            if len(pattern) == 1:
                singleton[token] = [chain for chain, _ in database]
            else:
                emitted.append((pattern, [chain for chain, _ in database]))
                if len(emitted) > budget:
                    overflow = True
                    return
            if len(pattern) < max_length:
                grow(pattern, database)
                if overflow:
                    return

    grow((), [(i, 0) for i in range(len(sequences))])
    return (
        emitted,
        singleton,
        {
            "status": "over_budget" if overflow else "complete",
            "result_complete": not overflow,
            "candidate_count": len(emitted),
            "visited_prefix_extensions": nodes,
        },
    )


def bounded_occurrences(sequence, pattern, ordinals, ticks, max_gap=2, max_span_ticks=200000):
    """All feasible position tuples; repeated symbols require different positions."""
    choices = {
        token: [i for i, item in enumerate(sequence) if token == item] for token in set(pattern)
    }
    found = []

    def extend(prefix):
        depth = len(prefix)
        if depth == len(pattern):
            found.append(tuple(prefix))
            return
        positions = choices[pattern[depth]]
        begin = bisect.bisect_right(positions, prefix[-1]) if prefix else 0
        for position in positions[begin:]:
            if prefix:
                if ordinals[position] - ordinals[prefix[-1]] - 1 > max_gap:
                    break
                if ticks[position] - ticks[prefix[0]] > max_span_ticks:
                    break
            extend(prefix + [position])

    extend([])
    return sorted(found, key=lambda p: (p[-1], p[0], p))


def quantiles(values):
    if not values:
        return None
    values = sorted(values)

    def q(fraction):
        ix = (len(values) - 1) * fraction
        lo = int(ix)
        hi = min(lo + 1, len(values) - 1)
        return values[lo] * (hi - ix) + values[hi] * (ix - lo) if hi != lo else values[lo]

    return {"min": values[0], "q25": q(0.25), "median": q(0.5), "q75": q(0.75), "max": values[-1]}


def support_record(indices, contexts, ids, denominators):
    block_counts = Counter(str(contexts[i]["time_block"]) for i in indices)
    matches = {contexts[i]["match_id"] for i in indices}
    parents = {contexts[i]["parent_id"] for i in indices}
    return {
        "chain_count": len(indices),
        "chain_support": len(indices) / len(ids),
        "matched_chain_indices": indices,
        "matched_transaction_ids": [ids[i] for i in indices],
        "parent_count": len(parents),
        "parent_denominator": len({c["parent_id"] for c in contexts}),
        "match_count": len(matches),
        "match_denominator": 216,
        "block_counts": {str(b): block_counts[str(b)] for b in range(1, 5)},
        "block_denominators": denominators,
        "block_supports": {
            str(b): block_counts[str(b)] / denominators[str(b)] for b in range(1, 5)
        },
        "display_gate_eligible": len(matches) >= 10 and len(block_counts) >= 3,
    }


def tests():
    # An independent combination oracle tests growth, duplicates and all three bounds.
    checks = 0
    for n in range(1, 6):
        for sequence in itertools.product("AB", repeat=n):
            patterns = {
                tuple(sequence[p] for p in positions)
                for length in range(2, min(4, n) + 1)
                for positions in itertools.combinations(range(n), length)
            }
            actual, _, state = enumerate_prefixes([sequence], 1)
            assert state["result_complete"] and {p for p, _ in actual} == patterns
            checks += 1
            for pattern in patterns:
                ticks = [i * 50000 for i in range(n)]
                ordinals = list(range(1, n + 1))
                for gap, span in CONSTRAINTS.values():
                    expected = [
                        p
                        for p in itertools.combinations(range(n), len(pattern))
                        if tuple(sequence[i] for i in p) == pattern
                        and all(ordinals[b] - ordinals[a] - 1 <= gap for a, b in zip(p, p[1:]))
                        and ticks[p[-1]] - ticks[p[0]] <= span
                    ]
                    actual_occ = bounded_occurrences(sequence, pattern, ordinals, ticks, gap, span)
                    assert set(actual_occ) == set(expected)
                    checks += 1
    _, _, cap = enumerate_prefixes([tuple("ABCD")], 1, budget=2)
    assert cap["status"] == "over_budget" and cap["candidate_count"] == 3
    # Non-monotone gap counterexample and first-start greedy trap.
    assert bounded_occurrences("AXB", tuple("AXB"), [1, 2, 3], [0, 1, 2], 0, 20)
    assert not bounded_occurrences("AXB", tuple("AB"), [1, 2, 3], [0, 1, 2], 0, 20)
    assert bounded_occurrences("AAB", tuple("AB"), [1, 2, 3], [0, 1, 2], 0, 20) == [(1, 2)]
    return {"checks": checks + 4, "errors": 0, "status": "passed"}


def main(input_dir: Path = INPUT, output_dir: Path = OUT):
    started = time.time()
    config = load(BASE / "configs/paired_mining_comparison_v1.json")
    ids = load(input_dir / "input_unit_manifest.json")["ordered_transaction_ids"]
    contexts = read_rows(input_dir / "common_context.jsonl.gz")
    slots = read_rows(input_dir / "common_action_slots.jsonl.gz")
    vocabulary = load(input_dir / "vocabulary_snapshot.json")
    assert ids == [r["transaction_id"] for r in contexts] == [r["transaction_id"] for r in slots]
    denominators = dict(Counter(str(c["time_block"]) for c in contexts))
    parent_denominator = len({c["parent_id"] for c in contexts})
    test_result = tests()
    cells = []
    for representation, vocab_key in [("fine6", "fine"), ("coarse4", "coarse")]:
        data = read_rows(input_dir / representation / "prefixspan_sequences.jsonl.gz")
        assert [r["transaction_id"] for r in data] == ids
        sequences = [r["sequence"] for r in data]
        words = {r["token_id"]: r["token"] for r in vocabulary[vocab_key]}
        # Compute the constant denominator once rather than scanning contexts per pattern.
        fast_contexts = contexts
        for support in config["candidate_grid"]["support"]:
            cell_start = time.time()
            minimum = int(
                (Decimal(str(support)) * len(ids)).to_integral_value(rounding=ROUND_CEILING)
            )
            tag = {0.005: "s005", 0.01: "s010", 0.02: "s020"}[support]
            target = output_dir / representation / tag
            patterns, singles, state = enumerate_prefixes(
                sequences,
                minimum,
                budget=config["candidate_grid"]["budget"][
                    "maximum_emitted_frequent_patterns_per_cell"
                ],
            )
            summary = dict(
                state,
                representation=representation,
                method="prefixspan",
                support_threshold=support,
                minimum_chain_count=minimum,
                chain_denominator=len(ids),
                parent_denominator=parent_denominator,
                match_denominator=216,
                block_denominators=denominators,
                count_by_length=dict(Counter(str(len(p)) for p, _ in patterns)),
                candidate_budget=250000,
                enumeration="unconstrained_prefix_projection_before_bounded_matching",
            )
            if not state["result_complete"]:
                save(target / "summary.json", summary)
                cells.append(summary)
                print(representation, support, state, flush=True)
                continue
            union = set()
            bounded_union = {key: set() for key in CONSTRAINTS}
            bounded_counts = Counter()
            repeated = Counter()
            with (
                writer(target / "patterns.jsonl.gz") as emit,
                writer(target / "occurrences.jsonl.gz") as emit_occ,
            ):
                for pattern, indices in patterns:
                    identity = hashlib.sha256(
                        json.dumps([representation, list(pattern)], separators=(",", ":")).encode()
                    ).hexdigest()[:16]
                    pid = f"{representation}:PS:{identity}"

                    # Small metadata helper avoids repeatedly calculating the constant parent denominator.
                    def rec(matched):
                        counts = Counter(str(contexts[i]["time_block"]) for i in matched)
                        return {
                            "chain_count": len(matched),
                            "chain_support": len(matched) / len(ids),
                            "matched_chain_indices": matched,
                            "matched_transaction_ids": [ids[i] for i in matched],
                            "parent_count": len({contexts[i]["parent_id"] for i in matched}),
                            "parent_denominator": parent_denominator,
                            "match_count": len({contexts[i]["match_id"] for i in matched}),
                            "match_denominator": 216,
                            "block_counts": {str(b): counts[str(b)] for b in range(1, 5)},
                            "block_denominators": denominators,
                            "block_supports": {
                                str(b): counts[str(b)] / denominators[str(b)] for b in range(1, 5)
                            },
                            "display_gate_eligible": len({contexts[i]["match_id"] for i in matched})
                            >= 10
                            and len(counts) >= 3,
                        }

                    row = dict(
                        pattern_id=pid,
                        representation=representation,
                        method="prefixspan",
                        support_threshold=support,
                        items=list(pattern),
                        token_strings=[words[t] for t in pattern],
                        length=len(pattern),
                        distinct_tokens=len(set(pattern)) == len(pattern),
                        **rec(indices),
                    )
                    matched = {key: [] for key in CONSTRAINTS}
                    spans = {key: [] for key in CONSTRAINTS}
                    gaps = {key: [] for key in CONSTRAINTS}
                    num_occ = Counter()
                    for chain in indices:
                        slot = slots[chain]
                        ordinals, ticks = (
                            slot["original_chain_action_ordinals"],
                            slot["period_elapsed_ticks"],
                        )
                        tuples = bounded_occurrences(sequences[chain], pattern, ordinals, ticks)
                        if not tuples:
                            continue
                        # Widest-bound tuples plus immutable slots losslessly reconstruct all three constraints.
                        emit_occ(
                            {
                                "pattern_id": pid,
                                "chain_index": chain,
                                "positions_zero_based": tuples,
                            }
                        )
                        for key, (gap, span) in CONSTRAINTS.items():
                            admissible = [
                                p
                                for p in tuples
                                if ticks[p[-1]] - ticks[p[0]] <= span
                                and all(
                                    ordinals[b] - ordinals[a] - 1 <= gap for a, b in zip(p, p[1:])
                                )
                            ]
                            if admissible:
                                matched[key].append(chain)
                                num_occ[key] += len(admissible)
                                spans[key].extend(
                                    (ticks[p[-1]] - ticks[p[0]]) / 10000 for p in admissible
                                )
                                gaps[key].extend(
                                    ordinals[b] - ordinals[a] - 1
                                    for p in admissible
                                    for a, b in zip(p, p[1:])
                                )
                    row["bounded"] = {}
                    for key, (gap, span) in CONSTRAINTS.items():
                        frequency = len(matched[key]) >= minimum
                        row["bounded"][key] = dict(
                            rec(matched[key]),
                            frequent=frequency,
                            max_intervening_progression_actions=gap,
                            max_span_seconds=span / 10000,
                            occurrence_count=num_occ[key],
                            observed_occurrence_span_seconds=quantiles(spans[key]),
                            observed_intervening_actions=quantiles(gaps[key]),
                        )
                        if frequency:
                            bounded_counts[key] += 1
                            bounded_union[key].update(matched[key])
                            repeated[key] += not row["distinct_tokens"]
                    emit(row)
                    union.update(indices)
            summary.update(
                bounded_frequent_counts=dict(bounded_counts),
                bounded_repeated_frequent_counts=dict(repeated),
                unconstrained_repeated_count=sum(len(set(p)) < len(p) for p, _ in patterns),
                union_unconstrained=rec(sorted(union)),
                union_bounded={key: rec(sorted(values)) for key, values in bounded_union.items()},
                occurrence_schema="Widest gap2/span20 all position tuples in occurrences.jsonl.gz; filter using frozen slots for narrower constraints. First completion: minimum (ending raw index, starting ordinal, full ordinal tuple).",
                seconds=round(time.time() - cell_start, 3),
            )
            save(target / "summary.json", summary)
            cells.append(summary)
            print(
                f"{representation} {tag}: {len(patterns)} unconstrained; bounded {dict(bounded_counts)}; {summary['seconds']}s",
                flush=True,
            )
    save(
        output_dir / "prefixspan_run_summary.json",
        {
            "status": "complete"
            if all(c["result_complete"] for c in cells)
            else "grid_contains_overflow",
            "cells": cells,
            "test_result": test_result,
            "seconds": round(time.time() - started, 3),
            "uses_outcomes": False,
            "validation_read": False,
            "segmentation_changed": False,
            "input_freeze_sha256": hashlib.sha256(
                (input_dir / "paired_input_freeze_v1.json").read_bytes()
            ).hexdigest(),
        },
    )


if __name__ == "__main__":
    main()
