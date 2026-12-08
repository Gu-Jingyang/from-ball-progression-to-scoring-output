#!/usr/bin/env python3
"""Exact development Apriori, using only the frozen paired token-set inputs.

The generation step is standard levelwise prefix join plus all-subset pruning;
Python integer bitsets supply transaction support.  Empty and singleton
transactions remain in the denominator.  No outcomes or validation data are read.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import itertools
import json
import random
import time
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

from build_paired_mining_inputs import provenance_name

BASE = Path(__file__).resolve().parents[1]
IN = BASE / "outputs/paired_mining_inputs_v1"
OUT = BASE / "outputs/sequence_development_v1/apriori"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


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


def indices(bits):
    output = []
    while bits:
        low = bits & -bits
        output.append(low.bit_length() - 1)
        bits ^= low
    return output


def vertical(transactions, universe):
    by_item = {item: 0 for item in universe}
    for i, transaction in enumerate(transactions):
        bit = 1 << i
        for item in transaction:
            by_item[item] |= bit
    return by_item


def apriori(by_item, minimum, max_length=4, budget=250000):
    """Return every frequent length-2..K itemset, or a labelled cap+1 prefix."""
    previous = {(i,): bits for i, bits in by_item.items() if bits.bit_count() >= minimum}
    emitted = {}
    generation = []
    for length in range(2, max_length + 1):
        candidates = 0
        frequent_this_level = {}
        groups = defaultdict(list)
        for key in sorted(previous):
            groups[key[:-1]].append(key)
        for prefix in sorted(groups):
            group = groups[prefix]
            for left_index, left in enumerate(group):
                for right in group[left_index + 1 :]:
                    candidate = left + (right[-1],)
                    # Full standard Apriori downward-closure pruning.
                    if any(
                        candidate[:i] + candidate[i + 1 :] not in previous for i in range(length)
                    ):
                        continue
                    candidates += 1
                    bits = previous[left] & previous[right]
                    if bits.bit_count() < minimum:
                        continue
                    frequent_this_level[candidate] = bits
                    emitted[candidate] = bits
                    if len(emitted) == budget + 1:
                        generation.append(
                            {
                                "length": length,
                                "tested_candidates": candidates,
                                "frequent_count": len(frequent_this_level),
                                "level_complete": False,
                            }
                        )
                        return {
                            "status": "over_budget",
                            "patterns": emitted,
                            "levels": generation,
                            "discovered_frequent_count": len(emitted),
                            "candidate_budget": budget,
                        }
        generation.append(
            {
                "length": length,
                "tested_candidates": candidates,
                "frequent_count": len(frequent_this_level),
                "level_complete": True,
            }
        )
        previous = frequent_this_level
    return {
        "status": "complete",
        "patterns": emitted,
        "levels": generation,
        "discovered_frequent_count": len(emitted),
        "candidate_budget": budget,
    }


def self_test():
    checks = 0
    examples = [
        [(), (0,), (0, 1), (0, 1, 2), (1, 2), (0, 2)],
        [(), (), (0,), (0,)],
        [(0, 1, 2, 3), (0, 1, 2, 3), (), (3,)],
    ]
    rng = random.Random(20261125)
    examples.extend(
        [tuple(i for i in range(7) if rng.random() < 0.5) for _ in range(12)] for _ in range(20)
    )
    for transactions in examples:
        universe = sorted(set(itertools.chain.from_iterable(transactions)))
        inverted = vertical(transactions, universe)
        for minimum in range(1, min(5, len(transactions) + 1)):
            actual = apriori(inverted, minimum)["patterns"]
            expected = {}
            for length in range(2, 5):
                for itemset in itertools.combinations(universe, length):
                    ids = [i for i, row in enumerate(transactions) if set(itemset) <= set(row)]
                    if len(ids) >= minimum:
                        expected[itemset] = sum(1 << i for i in ids)
            assert actual == expected
            checks += 1
    over = apriori(vertical([(0, 1, 2, 3)], range(4)), 1, budget=2)
    assert over["status"] == "over_budget" and len(over["patterns"]) == 3
    checks += 1
    return {
        "status": "PASS",
        "exhaustive_toy_comparisons": checks - 1,
        "overflow_check": "PASS",
        "total_checks": checks,
        "meaning": "Exact itemset identities and bitsets versus brute-force combinations, including empty/single rows.",
    }


def main(input_dir: Path = IN, output_dir: Path = OUT):
    started = time.perf_counter()
    protocol_path = BASE / "configs/paired_mining_comparison_v1.json"
    protocol = load(protocol_path)
    assert protocol["scope"]["common_transactions"] == 16759
    assert protocol["candidate_grid"]["emitted_pattern_lengths"] == [2, 3, 4]
    assert protocol["candidate_grid"]["apriori"]["minimum_rule_confidence"] == 0.5
    tests = self_test()
    contexts = read_rows(input_dir / "common_context.jsonl.gz")
    vocab = load(input_dir / "vocabulary_snapshot.json")
    total = len(contexts)
    assert total == 16759
    assert len({r["transaction_id"] for r in contexts}) == total
    assert len({r["match_id"] for r in contexts}) == 216
    block_denominators = [sum(r["time_block"] == b for r in contexts) for b in range(1, 5)]
    source_paths = [
        Path(__file__),
        protocol_path,
        input_dir / "paired_input_freeze_v1.json",
        input_dir / "vocabulary_snapshot.json",
        input_dir / "common_context.jsonl.gz",
        input_dir / "fine6/apriori_transactions.jsonl.gz",
        input_dir / "coarse4/apriori_transactions.jsonl.gz",
    ]
    source_hashes = {provenance_name(p): sha(p) for p in source_paths}
    output_dir.mkdir(parents=True, exist_ok=True)
    save(output_dir / "self_test.json", tests)
    unit_summary = []

    for representation, vocab_key in [("fine6", "fine"), ("coarse4", "coarse")]:
        raw_vocab = sorted(vocab[vocab_key], key=lambda r: r["token"])
        id_to_rank = {r["token_id"]: i for i, r in enumerate(raw_vocab)}
        transactions = read_rows(input_dir / representation / "apriori_transactions.jsonl.gz")
        assert [r["transaction_id"] for r in transactions] == [
            r["transaction_id"] for r in contexts
        ]
        assert sum(not r["items"] for r in transactions) == 694
        encoded = [tuple(sorted(id_to_rank[item] for item in r["items"])) for r in transactions]
        inverted = vertical(encoded, range(len(raw_vocab)))
        tid_names = [r["transaction_id"] for r in transactions]

        def describe(itemset, bits, minimum, support):
            ids = indices(bits)
            block_counts = [sum(contexts[i]["time_block"] == b for i in ids) for b in range(1, 5)]
            words = [raw_vocab[i]["token"] for i in itemset]
            token_ids = [raw_vocab[i]["token_id"] for i in itemset]
            pattern_hash = hashlib.sha256(
                json.dumps(
                    [representation, "apriori", words], separators=(",", ":"), ensure_ascii=False
                ).encode()
            ).hexdigest()[:16]
            return {
                "pattern_id": f"AP_{representation}_{pattern_hash}",
                "representation": representation,
                "method": "apriori",
                "support_threshold": support,
                "minimum_chain_count": minimum,
                "items": token_ids,
                "token_strings": words,
                "length": len(itemset),
                "chain_count": len(ids),
                "chain_denominator": total,
                "chain_support": len(ids) / total,
                "matched_chain_indices": ids,
                "matched_transaction_ids": [tid_names[i] for i in ids],
                "parent_count": len({contexts[i]["parent_id"] for i in ids}),
                "match_count": len({contexts[i]["match_id"] for i in ids}),
                "block_counts": block_counts,
                "block_denominators": block_denominators,
                "block_supports": [n / d for n, d in zip(block_counts, block_denominators)],
                "blocks_with_matches": sum(n > 0 for n in block_counts),
                "display_gate_eligible": len({contexts[i]["match_id"] for i in ids}) >= 10
                and sum(n > 0 for n in block_counts) >= 3,
            }

        for support in protocol["candidate_grid"]["support"]:
            begin = time.perf_counter()
            minimum = int((Decimal(str(support)) * total).to_integral_value(rounding=ROUND_CEILING))
            target = output_dir / representation / f"s{int(Decimal(str(support)) * 1000):03d}"
            result = apriori(
                inverted,
                minimum,
                max_length=protocol["candidate_grid"]["apriori"]["max_itemset_size"],
                budget=protocol["candidate_grid"]["budget"][
                    "maximum_emitted_frequent_patterns_per_cell"
                ],
            )
            ordered = sorted(result["patterns"])
            all_rows = [describe(key, result["patterns"][key], minimum, support) for key in ordered]
            singletons = [
                describe((item,), bits, minimum, support) for item, bits in inverted.items()
            ]
            for row in singletons:
                row["passes_support_threshold"] = row["chain_count"] >= minimum
            save_rows(target / "singletons.jsonl.gz", singletons)
            # Incomplete output is explicitly diagnostic and never a full/ranked result.
            itemset_name = (
                "itemsets.jsonl.gz"
                if result["status"] == "complete"
                else "partial_itemsets_diagnostic.jsonl.gz"
            )
            save_rows(target / itemset_name, all_rows)
            rule_rows = []
            if result["status"] == "complete":
                support_count = {(item,): bits.bit_count() for item, bits in inverted.items()}
                support_count.update(
                    {key: bits.bit_count() for key, bits in result["patterns"].items()}
                )
                for key, row in zip(ordered, all_rows):
                    numerator = row["chain_count"]
                    for left_length in range(1, len(key)):
                        for left in itertools.combinations(key, left_length):
                            right = tuple(i for i in key if i not in left)
                            denominator = support_count[left]
                            right_count = support_count[right]
                            if 2 * numerator < denominator:
                                continue
                            rule_rows.append(
                                {
                                    "itemset_pattern_id": row["pattern_id"],
                                    "representation": representation,
                                    "antecedent": [raw_vocab[i]["token_id"] for i in left],
                                    "consequent": [raw_vocab[i]["token_id"] for i in right],
                                    "antecedent_strings": [raw_vocab[i]["token"] for i in left],
                                    "consequent_strings": [raw_vocab[i]["token"] for i in right],
                                    "joint_chain_count": numerator,
                                    "antecedent_chain_count": denominator,
                                    "consequent_chain_count": right_count,
                                    "chain_denominator": total,
                                    "support": numerator / total,
                                    "confidence": numerator / denominator,
                                    "lift": numerator * total / (denominator * right_count),
                                    "semantics": "same-chain unordered association, not temporal or causal",
                                }
                            )
                save_rows(target / "rules.jsonl.gz", rule_rows)
            union = 0
            for bits in result["patterns"].values():
                union |= bits
            summary = {
                "representation": representation,
                "method": "apriori",
                "support_threshold": support,
                "minimum_chain_count": minimum,
                "chain_denominator": total,
                "status": result["status"],
                "result_complete": result["status"] == "complete",
                "levels": result["levels"],
                "frequent_itemsets_length_2_to_4": len(all_rows),
                "candidate_budget": result["candidate_budget"],
                "frequent_singletons": sum(r["passes_support_threshold"] for r in singletons),
                "all_dictionary_singletons_saved": len(singletons),
                "rules_confidence_at_least_half": len(rule_rows)
                if result["status"] == "complete"
                else None,
                "full_pattern_union_chain_count": union.bit_count()
                if result["status"] == "complete"
                else None,
                "full_pattern_union_chain_coverage": union.bit_count() / total
                if result["status"] == "complete"
                else None,
                "block_denominators": block_denominators,
                "parent_denominator": len({r["parent_id"] for r in contexts}),
                "match_denominator": 216,
                "length_counts": dict(sorted(Counter(r["length"] for r in all_rows).items())),
                "elapsed_seconds": round(time.perf_counter() - begin, 6),
                "selection_status": "unselected; root combines all four cells before fixing S_fine/S_four",
                "files": {
                    "itemsets": itemset_name,
                    "singletons": "singletons.jsonl.gz",
                    "rules": "rules.jsonl.gz" if result["status"] == "complete" else None,
                },
            }
            save(target / "summary.json", summary)
            unit_summary.append(summary)
            print(
                json.dumps(
                    {
                        k: summary[k]
                        for k in [
                            "representation",
                            "support_threshold",
                            "status",
                            "frequent_itemsets_length_2_to_4",
                            "rules_confidence_at_least_half",
                            "elapsed_seconds",
                        ]
                    }
                ),
                flush=True,
            )

    # Verify every source remains unchanged after execution.
    assert source_hashes == {provenance_name(p): sha(p) for p in source_paths}
    save(
        output_dir / "apriori_run_summary.json",
        {
            "version": "1.0.0",
            "date": "2026-11-25",
            "status": "completed",
            "algorithm": "standard Apriori prefix join + all-subset prune; vertical Python integer bitset support",
            "source_hashes": source_hashes,
            "self_test": tests,
            "units": unit_summary,
            "thresholds_selected": False,
            "validation_or_outcomes_read": False,
            "elapsed_seconds": round(time.perf_counter() - started, 6),
        },
    )


if __name__ == "__main__":
    main()
