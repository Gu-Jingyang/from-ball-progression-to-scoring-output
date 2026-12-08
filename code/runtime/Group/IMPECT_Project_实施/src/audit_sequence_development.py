#!/usr/bin/env python3
"""Independent audit for the frozen paired itemset / sequence experiment.

Only standard-library data readers and independent reference algorithms live here.
This module deliberately never imports the production miners or matchers.  The
prepare phase is useful before mining: it tests exact boundary semantics and
reconciles immutable source inputs.  Result checks are added against the exported
production schema rather than interpreting incomplete files as zero findings.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_CEILING
import gzip
import hashlib
import importlib.util
from itertools import combinations, product
import json
from pathlib import Path
import sys
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs/paired_mining_inputs_v1"
OUTPUT = ROOT / "outputs/sequence_development_v1/audit"
CONFIG = ROOT / "configs/paired_mining_comparison_v1.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows_read(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class Audit:
    def __init__(self):
        self.checks = 0
        self.errors = []
        self.sections = {}

    def check(self, condition, label, detail=None):
        self.checks += 1
        if not condition:
            self.errors.append({"check": label, "detail": detail})

    def equal(self, actual, expected, label):
        self.check(actual == expected, label, {"actual": actual, "expected": expected})


def brute_occurrences(
    sequence, pattern, ordinals=None, ticks=None, max_gap=None, max_span_ticks=None
):
    """Cartesian enumeration, used as a deliberately simple small-case oracle.

    Positions cannot be reused for repeated tokens.  Gap is expressed in the
    original progression ordinals; clock differences are integer ticks.  The
    inclusive comparisons match the contract without relying on float time.
    """
    sequence, pattern = tuple(sequence), tuple(pattern)
    if not pattern:
        return []
    ordinals = tuple(range(1, len(sequence) + 1)) if ordinals is None else tuple(ordinals)
    ticks = tuple(range(len(sequence))) if ticks is None else tuple(ticks)
    if not (len(sequence) == len(ordinals) == len(ticks)):
        raise ValueError("sequence, ordinals and ticks must have equal length")
    positions = [
        tuple(i for i, value in enumerate(sequence) if value == token) for token in pattern
    ]
    if any(not choice for choice in positions):
        return []
    answer = []
    for candidate in product(*positions):
        if any(left >= right for left, right in zip(candidate, candidate[1:])):
            continue
        if max_gap is not None and any(
            ordinals[right] - ordinals[left] - 1 > max_gap
            for left, right in zip(candidate, candidate[1:])
        ):
            continue
        if (
            max_span_ticks is not None
            and ticks[candidate[-1]] - ticks[candidate[0]] > max_span_ticks
        ):
            continue
        answer.append(tuple(candidate))
    return sorted(answer, key=lambda pos: (pos[-1], pos[0], pos))


def reference_occurrences(
    sequence, pattern, ordinals=None, ticks=None, max_gap=None, max_span_ticks=None
):
    """Independent depth-wise state expansion for real data occurrence checks.

    This starts from every matching first action and keeps every feasible index
    tuple.  It does not greedily keep only the first occurrence or use bounded
    subsequence anti-monotonicity.  The brute oracle verifies this implementation
    exhaustively on small alphabets below.
    """
    sequence, pattern = tuple(sequence), tuple(pattern)
    if not pattern:
        return []
    ordinals = tuple(range(1, len(sequence) + 1)) if ordinals is None else tuple(ordinals)
    ticks = tuple(range(len(sequence))) if ticks is None else tuple(ticks)
    if not (len(sequence) == len(ordinals) == len(ticks)):
        raise ValueError("sequence, ordinals and ticks must have equal length")
    choices = {
        value: [i for i, token in enumerate(sequence) if token == value] for value in set(pattern)
    }
    states = [(i,) for i in choices.get(pattern[0], [])]
    for token in pattern[1:]:
        extended = []
        for state in states:
            for at in choices.get(token, []):
                if at <= state[-1]:
                    continue
                if max_gap is not None and ordinals[at] - ordinals[state[-1]] - 1 > max_gap:
                    continue
                if max_span_ticks is not None and ticks[at] - ticks[state[0]] > max_span_ticks:
                    continue
                extended.append(state + (at,))
        states = extended
    return sorted(states, key=lambda pos: (pos[-1], pos[0], pos))


def simple_subsequence(sequence, pattern):
    at = 0
    for token in sequence:
        if token == pattern[at]:
            at += 1
            if at == len(pattern):
                return True
    return False


def prepare_selftests(audit: Audit):
    cases = [
        {"name": "empty_chain", "seq": [], "pat": ["A", "B"], "expected": []},
        {"name": "single_chain", "seq": ["A"], "pat": ["A", "A"], "expected": []},
        {
            "name": "repeat_cannot_reuse_position",
            "seq": ["A", "B", "A"],
            "pat": ["A", "A"],
            "expected": [(0, 2)],
        },
        {
            "name": "repeat_keeps_all_occurrences",
            "seq": ["A", "A", "A"],
            "pat": ["A", "A"],
            "expected": [(0, 1), (0, 2), (1, 2)],
        },
        {
            "name": "gap_inclusive",
            "seq": ["A", "X", "B"],
            "pat": ["A", "B"],
            "max_gap": 1,
            "expected": [(0, 2)],
        },
        {
            "name": "gap_one_too_large",
            "seq": ["A", "X", "X", "B"],
            "pat": ["A", "B"],
            "max_gap": 1,
            "expected": [],
        },
        {
            "name": "original_ordinal_not_compacted",
            "seq": ["A", "B"],
            "pat": ["A", "B"],
            "ordinals": [4, 7],
            "max_gap": 1,
            "expected": [],
        },
        {
            "name": "initial_ordinal_offset_irrelevant",
            "seq": ["A", "B"],
            "pat": ["A", "B"],
            "ordinals": [21, 22],
            "max_gap": 0,
            "expected": [(0, 1)],
        },
        {
            "name": "span_exactly_twenty_seconds",
            "seq": ["A", "B"],
            "pat": ["A", "B"],
            "ticks": [123, 200123],
            "max_span_ticks": 200000,
            "expected": [(0, 1)],
        },
        {
            "name": "span_one_tick_too_long",
            "seq": ["A", "B"],
            "pat": ["A", "B"],
            "ticks": [123, 200124],
            "max_span_ticks": 200000,
            "expected": [],
        },
        {
            "name": "same_timestamp_retains_source_order",
            "seq": ["B", "A"],
            "pat": ["B", "A"],
            "ticks": [25, 25],
            "max_span_ticks": 0,
            "expected": [(0, 1)],
        },
        {
            "name": "same_timestamp_cannot_reverse",
            "seq": ["B", "A"],
            "pat": ["A", "B"],
            "ticks": [25, 25],
            "max_span_ticks": 0,
            "expected": [],
        },
        {
            "name": "no_greedy_first_A_failure",
            "seq": ["A", "X", "A", "B"],
            "pat": ["A", "B"],
            "max_gap": 0,
            "expected": [(2, 3)],
        },
        {
            "name": "three_step_span_from_first",
            "seq": ["A", "B", "C"],
            "pat": ["A", "B", "C"],
            "ticks": [0, 150000, 300000],
            "max_span_ticks": 200000,
            "expected": [],
        },
    ]
    exported = []
    for case in cases:
        kwargs = {
            key: case[key]
            for key in ("ordinals", "ticks", "max_gap", "max_span_ticks")
            if key in case
        }
        expected = sorted(case["expected"], key=lambda pos: (pos[-1], pos[0], pos))
        brute = brute_occurrences(case["seq"], case["pat"], **kwargs)
        fast = reference_occurrences(case["seq"], case["pat"], **kwargs)
        audit.equal(brute, expected, "fixture_brute_" + case["name"])
        audit.equal(fast, expected, "fixture_reference_" + case["name"])
        exported.append({**case, "actual": brute})
    # Gap-bounded support is NOT anti-monotone under arbitrary subsequences.
    larger = reference_occurrences(["A", "X", "B"], ["A", "X", "B"], max_gap=0)
    smaller = reference_occurrences(["A", "X", "B"], ["A", "B"], max_gap=0)
    audit.check(bool(larger) and not smaller, "bounded_arbitrary_subsequence_non_antimonotonic")
    # Exhaustive independent implementation equivalence on all binary strings up
    # to length five, repeated-token patterns to length four and nine constraints.
    exhaustive = 0
    for n in range(6):
        for seq in product("AB", repeat=n):
            ticks = [i * i for i in range(n)]
            for size in (2, 3, 4):
                for pattern in product("AB", repeat=size):
                    for gap, span in (
                        (None, None),
                        (0, None),
                        (1, None),
                        (2, None),
                        (None, 4),
                        (0, 4),
                        (1, 4),
                        (2, 4),
                        (1, 0),
                    ):
                        expected = brute_occurrences(
                            seq, pattern, ticks=ticks, max_gap=gap, max_span_ticks=span
                        )
                        actual = reference_occurrences(
                            seq, pattern, ticks=ticks, max_gap=gap, max_span_ticks=span
                        )
                        audit.equal(actual, expected, "exhaustive_reference_oracle")
                        exhaustive += 1
    audit.sections["matcher_reference"] = {
        "fixed_cases": len(cases),
        "exhaustive_cases": exhaustive,
        "gap_antimonotonicity_counterexample": {
            "sequence": ["A", "X", "B"],
            "max_gap": 0,
            "A_X_B_occurrences": larger,
            "A_B_occurrences": smaller,
        },
        "case_file": "matcher_boundary_cases.json",
    }
    return exported


def load_inputs(audit: Audit):
    frozen = json_read(INPUT / "paired_input_freeze_v1.json")
    config = json_read(CONFIG)
    audit.equal(
        digest(CONFIG), frozen["comparison_protocol_sha256"], "frozen_comparison_contract_hash"
    )
    for info in frozen["input_files"]:
        audit.equal(
            digest(INPUT / info["path_from_output"]),
            info["sha256"],
            "frozen_input_hash_" + info["path_from_output"],
        )
    immutable_names = {
        "common_action_slots.jsonl.gz",
        "common_context.jsonl.gz",
        "fine_to_coarse_map.json",
        "vocabulary_snapshot.json",
        "development_blocks.json",
        "input_unit_manifest.json",
    }
    for info in frozen["artifacts"]:
        path = ROOT.parent / info["path_from_group"]
        if path.name in immutable_names:
            audit.equal(digest(path), info["sha256"], "frozen_sidecar_hash_" + path.name)
    sequences = {
        rep: rows_read(INPUT / rep / "prefixspan_sequences.jsonl.gz")
        for rep in ("fine6", "coarse4")
    }
    sets = {rep: rows_read(INPUT / rep / "apriori_transactions.jsonl.gz") for rep in sequences}
    slots = rows_read(INPUT / "common_action_slots.jsonl.gz")
    context = rows_read(INPUT / "common_context.jsonl.gz")
    ids = [row["transaction_id"] for row in sequences["fine6"]]
    audit.equal(len(ids), 16759, "common_denominator")
    audit.equal(len(set(ids)), 16759, "common_unique_ids")
    audit.equal(
        sum(len(row["sequence"]) for row in sequences["fine6"]), 70656, "common_action_count"
    )
    audit.equal(
        sum(not row["sequence"] for row in sequences["fine6"]), 694, "empty_chains_retained"
    )
    audit.equal(
        sum(len(row["sequence"]) == 1 for row in sequences["fine6"]), 5281, "single_chains_retained"
    )
    for rep in sequences:
        audit.equal([row["transaction_id"] for row in sequences[rep]], ids, rep + "_sequence_ids")
        audit.equal([row["transaction_id"] for row in sets[rep]], ids, rep + "_set_ids")
    audit.equal([row["transaction_id"] for row in slots], ids, "slot_ids")
    audit.equal([row["transaction_id"] for row in context], ids, "context_ids")
    audit.equal(len({row["match_id"] for row in context}), 216, "development_matches")
    audit.equal(len({row["parent_id"] for row in context}), 15036, "common_parent_denominator")
    audit.equal(
        config["candidate_grid"]["minimum_chain_counts"],
        [
            int((Decimal(str(value)) * Decimal(len(ids))).to_integral_value(rounding=ROUND_CEILING))
            for value in config["candidate_grid"]["support"]
        ],
        "exact_support_cutoffs",
    )
    vocab = json_read(INPUT / "vocabulary_snapshot.json")
    raw = {
        "fine6": {row["token_id"]: row["token"] for row in vocab["fine"]},
        "coarse4": {row["token_id"]: row["token"] for row in vocab["coarse"]},
    }
    projection = {
        token: next(
            coarse
            for coarse, word in raw["coarse4"].items()
            if word == "|".join(rawword.split("|")[i] for i in (0, 1, 3, 5))
        )
        for token, rawword in raw["fine6"].items()
    }
    for i, txid in enumerate(ids):
        fine = sequences["fine6"][i]["sequence"]
        coarse = sequences["coarse4"][i]["sequence"]
        audit.equal([projection[token] for token in fine], coarse, "per_position_projection")
        for rep in sequences:
            audit.equal(
                sorted(set(sequences[rep][i]["sequence"])), sets[rep][i]["items"], "set_projection"
            )
        audit.equal(len(slots[i]["period_elapsed_ticks"]), len(fine), "tick_position_count")
        audit.equal(
            len(slots[i]["original_chain_action_ordinals"]), len(fine), "ordinal_position_count"
        )
        audit.check(
            all(
                b >= a
                for a, b in zip(
                    slots[i]["period_elapsed_ticks"], slots[i]["period_elapsed_ticks"][1:]
                )
            ),
            "ticks_non_decreasing",
        )
        audit.check(
            all(
                b > a
                for a, b in zip(
                    slots[i]["original_chain_action_ordinals"],
                    slots[i]["original_chain_action_ordinals"][1:],
                )
            ),
            "ordinals_strictly_increasing",
        )
    audit.sections["immutable_inputs"] = {
        "transactions": len(ids),
        "parents": 15036,
        "matches": 216,
        "actions": 70656,
        "empty": 694,
        "single": 5281,
        "cutoffs": [84, 168, 336],
        "source_freeze_sha256": digest(INPUT / "paired_input_freeze_v1.json"),
        "contract_sha256": digest(CONFIG),
    }
    return {
        "config": config,
        "sequences": sequences,
        "sets": sets,
        "slots": slots,
        "context": context,
        "ids": ids,
        "raw": raw,
        "projection": projection,
        "block_totals": [sum(row["time_block"] == b for row in context) for b in range(1, 5)],
    }


def reference_frequent_sequences(sequence_rows, minimum_count=84, maximum_length=4):
    """Independent horizontal sequence enumeration, not prefix projection.

    Singletons prune only by UNCONSTRAINED support.  Every matching position
    combination is considered, deduplicated per original transaction; a valid
    unconstrained prefix can safely prune.  This method is independent of the
    production projected-database miner.  Result bitsets preserve exact chain IDs.
    """
    singletons = defaultdict(int)
    for index, row in enumerate(sequence_rows):
        for token in set(row["sequence"]):
            singletons[(token,)] |= 1 << index
    previous = {
        pattern: mask for pattern, mask in singletons.items() if mask.bit_count() >= minimum_count
    }
    alphabet = {pattern[0] for pattern in previous}
    compacted = [
        tuple(token for token in row["sequence"] if token in alphabet) for row in sequence_rows
    ]
    answer = {}
    for size in range(2, maximum_length + 1):
        candidates = defaultdict(int)
        for index, sequence in enumerate(compacted):
            observed = set()
            for positions in combinations(range(len(sequence)), size):
                pattern = tuple(sequence[position] for position in positions)
                if pattern[:-1] in previous:
                    observed.add(pattern)
            for pattern in observed:
                candidates[pattern] |= 1 << index
        previous = {
            pattern: mask
            for pattern, mask in candidates.items()
            if mask.bit_count() >= minimum_count
        }
        answer.update(previous)
    return answer


def reference_frequent_itemsets(set_rows, minimum_count=84, maximum_length=4):
    """Independent vertical all-combinations enumeration of frequent itemsets."""
    singletons = defaultdict(int)
    for index, row in enumerate(set_rows):
        for token in row["items"]:
            singletons[token] |= 1 << index
    frequent = {
        token: mask for token, mask in singletons.items() if mask.bit_count() >= minimum_count
    }
    tokens = sorted(frequent)
    answer = {}

    def visit(prefix, remaining, mask):
        for i, token in enumerate(remaining):
            combined = mask & frequent[token]
            if combined.bit_count() < minimum_count:
                continue
            pattern = prefix + (token,)
            if len(pattern) >= 2:
                answer[pattern] = combined
            if len(pattern) < maximum_length:
                visit(pattern, remaining[i + 1 :], combined)

    visit((), tokens, (1 << len(set_rows)) - 1)
    return answer


def bit_indices(mask):
    answer = []
    while mask:
        least = mask & -mask
        answer.append(least.bit_length() - 1)
        mask -= least
    return answer


def verify_pattern_metadata(audit, row, indices, loaded, label):
    contexts = loaded["context"]
    block_totals = loaded["block_totals"]
    counts = [sum(contexts[i]["time_block"] == b for i in indices) for b in range(1, 5)]
    matches = len({contexts[i]["match_id"] for i in indices})
    parents = len({contexts[i]["parent_id"] for i in indices})
    audit.equal(row["chain_count"], len(indices), label + "_chain_count")
    if "chain_denominator" in row:
        audit.equal(row["chain_denominator"], len(contexts), label + "_denominator")
    audit.equal(row["chain_support"], len(indices) / len(contexts), label + "_support")
    audit.equal(row["matched_chain_indices"], indices, label + "_matched_indices")
    if "matched_transaction_ids" in row:
        audit.equal(
            row["matched_transaction_ids"],
            [loaded["ids"][i] for i in indices],
            label + "_matched_ids",
        )
    audit.equal(row["parent_count"], parents, label + "_parents")
    if "parent_denominator" in row:
        audit.equal(row["parent_denominator"], 15036, label + "_parent_denominator")
    if "match_denominator" in row:
        audit.equal(row["match_denominator"], 216, label + "_match_denominator")
    audit.equal(row["match_count"], matches, label + "_matches")
    as_dict = isinstance(row["block_counts"], dict)

    def shaped(values):
        return {str(i + 1): value for i, value in enumerate(values)} if as_dict else values

    audit.equal(row["block_counts"], shaped(counts), label + "_block_counts")
    audit.equal(row["block_denominators"], shaped(block_totals), label + "_block_denominators")
    audit.equal(
        row["block_supports"],
        shaped([n / d for n, d in zip(counts, block_totals)]),
        label + "_block_supports",
    )
    if "blocks_with_matches" in row:
        audit.equal(
            row["blocks_with_matches"], sum(n > 0 for n in counts), label + "_blocks_present"
        )
    audit.equal(
        row["display_gate_eligible"],
        matches >= 10 and sum(n > 0 for n in counts) >= 3,
        label + "_display_gate",
    )


def audit_apriori(audit, loaded):
    output = ROOT / "outputs/sequence_development_v1/apriori"
    run = json_read(output / "apriori_run_summary.json")
    audit.equal(run["status"], "completed", "apriori_run_completed")
    for name, expected in run["source_hashes"].items():
        audit.equal(digest(ROOT / name), expected, "apriori_source_hash_" + name)
    result = []
    for rep in ("fine6", "coarse4"):
        # Enumerate once at the least threshold, then exact subset all higher cuts.
        expected_all = reference_frequent_itemsets(loaded["sets"][rep], 84, 4)
        single_masks = defaultdict(int)
        for i, row in enumerate(loaded["sets"][rep]):
            for token in row["items"]:
                single_masks[(token,)] |= 1 << i
        for cut, suffix in ((84, "s005"), (168, "s010"), (336, "s020")):
            target = output / rep / suffix
            summary = json_read(target / "summary.json")
            audit.equal(summary["status"], "complete", "apriori_status")
            expected = {key: mask for key, mask in expected_all.items() if mask.bit_count() >= cut}
            rows = rows_read(target / "itemsets.jsonl.gz")
            observed = {tuple(sorted(row["items"])): row for row in rows}
            audit.equal(len(observed), len(rows), "apriori_unique_itemsets")
            audit.equal(set(observed), set(expected), "apriori_complete_candidate_identity")
            by_id = {row["pattern_id"]: key for key, row in observed.items()}
            audit.equal(len(by_id), len(rows), "apriori_unique_pattern_ids")
            union = 0
            for key, mask in expected.items():
                union |= mask
                if key not in observed:
                    continue
                row = observed[key]
                verify_pattern_metadata(audit, row, bit_indices(mask), loaded, "apriori")
                audit.equal(row["length"], len(key), "apriori_pattern_length")
                audit.equal(row["representation"], rep, "apriori_representation")
                audit.equal(row["method"], "apriori", "apriori_method")
                audit.equal(
                    Decimal(str(row["support_threshold"])),
                    Decimal(cut // 84) / 200,
                    "apriori_support_threshold",
                )
                audit.equal(row["minimum_chain_count"], cut, "apriori_count_cut")
                audit.equal(
                    row["token_strings"],
                    sorted(loaded["raw"][rep][token] for token in key),
                    "apriori_raw_order",
                )
            singleton_rows = rows_read(target / "singletons.jsonl.gz")
            audit.equal(
                len(singleton_rows), len(loaded["raw"][rep]), "apriori_all_dictionary_singletons"
            )
            for row in singleton_rows:
                key = tuple(row["items"])
                mask = single_masks.get(key, 0)
                verify_pattern_metadata(audit, row, bit_indices(mask), loaded, "apriori_singleton")
                audit.equal(
                    row["passes_support_threshold"],
                    mask.bit_count() >= cut,
                    "apriori_singleton_cut",
                )
            expected_rules = {}
            for key, mask in expected.items():
                joint = mask.bit_count()
                for size in range(1, len(key)):
                    for left in combinations(key, size):
                        right = tuple(token for token in key if token not in left)
                        left_mask = single_masks[left] if len(left) == 1 else expected_all[left]
                        right_mask = single_masks[right] if len(right) == 1 else expected_all[right]
                        if 2 * joint >= left_mask.bit_count():
                            expected_rules[(left, right)] = (
                                joint,
                                left_mask.bit_count(),
                                right_mask.bit_count(),
                            )
            rules = rows_read(target / "rules.jsonl.gz")
            observed_rules = {
                (tuple(sorted(row["antecedent"])), tuple(sorted(row["consequent"]))): row
                for row in rules
            }
            audit.equal(len(observed_rules), len(rules), "apriori_unique_rules")
            audit.equal(set(observed_rules), set(expected_rules), "apriori_rule_completeness")
            for key, (joint, left_count, right_count) in expected_rules.items():
                if key not in observed_rules:
                    continue
                row = observed_rules[key]
                audit.equal(row["joint_chain_count"], joint, "apriori_rule_joint_count")
                audit.equal(row["antecedent_chain_count"], left_count, "apriori_rule_left_count")
                audit.equal(row["consequent_chain_count"], right_count, "apriori_rule_right_count")
                audit.equal(
                    row["chain_denominator"], len(loaded["ids"]), "apriori_rule_denominator"
                )
                audit.equal(row["confidence"], joint / left_count, "apriori_rule_confidence")
                audit.equal(
                    row["lift"],
                    joint * len(loaded["ids"]) / (left_count * right_count),
                    "apriori_rule_lift",
                )
                audit.equal(row["support"], joint / len(loaded["ids"]), "apriori_rule_support")
                audit.equal(
                    by_id.get(row["itemset_pattern_id"]),
                    tuple(sorted(key[0] + key[1])),
                    "apriori_rule_itemset_reference",
                )
            audit.equal(
                summary["frequent_itemsets_length_2_to_4"], len(expected), "apriori_summary_count"
            )
            audit.equal(
                summary["rules_confidence_at_least_half"],
                len(expected_rules),
                "apriori_summary_rule_count",
            )
            audit.equal(
                summary["full_pattern_union_chain_count"], union.bit_count(), "apriori_union_count"
            )
            audit.equal(
                summary["full_pattern_union_chain_coverage"],
                union.bit_count() / len(loaded["ids"]),
                "apriori_union_coverage",
            )
            audit.equal(
                summary["length_counts"],
                {
                    str(k): sum(len(key) == k for key in expected)
                    for k in (2, 3, 4)
                    if any(len(key) == k for key in expected)
                },
                "apriori_length_counts",
            )
            result.append(
                {
                    "representation": rep,
                    "cutoff": cut,
                    "itemsets": len(expected),
                    "rules": len(expected_rules),
                    "union_chains": union.bit_count(),
                    "all_candidate_identities_and_support_sets_checked": True,
                }
            )
    audit.sections["apriori"] = {
        "units": result,
        "enumeration": "Independent vertical all-combinations enumeration; no production imports",
        "scope": "Every frequent length-2..4 itemset and rule at all six cells; full matched-chain and metadata checks",
    }
    return result


def reference_quantiles(values):
    if not values:
        return None
    ordered = sorted(values)

    def value_at(q):
        numerator = Decimal(str(q)) * (len(ordered) - 1)
        left = int(numerator)
        right = min(left + 1, len(ordered) - 1)
        fraction = float(numerator - left)
        return ordered[left] * (1 - fraction) + ordered[right] * fraction

    return {
        "min": ordered[0],
        "q25": value_at(0.25),
        "median": value_at(0.5),
        "q75": value_at(0.75),
        "max": ordered[-1],
    }


def approximately_same(actual, expected):
    if actual is None or expected is None:
        return actual is expected
    return set(actual) == set(expected) and all(
        abs(actual[key] - expected[key]) <= 1e-10 for key in expected
    )


def check_production_matcher_against_oracle(audit):
    """Import only to TEST production functions, never to compute audit truth."""
    source = ROOT / "src/run_prefixspan_development.py"
    spec = importlib.util.spec_from_file_location("tested_production_prefixspan", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    checks = 0
    for n in range(6):
        for sequence in product("AB", repeat=n):
            ordinals = [5 + i for i in range(n)]
            ticks = [i * 50000 for i in range(n)]
            for length in (2, 3, 4):
                for pattern in product("AB", repeat=length):
                    for gap, span in ((0, 100000), (1, 200000), (2, 200000)):
                        expected = brute_occurrences(sequence, pattern, ordinals, ticks, gap, span)
                        actual = module.bounded_occurrences(
                            sequence, pattern, ordinals, ticks, gap, span
                        )
                        audit.equal(actual, expected, "production_matcher_vs_brute_oracle")
                        checks += 1
    # Exercise exact time boundaries and nonconsecutive original ordinals.
    for seq, pat, ordinal, ticks, gap, span in (
        ("AB", "AB", [4, 7], [0, 1], 1, 200000),
        ("AB", "AB", [4, 7], [0, 1], 2, 200000),
        ("AB", "AB", [4, 5], [123, 200123], 1, 200000),
        ("AB", "AB", [4, 5], [123, 200124], 1, 200000),
        ("BA", "BA", [4, 5], [123, 123], 0, 0),
        ("AXAB", "AB", [4, 5, 6, 7], [0, 1, 2, 3], 0, 200000),
    ):
        audit.equal(
            module.bounded_occurrences(seq, pat, ordinal, ticks, gap, span),
            brute_occurrences(seq, pat, ordinal, ticks, gap, span),
            "production_matcher_fixed_boundary",
        )
        checks += 1
    # Budget does not count singletons; the first over-budget candidate is kept as evidence.
    produced, _, status = module.enumerate_prefixes([tuple("ABCD")], 1, budget=2)
    audit.equal(status["status"], "over_budget", "production_prefixspan_budget_status")
    audit.equal(len(produced), 3, "production_prefixspan_budget_first_excess")
    audit.sections["production_matcher_oracle"] = {
        "full_brute_comparisons": checks,
        "budget_test": "first excess at budget+1",
        "production_import": "Only to exercise functions under test; reference truth does not import production implementation",
    }


def audit_prefixspan(audit, loaded):
    target_root = ROOT / "outputs/sequence_development_v1/prefixspan"
    run = json_read(target_root / "prefixspan_run_summary.json")
    audit.equal(run["status"], "complete", "prefixspan_all_cells_complete")
    audit.equal(
        run["input_freeze_sha256"],
        digest(INPUT / "paired_input_freeze_v1.json"),
        "prefixspan_input_freeze_hash",
    )
    audit.equal(run["uses_outcomes"], False, "prefixspan_outcome_firewall")
    audit.equal(run["validation_read"], False, "prefixspan_validation_firewall")
    constraints = {"primary": (1, 200000), "gap0_span10": (0, 100000), "gap2_span20": (2, 200000)}
    summary_rows = []
    total_occurrence_rows, total_exact_tuples = 0, 0
    for rep in ("fine6", "coarse4"):
        print("Independent horizontal reference enumeration:", rep, flush=True)
        expected_all = reference_frequent_sequences(loaded["sequences"][rep], 84, 4)
        # All matching tuples are derived once at the least cut. Higher cuts must
        # preserve their exact support and tuple lists without rematching semantics.
        cached = {}
        for pattern, mask in expected_all.items():
            matched = {key: [] for key in constraints}
            occurrence = {}
            all_spans = {key: [] for key in constraints}
            all_gaps = {key: [] for key in constraints}
            count_occ = Counter()
            for chain in bit_indices(mask):
                seq = loaded["sequences"][rep][chain]["sequence"]
                slot = loaded["slots"][chain]
                ordinals, ticks = (
                    slot["original_chain_action_ordinals"],
                    slot["period_elapsed_ticks"],
                )
                widest = reference_occurrences(seq, pattern, ordinals, ticks, 2, 200000)
                if widest:
                    occurrence[chain] = widest
                for key, (gap, span) in constraints.items():
                    tuples = [
                        positions
                        for positions in widest
                        if ticks[positions[-1]] - ticks[positions[0]] <= span
                        and all(
                            ordinals[b] - ordinals[a] - 1 <= gap
                            for a, b in zip(positions, positions[1:])
                        )
                    ]
                    if tuples:
                        matched[key].append(chain)
                        count_occ[key] += len(tuples)
                        all_spans[key].extend((ticks[p[-1]] - ticks[p[0]]) / 10000 for p in tuples)
                        all_gaps[key].extend(
                            ordinals[b] - ordinals[a] - 1 for p in tuples for a, b in zip(p, p[1:])
                        )
            cached[pattern] = {
                "matched": matched,
                "occurrence": occurrence,
                "num_occ": count_occ,
                "spans": {key: reference_quantiles(values) for key, values in all_spans.items()},
                "gaps": {key: reference_quantiles(values) for key, values in all_gaps.items()},
            }
        print("Independent bounded reference complete:", rep, len(expected_all), flush=True)
        for cut, suffix in ((84, "s005"), (168, "s010"), (336, "s020")):
            target = target_root / rep / suffix
            summary = json_read(target / "summary.json")
            audit.equal(summary["status"], "complete", "prefixspan_status")
            audit.equal(summary["result_complete"], True, "prefixspan_result_complete")
            audit.equal(
                summary["chain_denominator"], len(loaded["ids"]), "prefixspan_summary_denominator"
            )
            audit.equal(summary["minimum_chain_count"], cut, "prefixspan_summary_cutoff")
            audit.equal(summary["candidate_budget"], 250000, "prefixspan_summary_budget")
            audit.equal(
                summary["support_threshold"],
                {84: 0.005, 168: 0.01, 336: 0.02}[cut],
                "prefixspan_summary_threshold",
            )
            audit.equal(summary["representation"], rep, "prefixspan_summary_representation")
            audit.equal(summary["method"], "prefixspan", "prefixspan_summary_method")
            audit.equal(
                run["cells"][
                    (0 if rep == "fine6" else 3) + (0 if cut == 84 else 1 if cut == 168 else 2)
                ],
                summary,
                "prefixspan_run_cell_exact_copy",
            )
            expected = {key: mask for key, mask in expected_all.items() if mask.bit_count() >= cut}
            rows = rows_read(target / "patterns.jsonl.gz")
            actual = {tuple(row["items"]): row for row in rows}
            audit.equal(len(actual), len(rows), "prefixspan_unique_patterns")
            audit.equal(set(actual), set(expected), "prefixspan_full_candidate_identity")
            by_id = {row["pattern_id"]: pattern for pattern, row in actual.items()}
            audit.equal(len(by_id), len(actual), "prefixspan_unique_pattern_ids")
            occurrence_rows = rows_read(target / "occurrences.jsonl.gz")
            observed_occ = {
                (row["pattern_id"], row["chain_index"]): row["positions_zero_based"]
                for row in occurrence_rows
            }
            audit.equal(
                len(observed_occ), len(occurrence_rows), "prefixspan_unique_occurrence_rows"
            )
            expected_occ_keys = set()
            full_union = 0
            bounded_union = {key: set() for key in constraints}
            bounded_counts = Counter()
            repeated_counts = Counter()
            for pattern, mask in expected.items():
                full_union |= mask
                if pattern not in actual:
                    continue
                row = actual[pattern]
                verify_pattern_metadata(
                    audit, row, bit_indices(mask), loaded, "prefixspan_unconstrained"
                )
                audit.equal(row["length"], len(pattern), "prefixspan_length")
                audit.equal(row["representation"], rep, "prefixspan_representation")
                audit.equal(row["method"], "prefixspan", "prefixspan_method")
                audit.equal(
                    row["support_threshold"],
                    {84: 0.005, 168: 0.01, 336: 0.02}[cut],
                    "prefixspan_pattern_threshold",
                )
                audit.equal(
                    row["token_strings"],
                    [loaded["raw"][rep][token] for token in pattern],
                    "prefixspan_raw_token_sequence",
                )
                audit.equal(
                    row["distinct_tokens"],
                    len(set(pattern)) == len(pattern),
                    "prefixspan_repeated_flag",
                )
                cache = cached[pattern]
                for chain, positions in cache["occurrence"].items():
                    key = (row["pattern_id"], chain)
                    expected_occ_keys.add(key)
                    expected_list = [list(pos) for pos in positions]
                    audit.equal(
                        observed_occ.get(key),
                        expected_list,
                        "prefixspan_all_exact_occurrence_tuples",
                    )
                    total_exact_tuples += len(expected_list)
                for key, (gap, span) in constraints.items():
                    bounded = row["bounded"][key]
                    indices = cache["matched"][key]
                    verify_pattern_metadata(audit, bounded, indices, loaded, "prefixspan_" + key)
                    audit.equal(
                        bounded["frequent"], len(indices) >= cut, "prefixspan_bounded_frequent"
                    )
                    audit.equal(
                        bounded["max_intervening_progression_actions"],
                        gap,
                        "prefixspan_declared_gap",
                    )
                    audit.equal(
                        bounded["max_span_seconds"], span / 10000, "prefixspan_declared_span"
                    )
                    audit.equal(
                        bounded["occurrence_count"],
                        cache["num_occ"][key],
                        "prefixspan_occurrence_count",
                    )
                    audit.check(
                        approximately_same(
                            bounded["observed_occurrence_span_seconds"], cache["spans"][key]
                        ),
                        "prefixspan_span_quantiles",
                    )
                    audit.check(
                        approximately_same(
                            bounded["observed_intervening_actions"], cache["gaps"][key]
                        ),
                        "prefixspan_gap_quantiles",
                    )
                    if len(indices) >= cut:
                        bounded_counts[key] += 1
                        bounded_union[key].update(indices)
                        repeated_counts[key] += len(set(pattern)) < len(pattern)
            audit.equal(
                set(observed_occ), expected_occ_keys, "prefixspan_occurrence_row_completeness"
            )
            total_occurrence_rows += len(observed_occ)
            audit.equal(
                summary["candidate_count"], len(expected), "prefixspan_summary_candidate_count"
            )
            audit.equal(
                summary["count_by_length"],
                dict(Counter(str(len(pattern)) for pattern in expected)),
                "prefixspan_summary_length_counts",
            )
            audit.equal(
                summary["bounded_frequent_counts"],
                dict(bounded_counts),
                "prefixspan_summary_bounded_counts",
            )
            audit.equal(
                summary["bounded_repeated_frequent_counts"],
                dict(repeated_counts),
                "prefixspan_summary_repeated_counts",
            )
            audit.equal(
                summary["unconstrained_repeated_count"],
                sum(len(set(pattern)) < len(pattern) for pattern in expected),
                "prefixspan_summary_unconstrained_repeated",
            )
            verify_pattern_metadata(
                audit,
                summary["union_unconstrained"],
                bit_indices(full_union),
                loaded,
                "prefixspan_union_unconstrained",
            )
            for key, values in bounded_union.items():
                verify_pattern_metadata(
                    audit,
                    summary["union_bounded"][key],
                    sorted(values),
                    loaded,
                    "prefixspan_union_" + key,
                )
            summary_rows.append(
                {
                    "representation": rep,
                    "cutoff": cut,
                    "candidates": len(expected),
                    "bounded_counts": dict(bounded_counts),
                    "exact_occurrence_rows": len(observed_occ),
                }
            )
    audit.sections["prefixspan"] = {
        "cells": summary_rows,
        "full_occurrence_rows_checked": total_occurrence_rows,
        "full_position_tuples_checked": total_exact_tuples,
        "candidate_enumeration": "Independent horizontal position-combination enumerator at support 84, exact filtering for 168/336",
        "bounded_matcher": "Independent state-expansion matcher verified against brute Cartesian oracle",
        "scope": "All candidates, all bounded support sets, every widest-bound position tuple, all three constraints and metadata",
    }
    return summary_rows


def audit_comparison(audit, loaded):
    """Rebuild report selection and all comparison records independently.

    The input candidate records have already been checked exhaustively by the
    full numerical phase.  Direct family support is independently rematched
    against frozen original chains, rather than inferred from frequent branches.
    """
    out = ROOT / "outputs/sequence_development_v1/comparison"
    summary = json_read(out / "comparison_summary.json")
    selected = json_read(out / "selected_patterns.json")
    audit.equal(summary["status"], "complete", "comparison_complete")
    audit.equal(
        selected["rank_rule"],
        loaded["config"]["display"]["ranking"],
        "comparison_rank_protocol_metadata",
    )
    audit.equal(
        selected["redundancy_rule"],
        loaded["config"]["display"]["redundancy"],
        "comparison_redundancy_protocol_metadata",
    )
    for name, expected in summary["source_hashes"].items():
        audit.equal(digest(ROOT / name), expected, "comparison_source_hash_" + name)
    n = len(loaded["ids"])
    contexts = loaded["context"]
    files = set()

    def read_json(path):
        files.add(path)
        return json_read(path)

    def read_rows(path):
        files.add(path)
        return rows_read(path)

    def ckey(s):
        return "s" + str(int(Decimal(str(s)) * 1000)).zfill(3)

    def cov(values):
        indices = sorted(set(values))
        counts = [sum(contexts[i]["time_block"] == b for i in indices) for b in range(1, 5)]
        parents = len({contexts[i]["parent_id"] for i in indices})
        matches = len({contexts[i]["match_id"] for i in indices})
        return {
            "chain_count": len(indices),
            "chain_denominator": n,
            "chain_fraction": len(indices) / n,
            "parent_count": parents,
            "common_parent_denominator": 15036,
            "common_parent_fraction": parents / 15036,
            "match_count": matches,
            "match_denominator": 216,
            "match_fraction": matches / 216,
            "block_counts": counts,
            "block_denominators": loaded["block_totals"],
            "block_fractions": [c / d for c, d in zip(counts, loaded["block_totals"])],
        }

    def support(row, method):
        return row if method == "apriori" else row["bounded"]["primary"]

    def ids(row, method):
        return set(support(row, method)["matched_chain_indices"])

    def union(values):
        answer = set()
        for value in values:
            answer.update(value)
        return answer

    def qualify(row, method):
        return method == "apriori" or row["bounded"]["primary"]["frequent"]

    def gate(row, method):
        m = support(row, method)
        return (
            m["match_count"] >= 10
            and sum(
                x > 0
                for x in (
                    m["block_counts"].values()
                    if isinstance(m["block_counts"], dict)
                    else m["block_counts"]
                )
            )
            >= 3
        )

    def rank(row, method):
        m = support(row, method)
        return (-m["match_count"], -m["chain_count"], -row["length"], tuple(row["token_strings"]))

    statuses, summaries = [], {}
    for threshold in loaded["config"]["candidate_grid"]["support"]:
        for rep in ("fine6", "coarse4"):
            for method in ("apriori", "prefixspan"):
                p = (
                    ROOT
                    / "outputs/sequence_development_v1"
                    / method
                    / rep
                    / ckey(threshold)
                    / "summary.json"
                )
                cell = read_json(p)
                summaries[threshold, rep, method] = cell
                state = str(cell["status"]).lower()
                statuses.append(
                    {
                        "support": threshold,
                        "minimum_chain_count": int(
                            (Decimal(str(threshold)) * n).to_integral_value(rounding=ROUND_CEILING)
                        ),
                        "representation": rep,
                        "method": method,
                        "status": state,
                        "complete": state == "complete",
                    }
                )

    def complete(s, reps):
        return all(
            summaries[s, r, m]["status"].lower() == "complete"
            for r in reps
            for m in ("apriori", "prefixspan")
        )

    sfine = next(
        (s for s in loaded["config"]["candidate_grid"]["support"] if complete(s, ("fine6",))), None
    )
    sfour = next(
        (
            s
            for s in loaded["config"]["candidate_grid"]["support"]
            if complete(s, ("fine6", "coarse4"))
        ),
        None,
    )
    audit.equal(summary["threshold_status"], statuses, "comparison_grid_status")
    audit.equal(summary["selected_fine_support"], sfine, "comparison_selected_fine_threshold")
    audit.equal(summary["selected_four_cell_support"], sfour, "comparison_selected_four_threshold")
    data = {}
    for s in set((sfine, sfour)) - {None}:
        for rep in ("fine6", "coarse4"):
            for method in ("apriori", "prefixspan"):
                name = "itemsets.jsonl.gz" if method == "apriori" else "patterns.jsonl.gz"
                data[s, rep, method] = read_rows(
                    ROOT / "outputs/sequence_development_v1" / method / rep / ckey(s) / name
                )
    expected_displays, expected_cells, expected_redundant = [], [], []
    for view, s, reps in (
        ("fine_primary", sfine, ("fine6",)),
        ("paired_granularity", sfour, ("fine6", "coarse4")),
    ):
        if s is None:
            continue
        for rep in reps:
            for method in ("apriori", "prefixspan"):
                full = data[s, rep, method]
                qualified = [r for r in full if qualify(r, method)]
                gated = [r for r in qualified if gate(r, method)]
                buckets = defaultdict(list)
                for r in gated:
                    buckets[tuple(sorted(ids(r, method)))].append(r)
                representatives = []
                redundant_count = 0
                for indices, members in buckets.items():
                    members = sorted(members, key=lambda r: (-r["length"], rank(r, method)))
                    representatives.append(members[0])
                    if len(members) > 1:
                        redundant_count += 1
                        expected_redundant.append(
                            {
                                "view": view,
                                "support": s,
                                "representation": rep,
                                "method": method,
                                "representative_pattern_id": members[0]["pattern_id"],
                                "group_pattern_ids": [r["pattern_id"] for r in members],
                                "lengths": [r["length"] for r in members],
                                "token_strings": [r["token_strings"] for r in members],
                                "matched_chain_count": len(indices),
                                "meaning": "Identical transaction support; differing orders/multiplicities remain in complete candidate files.",
                            }
                        )
                chosen = sorted(representatives, key=lambda r: rank(r, method))[:12]
                for place, r in enumerate(chosen, 1):
                    expected_displays.append(
                        {
                            "view": view,
                            "support": s,
                            "representation": rep,
                            "method": method,
                            "display_rank": place,
                            "constraint": "unordered" if method == "apriori" else "primary",
                            **r,
                        }
                    )
                stat = {
                    "support": s,
                    "representation": rep,
                    "method": method,
                    "support_basis": "unordered same-chain set"
                    if method == "apriori"
                    else "primary bounded order: gap<=1, span<=20s",
                    "all_candidate_count": len(full),
                    "qualifying_pattern_count": len(qualified),
                    "display_gate_pattern_count": len(gated),
                    "redundancy_group_count": redundant_count,
                    "representatives_after_gate_and_redundancy": len(representatives),
                    "display_count": len(chosen),
                    "all_candidate_union": cov(
                        union(set(r["matched_chain_indices"]) for r in full)
                    ),
                    "full_qualifying_pattern_union": cov(union(ids(r, method) for r in qualified)),
                    "display_gate_pattern_union": cov(union(ids(r, method) for r in gated)),
                    "equal_budget_display_union": cov(union(ids(r, method) for r in chosen)),
                    "full_candidate_length_counts": {
                        str(k): v for k, v in sorted(Counter(r["length"] for r in full).items())
                    },
                    "qualifying_length_counts": {
                        str(k): v
                        for k, v in sorted(Counter(r["length"] for r in qualified).items())
                    },
                    "view": view,
                }
                expected_cells.append(stat)
    audit.equal(
        selected["patterns"], expected_displays, "comparison_exact_selected_display_records"
    )
    audit.equal(summary["cell_metrics"], expected_cells, "comparison_all_cell_metrics")
    audit.equal(
        read_rows(out / "redundant_pattern_groups.jsonl.gz"),
        expected_redundant,
        "comparison_complete_redundancy_records",
    )
    audit.equal(
        summary["display_entries_including_views"],
        len(expected_displays),
        "comparison_total_display_records",
    )
    audit.equal(
        summary["unique_displayed_prefixspan_patterns"],
        len(
            {
                (r["representation"], r["pattern_id"])
                for r in expected_displays
                if r["method"] == "prefixspan"
            }
        ),
        "comparison_unique_display_sequences",
    )
    inverted = {}
    for rep in ("fine6", "coarse4"):
        inv = defaultdict(set)
        for i, row in enumerate(loaded["sequences"][rep]):
            for token in set(row["sequence"]):
                inv[token].add(i)
        inverted[rep] = inv

    def unordered(rep, pattern):
        result = set(range(n))
        for token in set(pattern):
            result.intersection_update(inverted[rep][token])
        return result

    direct_cache = {}

    def direct_primary(rep, pattern):
        key = (rep, tuple(pattern))
        if key not in direct_cache:
            result = set()
            for i in unordered(rep, pattern):
                slot = loaded["slots"][i]
                if reference_occurrences(
                    loaded["sequences"][rep][i]["sequence"],
                    pattern,
                    slot["original_chain_action_ordinals"],
                    slot["period_elapsed_ticks"],
                    1,
                    200000,
                ):
                    result.add(i)
            direct_cache[key] = result
        return direct_cache[key]

    order_summaries, family_summaries = [], []
    order_count = family_count = 0
    for s in sorted(set((sfine, sfour)) - {None}):
        cut = int((Decimal(str(s)) * n).to_integral_value(rounding=ROUND_CEILING))
        dest = out / ckey(s)
        for rep in ("fine6", "coarse4"):
            comparisons = read_rows(dest / f"ordered_unordered_pairs_{rep}.jsonl.gz")
            originals = data[s, rep, "prefixspan"]
            audit.equal(len(comparisons), len(originals), "comparison_order_pair_completeness")
            for original, r in zip(originals, comparisons):
                p = original["items"]
                projected = [loaded["projection"][t] for t in p] if rep == "fine6" else p
                distinct = len(p) == len(set(p))
                pdistinct = len(projected) == len(set(projected))
                a = len(unordered(rep, p))
                b = original["chain_count"]
                c = original["bounded"]["primary"]["chain_count"]
                expected = {
                    "pattern_id": original["pattern_id"],
                    "items": p,
                    "token_strings": original["token_strings"],
                    "length": len(p),
                    "distinct_tokens": distinct,
                    "coarse_projection": projected,
                    "coarse_projection_distinct": pdistinct,
                    "clean_within_representation_pair": distinct,
                    "clean_cross_representation_pair": distinct and pdistinct,
                    "intrinsic_repetition": not distinct,
                    "projection_induced_repetition": distinct and not pdistinct,
                    "set_chain_count": a,
                    "unconstrained_order_chain_count": b,
                    "primary_bounded_chain_count": c,
                    "chain_denominator": n,
                    "set_support": a / n,
                    "unconstrained_order_support": b / n,
                    "primary_bounded_support": c / n,
                    "primary_frequent": c >= cut,
                    "ordered_to_set_ratio": b / a if a else None,
                    "bounded_to_set_ratio": c / a if a else None,
                    "bounded_to_unconstrained_ratio": c / b if b else None,
                    "interpretation": "Retention combines order, multiplicity if present, and timing/gap constraints; it is not a pure order or causal effect.",
                }
                audit.equal(r, expected, "comparison_order_pair_all_fields")
                order_count += 1
            order_summaries.append(
                {
                    "support": s,
                    "representation": rep,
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
        for method in ("apriori", "prefixspan"):
            fine = data[s, "fine6", method]
            coarse = data[s, "coarse4", method]
            main, collapsed = defaultdict(list), defaultdict(list)
            for r in fine:
                projected = [loaded["projection"][t] for t in r["items"]]
                key = (
                    tuple(sorted(set(projected), key=lambda x: loaded["raw"]["coarse4"][x]))
                    if method == "apriori"
                    else tuple(projected)
                )
                (collapsed if method == "apriori" and len(key) < r["length"] else main)[key].append(
                    r
                )
            coarse_index = {tuple(r["items"]): r for r in coarse}
            keys = set(coarse_index) | set(main) | set(collapsed)
            families = read_rows(dest / f"{method}_fine_coarse_families.jsonl.gz")
            indexed = {tuple(r["coarse_items"]): r for r in families}
            audit.equal(set(indexed), keys, "comparison_family_key_completeness")
            audit.equal(len(indexed), len(families), "comparison_family_unique_keys")
            for key in keys:
                r = indexed[key]
                direct = (
                    unordered("coarse4", key)
                    if method == "apriori"
                    else direct_primary("coarse4", key)
                )
                branches = main.get(key, [])
                branch_sets = [ids(b, method) for b in branches]
                branch_union = union(branch_sets)
                frequent_union = union(ids(b, method) for b in branches if qualify(b, method))
                counts = Counter(i for b in branch_sets for i in b)
                overlap = {i for i, v in counts.items() if v > 1}
                collision = collapsed.get(key, [])
                collision_union = union(ids(b, method) for b in collision)
                crow = coarse_index.get(key)
                if crow is not None:
                    audit.equal(
                        direct, ids(crow, method), "comparison_family_independent_direct_support"
                    )
                expected = {
                    "representation": "fine6_to_coarse4",
                    "method": method,
                    "support": s,
                    "coarse_items": list(key),
                    "coarse_token_strings": [loaded["raw"]["coarse4"][t] for t in key],
                    "coarse_length": len(key),
                    "coarse_candidate_pattern_id": crow["pattern_id"] if crow else None,
                    "constraint": "unordered" if method == "apriori" else "primary",
                    "coarse_direct": cov(direct),
                    "available_same_length_fine_branch_count": len(branches),
                    "fine_branch_pattern_ids": [b["pattern_id"] for b in branches],
                    "fine_branch_count_sum_nonadditive": sum(len(b) for b in branch_sets),
                    "fine_branch_union": cov(branch_union),
                    "fine_branch_overlap_at_least_two": cov(overlap),
                    "fine_frequent_under_constraint_branch_union": cov(frequent_union),
                    "residual_not_covered_by_available_same_length_fine_branches": cov(
                        direct - branch_union
                    ),
                    "branch_union_fraction_of_direct": len(branch_union) / len(direct)
                    if direct
                    else None,
                    "intrinsic_coarse_repetition": method == "prefixspan"
                    and len(key) != len(set(key)),
                    "projection_collapsed_longer_fine_count": len(collision),
                    "projection_collapsed_longer_fine_pattern_ids": [
                        b["pattern_id"] for b in collision
                    ],
                    "projection_collapsed_longer_fine_union_diagnostic_only": cov(collision_union),
                    "residual_caution": "Residual is exact uncovered support, not an exhaustive taxonomy of rare fine refinements; collapsed longer Apriori branches are diagnostic only.",
                }
                audit.equal(r, expected, "comparison_family_all_fields")
                family_count += 1
            family_summaries.append(
                {
                    "support": s,
                    "method": method,
                    "family_count": len(families),
                    "families_with_available_same_length_fine_branches": sum(
                        r["available_same_length_fine_branch_count"] > 0 for r in families
                    ),
                    "families_with_positive_residual": sum(
                        r["residual_not_covered_by_available_same_length_fine_branches"][
                            "chain_count"
                        ]
                        > 0
                        for r in families
                    ),
                    "families_with_collapsed_longer_fine_diagnostics": sum(
                        r["projection_collapsed_longer_fine_count"] > 0 for r in families
                    ),
                    "direct_coarse_primary_support_recomputed": method == "prefixspan",
                }
            )
    audit.equal(summary["order_comparison_summary"], order_summaries, "comparison_order_summary")
    audit.equal(summary["family_summary"], family_summaries, "comparison_family_summary")
    source_paths = files | {
        out / "comparison_summary.json",
        out / "selected_patterns.json",
        Path(__file__),
        ROOT / "src/run_apriori_development.py",
        ROOT / "src/run_prefixspan_development.py",
        ROOT / "src/summarize_sequence_development.py",
    }
    audit.sections["comparison"] = {
        "complete_order_pair_records_checked": order_count,
        "complete_family_records_checked": family_count,
        "display_records_checked_including_views": len(expected_displays),
        "cell_metric_records_checked": len(expected_cells),
        "direct_coarse_primary_families_rematched": len(direct_cache),
        "thresholds_checked": statuses,
        "current_consumed_artifact_sha256": {
            str(p.relative_to(ROOT)): digest(p) for p in sorted(source_paths)
        },
        "source_provenance_note": "Apriori and comparison recorded source maps are checked. PrefixSpan original run manifest records input freeze hash but no miner source hash; this audit captures current miner hash and independently verifies every result against frozen inputs.",
    }


def save_prepare(audit: Audit, fixtures):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "matcher_boundary_cases.json").write_text(
        json.dumps(fixtures, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    result = {
        "status": "PREPARE_PASS_AWAITING_PRODUCTION_RESULTS" if not audit.errors else "FAILED",
        "audit_script_sha256": digest(Path(__file__)),
        "checks": audit.checks,
        "errors": audit.errors,
        "sections": audit.sections,
        "limitations": [
            "No production candidate, support, rule, shuffle or display result has been audited in prepare phase.",
            "The matcher oracle is an event-record consistency audit, not video ground truth.",
        ],
    }
    (OUTPUT / "prepare_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=["prepare", "apriori", "prefixspan", "comparison", "full"],
        default="prepare",
    )
    args = parser.parse_args()
    audit = Audit()
    consumed = (
        set(INPUT.rglob("*.json"))
        | set(INPUT.rglob("*.jsonl.gz"))
        | {
            CONFIG,
            Path(__file__),
            ROOT / "src/run_apriori_development.py",
            ROOT / "src/run_prefixspan_development.py",
            ROOT / "src/summarize_sequence_development.py",
        }
    )
    for directory in ("apriori", "prefixspan", "comparison"):
        consumed.update(
            p
            for p in (ROOT / "outputs/sequence_development_v1" / directory).rglob("*")
            if p.is_file()
        )
    source_before = {str(p.relative_to(ROOT)): digest(p) for p in sorted(consumed)}
    fixtures = prepare_selftests(audit)
    loaded = load_inputs(audit)
    if args.phase == "prepare":
        result = save_prepare(audit, fixtures)
    else:
        if args.phase in ("apriori", "full"):
            audit_apriori(audit, loaded)
        if args.phase in ("prefixspan", "full"):
            check_production_matcher_against_oracle(audit)
            audit_prefixspan(audit, loaded)
        if args.phase in ("comparison", "full"):
            audit_comparison(audit, loaded)
        source_after = {str(p.relative_to(ROOT)): digest(p) for p in sorted(consumed)}
        for name, expected in source_before.items():
            audit.equal(source_after[name], expected, "consumed_file_stable_" + name)
        audit.sections["consumed_file_inventory"] = {
            "same_before_and_after": source_before == source_after,
            "file_count": len(source_before),
            "sha256": source_after,
            "meaning": "Current files independently consumed and held stable through audit; not a retroactive production-generation source assertion.",
        }
        result = {
            "status": (
                "ALL_MINING_NUMERICS_AND_COMPARISONS_PASS"
                if args.phase == "full"
                else args.phase.upper() + "_PASS_PENDING_REMAINING_AUDIT"
            )
            if not audit.errors
            else "FAILED",
            "audit_script_sha256": digest(Path(__file__)),
            "checks": audit.checks,
            "errors": audit.errors,
            "sections": audit.sections,
            "limitations": [
                "Shuffle and final freeze checks are separate; completed numeric mining and display comparison do not establish a tactical routine.",
                "PrefixSpan original run manifest omits the miner source hash; current source hash is captured here and exhaustive independent result validation passed.",
            ],
        }
        OUTPUT.mkdir(parents=True, exist_ok=True)
        (OUTPUT / (args.phase + "_audit.json")).write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(
        json.dumps(
            {
                "status": result["status"],
                "checks": result["checks"],
                "errors": len(result["errors"]),
            },
            ensure_ascii=False,
        )
    )
    return 1 if audit.errors else 0


if __name__ == "__main__":
    sys.exit(main())
