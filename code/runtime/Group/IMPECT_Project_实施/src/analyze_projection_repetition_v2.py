#!/usr/bin/env python3
"""Describe projection-induced repetition using every frozen observed fine occurrence.

This is a descriptive audit of a frozen development result. It does not mine new
patterns, change support, consult outcomes, or open held-out observations.
"""

from __future__ import annotations

import collections
import gzip
import hashlib
import itertools
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
INPUT = BASE / "outputs/paired_mining_inputs_v1"
V1 = BASE / "outputs/sequence_development_v1"
OUT = BASE / "outputs/joint_pattern_freeze_v2/repetition"
TYPES = ("intrinsic", "induced", "mixed")
CELLS = (
    "intrinsic",
    "induced",
    "mixed",
    "intrinsic+induced",
    "intrinsic+mixed",
    "induced+mixed",
    "intrinsic+induced+mixed",
)
checks = 0


def check(condition, message):
    global checks
    checks += 1
    if not condition:
        raise AssertionError(message)


def read_json(path):
    return json.loads(path.read_text())


def read_lines(path):
    with gzip.open(path, "rt") as f:
        for line in f:
            yield json.loads(line)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


class Jsonl:
    def __init__(self, path):
        self.file = gzip.GzipFile(filename="", mode="wb", fileobj=path.open("wb"), mtime=0)

    def emit(self, row):
        self.file.write(
            (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        )

    def close(self):
        self.file.close()


def hash_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def cell(types):
    return "+".join(x for x in TYPES if x in types)


def classify(coarse_pattern, fine_tuple):
    pairs = [
        (i, j)
        for i in range(len(coarse_pattern))
        for j in range(i + 1, len(coarse_pattern))
        if coarse_pattern[i] == coarse_pattern[j]
    ]
    if not pairs:
        return "nonrepeated", 0, 0
    equal = sum(fine_tuple[i] == fine_tuple[j] for i, j in pairs)
    different = len(pairs) - equal
    return (
        ("mixed" if equal and different else "intrinsic" if equal else "induced"),
        equal,
        different,
    )


def side_pair_signature(coarse_pattern, fine_tuple, fine_text):
    fields = [fine_text[t].split("|") for t in fine_tuple]
    signature = []
    for i in range(len(coarse_pattern)):
        for j in range(i + 1, len(coarse_pattern)):
            if coarse_pattern[i] != coarse_pattern[j]:
                continue
            start_diff = fields[i][2] != fields[j][2]
            end_diff = fields[i][4] != fields[j][4]
            label = (
                "both_start_and_end_sides_differ"
                if start_diff and end_diff
                else "start_side_only_differs"
                if start_diff
                else "end_side_only_differs"
                if end_diff
                else "identical_start_end_sides"
            )
            signature.append((i, j, label))
    return tuple(signature)


def all_primary_occurrences(sequence, pattern, ordinals, ticks):
    """Independent direct recursion, with original-slot maximum-gap constraints."""
    result = []

    def extend(prefix):
        k = len(prefix)
        if k == len(pattern):
            result.append(tuple(prefix))
            return
        start = prefix[-1] + 1 if prefix else 0
        for pos in range(start, len(sequence)):
            if prefix and ordinals[pos] - ordinals[prefix[-1]] - 1 > 1:
                break
            if prefix and ticks[pos] - ticks[prefix[0]] > 200000:
                break
            if sequence[pos] == pattern[k]:
                extend(prefix + [pos])

    extend([])
    return result


def counts(chain_types):
    exclusive = {name: [] for name in CELLS}
    marginal = {name: [] for name in TYPES}
    for i, ts in sorted(chain_types.items()):
        exclusive[cell(ts)].append(i)
        for name in ts:
            marginal[name].append(i)
    return exclusive, marginal


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source_paths = [
        INPUT / "fine6/prefixspan_sequences.jsonl.gz",
        INPUT / "coarse4/prefixspan_sequences.jsonl.gz",
        INPUT / "common_action_slots.jsonl.gz",
        INPUT / "common_context.jsonl.gz",
        INPUT / "fine_to_coarse_map.json",
        V1 / "prefixspan/coarse4/s005/patterns.jsonl.gz",
        V1 / "prefixspan/coarse4/s005/occurrences.jsonl.gz",
        V1 / "comparison/selected_patterns.json",
        V1 / "order_evaluation/displayed_pattern_order_tests.json",
        Path(__file__).resolve(),
    ]
    hashes_before = {str(p.relative_to(BASE)): hash_file(p) for p in source_paths}
    fine = list(read_lines(source_paths[0]))
    coarse = list(read_lines(source_paths[1]))
    slots = list(read_lines(source_paths[2]))
    context = list(read_lines(source_paths[3]))
    mapping = read_json(source_paths[4])["rows"]
    project = {r["fine_token_id"]: r["coarse_token_id"] for r in mapping}
    fine_text = {r["fine_token_id"]: r["fine_token"] for r in mapping}
    coarse_text = {r["coarse_token_id"]: r["coarse_token"] for r in mapping}
    check(
        len(fine) == len(coarse) == len(slots) == len(context) == 16759, "same original denominator"
    )
    for i, (f, c, s, ctx) in enumerate(zip(fine, coarse, slots, context)):
        check(
            f["transaction_id"]
            == c["transaction_id"]
            == s["transaction_id"]
            == ctx["transaction_id"],
            f"ID alignment {i}",
        )
        check([project[t] for t in f["sequence"]] == c["sequence"], f"projection {i}")
        check(
            len(f["sequence"])
            == len(s["period_elapsed_ticks"])
            == len(s["original_chain_action_ordinals"]),
            f"slot alignment {i}",
        )
    all_candidates = list(read_lines(source_paths[5]))
    patterns = {r["pattern_id"]: r for r in all_candidates if r["bounded"]["primary"]["frequent"]}
    repeated = {pid: p for pid, p in patterns.items() if not p["distinct_tokens"]}
    check(len(patterns) == 656, "656 fixed primary frequent patterns")
    check(len(repeated) == 244, "244 fixed repeated patterns")
    selected = {
        r["pattern_id"]
        for r in read_json(source_paths[7])["patterns"]
        if r["method"] == "prefixspan" and r["representation"] == "coarse4"
    }
    order_tests = {r["pattern_id"]: r for r in read_json(source_paths[8])["patterns"]}
    repeated_displayed = selected & repeated.keys()
    check(len(repeated_displayed) == 2, "two displayed repeated patterns")
    # All main patterns retain their main and tight matched-chain sets, regardless
    # of repetition. Detailed fine-instance decomposition applies to every repeat.
    matched = collections.defaultdict(set)
    tight_matched = collections.defaultdict(set)
    occurrence_count = collections.Counter()
    tight_occurrence_count = collections.Counter()
    chain_types = {pid: collections.defaultdict(set) for pid in repeated}
    tight_chain_types = {pid: collections.defaultdict(set) for pid in repeated}
    branch_chains = {pid: collections.defaultdict(set) for pid in repeated}
    tight_branch_chains = {pid: collections.defaultdict(set) for pid in repeated}
    branch_occurrences = {pid: collections.Counter() for pid in repeated}
    tight_branch_occurrences = {pid: collections.Counter() for pid in repeated}
    all_repeat_union_types = collections.defaultdict(set)
    observed_primary_positions = {pid: {} for pid in repeated}
    occurrence_writer = Jsonl(OUT / "repeated_primary_occurrences.jsonl.gz")
    tuple_total = 0
    repeat_tuple_total = 0
    for row in read_lines(source_paths[6]):
        pid = row["pattern_id"]
        if pid not in patterns:
            continue
        p = patterns[pid]
        ci = row["chain_index"]
        cs = coarse[ci]["sequence"]
        fs = fine[ci]["sequence"]
        s = slots[ci]
        ordinals = s["original_chain_action_ordinals"]
        ticks = s["period_elapsed_ticks"]
        seen = set()
        for raw_pos in row["positions_zero_based"]:
            pos = tuple(raw_pos)
            tuple_total += 1
            check(pos not in seen, f"no duplicate frozen occurrence {pid} {ci} {pos}")
            seen.add(pos)
            check(
                len(pos) == p["length"] and all(a < b for a, b in zip(pos, pos[1:])),
                "ordered complete positions",
            )
            check(tuple(cs[j] for j in pos) == tuple(p["items"]), "coarse occurrence exact tuple")
            ftuple = tuple(fs[j] for j in pos)
            check(tuple(project[t] for t in ftuple) == tuple(p["items"]), "exact fine projection")
            gaps = [ordinals[b] - ordinals[a] - 1 for a, b in zip(pos, pos[1:])]
            span = ticks[pos[-1]] - ticks[pos[0]]
            check(max(gaps) <= 2 and 0 <= span <= 200000, "widest frozen constraint")
            primary = max(gaps) <= 1
            if not primary:
                continue
            tight = max(gaps) == 0 and span <= 100000
            matched[pid].add(ci)
            occurrence_count[pid] += 1
            if tight:
                tight_matched[pid].add(ci)
                tight_occurrence_count[pid] += 1
            if pid not in repeated:
                continue
            repeat_tuple_total += 1
            kind, n_equal, n_different = classify(p["items"], ftuple)
            check(kind in TYPES, "repeated source assigned")
            observed_primary_positions[pid].setdefault(ci, set()).add(pos)
            chain_types[pid][ci].add(kind)
            all_repeat_union_types[ci].add(kind)
            branch_chains[pid][ftuple].add(ci)
            branch_occurrences[pid][ftuple] += 1
            if tight:
                tight_chain_types[pid][ci].add(kind)
                tight_branch_chains[pid][ftuple].add(ci)
                tight_branch_occurrences[pid][ftuple] += 1
            side_signature = [
                [fine_text[t].split("|")[2], fine_text[t].split("|")[4]] for t in ftuple
            ]
            occurrence_writer.emit(
                {
                    "pattern_id": pid,
                    "chain_index": ci,
                    "transaction_id": fine[ci]["transaction_id"],
                    "match_id": context[ci]["match_id"],
                    "positions_zero_based": pos,
                    "fine_items": ftuple,
                    "fine_tokens": [fine_text[t] for t in ftuple],
                    "side_signature_start_end": side_signature,
                    "source_category": kind,
                    "equal_fine_pairs_with_equal_coarse": n_equal,
                    "different_fine_pairs_with_equal_coarse": n_different,
                    "intervening_original_action_counts": gaps,
                    "span_ticks": span,
                    "tight_gap0_span10": tight,
                    "event_ids": [s["event_ids"][j] for j in pos],
                    "raw_indices": [s["raw_indices"][j] for j in pos],
                }
            )
    occurrence_writer.close()
    # Recompute primary tuples directly from original slot sequences. All chains
    # are searched for the two displayed repeats; every repeated matched chain is
    # exhaustively checked for tuple completeness.
    independent_recomputed_chains = 0
    for pid, p in repeated.items():
        candidate_chains = range(len(coarse)) if pid in repeated_displayed else matched[pid]
        for ci in candidate_chains:
            independent_recomputed_chains += 1
            actual = set(
                all_primary_occurrences(
                    coarse[ci]["sequence"],
                    p["items"],
                    slots[ci]["original_chain_action_ordinals"],
                    slots[ci]["period_elapsed_ticks"],
                )
            )
            check(
                actual == observed_primary_positions[pid].get(ci, set()),
                f"independent complete tuple reconstruction {pid} {ci}",
            )
    for pid, p in patterns.items():
        b = p["bounded"]["primary"]
        t = p["bounded"]["gap0_span10"]
        check(
            matched[pid] == set(b["matched_chain_indices"]), f"primary original-chain support {pid}"
        )
        check(len(matched[pid]) == b["chain_count"], f"primary count {pid}")
        check(occurrence_count[pid] == b["occurrence_count"], f"primary occurrence total {pid}")
        check(
            tight_matched[pid] == set(t["matched_chain_indices"]),
            f"tight original-chain support {pid}",
        )
        check(tight_occurrence_count[pid] == t["occurrence_count"], f"tight occurrence total {pid}")
    pattern_writer = Jsonl(OUT / "all_primary_patterns_repetition.jsonl.gz")
    chain_writer = Jsonl(OUT / "repeated_pattern_chain_sources.jsonl.gz")
    branch_writer = Jsonl(OUT / "all_observed_fine_branches.jsonl.gz")
    display_details = []
    summary_cells = collections.Counter()
    pattern_source_presence = collections.Counter()
    for pid, p in patterns.items():
        row = {
            "pattern_id": pid,
            "items": p["items"],
            "token_strings": p["token_strings"],
            "length": p["length"],
            "has_repeated_coarse_token": pid in repeated,
            "displayed_v1": pid in selected,
            "primary_chain_count": len(matched[pid]),
            "primary_occurrence_count": occurrence_count[pid],
            "tight_chain_count": len(tight_matched[pid]),
            "tight_occurrence_count": tight_occurrence_count[pid],
            "chain_denominator": 16759,
        }
        if pid in repeated:
            ex, mar = counts(chain_types[pid])
            tex, tmar = counts(tight_chain_types[pid])
            check(
                sum(map(len, ex.values())) == len(matched[pid]),
                "exclusive source cells conserve primary support",
            )
            check(
                sum(map(len, tex.values())) == len(tight_matched[pid]),
                "exclusive source cells conserve tight support",
            )
            check(
                set().union(*branch_chains[pid].values()) == matched[pid],
                "all exact observed fine branches union to coarse support",
            )
            check(
                sum(branch_occurrences[pid].values()) == occurrence_count[pid],
                "all fine branch occurrence counts conserve total",
            )
            check(
                sum(tight_branch_occurrences[pid].values()) == tight_occurrence_count[pid],
                "all tight fine branch occurrence counts conserve total",
            )
            marginal_counts = {name: len(ids) for name, ids in mar.items()}
            exclusive_counts = {name: len(ids) for name, ids in ex.items()}
            row.update(
                {
                    "primary_marginal_source_chain_counts_nonadditive": marginal_counts,
                    "primary_mutually_exclusive_source_chain_counts": exclusive_counts,
                    "tight_marginal_source_chain_counts_nonadditive": {
                        name: len(ids) for name, ids in tmar.items()
                    },
                    "tight_mutually_exclusive_source_chain_counts": {
                        name: len(ids) for name, ids in tex.items()
                    },
                    "all_observed_exact_fine_branch_count": len(branch_chains[pid]),
                    "fine_branch_support_sum_nonadditive": sum(
                        map(len, branch_chains[pid].values())
                    ),
                    "fine_branch_support_union": len(set().union(*branch_chains[pid].values())),
                    "fine_branch_occurrence_count_sum": sum(branch_occurrences[pid].values()),
                }
            )
            summary_cells.update(exclusive_counts)
            for name, ids in mar.items():
                if ids:
                    pattern_source_presence[name] += 1
            for ci, ts in sorted(chain_types[pid].items()):
                chain_writer.emit(
                    {
                        "pattern_id": pid,
                        "chain_index": ci,
                        "transaction_id": fine[ci]["transaction_id"],
                        "match_id": context[ci]["match_id"],
                        "primary_source_types": [x for x in TYPES if x in ts],
                        "primary_exclusive_cell": cell(ts),
                        "tight_source_types": [
                            x for x in TYPES if x in tight_chain_types[pid].get(ci, set())
                        ],
                        "tight_exclusive_cell": cell(tight_chain_types[pid].get(ci, set()))
                        or "not_tight_matched",
                    }
                )
            branches = []
            for ft, ids in branch_chains[pid].items():
                kind, equal, different = classify(p["items"], ft)
                br = {
                    "coarse_pattern_id": pid,
                    "fine_items": ft,
                    "fine_tokens": [fine_text[t] for t in ft],
                    "source_category": kind,
                    "side_signature_start_end": [
                        [fine_text[t].split("|")[2], fine_text[t].split("|")[4]] for t in ft
                    ],
                    "primary_chain_count": len(ids),
                    "primary_matched_chain_indices": sorted(ids),
                    "primary_occurrence_count": branch_occurrences[pid][ft],
                    "tight_chain_count": len(tight_branch_chains[pid].get(ft, set())),
                    "tight_occurrence_count": tight_branch_occurrences[pid][ft],
                    "different_fine_pairs_with_equal_coarse": different,
                    "equal_fine_pairs_with_equal_coarse": equal,
                    "side_change_signature_at_equal_coarse_pairs": side_pair_signature(
                        p["items"], ft, fine_text
                    ),
                }
                branch_writer.emit(br)
                branches.append(br)
            if pid in repeated_displayed:
                order = order_tests[pid]["constraints"]
                detail = dict(row)
                detail["matched_chain_indices"] = sorted(matched[pid])
                detail["source_cells"] = ex
                detail["source_marginals_nonadditive"] = mar
                detail["top_branches"] = sorted(
                    branches, key=lambda r: (-r["primary_chain_count"], r["fine_tokens"])
                )[:20]
                detail["branch_count_by_source"] = dict(
                    collections.Counter(b["source_category"] for b in branches)
                )
                side_sets = collections.defaultdict(set)
                side_occurrences = collections.Counter()
                for ft, ids in branch_chains[pid].items():
                    signature = side_pair_signature(p["items"], ft, fine_text)
                    side_sets[signature].update(ids)
                    side_occurrences[signature] += branch_occurrences[pid][ft]
                detail["side_variation_chain_marginals_nonadditive"] = [
                    {
                        "pair_signature": signature,
                        "primary_chain_count": len(ids),
                        "primary_matched_chain_indices": sorted(ids),
                        "primary_occurrence_count": side_occurrences[signature],
                    }
                    for signature, ids in sorted(side_sets.items())
                ]
                detail["primary_shuffle"] = {
                    k: v for k, v in order["primary"].items() if k != "null_counts_199"
                }
                detail["tight_shuffle"] = {
                    k: v for k, v in order["gap0_span10"].items() if k != "null_counts_199"
                }
                display_details.append(detail)
        pattern_writer.emit(row)
    pattern_writer.close()
    branch_writer.close()
    chain_writer.close()
    overall_exclusive, overall_marginal = counts(all_repeat_union_types)
    check(
        sum(map(len, overall_exclusive.values())) == len(all_repeat_union_types),
        "union support is conserved",
    )
    summary = {
        "status": "COMPLETE_DESCRIPTIVE_DEVELOPMENT_AUDIT",
        "frozen_primary_denominator": 16759,
        "all_main_patterns": len(patterns),
        "nonrepeated_main_patterns": len(patterns) - len(repeated),
        "repeated_main_patterns": len(repeated),
        "repeated_main_patterns_by_length": dict(
            collections.Counter(p["length"] for p in repeated.values())
        ),
        "all_pattern_widest_occurrence_tuples_checked": tuple_total,
        "repeated_primary_occurrence_tuples": repeat_tuple_total,
        "repeated_pattern_chain_incidence_count_not_union_support": sum(
            len(matched[pid]) for pid in repeated
        ),
        "repeated_pattern_chain_incidence_exclusive_cells_not_union_support": dict(summary_cells),
        "repeated_pattern_source_presence_counts_nonadditive": dict(pattern_source_presence),
        "distinct_original_chain_union_across_repeated_patterns": len(all_repeat_union_types),
        "original_chain_union_exclusive_source_cells": {
            k: len(v) for k, v in overall_exclusive.items()
        },
        "original_chain_union_marginal_source_counts_nonadditive": {
            k: len(v) for k, v in overall_marginal.items()
        },
        "independent_primary_tuple_recomputed_pattern_chains": independent_recomputed_chains,
        "displayed_repeated_pattern_ids": sorted(repeated_displayed),
        "denominator_or_matching_or_representation_changes": 0,
        "held_out_or_outcome_files_read": [],
    }
    write_json(OUT / "repetition_summary.json", summary)
    write_json(OUT / "displayed_repeated_pattern_details.json", {"patterns": display_details})
    write_json(
        OUT / "definitions.json",
        {
            "analysis_unit": "Original matched chain. Occurrence counts are descriptive, never support.",
            "occurrence_source_definition": {
                "intrinsic": "Among all position pairs with identical coarse tokens, every fine-token pair is identical.",
                "induced": "Among all position pairs with identical coarse tokens, every fine-token pair differs.",
                "mixed": "At least one equal-fine pair and at least one different-fine pair among equal-coarse positions in one occurrence.",
            },
            "chain_cell_definition": "The nonempty set of occurrence categories seen in this original chain for this pattern; seven mutually exclusive cells. intrinsic+induced is two separate source types across occurrences, not necessarily one mixed occurrence.",
            "all_original_union_definition": "Across all repeated patterns, union original chain IDs and categorize the set of occurrence source types observed anywhere in each chain.",
            "pair_denominator_warning": "Repeated groups of three or four tokens create multiple equal-coarse pairs. Pair totals are not counts of actions, chains, or tactical repetitions.",
            "fine_branches": "All exact observed fine tuples restored from original frozen occurrences, including below-threshold fine branches; no reliance on the finite frequent fine candidate list.",
            "side_variation": "Coarsening drops start_side and end_side only. Different fine tokens mapping to the same coarse token therefore differ in at least one of these side fields. Side differences do not prove a switch of play or player movement.",
            "interpretation": "Intrinsic fine-token repetition repeats an encoded action category, not an identical event, player, or tactic. Induced repetition can pool different side paths; keep coarse family and fine-branch identities distinct.",
            "tight_constraint": "Original progression gaps 0 and onset span <=10s. Main gap <=1 and onset span <=20s. These change together; differences cannot be attributed to just gap or just time.",
        },
    )
    hashes_after = {str(p.relative_to(BASE)): hash_file(p) for p in source_paths}
    check(hashes_before == hashes_after, "read-only frozen sources unchanged")
    write_json(
        OUT / "source_hashes.json", {"sha256": hashes_before, "read_only_verification": True}
    )
    self_tests = {
        "AA_same_fine_intrinsic": classify(("A", "A"), ("x", "x"))[0] == "intrinsic",
        "AA_different_fine_induced": classify(("A", "A"), ("x", "y"))[0] == "induced",
        "AAA_xxy_mixed": classify(("A", "A", "A"), ("x", "x", "y"))[0] == "mixed",
        "AABB_intrinsic_and_induced_groups_mixed": classify(
            ("A", "A", "B", "B"), ("x", "x", "y", "z")
        )[0]
        == "mixed",
    }
    for name, passed in self_tests.items():
        check(passed, name)
    write_json(
        OUT / "repetition_audit.json",
        {
            "status": "PASS",
            "checks": checks,
            "errors": 0,
            "tuple_completeness": "Independently direct-enumerated every repeated-pattern matched chain; all original 16759 chains searched for both displayed repeats.",
            "support_and_occurrence_conservation": "All 656 primary and tight original-chain matched sets and occurrence totals equal frozen results; all 244 repeat branch unions conserve coarse support.",
            "self_tests": self_tests,
        },
    )
    lines = [
        "# 粗化重复 token 来源审计 v2",
        "",
        "本审计只解释已经冻结的开发结果；支持度、粒度、匹配边界及16,759条链分母均未更改，不读取留出比赛或机会结果。",
        "",
        f"主约束656个合格粗模式中，412个无重复，244个含重复。244个模式共涉及{summary['distinct_original_chain_union_across_repeated_patterns']:,}条不同原链，产生{repeat_tuple_total:,}个合格occurrence；后一个数不是support。",
        "",
        "对每个合格occurrence，检查粗词相同的所有位置对：fine词全部相同为固有重复；全部不同为粗化诱发重复；两者并存为混合。链内可有多个occurrence，按来源类别集合划入7个互斥格。",
        "",
        "|原链跨全部重复模式的互斥来源集合|原链数|",
        "|---|---:|",
    ]
    for k, ids in overall_exclusive.items():
        lines.append(f"|{k}|{len(ids):,}|")
    lines += [
        "",
        "同一链可匹配多个模式；跨模式支持度不能直接相加。每模式完整链来源、原始位置、fine实例及细分支匹配集合均保存在机器结果中。",
        "",
        "## 两个冻结展示的重复粗模式",
        "",
    ]
    for d in sorted(display_details, key=lambda r: r["pattern_id"]):
        lines += [
            f"### {d['pattern_id']}",
            "",
            " → ".join(d["token_strings"]),
            "",
            f"主约束{d['primary_chain_count']:,}链；紧约束{d['tight_chain_count']:,}链；原始fine实例恢复出{d['all_observed_exact_fine_branch_count']}个不同细分支。细分支支持直接相加为{d['fine_branch_support_sum_nonadditive']:,}，取并集才是{d['fine_branch_support_union']:,}。",
            "",
            "|链级来源互斥格|主约束链数|紧约束链数|",
            "|---|---:|---:|",
        ]
        for k in CELLS:
            lines.append(
                f"|{k}|{d['primary_mutually_exclusive_source_chain_counts'][k]}|{d['tight_mutually_exclusive_source_chain_counts'][k]}|"
            )
        ps, ts = d["primary_shuffle"], d["tight_shuffle"]
        lines += [
            "",
            f"主约束打乱均值{ps['null_mean_count']:.2f}，联合q={ps['joint_family_bh_q']:.6g}；紧约束打乱均值{ts['null_mean_count']:.2f}，联合q={ts['joint_family_bh_q']:.6g}。紧约束未通过“正增量且q≤0.05”筛查，不能称作紧密连续重复横传套路。",
            "",
            "前5个细分支如下；仅为完整结果中的描述性展开，不据其频率重新选择冻结模式。",
            "",
            "|细分支|来源|主链数|紧链数|",
            "|---|---|---:|---:|",
        ]
        for b in d["top_branches"][:5]:
            labels = ["/".join(x) for x in b["side_signature_start_end"]]
            lines.append(
                f"|{' → '.join(labels)}|{b['source_category']}|{b['primary_chain_count']}|{b['tight_chain_count']}|"
            )
        lines += [
            "",
            "重复位置侧区变化的原链并集边际（同链可落入多类，不可相加）：",
            "",
            "|重复位置的侧区差异|原链数|occurrence数|",
            "|---|---:|---:|",
        ]
        for sv in d["side_variation_chain_marginals_nonadditive"]:
            label = ", ".join(x[2] for x in sv["pair_signature"])
            lines.append(f"|{label}|{sv['primary_chain_count']}|{sv['primary_occurrence_count']}|")
        lines += [
            "",
            "完整fine token串及原匹配链集合见`all_observed_fine_branches.jsonl.gz`，非仅依靠达频fine候选。",
            "",
        ]
    lines += [
        "## 解释建议",
        "",
        "重复粗词只能称“同一粗动作类别的再次出现”。主约束支持且超过打乱，可保留为宽松间隔下的重复接续家族；这两个展示模式应附紧约束阴性标签，不使用“连续横传套路”。",
        "",
        "粗化诱发重复明确汇合了不同起止侧区的fine动作；采用粗家族概览时必须同时展开侧区分支及链集合覆盖，不能把家族命名为某一具体左右线路。固有fine重复也只表示相同编码类别重复，不代表同一球员、完全相同动作或既定战术意图。",
        "",
        "不能从粗化诱发来源直接推断转移调度、无球跑动或防守结构；侧区变化本身也不证明完成横向转移。未检查机会结果，因此不评价这些模式是否有效。",
        "",
        f"数值与元组审计通过：{checks:,}项检查、0错误。所有源文件哈希读前读后相同。",
        "",
    ]
    (OUT / "粗化重复token来源分解_v2.md").write_text("\n".join(lines))
    print(
        json.dumps(
            {"summary": summary, "checks": checks, "output": str(OUT)}, ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
