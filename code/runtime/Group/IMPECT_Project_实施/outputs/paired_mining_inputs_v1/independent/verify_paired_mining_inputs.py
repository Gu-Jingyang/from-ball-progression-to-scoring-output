#!/usr/bin/env python3
"""Independent read-only verification of paired development mining snapshots.

No production builder or mining module is imported. The expected rows are
reconstructed from the earlier transaction/record ledger and original event
files. This program never mines a pattern or reads validation raw events.
"""

import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path


BASE = Path(__file__).resolve().parents[3]
PAIRED = BASE / "outputs/paired_mining_inputs_v1"
OUT = Path(__file__).resolve().parent
SOURCES = {
    "transactions": BASE / "outputs/preprocessing_v1/token_transactions.jsonl.gz",
    "records": BASE / "outputs/preprocessing_v1/token_ledger.jsonl.gz",
    "episodes": BASE / "outputs/preprocessing_v1/episode_first_ft.jsonl.gz",
    "dictionary": BASE / "configs/token_dictionary_v1.json",
    "split": BASE / "configs/match_split_v1.json",
    "boundary_decision": BASE / "outputs/boundary_cause_audit_v1/boundary_revision_assessment.json",
}
CLOCK = re.compile(r"^(\d+):(\d+(?:\.\d+)?)(?: \(\+(\d+):(\d+(?:\.\d+)?)\))?$")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def selected(row):
    return (
        row["header_variant"] == "primary"
        and row["split"] == "development"
        and row["main_observation_eligible"]
    )


def coarse(token):
    fields = token.split("|")
    if len(fields) != 6:
        raise ValueError(f"Expected six components: {token}")
    return "|".join(fields[i] for i in (0, 1, 3, 5))


def ticks_from_text(clock, period):
    match = CLOCK.fullmatch(clock)
    if match is None:
        raise ValueError(f"Unrecognised published clock {clock!r}")
    minute, second, added_minute, added_second = match.groups()
    elapsed = Decimal(minute) * 60 + Decimal(second) - 2700 * (period - 1)
    if added_minute is not None:
        elapsed += Decimal(added_minute) * 60 + Decimal(added_second)
    ticks = elapsed * 10000
    if ticks != ticks.to_integral_value():
        raise ValueError("Clock does not fit the 100 microsecond grid")
    return int(ticks)


def main():
    checks, errors = Counter(), []

    def check(name, condition, **context):
        checks[name] += 1
        if not condition:
            errors.append({"check": name, **context})

    source_hash_before = {name: digest(path) for name, path in SOURCES.items()}
    split = json.loads(SOURCES["split"].read_text(encoding="utf-8"))
    dev_ids = split["development"]["match_ids"]
    validation_ids = set(split["validation"]["match_ids"])
    rank = {mid: i + 1 for i, mid in enumerate(dev_ids)}
    blocks = {mid: i // 54 + 1 for i, mid in enumerate(dev_ids)}
    check("development_216_unique", len(dev_ids) == len(set(dev_ids)) == 216)
    check("validation_disjoint", not set(dev_ids) & validation_ids)
    check("four_54_match_blocks", Counter(blocks.values()) == {1: 54, 2: 54, 3: 54, 4: 54})

    transactions = {x["transaction_id"]: x for x in rows(SOURCES["transactions"]) if selected(x)}
    records = {x["token_record_id"]: x for x in rows(SOURCES["records"]) if selected(x)}
    episodes = {x["episode_id"]: x for x in rows(SOURCES["episodes"]) if selected(x)}
    common = {tid: tx for tid, tx in transactions.items() if tx["common_eligible"]}
    check("source_all_18137", len(transactions) == 18137)
    check("source_common_16759", len(common) == 16759)
    check("source_episodes_16266", len(episodes) == 16266)
    check("source_record_77553", len(records) == 77553)

    needed = {x["event_id"] for x in records.values()}
    raw_events, raw_hashes, intersection_indices, raw_match_ids = {}, {}, {}, {}
    needed_intersections = {
        eid for tx in transactions.values() for eid in tx["intersection_event_ids"]
    }
    raw_root = BASE.parent / "IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"
    for mid in dev_ids:
        path = raw_root / f"events_{mid}.json"
        raw_hashes[str(mid)] = digest(path)
        events = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
        for event in events:
            if event["id"] in needed_intersections:
                intersection_indices[event["id"]] = event["index"]
            if event["id"] in needed:
                check("raw_event_unique", event["id"] not in raw_events, event_id=event["id"])
                raw_events[event["id"]] = event
                raw_match_ids[event["id"]] = mid
    check("all_record_events_found", len(raw_events) == len(needed))

    source_vocab = json.loads(SOURCES["dictionary"].read_text(encoding="utf-8"))["vocabulary"]
    fine_raw = {x["token_id"]: x["token"] for x in source_vocab}
    coarse_words = sorted({coarse(word) for word in fine_raw.values()})
    check("source_dictionary841_coarse165", len(fine_raw) == 841 and len(coarse_words) == 165)

    snapshots = [
        PAIRED / "fine_to_coarse_map.json",
        PAIRED / "vocabulary_snapshot.json",
        PAIRED / "development_blocks.json",
        PAIRED / "input_unit_manifest.json",
        PAIRED / "input_snapshot_summary.json",
        PAIRED / "common_action_slots.jsonl.gz",
        PAIRED / "common_context.jsonl.gz",
        PAIRED / "main_local_coverage_ledger.jsonl.gz",
    ] + [
        PAIRED / layer / name
        for layer in ("fine6", "coarse4")
        for name in ("apriori_transactions.jsonl.gz", "prefixspan_sequences.jsonl.gz")
    ]
    snapshot_hashes = {str(path.relative_to(BASE)): digest(path) for path in snapshots}
    mapping_json = json.loads((PAIRED / "fine_to_coarse_map.json").read_text(encoding="utf-8"))
    mapping = {row["fine_token_id"]: row for row in mapping_json["rows"]}
    check("mapping841_unique", len(mapping_json["rows"]) == len(mapping) == 841)
    check("mapping_projection_indices", mapping_json["projection_zero_based"] == [0, 1, 3, 5])
    check("mapping_exact_source_keys", set(mapping) == set(fine_raw))
    expected_coarse_ids = {word: f"C{i + 1:03d}" for i, word in enumerate(coarse_words)}
    for fid, word in fine_raw.items():
        item = mapping[fid]
        check("map_fine_word", item["fine_token"] == word, token_id=fid)
        check("map_exact_projection", item["coarse_token"] == coarse(word), token_id=fid)
        check(
            "map_deterministic_coarse_id",
            item["coarse_token_id"] == expected_coarse_ids[coarse(word)],
            token_id=fid,
        )
    projected = {fid: item["coarse_token_id"] for fid, item in mapping.items()}
    vocab = json.loads((PAIRED / "vocabulary_snapshot.json").read_text(encoding="utf-8"))
    check("fine_vocab_unchanged", vocab["fine"] == source_vocab)
    check("coarse_vocab_165", len(vocab["coarse"]) == 165)
    check(
        "coarse_vocab_exact",
        {x["token_id"]: x["token"] for x in vocab["coarse"]}
        == {v: k for k, v in expected_coarse_ids.items()},
    )

    def indexed(path, expected_ids):
        result, order = {}, []
        for row in rows(path):
            tid = row["transaction_id"]
            check(
                "snapshot_unique_transaction",
                tid not in result,
                file=str(path.relative_to(PAIRED)),
                transaction_id=tid,
            )
            result[tid] = row
            order.append(tid)
        check(
            "snapshot_exact_transaction_ids",
            set(result) == set(expected_ids),
            file=str(path.relative_to(PAIRED)),
        )
        return result, order

    # Empty chains contain no progression records; original intersection event
    # indices must be obtained from raw events rather than guessed from tokens.
    def intersection_start(tx):
        return min(intersection_indices[eid] for eid in tx["intersection_event_ids"])

    expected_order = sorted(
        common,
        key=lambda tid: (
            rank[common[tid]["match_id"]],
            common[tid]["first_ft_index"],
            intersection_start(common[tid]),
            tid,
        ),
    )

    inputs = {}
    for layer in ("fine6", "coarse4"):
        for kind, filename in (
            ("items", "apriori_transactions.jsonl.gz"),
            ("sequence", "prefixspan_sequences.jsonl.gz"),
        ):
            value, order = indexed(PAIRED / layer / filename, common)
            check("snapshot_common_order", order == expected_order, layer=layer, kind=kind)
            for row in value.values():
                check(
                    "algorithm_input_whitelist",
                    set(row) == {"transaction_id", kind},
                    layer=layer,
                    kind=kind,
                    transaction_id=row["transaction_id"],
                )
            inputs[(layer, kind)] = value
    slots, slot_order = indexed(PAIRED / "common_action_slots.jsonl.gz", common)
    contexts, context_order = indexed(PAIRED / "common_context.jsonl.gz", common)
    coverage, coverage_order = indexed(PAIRED / "main_local_coverage_ledger.jsonl.gz", transactions)
    check("slot_context_common_order", slot_order == context_order == expected_order)

    all_block, common_block = defaultdict(Counter), defaultdict(Counter)
    block_parents = defaultdict(set)
    lengths, fine_counts, coarse_counts, duplicates = Counter(), Counter(), Counter(), Counter()
    end_all, end_common, exclusion_partition = Counter(), Counter(), Counter()
    record_ticks = {}
    max_float_residual = Decimal(0)
    for rid, rec in records.items():
        event = raw_events[rec["event_id"]]
        pid = rec["period_id"]
        check(
            "record_raw_event_id_index",
            rec["event_id"] == event["id"] and rec["raw_index"] == event["index"],
            token_record_id=rid,
        )
        check("record_raw_period", pid == event["periodId"], token_record_id=rid)
        check(
            "record_original_match",
            rec["match_id"] == raw_match_ids[rec["event_id"]],
            token_record_id=rid,
        )
        check(
            "record_raw_action",
            rec["action_type"] == event["actionType"] and rec["raw_action"] == event["action"],
            token_record_id=rid,
        )
        check(
            "record_raw_clock_text",
            rec["raw_clock"]["gameTime"] == event["gameTime"]["gameTime"],
            token_record_id=rid,
        )
        numeric = Decimal(str(event["gameTime"]["gameTimeInSec"])) - 10000 * (pid - 1)
        ticks = numeric * 10000
        check("numeric_tick_exact", ticks == ticks.to_integral_value(), token_record_id=rid)
        check(
            "published_clock_double_source",
            int(ticks) == ticks_from_text(event["gameTime"]["gameTime"], pid),
            token_record_id=rid,
        )
        record_ticks[rid] = int(ticks)
        max_float_residual = max(
            max_float_residual, abs(Decimal(str(rec["period_elapsed_s"])) - numeric)
        )

    for tid, tx in transactions.items():
        ep = episodes[tx["episode_id"]]
        cov = coverage[tid]
        block = blocks[tx["match_id"]]
        all_block[block]["all_local_intersections"] += 1
        end_all[tx["raw_chain_end_reason"]] += 1
        expected_common = tx["local_window_observation_complete"] and tx["barrier_count"] == 0
        check(
            "common_rule_recomputed", tx["common_eligible"] == expected_common, transaction_id=tid
        )
        for key in (
            "transaction_id",
            "episode_id",
            "parent_id",
            "chain_id",
            "match_id",
            "squad_id",
            "common_eligible",
            "common_ineligibility_reasons",
            "raw_chain_end_reason",
            "local_window_observation_complete",
            "chain_observation_complete",
            "original_progression_count",
            "known_token_count",
            "barrier_count",
            "pattern_absence_fully_determinable",
            "known_positive_matches_are_observed_lower_bounds",
            "barrier_token_record_ids",
        ):
            check("coverage_original_field", cov[key] == tx[key], transaction_id=tid, field=key)
        check(
            "coverage_identity_order",
            cov["period_id"] == ep["period_id"]
            and cov["development_match_rank"] == rank[tx["match_id"]]
            and cov["time_block"] == block,
            transaction_id=tid,
        )
        check(
            "coverage_record_ids",
            cov["token_record_ids"] == tx["ordered_token_record_ids"],
            transaction_id=tid,
        )
        seq = tx["ordered_token_ids_with_barriers"]
        coarse_seq = [projected[x] if x != "UNK" else "UNK" for x in seq]
        check(
            "coverage_fine_original_order",
            cov["fine_sequence_with_unknowns"] == seq,
            transaction_id=tid,
        )
        check(
            "coverage_coarse_original_order",
            cov["coarse_sequence_with_unknowns"] == coarse_seq,
            transaction_id=tid,
        )
        check(
            "known_segments_not_transactions",
            cov["known_segments_are_not_transactions"] is True,
            transaction_id=tid,
        )
        check(
            "barrier_position_unchanged",
            [i for i, x in enumerate(seq) if x == "UNK"]
            == [i for i, x in enumerate(coarse_seq) if x == "UNK"],
            transaction_id=tid,
        )
        if not tx["common_eligible"]:
            all_block[block]["not_common_transactions"] += 1
            partition = (
                "complete" if tx["local_window_observation_complete"] else "incomplete"
            ) + ("_with_barrier" if tx["barrier_count"] else "_without_barrier")
            exclusion_partition[partition] += 1
            check(
                "excluded_role",
                cov["role"] == "excluded_lower_bound_sidecar_only",
                transaction_id=tid,
            )
            expected_segments = [
                {
                    "known_segment_id": s["known_segment_id"],
                    "token_record_ids": s["token_record_ids"],
                    "fine_token_ids": s["token_ids"],
                    "coarse_token_ids": [projected[x] for x in s["token_ids"]],
                    "original_chain_action_ordinals": s["original_chain_action_ordinals"],
                    "original_raw_indices": s["original_raw_indices"],
                }
                for s in tx["known_segments"]
            ]
            check(
                "excluded_known_segments_exact",
                cov["known_segments"] == expected_segments,
                transaction_id=tid,
            )
            continue
        check(
            "common_role_no_extra_segments",
            cov["role"] == "common_coverage_record" and cov["known_segments"] == [],
            transaction_id=tid,
        )
        n = len(seq)
        lengths[n] += 1
        fine_counts.update(seq)
        coarse_counts.update(coarse_seq)
        duplicates["fine_chains_with_repeats"] += n > len(set(seq))
        duplicates["coarse_chains_with_repeats"] += n > len(set(coarse_seq))
        duplicates["chains_with_projection_cardinality_loss"] += len(set(seq)) > len(
            set(coarse_seq)
        )
        duplicates["newly_repeated_chains_after_projection"] += n == len(set(seq)) and n > len(
            set(coarse_seq)
        )
        duplicates["fine_distinct_action_slots_summed"] += len(set(seq))
        duplicates["coarse_distinct_action_slots_summed"] += len(set(coarse_seq))
        common_block[block]["common_transactions"] += 1
        common_block[block]["common_actions"] += n
        common_block[block]["common_empty"] += n == 0
        common_block[block]["common_one_action"] += n == 1
        block_parents[block].add(tx["parent_id"])
        end_common[tx["raw_chain_end_reason"]] += 1
        for layer, expected_seq in (("fine6", seq), ("coarse4", coarse_seq)):
            check(
                "sequence_exact_including_repeats",
                inputs[(layer, "sequence")][tid]["sequence"] == expected_seq,
                transaction_id=tid,
                layer=layer,
            )
            check(
                "apriori_set_after_projection",
                inputs[(layer, "items")][tid]["items"] == sorted(set(expected_seq)),
                transaction_id=tid,
                layer=layer,
            )
            check(
                "sequence_length_unchanged",
                len(inputs[(layer, "sequence")][tid]["sequence"])
                == tx["original_progression_count"],
                transaction_id=tid,
                layer=layer,
            )
        slot = slots[tid]
        rr = [records[rid] for rid in tx["ordered_token_record_ids"]]
        check("slot_period", slot["period_id"] == ep["period_id"], transaction_id=tid)
        expected_arrays = {
            "token_record_ids": tx["ordered_token_record_ids"],
            "event_ids": [r["event_id"] for r in rr],
            "raw_indices": tx["original_raw_indices"],
            "original_chain_action_ordinals": tx["original_chain_action_ordinals"],
            "raw_clock_texts": [r["raw_clock"]["gameTime"] for r in rr],
            "period_elapsed_ticks": [record_ticks[r["token_record_id"]] for r in rr],
            "source_period_elapsed_s_decimal": [str(r["period_elapsed_s"]) for r in rr],
        }
        for key, value in expected_arrays.items():
            check("action_slot_array", slot[key] == value, transaction_id=tid, field=key)
        check(
            "published_decimal_array",
            len(slot["published_game_time_in_sec_decimal"]) == len(rr)
            and all(
                Decimal(value)
                == Decimal(str(raw_events[r["event_id"]]["gameTime"]["gameTimeInSec"]))
                for value, r in zip(slot["published_game_time_in_sec_decimal"], rr)
            ),
            transaction_id=tid,
        )
        check(
            "slot_original_identity_ordinal",
            all(
                r["transaction_id"] == tid
                and r["chain_id"] == tx["chain_id"]
                and r["chain_progression_ordinal"] == ordinal
                for r, ordinal in zip(rr, tx["original_chain_action_ordinals"])
            ),
            transaction_id=tid,
        )
        check(
            "slot_sequence_matches_record_tokens",
            [r["token_id"] for r in rr] == seq,
            transaction_id=tid,
        )
        check(
            "slot_monotone_indices_ordinals_ticks",
            all(a < b for a, b in zip(slot["raw_indices"], slot["raw_indices"][1:]))
            and all(
                a < b
                for a, b in zip(
                    slot["original_chain_action_ordinals"],
                    slot["original_chain_action_ordinals"][1:],
                )
            )
            and all(
                a <= b
                for a, b in zip(slot["period_elapsed_ticks"], slot["period_elapsed_ticks"][1:])
            ),
            transaction_id=tid,
        )
        context = contexts[tid]
        expected_context = {
            "transaction_id": tid,
            "episode_id": tx["episode_id"],
            "parent_id": tx["parent_id"],
            "chain_id": tx["chain_id"],
            "match_id": tx["match_id"],
            "squad_id": tx["squad_id"],
            "period_id": ep["period_id"],
            "development_match_rank": rank[tx["match_id"]],
            "time_block": block,
            "first_ft_event_id": tx["first_ft_event_id"],
            "first_ft_raw_index": tx["first_ft_index"],
            "first_ft_phase": ep["first_ft_phase"],
            "first_ft_source": ep["first_ft_source"],
            "state_at_first_ft": ep["state_at_first_ft"],
            "raw_chain_end_reason": tx["raw_chain_end_reason"],
            "original_progression_count": tx["original_progression_count"],
        }
        for key, value in expected_context.items():
            check("context_original_field", context[key] == value, transaction_id=tid, field=key)
        check(
            "context_no_validation", context["match_id"] not in validation_ids, transaction_id=tid
        )
        check(
            "context_intersection_first_index",
            context["intersection_first_raw_index"] == intersection_start(tx),
            transaction_id=tid,
        )

    blocks_file = json.loads((PAIRED / "development_blocks.json").read_text(encoding="utf-8"))
    check("development_block_original_match_order", blocks_file["development_match_ids"] == dev_ids)
    block_summary = []
    for row in blocks_file["blocks"]:
        block = row["block"]
        check(
            "block_exact_ids",
            row["match_ids"] == dev_ids[(block - 1) * 54 : block * 54],
            block=block,
        )
        check("block_matches54", row["matches"] == 54, block=block)
        expected = {
            **dict(all_block[block]),
            **dict(common_block[block]),
            "common_parents": len(block_parents[block]),
        }
        for key, value in expected.items():
            check("block_counter", row[key] == value, block=block, field=key)
        block_summary.append({"block": block, **expected})
    unit = json.loads((PAIRED / "input_unit_manifest.json").read_text(encoding="utf-8"))
    sorted_ids_sha = hashlib.sha256(
        json.dumps(sorted(common), separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    check("unit_manifest_ordered_ids", unit["ordered_transaction_ids"] == expected_order)
    check(
        "unit_manifest_denominator",
        unit["common_denominator"] == 16759 and unit["same_ids_for_all_four_cells"] is True,
    )
    check(
        "unit_manifest_empty_ids",
        unit["empty_transaction_ids"]
        == [tid for tid in expected_order if not common[tid]["original_progression_count"]],
    )
    check(
        "unit_manifest_single_ids",
        unit["one_action_transaction_ids"]
        == [tid for tid in expected_order if common[tid]["original_progression_count"] == 1],
    )
    check("unit_manifest_hash", unit["common_ids_sha256_sorted_compact_json"] == sorted_ids_sha)
    check(
        "unit_manifest_parent_match_counts",
        unit["all_common_parents"] == len({t["parent_id"] for t in common.values()})
        and unit["all_common_matches"] == 216,
    )
    decision = json.loads(SOURCES["boundary_decision"].read_text(encoding="utf-8"))
    check(
        "boundary_common_id_hash_unchanged",
        decision["common_ids"]["sha256_sorted_compact_json"] == sorted_ids_sha,
    )
    check(
        "exclusion_partition_unchanged",
        dict(exclusion_partition) == decision["existing_exclusion_selection"]["partitions"],
    )
    check(
        "foul_offside_exclusion_preserved",
        end_all["FOUL_CONFIRMED_STOP"] == 721
        and end_all["OFFSIDE"] == 203
        and not end_common["FOUL_CONFIRMED_STOP"]
        and not end_common["OFFSIDE"],
    )
    for row in vocab["coarse"]:
        check(
            "coarse_vocabulary_action_count",
            row["common_action_count"] == coarse_counts[row["token_id"]],
            token_id=row["token_id"],
        )
    summary = json.loads((PAIRED / "input_snapshot_summary.json").read_text(encoding="utf-8"))
    expected_counts = {
        "main_episodes": len(episodes),
        "all_main_local": len(transactions),
        "common": len(common),
        "not_common": len(transactions) - len(common),
        "empty": lengths[0],
        "one_action": lengths[1],
        "two_or_more": sum(v for k, v in lengths.items() if k >= 2),
        "actions": sum(k * v for k, v in lengths.items()),
        "fine_full_vocabulary": 841,
        "coarse_full_vocabulary": 165,
        "fine_observed_vocabulary": len(fine_counts),
        "coarse_observed_vocabulary": len(coarse_counts),
        "exact_clock_check_main_actions": len(records),
        "ticks_per_second": 10000,
    }
    for key, value in expected_counts.items():
        check("summary_recomputed", summary[key] == value, field=key)
    check("summary_duplication", summary["duplication_descriptives_only"] == dict(duplicates))
    check(
        "summary_length_counts",
        summary["chain_length_counts"] == {str(k): v for k, v in sorted(lengths.items())},
    )
    check(
        "summary_float_residual",
        Decimal(summary["maximum_old_float_elapsed_residual_seconds"]) == max_float_residual,
    )
    check(
        "no_execution_or_support_selection",
        not summary["pattern_mining_performed"]
        and not summary["shuffle_performed"]
        and not summary["validation_analysis_performed"]
        and summary["selected_fine_support"] is None
        and summary["selected_four_cell_support"] is None,
    )
    for relative, expected_hash in summary["source_sha256"].items():
        check("summary_source_hash", digest(BASE / relative) == expected_hash, path=relative)
    check(
        "summary_builder_hash",
        digest(BASE / "src/build_paired_mining_inputs.py") == summary["script_sha256"],
    )
    for path in snapshots:
        check(
            "snapshot_unchanged_during_check",
            digest(path) == snapshot_hashes[str(path.relative_to(BASE))],
            path=str(path.relative_to(BASE)),
        )
    for name, path in SOURCES.items():
        check(
            "source_unchanged_during_check", digest(path) == source_hash_before[name], source=name
        )

    result = {
        "version": "paired_mining_inputs_independent_verification_v1",
        "date": "2026-11-25",
        "status": "PASS" if not errors else "FAIL",
        "passed": not errors,
        "checks": sum(checks.values()),
        "error_count": len(errors),
        "errors": errors,
        "check_counts": dict(sorted(checks.items())),
        "error_details": errors[:100],
        "scope": "216 development matches only; no production builder imports, no pattern mining, no validation raw event reads",
        "counts": expected_counts,
        "duplication_descriptives_only": dict(duplicates),
        "exclusion_partition": dict(exclusion_partition),
        "development_blocks": block_summary,
        "common_ids_sha256_sorted_compact_json": sorted_ids_sha,
        "maximum_old_float_elapsed_residual_seconds": str(max_float_residual),
        "source_sha256": {
            str(path.relative_to(BASE)): source_hash_before[name] for name, path in SOURCES.items()
        },
        "hash_path_base": "Group/IMPECT_Project_实施",
        "raw_development_event_sha256": raw_hashes,
        "snapshot_sha256": snapshot_hashes,
        "verifier_script_sha256": digest(Path(__file__)),
        "script_sha256": digest(Path(__file__)),
    }
    (OUT / "independent_paired_input_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = [
        "# 粗细输入独立核验",
        "",
        f"状态：{result['status']}；{result['checks']:,} 项核对，{len(errors)} 项错误。",
        "",
        "以原 token transactions、record ledger、episode、冻结字典及 216 份原始 event 文件独立重建预期；未导入生产构建器，未执行模式挖掘，未读取 90 场留出原事件。",
        "",
        "四格输入逐链 ID、顺序与动作槽位完全核对；细词投影后保留重复，Apriori 在投影后取集合。原始字符串与 numeric 时钟独立重算 100 微秒 tick，包含上下半场和补时。",
        "",
        f"共同链 {len(common):,}，动作 {expected_counts['actions']:,}；空链 {lengths[0]:,}，单动作链 {lengths[1]:,}。全部 {len(transactions):,} 条交集及 {len(transactions) - len(common):,} 条排除记录保留原 ID、屏障和已知段；后者不计作新增交易。",
        "",
        "确认犯规结尾 721 条、越位结尾 203 条仍全部排除于共同分母；这是原有编码覆盖边界，未通过粗化补齐端点。",
        "",
        "完整检查计数、逐项哈希、4 块分母及重复变化见同目录 independent_paired_input_audit.json。",
    ]
    (OUT / "independent_verification.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": result["status"],
                "checks": result["checks"],
                "errors": len(errors),
                "first_errors": errors[:10],
            },
            ensure_ascii=False,
        )
    )
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
