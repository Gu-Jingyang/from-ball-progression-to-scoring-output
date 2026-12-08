#!/usr/bin/env python3
"""Materialize exact paired development inputs. Never enumerate patterns."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import re
import shutil
from collections import Counter
from decimal import Decimal
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
GROUP = BASE.parent
OUT = BASE / "outputs/paired_mining_inputs_v1"
DOCS = ["IMPECT_Project_研究总纲.md", "当前进度.md", "项目文档/研究日志.md"]


def provenance_name(path: Path) -> str:
    """Keep old relative audit names; allow local replay outputs on any drive."""
    return str(path.relative_to(BASE) if path.is_relative_to(BASE) else path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path, exact=False):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line, parse_float=Decimal) if exact else json.loads(line)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def write_rows(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Stable gzip bytes make repeated materialization verifiable by SHA256.
    with path.open("wb") as binary:
        with gzip.GzipFile(filename="", mode="wb", fileobj=binary, mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="\n") as handle:
                for row in values:
                    handle.write(
                        json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                        + "\n"
                    )


def project(token):
    p = token.split("|")
    assert len(p) == 6
    return "|".join(p[i] for i in (0, 1, 3, 5))


def displayed_elapsed(text, period):
    m = re.fullmatch(r"(\d+):(\d{2}\.\d+)(?: \(\+(\d+):(\d{2}\.\d+)\))?", text)
    assert m, text
    minutes, seconds, extra_m, extra_s = m.groups()
    value = Decimal(minutes) * 60 + Decimal(seconds)
    if extra_m is not None:
        value += Decimal(extra_m) * 60 + Decimal(extra_s)
    return value - Decimal(2700) * (period - 1)


def preserve_previous():
    previous = BASE / "outputs/boundary_cause_audit_v1/boundary_audit_delivery_manifest.json"
    receipt_path = OUT / "provenance/previous_delivery_verification.json"
    manifest = read(previous)
    if receipt_path.exists():
        receipt = read(receipt_path)
        assert receipt["previous_manifest_sha256"] == sha(previous)
    else:
        for entry in manifest["artifacts"]:
            assert sha(GROUP / entry["path_from_group"]) == entry["sha256"], entry[
                "path_from_group"
            ]
        relocation = {}
        for doc in DOCS:
            target = OUT / "provenance/previous_documents" / doc
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(GROUP / doc, target)
            relocation[doc] = str(target.relative_to(GROUP))
        receipt = {
            "previous_manifest_path_from_group": str(previous.relative_to(GROUP)),
            "previous_manifest_sha256": sha(previous),
            "previous_document_relocations": relocation,
            "previous_artifacts_verified": len(manifest["artifacts"]),
        }
        save(receipt_path, receipt)
    for entry in manifest["artifacts"]:
        rel = entry["path_from_group"]
        resolved = GROUP / receipt["previous_document_relocations"].get(rel, rel)
        assert sha(resolved) == entry["sha256"], str(resolved)
    return receipt


def main() -> None:
    build(OUT)


def build(output: Path, *, public_freeze: dict | None = None) -> dict:
    """Build the original inputs; public replay binds to the published input freeze."""
    output.mkdir(parents=True, exist_ok=True)
    if public_freeze is None:
        receipt = preserve_previous()
        decision = read(BASE / "outputs/boundary_cause_audit_v1/boundary_revision_assessment.json")
        assert decision["revision_triggered"] is False
        expected_ids = decision["common_ids"]["sha256_sorted_compact_json"]
    else:
        assert public_freeze["segmentation_revision_triggered"] is False
        expected_ids = public_freeze["common_ids_sha256_sorted_compact_json"]
    config_path = BASE / "configs/paired_mining_comparison_v1.json"
    protocol = read(config_path)
    pre = BASE / "outputs/preprocessing_v1"
    parent = read(BASE / "configs/development_experiments_v1.json")
    assert protocol["parent_protocol_version"] == parent["version"] == "1.1.1"
    assert (
        protocol["candidate_grid"]["support"]
        == parent["association_and_sequence"]["support_candidates"]
    )
    assert (
        protocol["candidate_grid"]["emitted_pattern_lengths"]
        == parent["association_and_sequence"]["pattern_lengths"]
    )
    assert not any(protocol["execution_status"].values())
    split = read(BASE / "configs/match_split_v1.json")
    development = split["development"]["match_ids"]
    assert len(development) == len(set(development)) == 216
    ranks = {mid: i + 1 for i, mid in enumerate(development)}
    blocks = {mid: i // 54 + 1 for i, mid in enumerate(development)}
    dictionary = read(BASE / "configs/token_dictionary_v1.json")
    fine = dictionary["vocabulary"]
    assert len(fine) == 841
    fine_lookup = {r["token_id"]: r["token"] for r in fine}
    coarse_words = sorted({project(r["token"]) for r in fine})
    coarse_lookup = {word: f"C{i:03d}" for i, word in enumerate(coarse_words, 1)}
    mapping = [
        {
            "fine_token_id": r["token_id"],
            "fine_token": r["token"],
            "coarse_token_id": coarse_lookup[project(r["token"])],
            "coarse_token": project(r["token"]),
        }
        for r in fine
    ]
    fine_to_coarse = {r["fine_token_id"]: r["coarse_token_id"] for r in mapping}
    assert len(coarse_words) == 165
    main_tx = [
        r
        for r in rows(pre / "token_transactions.jsonl.gz")
        if r["header_variant"] == "primary"
        and r["split"] == "development"
        and r["main_observation_eligible"]
    ]
    assert len(main_tx) == len({r["transaction_id"] for r in main_tx}) == 18137
    episodes = {}
    for ep in rows(pre / "episode_first_ft.jsonl.gz"):
        if (
            ep["header_variant"] != "primary"
            or ep["split"] != "development"
            or not ep["main_observation_eligible"]
        ):
            continue
        episodes[ep["episode_id"]] = {
            k: ep[k]
            for k in [
                "episode_id",
                "parent_id",
                "match_id",
                "period_id",
                "squad_id",
                "first_ft_event_id",
                "first_ft_index",
                "first_ft_phase",
                "first_ft_source",
                "state_at_first_ft",
            ]
        }
        episodes[ep["episode_id"]]["local_first_indices"] = {
            r["chain_id"]: r["indices"][0] for r in ep["local_chain_refs"]
        }
    assert len(episodes) == 16266
    main_tx.sort(
        key=lambda r: (
            ranks[r["match_id"]],
            episodes[r["episode_id"]]["first_ft_index"],
            episodes[r["episode_id"]]["local_first_indices"][r["chain_id"]],
            r["transaction_id"],
        )
    )
    ledger = {}
    maximum_prior_float_residual = Decimal(0)
    main_time_checked = 0
    for record in rows(pre / "token_ledger.jsonl.gz", exact=True):
        if (
            record["header_variant"] != "primary"
            or record["split"] != "development"
            or not record["main_observation_eligible"]
        ):
            continue
        period = record["period_id"]
        assert period in (1, 2)
        published = Decimal(record["raw_clock"]["gameTimeInSec"])
        elapsed = published - Decimal(10000) * (period - 1)
        assert elapsed == displayed_elapsed(record["raw_clock"]["gameTime"], period)
        ticks = elapsed * 10000
        assert ticks == ticks.to_integral_value()
        residual = abs(elapsed - Decimal(record["period_elapsed_s"]))
        maximum_prior_float_residual = max(maximum_prior_float_residual, residual)
        assert residual <= Decimal("0.00000001")
        key = record["token_record_id"]
        assert key not in ledger
        ledger[key] = {
            "token_record_id": key,
            "event_id": record["event_id"],
            "raw_index": record["raw_index"],
            "period_id": period,
            "ordinal": record["chain_progression_ordinal"],
            "raw_clock_text": record["raw_clock"]["gameTime"],
            "published_seconds": str(published),
            "ticks": int(ticks),
            "source_period_elapsed_s_decimal": str(record["period_elapsed_s"]),
            "token_id": record["token_id"],
            "raw_token": record["raw_token"],
            "is_barrier": record["is_barrier"],
        }
        main_time_checked += 1
    assert main_time_checked == 77553
    common = [r for r in main_tx if r["common_eligible"]]
    excluded = [r for r in main_tx if not r["common_eligible"]]
    assert len(common) == 16759 and len(excluded) == 1378
    fine_sequences, coarse_sequences, fine_sets, coarse_sets = [], [], [], []
    slots, contexts, coverage = [], [], []
    lengths, fine_counts, coarse_counts = Counter(), Counter(), Counter()
    duplicate_counts = Counter()
    traces = {}
    for tx in main_tx:
        tid, ep = tx["transaction_id"], episodes[tx["episode_id"]]
        common_flag = tx["common_eligible"]
        assert tx["match_id"] in ranks
        ids = tx["ordered_token_ids_with_barriers"]
        coarse_ids = [fine_to_coarse[t] if t != "UNK" else "UNK" for t in ids]
        records = [ledger[k] for k in tx["ordered_token_record_ids"]]
        assert len(records) == tx["original_progression_count"]
        assert [r["token_id"] for r in records] == ids
        assert [r["raw_index"] for r in records] == tx["original_raw_indices"]
        assert [r["ordinal"] for r in records] == tx["original_chain_action_ordinals"]
        assert [r["raw_token"] for r in records] == tx["ordered_raw_tokens_with_unknowns"]
        assert all(r["period_id"] == ep["period_id"] for r in records)
        known_runs = []
        for run in tx["known_segments"]:
            known_runs.append(
                {
                    "known_segment_id": run["known_segment_id"],
                    "token_record_ids": run["token_record_ids"],
                    "fine_token_ids": run["token_ids"],
                    "coarse_token_ids": [fine_to_coarse[t] for t in run["token_ids"]],
                    "original_chain_action_ordinals": run["original_chain_action_ordinals"],
                    "original_raw_indices": run["original_raw_indices"],
                }
            )
        coverage.append(
            {
                "transaction_id": tid,
                "episode_id": tx["episode_id"],
                "parent_id": tx["parent_id"],
                "chain_id": tx["chain_id"],
                "match_id": tx["match_id"],
                "squad_id": tx["squad_id"],
                "period_id": ep["period_id"],
                "development_match_rank": ranks[tx["match_id"]],
                "time_block": blocks[tx["match_id"]],
                "common_eligible": common_flag,
                "common_ineligibility_reasons": tx["common_ineligibility_reasons"],
                "raw_chain_end_reason": tx["raw_chain_end_reason"],
                "local_window_observation_complete": tx["local_window_observation_complete"],
                "chain_observation_complete": tx["chain_observation_complete"],
                "original_progression_count": tx["original_progression_count"],
                "known_token_count": tx["known_token_count"],
                "barrier_count": tx["barrier_count"],
                "pattern_absence_fully_determinable": tx["pattern_absence_fully_determinable"],
                "known_positive_matches_are_observed_lower_bounds": tx[
                    "known_positive_matches_are_observed_lower_bounds"
                ],
                "fine_sequence_with_unknowns": ids,
                "coarse_sequence_with_unknowns": coarse_ids,
                "token_record_ids": tx["ordered_token_record_ids"],
                "barrier_token_record_ids": tx["barrier_token_record_ids"],
                "known_segments_are_not_transactions": True,
                "known_segments": known_runs if not common_flag else [],
                "role": "common_coverage_record"
                if common_flag
                else "excluded_lower_bound_sidecar_only",
            }
        )
        if not common_flag:
            if (
                tx["raw_chain_end_reason"] in ("FOUL_CONFIRMED_STOP", "OFFSIDE")
                and tx["raw_chain_end_reason"] not in traces
            ):
                traces[tx["raw_chain_end_reason"]] = coverage[-1]
            continue
        assert (
            tx["local_window_observation_complete"]
            and not tx["barrier_count"]
            and all(t != "UNK" for t in ids)
        )
        assert ids == tx["prefixspan_sequence"]
        assert sorted(set(ids)) == tx["apriori_items"]
        n = len(ids)
        lengths[n] += 1
        fine_counts.update(ids)
        coarse_counts.update(coarse_ids)
        duplicate_counts["fine_chains_with_repeats"] += len(set(ids)) < n
        duplicate_counts["coarse_chains_with_repeats"] += len(set(coarse_ids)) < n
        duplicate_counts["chains_with_projection_cardinality_loss"] += len(set(coarse_ids)) < len(
            set(ids)
        )
        duplicate_counts["newly_repeated_chains_after_projection"] += (
            len(set(ids)) == n and len(set(coarse_ids)) < n
        )
        duplicate_counts["fine_distinct_action_slots_summed"] += len(set(ids))
        duplicate_counts["coarse_distinct_action_slots_summed"] += len(set(coarse_ids))
        fine_sequences.append({"transaction_id": tid, "sequence": ids})
        coarse_sequences.append({"transaction_id": tid, "sequence": coarse_ids})
        fine_sets.append({"transaction_id": tid, "items": sorted(set(ids))})
        coarse_sets.append({"transaction_id": tid, "items": sorted(set(coarse_ids))})
        slot = {
            "transaction_id": tid,
            "period_id": ep["period_id"],
            "token_record_ids": tx["ordered_token_record_ids"],
            "event_ids": [r["event_id"] for r in records],
            "raw_indices": tx["original_raw_indices"],
            "original_chain_action_ordinals": tx["original_chain_action_ordinals"],
            "raw_clock_texts": [r["raw_clock_text"] for r in records],
            "published_game_time_in_sec_decimal": [r["published_seconds"] for r in records],
            "period_elapsed_ticks": [r["ticks"] for r in records],
            "source_period_elapsed_s_decimal": [
                r["source_period_elapsed_s_decimal"] for r in records
            ],
        }
        assert all(
            a <= b for a, b in zip(slot["period_elapsed_ticks"], slot["period_elapsed_ticks"][1:])
        )
        slots.append(slot)
        contexts.append(
            {
                "transaction_id": tid,
                "episode_id": tx["episode_id"],
                "parent_id": tx["parent_id"],
                "chain_id": tx["chain_id"],
                "match_id": tx["match_id"],
                "squad_id": tx["squad_id"],
                "period_id": ep["period_id"],
                "development_match_rank": ranks[tx["match_id"]],
                "time_block": blocks[tx["match_id"]],
                "first_ft_event_id": ep["first_ft_event_id"],
                "first_ft_raw_index": ep["first_ft_index"],
                "intersection_first_raw_index": ep["local_first_indices"][tx["chain_id"]],
                "first_ft_phase": ep["first_ft_phase"],
                "first_ft_source": ep["first_ft_source"],
                "state_at_first_ft": ep["state_at_first_ft"],
                "raw_chain_end_reason": tx["raw_chain_end_reason"],
                "original_progression_count": n,
            }
        )
        category = (
            "empty_common"
            if n == 0
            else "single_common"
            if n == 1
            else "projection_collision"
            if len(set(coarse_ids)) < len(set(ids))
            else "multi_common"
        )
        if category not in traces:
            traces[category] = {
                "transaction_id": tid,
                "fine_sequence": ids,
                "coarse_sequence": coarse_ids,
                "fine_tokens": [fine_lookup[t] for t in ids],
                "coarse_tokens": [coarse_words[int(t[1:]) - 1] for t in coarse_ids],
                "action_slots": slot,
                "selection": "first eligible example in frozen input order; no outcome-based choice",
            }
    assert (
        lengths[0] == 694 and lengths[1] == 5281 and sum(n * c for n, c in lengths.items()) == 70656
    )
    assert len(fine_counts) == 826 and len(coarse_counts) == 164
    ordered_ids = [r["transaction_id"] for r in common]
    ids_hash = hashlib.sha256(
        json.dumps(sorted(ordered_ids), separators=(",", ":")).encode()
    ).hexdigest()
    assert ids_hash == expected_ids
    write_rows(output / "fine6/apriori_transactions.jsonl.gz", fine_sets)
    write_rows(output / "fine6/prefixspan_sequences.jsonl.gz", fine_sequences)
    write_rows(output / "coarse4/apriori_transactions.jsonl.gz", coarse_sets)
    write_rows(output / "coarse4/prefixspan_sequences.jsonl.gz", coarse_sequences)
    write_rows(output / "common_action_slots.jsonl.gz", slots)
    write_rows(output / "common_context.jsonl.gz", contexts)
    write_rows(output / "main_local_coverage_ledger.jsonl.gz", coverage)
    save(
        output / "fine_to_coarse_map.json",
        {"version": "1.0.0", "projection_zero_based": [0, 1, 3, 5], "rows": mapping},
    )
    save(
        output / "vocabulary_snapshot.json",
        {
            "fine_dictionary_version": "1.1.0",
            "fine": fine,
            "coarse": [
                {
                    "token_id": coarse_lookup[w],
                    "token": w,
                    "common_action_count": coarse_counts[coarse_lookup[w]],
                }
                for w in coarse_words
            ],
            "fine_dictionary_size": 841,
            "coarse_dictionary_size": 165,
            "fine_common_observed": 826,
            "coarse_common_observed": 164,
            "dictionary_role": "Full frozen fine vocabulary and its deterministic projection; do not prune unobserved words in common subset.",
        },
    )
    block_data = []
    for number in range(1, 5):
        mids = development[(number - 1) * 54 : number * 54]
        all_rows = [r for r in coverage if r["time_block"] == number]
        block_common = [r for r in all_rows if r["common_eligible"]]
        block_data.append(
            {
                "block": number,
                "match_ids": mids,
                "matches": len(mids),
                "all_local_intersections": len(all_rows),
                "common_transactions": len(block_common),
                "not_common_transactions": len(all_rows) - len(block_common),
                "common_parents": len({r["parent_id"] for r in block_common}),
                "common_actions": sum(r["original_progression_count"] for r in block_common),
                "common_empty": sum(r["original_progression_count"] == 0 for r in block_common),
                "common_one_action": sum(
                    r["original_progression_count"] == 1 for r in block_common
                ),
            }
        )
    save(
        output / "development_blocks.json",
        {
            "source": "configs/match_split_v1.json development.match_ids",
            "development_match_ids": development,
            "blocks": block_data,
        },
    )
    save(
        output / "input_unit_manifest.json",
        {
            "ordered_transaction_ids": ordered_ids,
            "same_ids_for_all_four_cells": True,
            "common_denominator": 16759,
            "all_common_parents": len({r["parent_id"] for r in common}),
            "all_common_matches": 216,
            "empty_transaction_ids": [
                r["transaction_id"] for r in common if r["original_progression_count"] == 0
            ],
            "one_action_transaction_ids": [
                r["transaction_id"] for r in common if r["original_progression_count"] == 1
            ],
            "common_ids_sha256_sorted_compact_json": ids_hash,
            "input_order": protocol["time_and_order"]["unit_order"],
            "time_slots": "common_action_slots.jsonl.gz",
            "context": "common_context.jsonl.gz",
        },
    )
    save(
        output / "projection_trace_examples.json",
        {
            "meaning": "Pre-mining identity/projection examples, not frequent patterns or tactical discoveries.",
            "examples": traces,
        },
    )
    sources = [
        config_path,
        BASE / "configs/development_experiments_v1.json",
        BASE / "configs/baseline_comparison_plan.json",
        BASE / "configs/token_dictionary_v1.json",
        BASE / "configs/match_split_v1.json",
        BASE / "configs/segmentation_v0_1.json",
        BASE / "configs/sample_policy_v1.json",
        pre / "token_transactions.jsonl.gz",
        pre / "token_ledger.jsonl.gz",
        pre / "token_common_sample.json",
        pre / "episode_first_ft.jsonl.gz",
    ]
    if public_freeze is None:
        sources += [
            pre / "preprocessing_freeze_v1.json",
            BASE / "粒度敏感性补充协议_v1.md",
            BASE / "outputs/boundary_cause_audit_v1/boundary_revision_assessment.json",
        ]
    summary = {
        "version": "paired_mining_inputs_v1",
        "date": "2026-11-25",
        "status": "BUILT_PENDING_INDEPENDENT_AUDIT_AND_FREEZE",
        "pattern_mining_performed": False,
        "shuffle_performed": False,
        "validation_analysis_performed": False,
        "main_episodes": 16266,
        "all_main_local": 18137,
        "common": 16759,
        "not_common": 1378,
        "empty": 694,
        "one_action": 5281,
        "two_or_more": 10784,
        "actions": 70656,
        "fine_full_vocabulary": 841,
        "fine_observed_vocabulary": 826,
        "coarse_full_vocabulary": 165,
        "coarse_observed_vocabulary": 164,
        "chain_length_counts": dict(sorted(lengths.items())),
        "duplication_descriptives_only": dict(duplicate_counts),
        "exact_clock_check_main_actions": main_time_checked,
        "maximum_old_float_elapsed_residual_seconds": str(maximum_prior_float_residual),
        "ticks_per_second": 10000,
        "common_ids_sha256_sorted_compact_json": ids_hash,
        "source_sha256": {str(p.relative_to(BASE)): sha(p) for p in sources},
        "script_sha256": sha(Path(__file__).resolve()),
        **({"previous_manifest_sha256": receipt["previous_manifest_sha256"]}
           if public_freeze is None else {}),
        "rules": "configs/paired_mining_comparison_v1.json",
        "selected_fine_support": None,
        "selected_four_cell_support": None,
        "limits": [
            "Only complete encodable original common intersections enter all four algorithm inputs.",
            "841/165 are dictionary sizes, 826/164 are observed common-subset vocabularies.",
            "Projection-induced repeats remain action slots; Apriori and sequence semantics differ.",
            "No input snapshot establishes a tactical routine or opportunity benefit.",
        ],
    }
    if public_freeze is not None:
        summary["status"] = "PUBLIC_REPLAY_INPUTS_BUILT_PENDING_HASH_COMPARISON"
        summary["protocol_input_reference"] = "paired_input_freeze_v1.json"
    save(output / "input_snapshot_summary.json", summary)
    print(
        json.dumps(
            {
                k: summary[k]
                for k in [
                    "status",
                    "common",
                    "actions",
                    "fine_full_vocabulary",
                    "coarse_full_vocabulary",
                    "duplication_descriptives_only",
                    "maximum_old_float_elapsed_residual_seconds",
                ]
            },
            ensure_ascii=False,
        )
    )

    return summary


if __name__ == "__main__":
    main()
