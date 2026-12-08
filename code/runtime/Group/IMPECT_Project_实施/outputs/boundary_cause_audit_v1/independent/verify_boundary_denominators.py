#!/usr/bin/env python3
"""Independent, development-only chain denominator and boundary-ledger checks.

Does not import the primary audit or any preprocessing implementation. Existing
inputs are read only. Compressed mixed-split files are streamed, then selected
on primary/development before numerical checks and summaries.
"""

import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


BASE = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
PATHS = {
    "episodes": BASE / "outputs/preprocessing_v1/episode_first_ft.jsonl.gz",
    "transactions": BASE / "outputs/preprocessing_v1/token_transactions.jsonl.gz",
    "ledger": BASE / "outputs/preprocessing_v1/token_ledger.jsonl.gz",
    "episode_coverage": BASE / "outputs/preprocessing_v1/token_episode_coverage.jsonl.gz",
    "local_chain": BASE / "outputs/representation_v0_1/local_chain.jsonl.gz",
    "standard_action": BASE / "outputs/representation_v0_1/standard_action.jsonl.gz",
    "common_manifest": BASE / "outputs/preprocessing_v1/token_common_sample.json",
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def selected(row):
    return row["header_variant"] == "primary" and row["split"] == "development"


def length_bin(n):
    return "empty" if n == 0 else "one_action" if n == 1 else "two_or_more"


def main():
    initial_hashes = {name: sha(path) for name, path in PATHS.items()}
    errors, checks = [], Counter()

    def check(name, condition, **context):
        checks[name] += 1
        if not condition:
            errors.append({"check": name, **context})

    episodes = {}
    matches = set()
    for ep in rows(PATHS["episodes"]):
        if not selected(ep) or not ep["main_observation_eligible"]:
            continue
        check("unique_episode", ep["episode_id"] not in episodes, episode_id=ep["episode_id"])
        episodes[ep["episode_id"]] = ep
        matches.add(ep["match_id"])
    txs, txs_by_ep = {}, defaultdict(list)
    for tx in rows(PATHS["transactions"]):
        if not selected(tx) or not tx["main_observation_eligible"]:
            continue
        tid, eid = tx["transaction_id"], tx["episode_id"]
        check("unique_transaction", tid not in txs, transaction_id=tid)
        check("transaction_episode_exists", eid in episodes, transaction_id=tid)
        txs[tid] = tx
        txs_by_ep[eid].append(tid)
    needed_cids = {tx["chain_id"] for tx in txs.values() if tx["chain_id"] is not None}
    chains = {}
    for chain in rows(PATHS["local_chain"]):
        if chain["match_id"] in matches and chain["chain_id"] in needed_cids:
            check("unique_saved_local", chain["chain_id"] not in chains, chain_id=chain["chain_id"])
            chains[chain["chain_id"]] = chain
    needed_events = {event for chain in chains.values() for event in chain["event_ids"]}
    actions = {}
    for action in rows(PATHS["standard_action"]):
        if action["match_id"] not in matches or action["event_id"] not in needed_events:
            continue
        # Only retain fields needed for independent identity and time checks.
        aid = action["event_id"]
        check("unique_standard_action", aid not in actions, event_id=aid)
        actions[aid] = {
            k: action.get(k)
            for k in (
                "event_id",
                "parent_id",
                "chain_id",
                "index",
                "period_id",
                "squad_id",
                "action_type",
                "action",
                "period_elapsed_s",
                "is_progression_unit",
            )
        }
    records = {}
    for record in rows(PATHS["ledger"]):
        if not selected(record) or not record["main_observation_eligible"]:
            continue
        rid = record["token_record_id"]
        check("unique_ledger_record", rid not in records, token_record_id=rid)
        records[rid] = {
            k: record[k]
            for k in (
                "event_id",
                "episode_id",
                "chain_id",
                "transaction_id",
                "raw_index",
                "token_id",
                "raw_token",
                "period_elapsed_s",
                "chain_progression_ordinal",
                "is_barrier",
                "barrier_reasons",
            )
        }

    aggregate = Counter()
    reasons, barrier_reasons, barrier_raw_actions = Counter(), Counter(), Counter()
    common_lengths, main_lengths, raw_end_main, raw_end_common = (
        Counter(),
        Counter(),
        Counter(),
        Counter(),
    )
    matrix = defaultdict(Counter)
    effective_matrix = defaultdict(Counter)
    excluded_partition, excluded_end_partition = Counter(), defaultdict(Counter)
    excluded_prefix = Counter()
    main_common_episode = Counter()
    used_records, used_chain_refs = set(), set()
    common_ids = set()
    raw_end_fully_seen_ids = set()
    main_reference_count = sum(len(ep["local_chain_refs"]) for ep in episodes.values())
    for eid, ep in episodes.items():
        refs = {r["chain_id"]: r for r in ep["local_chain_refs"]}
        actual_cids = {txs[tid]["chain_id"] for tid in txs_by_ep[eid]}
        check(
            "exact_episode_transaction_local_refs",
            actual_cids == set(refs) if refs else actual_cids == {None},
            episode_id=eid,
        )
        all_ep_ids = []
        all_progression = []
        for tid in txs_by_ep[eid]:
            tx = txs[tid]
            ref = refs.get(tx["chain_id"])
            cid = tx["chain_id"]
            n = tx["original_progression_count"]
            main_lengths[n] += 1
            raw_end_main[str(tx["raw_chain_end_reason"])] += 1
            aggregate["main_transactions"] += 1
            aggregate["main_progression_occurrences"] += n
            aggregate["main_unknown_barrier_occurrences"] += tx["barrier_count"]
            aggregate["main_transactions_with_barriers"] += bool(tx["barrier_count"])
            aggregate["main_incomplete_intersections"] += not tx[
                "local_window_observation_complete"
            ]
            aggregate["main_incomplete_raw_chains"] += not tx["chain_observation_complete"]
            aggregate["unknown_and_incomplete_overlap"] += bool(
                tx["barrier_count"] and not tx["local_window_observation_complete"]
            )
            aggregate["window_exclusive_stop_affected_transactions"] += (
                ep["exclusive_stop_index"] is not None
            )
            reasons.update(tx["common_ineligibility_reasons"])
            check(
                "transaction_array_lengths",
                all(
                    len(tx[key]) == n
                    for key in (
                        "ordered_token_record_ids",
                        "ordered_token_ids_with_barriers",
                        "ordered_raw_tokens_with_unknowns",
                        "original_chain_action_ordinals",
                        "original_raw_indices",
                        "period_elapsed_s",
                    )
                ),
                transaction_id=tid,
            )
            expected_common = bool(
                ep["main_observation_eligible"]
                and ref is not None
                and ref["window_followup_complete"]
                and tx["barrier_count"] == 0
            )
            check(
                "common_eligibility_recomputed",
                tx["common_eligible"] == expected_common,
                transaction_id=tid,
            )
            check(
                "segment_not_new_transaction",
                tx["segments_are_not_transactions"] is True,
                transaction_id=tid,
            )
            check(
                "apriori_prefixspan_same_sample",
                (tx["apriori_items"] is not None) == expected_common
                and (tx["prefixspan_sequence"] is not None) == expected_common,
                transaction_id=tid,
            )
            if ref:
                used_chain_refs.add((eid, cid))
                check("saved_local_exists", cid in chains, transaction_id=tid)
                chain = chains[cid]
                check(
                    "raw_end_matches_saved_local",
                    tx["raw_chain_end_reason"] == chain["end_reason"] == ref["end_reason"],
                    transaction_id=tid,
                )
                expected_intersection = [
                    i for i in chain["event_ids"] if i in set(ep["behavior_event_ids"])
                ]
                check(
                    "exact_saved_local_episode_intersection",
                    expected_intersection == ref["event_ids"] == tx["intersection_event_ids"],
                    transaction_id=tid,
                )
                check(
                    "window_completeness_matches_ref",
                    tx["local_window_observation_complete"] == ref["window_followup_complete"],
                    transaction_id=tid,
                )
                original_last_index = actions[chain["event_ids"][-1]]["index"]
                includes_end = (
                    ep["exclusive_stop_index"] is None
                    or original_last_index < ep["exclusive_stop_index"]
                )
                check(
                    "raw_end_inclusion_recomputed",
                    ref["window_includes_chain_end"] == includes_end,
                    transaction_id=tid,
                )
                aggregate["clipped_before_raw_chain_end"] += not includes_end
                if includes_end:
                    raw_end_fully_seen_ids.add(tid)
                actual_tail = chain["end_reason"] if includes_end else ep["stop_rule"]
                expected_eids = [
                    i for i in ep["progression_event_ids"] if i in set(ref["event_ids"])
                ]
                check(
                    "exact_progression_events_per_intersection",
                    [records[rid]["event_id"] for rid in tx["ordered_token_record_ids"]]
                    == expected_eids,
                    transaction_id=tid,
                )
            else:
                actual_tail = "NO_LOCAL_CHAIN_INTERSECTION"
                aggregate["no_local_chain_transactions"] += 1
            current_segment, expected_segments = [], []
            unknown_ids = []
            for j, rid in enumerate(tx["ordered_token_record_ids"]):
                check("ledger_record_exists", rid in records, token_record_id=rid)
                check("ledger_record_used_once", rid not in used_records, token_record_id=rid)
                used_records.add(rid)
                record = records[rid]
                a = actions[record["event_id"]]
                check(
                    "ledger_transaction_identity",
                    record["episode_id"] == eid
                    and record["transaction_id"] == tid
                    and record["chain_id"] == cid,
                    token_record_id=rid,
                )
                check(
                    "ledger_standard_action_identity",
                    a["chain_id"] == cid
                    and a["parent_id"] == tx["parent_id"]
                    and a["action_type"] in {"PASS", "DRIBBLE"}
                    and a["is_progression_unit"] is True
                    and a["squad_id"] == ep["squad_id"],
                    token_record_id=rid,
                )
                check(
                    "ledger_time_and_index",
                    a["index"] == record["raw_index"] == tx["original_raw_indices"][j]
                    and a["period_elapsed_s"]
                    == record["period_elapsed_s"]
                    == tx["period_elapsed_s"][j]
                    and a["period_id"] == ep["period_id"]
                    and a["index"] >= ep["first_ft_index"],
                    token_record_id=rid,
                )
                check(
                    "ledger_arrays_exact",
                    record["token_id"] == tx["ordered_token_ids_with_barriers"][j]
                    and record["raw_token"] == tx["ordered_raw_tokens_with_unknowns"][j]
                    and record["chain_progression_ordinal"]
                    == tx["original_chain_action_ordinals"][j]
                    == j + 1,
                    token_record_id=rid,
                )
                if record["is_barrier"]:
                    unknown_ids.append(rid)
                    barrier_reasons.update(record["barrier_reasons"])
                    barrier_raw_actions[a["action"]] += 1
                    if current_segment:
                        expected_segments.append(current_segment)
                        current_segment = []
                else:
                    current_segment.append(rid)
                all_progression.append(record["event_id"])
                all_ep_ids.append(rid)
            if current_segment:
                expected_segments.append(current_segment)
            check(
                "unknown_barrier_count_and_ids",
                unknown_ids == tx["barrier_token_record_ids"]
                and len(unknown_ids) == tx["barrier_count"],
                transaction_id=tid,
            )
            check(
                "known_segments_are_contiguous_runs",
                expected_segments == [s["token_record_ids"] for s in tx["known_segments"]],
                transaction_id=tid,
            )
            if not expected_common:
                partition = (
                    ("incomplete_with_barrier" if unknown_ids else "incomplete_without_barrier")
                    if not tx["local_window_observation_complete"]
                    else "complete_with_barrier"
                )
                excluded_partition[partition] += 1
                excluded_end_partition[str(tx["raw_chain_end_reason"])][partition] += 1
                prefix_len = next(
                    (
                        i
                        for i, token in enumerate(tx["ordered_token_ids_with_barriers"])
                        if token == "UNK"
                    ),
                    n,
                )
                excluded_prefix["known_initial_run_two_or_more"] += prefix_len >= 2
                excluded_prefix["known_initial_run_one"] += prefix_len == 1
                excluded_prefix["known_initial_run_empty"] += prefix_len == 0
                excluded_prefix["any_known_run_two_or_more"] += any(
                    len(s) >= 2 for s in expected_segments
                )
                excluded_prefix["known_initial_run_actions"] += prefix_len
                excluded_prefix["barrier_at_final_position"] += bool(
                    unknown_ids and tx["ordered_token_record_ids"][-1] in unknown_ids
                )
            if expected_common:
                common_ids.add(tid)
                common_lengths[n] += 1
                raw_end_common[str(tx["raw_chain_end_reason"])] += 1
                matrix[str(tx["raw_chain_end_reason"])][length_bin(n)] += 1
                effective_matrix[actual_tail][length_bin(n)] += 1
                aggregate["common_progression_occurrences"] += n
                check(
                    "common_sequence_keeps_empty_single",
                    tx["prefixspan_sequence"] == tx["ordered_token_ids_with_barriers"],
                    transaction_id=tid,
                )
                check(
                    "common_items_are_set_projection",
                    tx["apriori_items"] == sorted(set(tx["prefixspan_sequence"])),
                    transaction_id=tid,
                )
                main_common_episode[eid] += 1
        check(
            "episode_progression_covered_exactly",
            sorted(all_progression) == sorted(ep["progression_event_ids"]),
            episode_id=eid,
        )
    check("all_main_ledger_records_used", used_records == set(records))
    check("all_main_refs_used", len(used_chain_refs) == main_reference_count)
    manifest = json.loads(PATHS["common_manifest"].read_text(encoding="utf-8"))
    prior_ids = {
        tid
        for tid in manifest["transaction_ids"]
        if ":primary:" in tid and int(tid.split(":", 1)[0]) in matches
    }
    check("common_manifest_exact_development_ids", prior_ids == common_ids)
    coverage_seen = set()
    for coverage in rows(PATHS["episode_coverage"]):
        if not selected(coverage) or not coverage["main_observation_eligible"]:
            continue
        eid = coverage["episode_id"]
        coverage_seen.add(eid)
        check(
            "coverage_exact_transaction_ids",
            set(coverage["transaction_ids"]) == set(txs_by_ep[eid]),
            episode_id=eid,
        )
        check(
            "coverage_exact_common_ids",
            set(coverage["common_transaction_ids"]) == (set(txs_by_ep[eid]) & common_ids),
            episode_id=eid,
        )
        check(
            "coverage_no_silent_null_progression",
            coverage["null_chain_progression_count"] == 0,
            episode_id=eid,
        )
    check("coverage_all_main_episodes", coverage_seen == set(episodes))
    final_hashes = {name: sha(path) for name, path in PATHS.items()}
    check("inputs_unchanged", initial_hashes == final_hashes)
    expected = {
        "main_episodes": 16266,
        "matches": 216,
        "main_transactions": 18137,
        "common_transactions": 16759,
        "common_empty": 694,
        "common_one_action": 5281,
        "common_two_or_more": 10784,
        "common_progression_occurrences": 70656,
    }
    observed = {
        "main_episodes": len(episodes),
        "matches": len(matches),
        **dict(aggregate),
        "common_transactions": len(common_ids),
        "common_empty": common_lengths[0],
        "common_one_action": common_lengths[1],
        "common_two_or_more": sum(v for n, v in common_lengths.items() if n >= 2),
        "main_episodes_with_multiple_intersections": sum(len(v) > 1 for v in txs_by_ep.values()),
        "main_episodes_without_common_transaction": len(episodes) - len(main_common_episode),
        "common_raw_end_fully_seen": len(common_ids & raw_end_fully_seen_ids),
    }
    for key, value in expected.items():
        check(
            "published_denominator_" + key,
            observed[key] == value,
            observed=observed[key],
            expected=value,
        )
    primary_path = BASE / "outputs/boundary_cause_audit_v1/boundary_cause_summary.json"
    primary = json.loads(primary_path.read_text(encoding="utf-8"))
    primary_fields_checked = {
        "main_observations": len(episodes),
        "development_matches": len(matches),
        "episodes_with_multiple_locals": observed["main_episodes_with_multiple_intersections"],
        "episodes_without_common_chain": observed["main_episodes_without_common_transaction"],
        "window_exclusive_stops": aggregate["window_exclusive_stop_affected_transactions"],
        "semantic_barrier_action_count": aggregate["main_unknown_barrier_occurrences"],
    }
    for key, value in primary_fields_checked.items():
        check(
            "primary_summary_" + key, primary[key] == value, primary=primary[key], independent=value
        )
    for name, length_counts, end_counts in [
        ("all_main_local", main_lengths, raw_end_main),
        ("common", common_lengths, raw_end_common),
        ("not_common", main_lengths - common_lengths, raw_end_main - raw_end_common),
    ]:
        independent = {
            "chains": sum(length_counts.values()),
            "empty": length_counts[0],
            "one_action": length_counts[1],
            "two_or_more": sum(v for n, v in length_counts.items() if n >= 2),
            "actions": sum(n * v for n, v in length_counts.items()),
            "actions_in_two_or_more": sum(n * v for n, v in length_counts.items() if n >= 2),
            "end_reason_counts": dict(end_counts),
            "effective_end_reason_counts": dict(end_counts),
        }
        for key, value in independent.items():
            check(
                "primary_summary_" + name + "." + key,
                primary[name][key] == value,
                primary=primary[name][key],
                independent=value,
            )
    result = {
        "version": "independent_boundary_denominator_v1",
        "date": "2026-11-25",
        "scope": "primary development main-observation episodes and their local intersections only",
        "validation_analysis_performed": False,
        "pattern_mining_performed": False,
        "segmentation_changed": False,
        "input_files_modified": False,
        "counts": observed,
        "exclusion_reasons_nonexclusive": dict(reasons),
        "barrier_reasons_nonexclusive": dict(barrier_reasons),
        "barrier_raw_actions": dict(barrier_raw_actions),
        "excluded_partitions_mutually_exclusive": dict(excluded_partition),
        "excluded_raw_end_by_partition": {k: dict(v) for k, v in excluded_end_partition.items()},
        "excluded_known_prefix_and_runs": dict(excluded_prefix),
        "main_lengths": dict(sorted(main_lengths.items())),
        "common_lengths": dict(sorted(common_lengths.items())),
        "raw_end_main": dict(raw_end_main),
        "raw_end_common": dict(raw_end_common),
        "common_raw_end_by_length": {k: dict(v) for k, v in matrix.items()},
        "common_effective_end_by_length": {k: dict(v) for k, v in effective_matrix.items()},
        "checks": sum(checks.values()),
        "checks_by_type": dict(checks),
        "errors": errors,
        "error_count": len(errors),
        "passed": not errors,
        "common_ids_sha256_json_sorted": hashlib.sha256(
            json.dumps(sorted(common_ids), separators=(",", ":")).encode()
        ).hexdigest(),
        "sources": {
            name: {
                "path_from_implementation": str(path.relative_to(BASE)),
                "sha256": initial_hashes[name],
            }
            for name, path in PATHS.items()
        },
        "script_sha256": sha(Path(__file__).resolve()),
        "primary_summary_numeric_comparison": {
            "path_from_implementation": str(primary_path.relative_to(BASE)),
            "all_checked_numeric_fields_agree": not any(
                e["check"].startswith("primary_summary_") for e in errors
            ),
        },
        "interpretation_limits": [
            "Raw local end reasons, first-FT exclusive window stops, and UNK barriers are separate concepts.",
            "UNK barriers do not create new denominator units; known runs remain attached to original transaction IDs.",
            "Counts and ledger consistency are not video-grounded possession truth or an independent replay of football segmentation.",
            "Short-chain prevalence alone does not establish a segmentation error.",
            "Excluded known prefixes can support observed positive lower bounds; they cannot be added to the common denominator or used as confirmed pattern absences.",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "independent_boundary_denominators.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (OUT / "independent_common_raw_end_by_length.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["raw_chain_end_reason", "empty", "one_action", "two_or_more", "total"])
        for reason, values in matrix.items():
            writer.writerow(
                [
                    reason,
                    values["empty"],
                    values["one_action"],
                    values["two_or_more"],
                    sum(values.values()),
                ]
            )
    print(
        json.dumps(
            {
                "passed": not errors,
                "checks": sum(checks.values()),
                "error_count": len(errors),
                "counts": observed,
            },
            ensure_ascii=False,
        )
    )
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
