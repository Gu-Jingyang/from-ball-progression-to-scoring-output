#!/usr/bin/env python3
"""Apply the entire frozen 48-unit register to both saved representations.

No discovery, fitting, dictionary expansion, outcome reading or winner selection.
All timestamps come from published clocks via Decimal -> exact 1e-4 s ticks.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from build_paired_mining_inputs import displayed_elapsed
from freeze_joint_patterns_v2 import occurrence_positions, matcher_checks
from analyze_projection_repetition_v2 import classify

BASE = Path(__file__).resolve().parents[1]
GROUP = BASE.parent
OUT = BASE / "outputs/temporal_recheck_v1/patterns"
PRE = BASE / "outputs/preprocessing_v1"
FROZEN = BASE / "outputs/joint_pattern_freeze_v2"
CONSTRAINTS = {"gap0_span10": (0, 100000), "primary": (1, 200000), "gap2_span20": (2, 200000)}
HEADERS = ("primary", "header_context")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path, exact=False):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line, parse_float=Decimal) if exact else json.loads(line)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as binary:
        with gzip.GzipFile(filename="", mode="wb", fileobj=binary, mtime=0) as handle:
            for row in rows:
                handle.write(
                    (
                        json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                        + "\n"
                    ).encode()
                )


def binding(path):
    return {
        "path_from_group": str(path.relative_to(GROUP) if path.is_relative_to(GROUP) else path),
        "sha256": digest(path),
        "bytes": path.stat().st_size,
    }


EP_FIELDS = [
    "episode_id",
    "parent_id",
    "match_id",
    "period_id",
    "squad_id",
    "split",
    "header_variant",
    "representation_variant",
    "main_observation_eligible",
    "main_observation_reasons",
    "first_ft_event_id",
    "first_ft_index",
    "first_ft_source",
    "first_ft_phase",
    "exclusive_stop_index",
    "behavior_start_index",
    "behavior_end_index",
    "window_context_end_index",
    "parent_right_censored",
    "left_censored",
    "right_censored",
    "window_right_censored",
    "window_followup_complete",
    "window_end_reason",
    "main_without_restart_origin_eligible",
    "restart_origin",
    "observation_stratum",
]
REF_FIELDS = [
    "chain_id",
    "event_ids",
    "indices",
    "original_start_index",
    "original_last_index",
    "chain_observation_complete",
    "window_followup_complete",
    "window_includes_chain_end",
    "chain_end_reason",
    "terminal_observation_unknown",
    "terminal_unknown_reasons",
]
TX_FIELDS = [
    "transaction_id",
    "episode_id",
    "parent_id",
    "chain_id",
    "match_id",
    "squad_id",
    "split",
    "header_variant",
    "main_observation_eligible",
    "common_eligible",
    "common_ineligibility_reasons",
    "chain_observation_complete",
    "window_followup_complete",
    "local_window_observation_complete",
    "window_observation_reasons",
    "raw_chain_end_reason",
    "intersection_event_ids",
    "original_progression_count",
    "known_token_count",
    "barrier_count",
    "is_observed_empty",
    "empty_reason",
    "is_one_action",
    "is_one_known_token",
    "pattern_absence_fully_determinable",
    "known_positive_matches_are_observed_lower_bounds",
    "ordered_token_record_ids",
    "ordered_token_ids_with_barriers",
    "ordered_raw_tokens_with_unknowns",
    "original_chain_action_ordinals",
    "original_raw_indices",
    "known_segments",
]


def load_cohort(match_ids, split_name, fine_words, mapping):
    """Filter match membership before inspecting any analytic row fields."""
    mids = set(match_ids)
    ep_all = {}
    for row in lines(PRE / "episode_first_ft.jsonl.gz"):
        if row["match_id"] not in mids:
            continue
        assert row["split"] == split_name
        if row["header_variant"] not in HEADERS:
            continue
        ep = {k: row[k] for k in EP_FIELDS if k in row}
        ep["local_chain_refs"] = [
            {k: ref[k] for k in REF_FIELDS if k in ref} for ref in row["local_chain_refs"]
        ]
        ep_all[ep["episode_id"]] = ep
    transactions = []
    for row in lines(PRE / "token_transactions.jsonl.gz"):
        if row["match_id"] not in mids:
            continue
        assert row["split"] == split_name
        if row["header_variant"] not in HEADERS:
            continue
        tx = {k: row[k] for k in TX_FIELDS if k in row}
        assert tx["episode_id"] in ep_all
        transactions.append(tx)
    ranks = {mid: i for i, mid in enumerate(match_ids)}
    transactions.sort(
        key=lambda r: (
            r["header_variant"],
            ranks[r["match_id"]],
            ep_all[r["episode_id"]]["first_ft_index"],
            r["original_raw_indices"][:1],
            r["transaction_id"],
        )
    )
    ledger = {}
    for row in lines(PRE / "token_ledger.jsonl.gz", exact=True):
        if row["match_id"] not in mids:
            continue
        assert row["split"] == split_name
        if row["header_variant"] not in HEADERS:
            continue
        period = row["period_id"]
        elapsed = Decimal(row["raw_clock"]["gameTimeInSec"]) - Decimal(10000) * (period - 1)
        assert elapsed == displayed_elapsed(row["raw_clock"]["gameTime"], period)
        ticks = elapsed * 10000
        assert ticks == ticks.to_integral_value()
        assert abs(elapsed - Decimal(row["period_elapsed_s"])) <= Decimal("0.00000001")
        token = row["token_id"]
        if token != "UNK":
            assert not row["is_barrier"] and fine_words[token] == row["raw_token"]
        else:
            assert row["is_barrier"]
        record = {
            k: row[k]
            for k in [
                "token_record_id",
                "event_id",
                "raw_index",
                "period_id",
                "chain_progression_ordinal",
                "token_id",
                "raw_token",
                "is_barrier",
                "barrier_reasons",
                "action_type",
                "raw_action",
                "match_id",
                "header_variant",
                "main_observation_eligible",
            ]
        }
        record["period_elapsed_ticks"] = int(ticks)
        record["published_seconds_decimal"] = str(row["raw_clock"]["gameTimeInSec"])
        ledger[row["token_record_id"]] = record
    for tx in transactions:
        recs = [ledger[key] for key in tx["ordered_token_record_ids"]]
        ep = ep_all[tx["episode_id"]]
        assert len(recs) == tx["original_progression_count"]
        assert [r["token_id"] for r in recs] == tx["ordered_token_ids_with_barriers"]
        assert [r["raw_index"] for r in recs] == tx["original_raw_indices"]
        assert [r["chain_progression_ordinal"] for r in recs] == tx[
            "original_chain_action_ordinals"
        ]
        assert all(r["period_id"] == ep["period_id"] for r in recs)
        assert all(
            a["raw_index"] < b["raw_index"]
            and a["period_elapsed_ticks"] <= b["period_elapsed_ticks"]
            for a, b in zip(recs, recs[1:])
        )
        tx["_records"] = recs
        tx["_fine"] = [r["token_id"] for r in recs]
        tx["_coarse"] = [mapping[t] if t != "UNK" else "UNK" for t in tx["_fine"]]
        tx["_ordinals"] = [r["chain_progression_ordinal"] for r in recs]
        tx["_ticks"] = [r["period_elapsed_ticks"] for r in recs]
        if tx["common_eligible"]:
            assert tx["main_observation_eligible"] and tx["local_window_observation_complete"]
            assert not tx["barrier_count"] and "UNK" not in tx["_fine"]
    return ep_all, transactions, ledger


def run_positions(tx):
    """Known runs preserve original slots; no match crosses an UNK barrier."""
    runs, run = [], []
    for i, token in enumerate(tx["_fine"]):
        if token == "UNK":
            if run:
                runs.append(run)
                run = []
        else:
            run.append(i)
    if run:
        runs.append(run)
    assert [list(tx["ordered_token_record_ids"][i] for i in run) for run in runs] == [
        r["token_record_ids"] for r in tx["known_segments"]
    ]
    return runs


def set_completion(sequence, items):
    if not set(items).issubset(sequence):
        return None
    # First occurrence of each distinct item, then earliest complete set.
    first = {item: sequence.index(item) for item in items}
    return tuple(sorted(first.values()))


def row_occurrence(tx, ep, p, positions, constraint, role="common_primary_eligible"):
    recs = [tx["_records"][i] for i in positions]
    return {
        "header_variant": tx["header_variant"],
        "pattern_id": p["pattern_id"],
        "method": p["method"],
        "representation": p["representation"],
        "constraint": constraint,
        "interpretation_class": p["interpretation_class"],
        "transaction_id": tx["transaction_id"],
        "episode_id": tx["episode_id"],
        "parent_id": tx["parent_id"],
        "chain_id": tx["chain_id"],
        "match_id": tx["match_id"],
        "squad_id": tx["squad_id"],
        "period_id": ep["period_id"],
        "positions_zero_based": list(positions),
        "raw_index_tuple": [r["raw_index"] for r in recs],
        "event_id_tuple": [r["event_id"] for r in recs],
        "completion_raw_index": recs[-1]["raw_index"],
        "completion_event_id": recs[-1]["event_id"],
        "completion_onset_ticks": recs[-1]["period_elapsed_ticks"],
        "fine_items": [r["token_id"] for r in recs],
        "role": role,
        "completion_definition": "first_set_completion_baseline"
        if p["method"] == "apriori"
        else "final_action_onset_not_physical_receipt",
    }


def anchor_context(occ, tx, ep, p):
    refs = [ref for ref in ep["local_chain_refs"] if ref["chain_id"] == tx["chain_id"]]
    assert len(refs) == 1
    ref = refs[0]
    assert tx["intersection_event_ids"] == ref["event_ids"]
    assert occ["completion_raw_index"] in ref["indices"]
    strings = p["token_strings"]
    return {
        **occ,
        "local_first_index": ref["indices"][0],
        "local_last_index": ref["indices"][-1],
        "local_event_ids": ref["event_ids"],
        "local_event_indices": ref["indices"],
        "original_local_last_index": ref["original_last_index"],
        "episode_exclusive_stop_index": ep.get("exclusive_stop_index"),
        "local_window_observation_complete": tx["local_window_observation_complete"],
        "chain_observation_complete": tx["chain_observation_complete"],
        "window_followup_complete": tx["window_followup_complete"],
        "window_includes_chain_end": ref["window_includes_chain_end"],
        "raw_chain_end_reason": tx["raw_chain_end_reason"],
        "first_ft_event_id": ep["first_ft_event_id"],
        "first_ft_index": ep["first_ft_index"],
        "first_ft_source": ep["first_ft_source"],
        "endpoint_BOX_encoded": any(s.split("|")[-1] == "OPPONENT_BOX" for s in strings),
        "start_BOX_encoded": any(
            s.split("|")[-2 if p["representation"] == "coarse4" else -3] == "OPPONENT_BOX"
            for s in strings
        ),
    }


def summarize(indices, txs, episodes, mids):
    hit = [txs[i] for i in sorted(indices)]
    common = [t for t in txs if t["common_eligible"]]
    main_eps = [ep for ep in episodes.values() if ep["main_observation_eligible"]]
    observable_eps = {t["episode_id"] for t in common}
    ep_hits = {t["episode_id"] for t in hit}
    return {
        "chain_count": len(indices),
        "chain_denominator": len(common),
        "chain_support": len(indices) / len(common),
        "parent_count": len({t["parent_id"] for t in hit}),
        "episode_count": len(ep_hits),
        "main_arrival_denominator": len(main_eps),
        "all_main_arrival_usage": len(ep_hits) / len(main_eps),
        "common_observable_episode_denominator": len(observable_eps),
        "common_observable_episode_usage": len(ep_hits) / len(observable_eps),
        "match_count": len({t["match_id"] for t in hit}),
        "match_denominator": len(mids),
    }


def apply_cohort(name, mids, episodes, transactions, patterns, development_sets=None):
    all_results = {}
    occurrence_rows, anchor_rows, set_rows, lower_rows, per_match_rows, coverage_rows = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    family_rows, repeat_rows, overlap_rows = [], [], []
    for header in HEADERS:
        txs = [
            t
            for t in transactions
            if t["header_variant"] == header and t["main_observation_eligible"]
        ]
        eps = {key: ep for key, ep in episodes.items() if ep["header_variant"] == header}
        main_eps = {key: ep for key, ep in eps.items() if ep["main_observation_eligible"]}
        assert len({ep["parent_id"] for ep in main_eps.values()}) == len(main_eps)
        common = {i for i, t in enumerate(txs) if t["common_eligible"]}
        # Denominators depend on the match and boundary definition, never on the pattern.
        common_by_match = Counter(txs[i]["match_id"] for i in common)
        arrivals_by_match = Counter(ep["match_id"] for ep in main_eps.values())
        matches = {}
        by_pattern_occ = {}
        for p in patterns:
            pid = p["pattern_id"]
            matched = {
                key: set() for key in (["unordered"] if p["method"] == "apriori" else CONSTRAINTS)
            }
            occs = {key: [] for key in matched}
            lower = set()
            for i, tx in enumerate(txs):
                ep = main_eps[tx["episode_id"]]
                sequence = tx["_fine" if p["representation"] == "fine6" else "_coarse"]
                if i in common:
                    if p["method"] == "apriori":
                        pos = set_completion(sequence, p["items"])
                        found = {"unordered": [pos] if pos is not None else []}
                    else:
                        found = {
                            key: occurrence_positions(
                                sequence, p["items"], tx["_ordinals"], tx["_ticks"], gap, span
                            )
                            for key, (gap, span) in CONSTRAINTS.items()
                        }
                    for key, positions in found.items():
                        if positions:
                            matched[key].add(i)
                        for pos in positions:
                            occ = row_occurrence(tx, ep, p, pos, key)
                            occs[key].append((i, occ))
                            if name == "validation":
                                occurrence_rows.append(occ)
                else:
                    # Known positives remain lower bounds on the original ID.
                    for run in run_positions(tx):
                        seq = [sequence[j] for j in run]
                        if p["method"] == "apriori":
                            pos = set_completion(seq, p["items"])
                            found = [pos] if pos is not None else []
                        else:
                            found = occurrence_positions(
                                seq,
                                p["items"],
                                [tx["_ordinals"][j] for j in run],
                                [tx["_ticks"][j] for j in run],
                            )
                        for pos in found:
                            lower.add(i)
                            if name == "validation":
                                lower_rows.append(
                                    row_occurrence(
                                        tx,
                                        ep,
                                        p,
                                        tuple(run[j] for j in pos),
                                        "unordered" if p["method"] == "apriori" else "primary",
                                        "excluded_known_run_observed_positive_lower_bound",
                                    )
                                )
            main_key = "unordered" if p["method"] == "apriori" else "primary"
            if name == "development" and header == "primary":
                actual = {txs[i]["transaction_id"] for i in matched[main_key]}
                assert actual == development_sets[pid], pid
            if p["method"] != "apriori":
                assert matched["gap0_span10"] <= matched["primary"] <= matched["gap2_span20"]
            by_parent = {}
            for i, occ in occs[main_key]:
                key = (occ["completion_raw_index"], tuple(occ["raw_index_tuple"]))
                parent = occ["parent_id"]
                if parent not in by_parent or key < by_parent[parent][0]:
                    by_parent[parent] = (
                        key,
                        anchor_context(occ, txs[i], main_eps[occ["episode_id"]], p),
                    )
            anchor_rows.extend(by_parent[parent][1] for parent in sorted(by_parent))
            metrics = {key: summarize(value, txs, eps, mids) for key, value in matched.items()}
            main_metric = metrics[main_key]
            assert len(by_parent) == main_metric["parent_count"]
            result = {
                "header_variant": header,
                "pattern_id": pid,
                "method": p["method"],
                "representation": p["representation"],
                "items": p["items"],
                "token_strings": p["token_strings"],
                "interpretation_class_frozen": p["interpretation_class"],
                "main_constraint": main_key,
                "metrics": metrics,
                "excluded_original_chain_lower_bound_positive_count": len(lower),
                "lower_bounds_excluded_from_main_support_and_anchors": True,
                "repeated_match_coverage_label_only": main_metric["match_count"] >= 5,
                "retained_regardless_of_support": True,
            }
            all_results[(header, pid)] = result
            matches[pid] = matched
            by_pattern_occ[pid] = occs
            if name == "validation":
                set_rows.append(
                    {
                        "header_variant": header,
                        "pattern_id": pid,
                        "method": p["method"],
                        "matched_transaction_ids_by_constraint": {
                            key: [txs[i]["transaction_id"] for i in sorted(value)]
                            for key, value in matched.items()
                        },
                        "lower_bound_excluded_original_transaction_ids": [
                            txs[i]["transaction_id"] for i in sorted(lower)
                        ],
                    }
                )
            support_by_constraint = {}
            for key, value in matched.items():
                matched_by_match = defaultdict(list)
                for i in value:
                    matched_by_match[txs[i]["match_id"]].append(txs[i])
                support_by_constraint[key] = {
                    mid: {
                        "chain_count": len(found),
                        "parent_count": len({tx["parent_id"] for tx in found}),
                        "episode_count": len({tx["episode_id"] for tx in found}),
                    }
                    for mid, found in matched_by_match.items()
                }
            zero = {"chain_count": 0, "parent_count": 0, "episode_count": 0}
            for mid in mids:
                per_match_rows.append(
                    {
                        "cohort": name,
                        "header_variant": header,
                        "pattern_id": pid,
                        "match_id": mid,
                        "common_chain_denominator": common_by_match[mid],
                        "main_arrival_denominator": arrivals_by_match[mid],
                        "constraints": {
                            key: support.get(mid, zero)
                            for key, support in support_by_constraint.items()
                        },
                    }
                )
        if name == "validation":
            for p in patterns:
                if p["method"] != "prefixspan" or p["representation"] != "coarse4":
                    continue
                pid = p["pattern_id"]
                by_fine, fine_occurrences, source_chains = (
                    defaultdict(set),
                    Counter(),
                    defaultdict(set),
                )
                for i, occ in by_pattern_occ[pid]["primary"]:
                    fine_tuple = tuple(occ["fine_items"])
                    by_fine[fine_tuple].add(i)
                    fine_occurrences[fine_tuple] += 1
                    source, _, _ = classify(p["items"], fine_tuple)
                    source_chains[i].add(source)
                assert (
                    set().union(*by_fine.values()) == matches[pid]["primary"]
                    if by_fine
                    else not matches[pid]["primary"]
                )
                family_rows.append(
                    {
                        "header_variant": header,
                        "coarse_pattern_id": pid,
                        "coarse_items": p["items"],
                        "_by_fine": by_fine,
                        "_fine_occurrences": fine_occurrences,
                        "_matched": matches[pid]["primary"],
                        "_txs": txs,
                        "_episodes": eps,
                        "_mids": mids,
                    }
                )
                if len(set(p["items"])) < len(p["items"]):
                    cells = defaultdict(set)
                    for i, sources in source_chains.items():
                        cells[
                            "+".join(x for x in ["intrinsic", "induced", "mixed"] if x in sources)
                        ].add(i)
                    repeat_rows.append(
                        {
                            "header_variant": header,
                            "pattern_id": pid,
                            "chain_union_count": len(source_chains),
                            "mutually_exclusive_source_cells": {
                                key: {
                                    "chain_count": len(value),
                                    "transaction_ids": [
                                        txs[i]["transaction_id"] for i in sorted(value)
                                    ],
                                }
                                for key, value in sorted(cells.items())
                            },
                            "occurrence_count_not_support": sum(fine_occurrences.values()),
                            "original_slots_kept_no_compression": True,
                        }
                    )
            for i in sorted(common):
                pids = [
                    p["pattern_id"]
                    for p in patterns
                    if i
                    in matches[p["pattern_id"]][
                        "unordered" if p["method"] == "apriori" else "primary"
                    ]
                ]
                if pids:
                    tx = txs[i]
                    overlap_rows.append(
                        {
                            "header_variant": header,
                            "transaction_id": tx["transaction_id"],
                            "parent_id": tx["parent_id"],
                            "episode_id": tx["episode_id"],
                            "match_id": tx["match_id"],
                            "pattern_ids": pids,
                        }
                    )
        for mid in mids:
            mid_tx = [t for t in txs if t["match_id"] == mid]
            reasons = Counter(
                reason for tx in mid_tx for reason in tx["common_ineligibility_reasons"]
            )
            coverage_rows.append(
                {
                    "cohort": name,
                    "header_variant": header,
                    "match_id": mid,
                    "all_observed_first_ft_episodes": sum(
                        ep["match_id"] == mid for ep in eps.values()
                    ),
                    "main_arrival_episodes": sum(ep["match_id"] == mid for ep in main_eps.values()),
                    "all_main_local_intersections": len(mid_tx),
                    "common_chains": sum(t["common_eligible"] for t in mid_tx),
                    "excluded_main_local_intersections": sum(
                        not t["common_eligible"] for t in mid_tx
                    ),
                    "common_empty_chains": sum(
                        t["common_eligible"] and t["original_progression_count"] == 0
                        for t in mid_tx
                    ),
                    "common_single_action_chains": sum(
                        t["common_eligible"] and t["original_progression_count"] == 1
                        for t in mid_tx
                    ),
                    "main_original_action_slots": sum(
                        t["original_progression_count"] for t in mid_tx
                    ),
                    "common_action_slots": sum(
                        t["original_progression_count"] for t in mid_tx if t["common_eligible"]
                    ),
                    "barrier_slots": sum(t["barrier_count"] for t in mid_tx),
                    "exclusion_reasons_nonexclusive": dict(reasons),
                }
            )
    return {
        "results": all_results,
        "occurrences": occurrence_rows,
        "anchors": anchor_rows,
        "sets": set_rows,
        "lower": lower_rows,
        "per_match": per_match_rows,
        "coverage": coverage_rows,
        "families": family_rows,
        "repeats": repeat_rows,
        "overlap": overlap_rows,
    }


def bootstrap(development, validation, mids_dev, mids_val, patterns):
    rng = np.random.default_rng(20261126)
    sampled_dev = rng.integers(0, len(mids_dev), size=(1000, len(mids_dev)))
    sampled_val = rng.integers(0, len(mids_val), size=(1000, len(mids_val)))
    checks = {
        "replicates": 1000,
        "seed": 20261126,
        "unit": "whole_match_both_teams_all_descendants",
        "same_sampled_matches_across_patterns_constraints_and_headers": True,
        "development_and_validation_resampled_independently": True,
        "development_index_array_sha256": hashlib.sha256(sampled_dev.tobytes()).hexdigest(),
        "validation_index_array_sha256": hashlib.sha256(sampled_val.tobytes()).hexdigest(),
    }
    out = []
    lookup = {
        (r["cohort"], r["header_variant"], r["pattern_id"], r["match_id"]): r
        for r in development["per_match"] + validation["per_match"]
    }

    def ci(x):
        return [float(v) for v in np.quantile(x[np.isfinite(x)], [0.025, 0.975])]

    for header in HEADERS:
        for p in patterns:
            pid = p["pattern_id"]
            for key in ["unordered"] if p["method"] == "apriori" else CONSTRAINTS:
                rates = {}
                for cohort, mids, sample in [
                    ("development", mids_dev, sampled_dev),
                    ("validation", mids_val, sampled_val),
                ]:
                    rows = [lookup[(cohort, header, pid, mid)] for mid in mids]
                    den = np.array([r["common_chain_denominator"] for r in rows])
                    num = np.array([r["constraints"][key]["chain_count"] for r in rows])
                    rates[cohort] = num[sample].sum(1) / den[sample].sum(1)
                valid = rates["development"] > 0
                ratio = rates["validation"][valid] / rates["development"][valid]
                out.append(
                    {
                        "header_variant": header,
                        "pattern_id": pid,
                        "constraint": key,
                        "development_support_95ci": ci(rates["development"]),
                        "validation_support_95ci": ci(rates["validation"]),
                        "validation_minus_development_95ci": ci(
                            rates["validation"] - rates["development"]
                        ),
                        "validation_vs_development_ratio_95ci": ci(ratio),
                        "ratio_finite_replicates": int(valid.sum()),
                    }
                )
    return out, checks


def episode_observability(episodes, transactions):
    grouped = defaultdict(list)
    for tx in transactions:
        grouped[tx["episode_id"]].append(tx)
    result = []
    for ep in sorted(
        episodes.values(), key=lambda r: (r["header_variant"], r["match_id"], r["first_ft_index"])
    ):
        txs = grouped[ep["episode_id"]]
        oov_slots = sum(
            "OUT_OF_DEVELOPMENT_VOCABULARY" in r["barrier_reasons"]
            for tx in txs
            for r in tx["_records"]
        )
        # Whole-episode absence requires every original intersection known and
        # complete, including empty/single chains, and complete episode window.
        whole_known = (
            bool(txs)
            and all(
                tx["local_window_observation_complete"] and not tx["barrier_count"] for tx in txs
            )
            and ep["window_followup_complete"]
        )
        result.append(
            {
                **ep,
                "all_local_intersections": len(txs),
                "original_intersections": len(txs),
                "common_eligible_local_intersections": sum(t["common_eligible"] for t in txs),
                "total_common_intersections": sum(t["common_eligible"] for t in txs),
                "at_least_one_common_intersection": any(t["common_eligible"] for t in txs),
                "episode_absence_fully_determinable": whole_known,
                "episode_absence_rule": "at_least_one_ref_and_all_original_intersections_known_complete_and_episode_window_complete",
                "has_unknown_or_barrier": any(t["barrier_count"] for t in txs),
                "has_incomplete_local_intersection": any(
                    not t["local_window_observation_complete"] for t in txs
                ),
                "has_OOV": bool(oov_slots),
                "OOV_slots": oov_slots,
                "empty_original_local_intersections": sum(
                    t["original_progression_count"] == 0 for t in txs
                ),
                "single_action_local_intersections": sum(
                    t["original_progression_count"] == 1 for t in txs
                ),
                "barrier_slots": sum(t["barrier_count"] for t in txs),
            }
        )
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ready = read(FROZEN / "ready_for_temporal_recheck.json")
    assert ready["ready"] and not ready["refit_or_reselection_allowed"]
    frozen = read(FROZEN / "joint_pattern_interpretation_freeze_v2.json")
    assert (
        digest(FROZEN / "joint_pattern_interpretation_freeze_v2.json") == ready["freeze"]["sha256"]
    )
    protocol = read(FROZEN / "protocol_review/proposed_postfreeze_protocol_v2.json")
    assert (
        digest(FROZEN / "protocol_review/proposed_postfreeze_protocol_v2.json")
        == frozen["temporal_and_opportunity_protocol"]["sha256"]
    )
    for item in protocol["source_sha256"]:
        assert digest(BASE / item["path_from_implementation"]) == item["sha256"], item
    registry = read(FROZEN / "evidence/display_pattern_registry.json")
    patterns = registry["patterns"]
    assert len(patterns) == len({p["pattern_id"] for p in patterns}) == 48
    assert sum(p["method"] == "prefixspan" for p in patterns) == 24
    assert digest(FROZEN / "evidence/display_pattern_registry.json") == frozen["registry"]["sha256"]
    views = read(BASE / "outputs/sequence_development_v1/comparison/selected_patterns.json")[
        "patterns"
    ]
    assert len(views) == 72 and {p["pattern_id"] for p in views} == {
        p["pattern_id"] for p in patterns
    }
    mapping_rows = read(BASE / "outputs/paired_mining_inputs_v1/fine_to_coarse_map.json")["rows"]
    mapping = {r["fine_token_id"]: r["coarse_token_id"] for r in mapping_rows}
    fine_words = {
        r["token_id"]: r["token"]
        for r in read(BASE / "configs/token_dictionary_v1.json")["vocabulary"]
    }
    assert len(mapping) == len(fine_words) == 841
    split = read(BASE / "configs/match_split_v1.json")
    dev_ids, val_ids = split["development"]["match_ids"], split["validation"]["match_ids"]
    assert len(dev_ids) == 216 and len(val_ids) == 90 and not set(dev_ids) & set(val_ids)
    assert val_ids == protocol["validation_population"]["match_ids"]
    sources = [
        Path(__file__),
        BASE / "src/freeze_joint_patterns_v2.py",
        BASE / "src/analyze_projection_repetition_v2.py",
        BASE / "src/build_paired_mining_inputs.py",
        FROZEN / "joint_pattern_interpretation_freeze_v2.json",
        FROZEN / "ready_for_temporal_recheck.json",
        FROZEN / "evidence/display_pattern_registry.json",
        FROZEN / "protocol_review/proposed_postfreeze_protocol_v2.json",
        FROZEN / "evidence/display_matched_chain_sets.jsonl.gz",
        FROZEN / "evidence/exhaustive_display_coarse_fine_refinements.jsonl.gz",
        BASE / "outputs/sequence_development_v1/comparison/selected_patterns.json",
        BASE / "outputs/paired_mining_inputs_v1/fine_to_coarse_map.json",
        BASE / "outputs/paired_mining_inputs_v1/common_context.jsonl.gz",
        BASE / "configs/token_dictionary_v1.json",
        BASE / "configs/match_split_v1.json",
    ]
    sources += [
        PRE / f"{name}.jsonl.gz"
        for name in ("episode_first_ft", "token_transactions", "token_ledger")
    ]
    development_sets = {
        r["pattern_id"]: set(r["matched_transaction_ids"])
        for r in lines(FROZEN / "evidence/display_matched_chain_sets.jsonl.gz")
    }
    dev_refinements = defaultdict(dict)
    for row in lines(FROZEN / "evidence/exhaustive_display_coarse_fine_refinements.jsonl.gz"):
        dev_refinements[row["coarse_pattern_id"]][tuple(row["fine_items"])] = row
    return apply_frozen(
        OUT,
        dev_ids=dev_ids,
        val_ids=val_ids,
        patterns=patterns,
        views=views,
        fine_words=fine_words,
        mapping=mapping,
        sources=sources,
        context_path=BASE / "outputs/paired_mining_inputs_v1/common_context.jsonl.gz",
        development_sets=development_sets,
        dev_refinements=dev_refinements,
        historic_exposure_limit=protocol["validation_population"]["prior_exposure_disclosure"],
    )


def apply_frozen(
    output_dir,
    *,
    dev_ids,
    val_ids,
    patterns,
    views,
    fine_words,
    mapping,
    sources,
    context_path,
    development_sets,
    dev_refinements,
    historic_exposure_limit,
):
    """Run the same temporal calculations with audited or regenerated prerequisites."""
    output_dir.mkdir(parents=True, exist_ok=True)
    hashes_before = [binding(path) for path in sources]
    save(output_dir / "source_hashes_before.json", hashes_before)
    matcher_audit = matcher_checks()
    print(
        "Loading and reproducing development primary; applying fixed units to header sensitivity.",
        flush=True,
    )
    dev_eps, dev_tx, dev_ledger = load_cohort(dev_ids, "development", fine_words, mapping)
    development = apply_cohort("development", dev_ids, dev_eps, dev_tx, patterns, development_sets)
    development_observability = episode_observability(dev_eps, dev_tx)
    del dev_eps, dev_tx, dev_ledger
    print(
        "Applying all48 to all90 validation matches, both saved boundary representations.",
        flush=True,
    )
    val_eps, val_tx, val_ledger = load_cohort(val_ids, "validation", fine_words, mapping)
    validation = apply_cohort("validation", val_ids, val_eps, val_tx, patterns)
    intervals, bootstrap_audit = bootstrap(development, validation, dev_ids, val_ids, patterns)
    interval_lookup = {
        (r["header_variant"], r["pattern_id"], r["constraint"]): r for r in intervals
    }
    comparisons = []
    for key, val in validation["results"].items():
        dev = development["results"][key]
        row = {
            **val,
            "development_metrics": dev["metrics"],
            "validation_metrics": val["metrics"],
            "metrics": None,
            "support_comparison": {
                constraint: {
                    "validation_vs_development_support_ratio": vm["chain_support"]
                    / dev["metrics"][constraint]["chain_support"]
                    if dev["metrics"][constraint]["chain_support"]
                    else None,
                    "validation_minus_development_support": vm["chain_support"]
                    - dev["metrics"][constraint]["chain_support"],
                    **interval_lookup[(*key, constraint)],
                }
                for constraint, vm in val["metrics"].items()
            },
        }
        comparisons.append(row)
    families, branches = [], []
    for f in validation["families"]:
        pid, header = f["coarse_pattern_id"], f["header_variant"]
        txs, eps, mids = f["_txs"], f["_episodes"], f["_mids"]
        by_fine, original = f["_by_fine"], dev_refinements[pid]
        old_union = (
            set().union(*(indices for ft, indices in by_fine.items() if ft in original))
            if any(ft in original for ft in by_fine)
            else set()
        )
        new_union = (
            set().union(*(indices for ft, indices in by_fine.items() if ft not in original))
            if any(ft not in original for ft in by_fine)
            else set()
        )
        displayed_fine = {
            tuple(p["items"]): p["pattern_id"]
            for p in patterns
            if p["method"] == "prefixspan"
            and p["representation"] == "fine6"
            and tuple(mapping[t] for t in p["items"]) == tuple(f["coarse_items"])
        }
        display_union = set()
        for ft in sorted(set(original) | set(by_fine)):
            indices = by_fine.get(ft, set())
            if ft in displayed_fine:
                fine_set_row = next(
                    s
                    for s in validation["sets"]
                    if s["header_variant"] == header and s["pattern_id"] == displayed_fine[ft]
                )
                assert {txs[i]["transaction_id"] for i in indices} == set(
                    fine_set_row["matched_transaction_ids_by_constraint"]["primary"]
                )
                display_union |= indices
            branches.append(
                {
                    "header_variant": header,
                    "coarse_pattern_id": pid,
                    "fine_items": list(ft),
                    "fine_token_strings": [fine_words[t] for t in ft],
                    "development_observed": ft in original,
                    "new_to_development_descriptive_only": ft not in original,
                    "main_frozen_fine_pattern_id": displayed_fine.get(ft),
                    "development_coverage": original[ft]["coverage"] if ft in original else None,
                    "validation_coverage": summarize(indices, txs, eps, mids),
                    "matched_transaction_ids": [txs[i]["transaction_id"] for i in sorted(indices)],
                    "occurrence_count_not_support": f["_fine_occurrences"][ft],
                    "promoted_to_main_list": False,
                }
            )
        multiplicity = Counter(i for indices in by_fine.values() for i in indices)
        assert old_union | new_union == f["_matched"]
        families.append(
            {
                "header_variant": header,
                "coarse_pattern_id": pid,
                "coarse_direct": summarize(f["_matched"], txs, eps, mids),
                "full_actual_fine_refinement_union": summarize(
                    set().union(*by_fine.values()) if by_fine else set(), txs, eps, mids
                ),
                "development_observed_branch_union": summarize(old_union, txs, eps, mids),
                "new_to_development_branch_union": summarize(new_union, txs, eps, mids),
                "old_new_branch_overlap_chain_count": len(old_union & new_union),
                "coarse_residual_outside_development_observed_branches": summarize(
                    f["_matched"] - old_union, txs, eps, mids
                ),
                "frozen_display_fine_branch_union": summarize(display_union, txs, eps, mids),
                "coarse_residual_outside_frozen_display_fine_branches": summarize(
                    f["_matched"] - display_union, txs, eps, mids
                ),
                "chains_with_multiple_fine_refinements": sum(n > 1 for n in multiplicity.values()),
                "validation_observed_refinement_count": len(by_fine),
                "new_to_development_refinement_count": sum(ft not in original for ft in by_fine),
                "overlap_supports_never_summed": True,
            }
        )
    # Ledger entries keep all excluded episodes/local intersections; unknown is not failure.
    obs = episode_observability(val_eps, val_tx)
    coverage_ledger = [{k: v for k, v in tx.items() if not k.startswith("_")} for tx in val_tx]
    oov_rows = [r for r in val_ledger.values() if r["is_barrier"]]
    oov_summary = []
    for header in HEADERS:
        for main in (True, False):
            rr = [
                r
                for r in val_ledger.values()
                if r["header_variant"] == header and r["main_observation_eligible"] == main
            ]
            barriers = [r for r in rr if r["is_barrier"]]
            oov = [r for r in barriers if "OUT_OF_DEVELOPMENT_VOCABULARY" in r["barrier_reasons"]]
            oov_summary.append(
                {
                    "header_variant": header,
                    "main_observation_eligible": main,
                    "all_action_slots": len(rr),
                    "barrier_slots": len(barriers),
                    "out_of_vocabulary_slots": len(oov),
                    "distinct_out_of_vocabulary_raw_tokens": len({r["raw_token"] for r in oov}),
                    "barrier_reason_counts_nonexclusive": dict(
                        Counter(reason for r in barriers for reason in r["barrier_reasons"])
                    ),
                    "coarse_recovery_of_fine_OOV_forbidden": True,
                }
            )
    write_rows(output_dir / "all48_support_comparisons.jsonl.gz", comparisons)
    write_rows(output_dir / "all_constraint_occurrences.jsonl.gz", validation["occurrences"])
    write_rows(output_dir / "primary_parent_pattern_anchors.jsonl.gz", validation["anchors"])
    write_rows(output_dir / "development_primary_parent_pattern_anchors.jsonl.gz", development["anchors"])
    write_rows(output_dir / "all48_matched_chain_sets.jsonl.gz", validation["sets"])
    write_rows(output_dir / "excluded_known_run_positive_lower_bounds.jsonl.gz", validation["lower"])
    write_rows(
        output_dir / "all48_per_match_support.jsonl.gz", development["per_match"] + validation["per_match"]
    )
    write_rows(
        output_dir / "cohort_per_match_coverage.jsonl.gz", development["coverage"] + validation["coverage"]
    )
    write_rows(output_dir / "main_episode_observability.jsonl.gz", obs)
    write_rows(output_dir / "development_main_episode_observability.jsonl.gz", development_observability)
    write_rows(output_dir / "all_local_observability_ledger.jsonl.gz", coverage_ledger)
    write_rows(output_dir / "OOV_and_unknown_barrier_slots.jsonl.gz", oov_rows)
    write_rows(output_dir / "exhaustive_coarse_fine_refinements.jsonl.gz", branches)
    write_rows(output_dir / "matched_chain_pattern_overlap.jsonl.gz", validation["overlap"])
    save(
        output_dir / "coarse_fine_consistency.json",
        {
            "families": families,
            "all_direct_equals_full_refinement_union": True,
            "no_overlap_support_sum": True,
        },
    )
    save(
        output_dir / "coarse_repetition_sources.json",
        {"families": validation["repeats"], "no_token_compression": True},
    )
    save(
        output_dir / "OOV_summary.json",
        {"rows": oov_summary, "dictionary_size_unchanged": 841, "mapping_size_unchanged": 841},
    )
    save(
        output_dir / "all72_original_views.json",
        {
            "entries": [
                {
                    k: p[k]
                    for k in [
                        "view",
                        "support",
                        "representation",
                        "method",
                        "display_rank",
                        "constraint",
                        "pattern_id",
                    ]
                }
                for p in views
            ],
            "all_views_retained": True,
            "unique_units": 48,
        },
    )
    save(output_dir / "bootstrap_audit.json", bootstrap_audit)
    # Reuse the original four development time blocks and report denominators.
    dev_context = list(lines(context_path))
    save(
        output_dir / "development_four_block_evidence.json",
        {
            "block_denominators": dict(
                sorted(Counter(r["time_block"] for r in dev_context).items())
            ),
            "patterns": [
                {
                    "pattern_id": p["pattern_id"],
                    "block_counts": p["development_primary_or_set_coverage"]["block_counts"],
                    "chain_denominator": p["development_primary_or_set_coverage"][
                        "chain_denominator"
                    ],
                }
                for p in patterns
            ],
            "status": "unchanged_frozen_development_evidence_not_retesting_or_reselecting",
        },
    )
    hashes_after = [binding(path) for path in sources]
    assert hashes_before == hashes_after
    save(output_dir / "source_hashes_after.json", hashes_after)
    primary = [r for r in comparisons if r["header_variant"] == "primary"]
    ordered = [r for r in primary if r["method"] == "prefixspan"]
    summary = {
        "schema_version": "temporal_fixed_patterns_v1.0.0",
        "status": "ALL48_APPLIED_PENDING_INDEPENDENT_AUDIT",
        "validation_match_count": 90,
        "development_match_count": 216,
        "unique_frozen_units": 48,
        "original_report_views": 72,
        "header_variants_separate": list(HEADERS),
        "dictionary_unchanged": True,
        "no_refit_remining_or_reselection": True,
        "outcome_or_xg_read_for_selection": False,
        "primary_development_matched_sets_reproduced_all48": True,
        "coarse_full_refinement_unions_equal_direct_sets": True,
        "all48_primary_match_coverage_min_max": [
            min(r["validation_metrics"][r["main_constraint"]]["match_count"] for r in primary),
            max(r["validation_metrics"][r["main_constraint"]]["match_count"] for r in primary),
        ],
        "all48_primary_repeated_match_coverage_at_least5": all(
            r["repeated_match_coverage_label_only"] for r in primary
        ),
        "ordered_primary_support_ratio_min_max": [
            min(
                r["support_comparison"]["primary"]["validation_vs_development_support_ratio"]
                for r in ordered
            ),
            max(
                r["support_comparison"]["primary"]["validation_vs_development_support_ratio"]
                for r in ordered
            ),
        ],
        "primary_parent_pattern_anchors_all_headers": len(validation["anchors"]),
        "all_constraint_occurrence_rows": len(validation["occurrences"]),
        "excluded_lower_bound_occurrence_rows": len(validation["lower"]),
        "matcher_checks": matcher_audit,
        "source_hashes_unchanged": True,
        "historic_exposure_limit": historic_exposure_limit,
        "interpretation": "Repeated coverage only; no tactical effectiveness, causal benefit, supply-type superiority or decision-quality claim.",
    }
    save(output_dir / "temporal_pattern_summary.json", summary)
    report = [
        "# 90场冻结模式时间复核",
        "",
        "本轮只应用冻结字典、粗细映射及全部48项（72原视图），没有重新拟合、挖掘、补词、调阈值或筛选复现赢家。primary为主分析，header_context为另有分母的头球边界敏感性，两个口径不合并。",
        "",
        "本赛季曾有历史探索，因此属于固定协议时间复核，不能称未接触过的外部验证。",
        "",
        "## 分母与覆盖",
        "",
        "|口径|90场主到达|主局部交集|共同合格链|空链|单动作链|排除链|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for header in HEADERS:
        cov = [r for r in validation["coverage"] if r["header_variant"] == header]
        keys = [
            "main_arrival_episodes",
            "all_main_local_intersections",
            "common_chains",
            "common_empty_chains",
            "common_single_action_chains",
            "excluded_main_local_intersections",
        ]
        report.append(
            "|" + header + "|" + "|".join(str(sum(r[k] for r in cov)) for k in keys) + "|"
        )
    report += [
        "",
        "全部48项保留开发与90场链支持分母、支持保持比、比赛/parent/episode覆盖、1000次整场配对bootstrap区间；不得相加重叠模式的支持。空/单链留在共同分母，未知链仅报告独立known-run阳性下界，未知缺席不当作阴性。",
        "",
        "## 全48项主口径结果",
        "",
        "|模式|类型|开发支持链/16759|90场支持链|支持保持比|比赛|parent|",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in primary:
        key = r["main_constraint"]
        d = r["development_metrics"][key]
        v = r["validation_metrics"][key]
        report.append(
            f"|{r['pattern_id']}|{r['interpretation_class_frozen']}|{d['chain_count']}|{v['chain_count']}|{r['support_comparison'][key]['validation_vs_development_support_ratio']:.3f}|{v['match_count']}/90|{v['parent_count']}|"
        )
    report += [
        "",
        "## 粒度、间隔与未知",
        "",
        "24个有序项都同时报告gap0/span10、primary gap1/span20与gap2/span20，保留每个完整可行匹配及原始slot；没有贪心匹配、压缩重复token或跨未知barrier拼接。12粗家族按实际完整fine tuple恢复，逐家族分支链集合并集等于粗直接支持；开发未见细分支仅描述，不升级为主项。",
        "",
        "两类粗重复家族保留固有、粗化诱发、混合及链内来源组合的互斥格。全部OOV和几何未知slot及空/短/排除链保存在观测账本，fine OOV不会因粗词熟悉而被救回主分母。",
        "",
        "模式频繁或保持支持只表示可重复观察到有球接续，不证明有效战术或训练因果收益。完成时机会/state分析应使用parent×pattern最早完成锚，不能根据之后射门选择更晚occurrence。",
        "",
        "## 审核入口",
        "",
        "- `all48_support_comparisons.jsonl.gz`：全部48项×两个边界口径及各约束/区间。",
        "- `all48_per_match_support.jsonl.gz`：216+90场每项原始计数与分母。",
        "- `all_constraint_occurrences.jsonl.gz`、`primary_parent_pattern_anchors.jsonl.gz`：完整匹配与最早完成锚。",
        "- `coarse_fine_consistency.json`、`exhaustive_coarse_fine_refinements.jsonl.gz`：粗细集合关系，含零复现旧分支与新描述分支。",
        "- `main_episode_observability.jsonl.gz`、`all_local_observability_ledger.jsonl.gz`、`OOV_summary.json`：全部90场观测覆盖与排除账目。",
        "- `source_hashes_before.json`与`source_hashes_after.json`：全部输入字节未改。",
        "",
    ]
    (output_dir / "90场冻结模式复核简报_v1.md").write_text("\n".join(report), encoding="utf-8")
    save(
        output_dir / "pattern_artifact_manifest.json",
        {
            "schema_version": "temporal_pattern_artifacts_v1",
            "artifacts": [
                binding(p)
                for p in sorted(output_dir.rglob("*"))
                if p.is_file() and p.name != "pattern_artifact_manifest.json"
            ],
        },
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


if __name__ == "__main__":
    main()
