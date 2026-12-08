#!/usr/bin/env python3
"""Audit longitudinal token refinement and show finite raw-event examples.

Counts are descriptive representation coverage, not mined frequent paths.
No model, support threshold, or football outcome is used to choose examples.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path


DEPTHS = ["OWN_BOX", "FIRST_THIRD", "MIDDLE_THIRD", "FINAL_THIRD", "OPPONENT_BOX"]
RANK = {name: index for index, name in enumerate(DEPTHS)}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def grouped(path):
    for match_id, group in itertools.groupby(rows(path), key=lambda row: row["match_id"]):
        yield match_id, list(group)


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def write_csv(path, values, columns):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(values)


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


class Audit:
    def __init__(self):
        self.checks = Counter()
        self.errors = Counter()
        self.examples = []

    def check(self, code, condition, **context):
        self.checks[code] += 1
        if not condition:
            self.errors[code] += 1
            if len(self.examples) < 300:
                self.examples.append({"code": code, **context})


def pair_groups(new_path, old_path):
    for new, old in itertools.zip_longest(grouped(new_path), grouped(old_path)):
        if new is None or old is None or new[0] != old[0]:
            raise ValueError(f"Mismatched old/new match groups in {new_path.name}")
        yield new[0], new[1], old[1]


def compact_token(row):
    contact = row.get("pass_contact_attribute_audit") or {}
    return {
        key: row.get(key)
        for key in (
            "token_record_id",
            "event_id",
            "raw_index",
            "period_id",
            "period_elapsed_s",
            "regulation_clock_s",
            "chain_progression_ordinal",
            "action_type",
            "raw_action",
            "raw_token",
            "token_id",
            "is_barrier",
            "start_side",
            "start_depth",
            "end_side",
            "end_depth",
            "start_depth_rank",
            "end_depth_rank",
            "depth_delta_steps",
            "dx_adjusted_m",
            "dy_adjusted_m",
        )
    } | {
        "contact_status": contact.get("status"),
        "linked_contact_event_id": contact.get("linked_contact_event_id"),
        "linked_contact_in_same_local_chain": contact.get("linked_contact_in_same_local_chain"),
        "recorded_endpoint_is_confirmed_teammate_contact": bool(
            contact.get("usable_in_window_teammate_contact_attribute")
        )
        if row["action_type"] == "PASS"
        else None,
    }


def window_kind(window):
    transitions = [(row["start_depth"], row["end_depth"]) for row in window]
    for i, value in enumerate(transitions):
        if value != ("FINAL_THIRD", "MIDDLE_THIRD"):
            continue
        for j in range(i + 1, len(transitions)):
            if (
                transitions[j] == ("MIDDLE_THIRD", "FINAL_THIRD")
                and ("FINAL_THIRD", "OPPONENT_BOX") in transitions[j + 1 :]
            ):
                return "RETREAT_MIDDLE_RETURN_FINAL_RECORDED_BOX_ENDPOINT"
    if ("FINAL_THIRD", "OPPONENT_BOX") in transitions:
        return "FINAL_TO_RECORDED_BOX_ENDPOINT_WITH_CONSECUTIVE_CONTEXT"
    return None


def finite_path_candidates(chain):
    # Every member of each window is an adjacent progression action from the
    # same saved chain; no barriers or skipped intervening progression actions.
    for length in range(3, 7):
        for start in range(len(chain) - length + 1):
            window = chain[start : start + length]
            if any(row["is_barrier"] for row in window):
                continue
            if any(
                b["chain_progression_ordinal"] != a["chain_progression_ordinal"] + 1
                for a, b in zip(window, window[1:])
            ):
                continue
            kind = window_kind(window)
            if kind:
                yield kind, window


def compact_entry(event, action):
    start, end = event.get("start") or {}, event.get("end") or {}
    sx, ex = start.get("adjCoordinates") or {}, end.get("adjCoordinates") or {}
    delta = None
    if sx.get("x") is not None and ex.get("x") is not None:
        delta = float(Decimal(str(ex["x"])) - Decimal(str(sx["x"])))
    period = event["periodId"]
    elapsed = float(
        Decimal(str(event["gameTime"]["gameTimeInSec"])) - (10000 if period == 2 else 0)
    )
    return {
        "event_id": event["id"],
        "raw_index": event["index"],
        "period_id": period,
        "period_elapsed_s": elapsed,
        "action_type": event["actionType"],
        "raw_action": event.get("action"),
        "start_depth": start.get("pitchPosition"),
        "end_depth": end.get("pitchPosition"),
        "start_depth_rank": RANK.get(start.get("pitchPosition")),
        "end_depth_rank": RANK.get(end.get("pitchPosition")),
        "depth_delta_steps": RANK[end["pitchPosition"]] - RANK[start["pitchPosition"]]
        if start.get("pitchPosition") in RANK and end.get("pitchPosition") in RANK
        else None,
        "dx_adjusted_m": delta,
        "reason": action["reason"],
        "is_main_token": action["is_main_token"],
        "contact_status": None,
        "contact_status_applicability": "NOT_APPLICABLE_NON_PASS"
        if event["actionType"] != "PASS"
        else "ENTRY_CONTEXT_EXACT_SUBTYPE_NOT_STORED",
        "saved_depth_context": action.get("depth_context"),
    }


def run(base):
    out = base / "outputs" / "preprocessing_v1"
    history = base / "history" / "preprocessing_before_depth_2026-11-25"
    oldout = history / "outputs" / "preprocessing_v1"
    paths = {
        "new_tokens": out / "token_ledger.jsonl.gz",
        "old_tokens": oldout / "token_ledger.jsonl.gz",
        "new_transactions": out / "token_transactions.jsonl.gz",
        "old_transactions": oldout / "token_transactions.jsonl.gz",
        "new_entry_context": out / "token_entry_context.jsonl.gz",
        "new_dictionary": base / "configs" / "token_dictionary_v1.json",
        "old_dictionary": history / "configs" / "token_dictionary_v1.json",
        "new_feature_dictionary": base / "configs" / "feature_dictionary_v1.json",
        "old_feature_dictionary": history / "configs" / "feature_dictionary_v1.json",
    }
    before = {name: (path.stat().st_size, path.stat().st_mtime_ns) for name, path in paths.items()}
    newdict, olddict = load(paths["new_dictionary"]), load(paths["old_dictionary"])
    feature_new, feature_old = (
        load(paths["new_feature_dictionary"]),
        load(paths["old_feature_dictionary"]),
    )
    newcols = [
        column for group in feature_new["feature_groups"].values() for column in group["columns"]
    ]
    oldcols = [
        column for group in feature_old["feature_groups"].values() for column in group["columns"]
    ]
    raw_root = base.parent / "IMPECT" / "IMPECT_DM_Candidate_2026-11-24" / "raw" / "data" / "events"
    audit = Audit()
    counts, transitions, refinements = defaultdict(Counter), Counter(), Counter()
    refinement_example, unique_primary_events, seen_tokens = {}, set(), set()
    cases, raw_sources = {}, {}
    entry_case = None
    entry_iterator = iter(grouped(paths["new_entry_context"]))
    next_entries = next(entry_iterator, None)
    for match_id, newrows, oldrows in pair_groups(paths["new_tokens"], paths["old_tokens"]):
        old_by_id = {row["token_record_id"]: row for row in oldrows}
        audit.check("old_token_record_unique", len(old_by_id) == len(oldrows), match_id=match_id)
        audit.check(
            "token_record_identity_unchanged",
            set(old_by_id) == {row["token_record_id"] for row in newrows},
            match_id=match_id,
        )
        raw_path = raw_root / f"events_{match_id}.json"
        raw = {event["id"]: event for event in load(raw_path)}
        raw_sources[str(raw_path)] = fingerprint(raw_path)
        by_chain, primary_rows = defaultdict(list), {}
        for row in newrows:
            rid, eid = row["token_record_id"], row["event_id"]
            audit.check("token_record_globally_unique", rid not in seen_tokens, token_record_id=rid)
            seen_tokens.add(rid)
            old = old_by_id[rid]
            event = raw[eid]
            ctx = {"token_record_id": rid}
            for key in (
                "episode_id",
                "parent_id",
                "event_id",
                "raw_index",
                "chain_id",
                "main_observation_eligible",
                "action_type",
            ):
                audit.check("unchanged_" + key, row[key] == old[key], **ctx)
            for endpoint in ("start", "end"):
                region = (event.get(endpoint) or {}).get("pitchPosition")
                audit.check(
                    "depth_matches_original_" + endpoint, row[endpoint + "_depth"] == region, **ctx
                )
                audit.check(
                    "depth_rank_matches_original_" + endpoint,
                    row[endpoint + "_depth_rank"] == RANK.get(region),
                    **ctx,
                )
                audit.check(
                    "saved_region_matches_original_" + endpoint,
                    row[endpoint + "_region"] == region,
                    **ctx,
                )
            a, b = row["start_depth_rank"], row["end_depth_rank"]
            audit.check(
                "signed_depth_span",
                row["depth_delta_steps"] == (b - a if a is not None and b is not None else None),
                **ctx,
            )
            if row["raw_token"] is not None:
                pieces = row["raw_token"].split("|")
                audit.check(
                    "six_token_fields",
                    pieces
                    == [
                        row[k]
                        for k in (
                            "form",
                            "direction",
                            "start_side",
                            "start_depth",
                            "end_side",
                            "end_depth",
                        )
                    ],
                    **ctx,
                )
                coarse = "|".join(row[k] for k in ("form", "direction", "start_side", "end_side"))
                audit.check(
                    "refinement_preserves_form_direction_side", coarse == old["raw_token"], **ctx
                )
            else:
                coarse = old["raw_token"]
            if row["header_variant"] == "primary":
                primary_rows[eid] = row
            for scope in ["all_descriptive"] + (
                ["main_observation"] if row["main_observation_eligible"] else []
            ):
                key = (row["header_variant"], row["split"], scope)
                c = counts[key]
                c["events"] += 1
                c["old_known_tokens"] += not old["is_barrier"]
                c["new_known_tokens"] += not row["is_barrier"]
                c["old_barrier_events"] += old["is_barrier"]
                c["new_barrier_events"] += row["is_barrier"]
                c["old_oov_events"] += "OUT_OF_DEVELOPMENT_VOCABULARY" in old["barrier_reasons"]
                c["new_oov_events"] += "OUT_OF_DEVELOPMENT_VOCABULARY" in row["barrier_reasons"]
                c["new_unknown_depth_events"] += (
                    "MISSING_OR_UNKNOWN_DEPTH_REGION" in row["barrier_reasons"]
                )
                c["known_depth_events"] += a is not None and b is not None
                c["known_to_barrier_events"] += not old["is_barrier"] and row["is_barrier"]
                c["barrier_to_known_events"] += old["is_barrier"] and not row["is_barrier"]
            if row["header_variant"] == "primary" and row["main_observation_eligible"]:
                event_key = (match_id, eid)
                audit.check(
                    "primary_main_events_unique", event_key not in unique_primary_events, **ctx
                )
                if event_key not in unique_primary_events:
                    unique_primary_events.add(event_key)
                    transitions[
                        (
                            row["split"],
                            row["start_depth"] or "UNKNOWN",
                            row["end_depth"] or "UNKNOWN",
                        )
                    ] += 1
                if row["split"] == "development" and not row["is_barrier"] and coarse is not None:
                    refinements[(coarse, row["raw_token"])] += 1
                    refinement_example.setdefault((coarse, row["raw_token"]), compact_token(row))
                if row["chain_id"]:
                    by_chain[(row["episode_id"], row["chain_id"])].append(row)
        # Deterministic first real example per category in source match order;
        # this is a coding demonstration, not frequency or quality selection.
        for (episode_id, chain_id), chain in by_chain.items():
            chain.sort(key=lambda row: row["chain_progression_ordinal"])
            for kind, window in finite_path_candidates(chain):
                if kind not in cases:
                    cases[kind] = {
                        "case_type": kind,
                        "match_id": match_id,
                        "episode_id": episode_id,
                        "chain_id": chain_id,
                        "split": window[0]["split"],
                        "squad_id": window[0]["squad_id"],
                        "selection": "first qualifying primary-main consecutive 3–6-action window in saved event order; no result condition",
                        "is_mined_pattern": False,
                        "actions": [compact_token(row) for row in window],
                    }
        if next_entries is None or next_entries[0] != match_id:
            raise ValueError(f"Entry-context match group mismatch: {match_id}")
        # Select an incoming middle-to-final action while its original match is
        # loaded. The later anchor must itself be a displayed PASS/DRIBBLE.
        if entry_case is None:
            for context in next_entries[1]:
                if context["header_variant"] != "primary":
                    continue
                anchor = primary_rows.get(context["first_ft_event_id"])
                if anchor is None or not anchor["main_observation_eligible"]:
                    continue
                for action in context["pre_anchor_supply_actions"]:
                    depth = action.get("depth_context") or {}
                    if (depth.get("start_depth"), depth.get("end_depth")) != (
                        "MIDDLE_THIRD",
                        "FINAL_THIRD",
                    ):
                        continue
                    event = raw[action["event_id"]]
                    audit.check(
                        "preanchor_excluded_from_episode_behaviour",
                        not any(
                            row["episode_id"] == context["episode_id"]
                            and row["event_id"] == action["event_id"]
                            for row in newrows
                        ),
                        episode_id=context["episode_id"],
                        event_id=action["event_id"],
                    )
                    audit.check(
                        "preanchor_index_before_anchor",
                        action["index"] < context["first_ft_index"]
                        and action["is_main_token"] is False,
                        episode_id=context["episode_id"],
                        event_id=action["event_id"],
                    )
                    entry_case = {
                        "case_type": "PRE_ANCHOR_MIDDLE_TO_FINAL_CONTEXT_ONLY",
                        "episode_id": context["episode_id"],
                        "match_id": match_id,
                        "split": context["split"],
                        "is_mined_pattern": False,
                        "incoming_context": compact_entry(event, action),
                        "first_after_arrival_behaviour": compact_token(anchor),
                        "interpretation": "Incoming action is entry context, never added to the post-arrival token sequence.",
                    }
                    for key, value in depth.items():
                        audit.check(
                            "entry_context_raw_" + key,
                            entry_case["incoming_context"].get(key) == value,
                            episode_id=context["episode_id"],
                            event_id=action["event_id"],
                        )
                    break
                if entry_case:
                    break
        next_entries = next(entry_iterator, None)
    # Exact old/new transaction identity, with sample-eligibility changes
    # separated from token-ID changes caused by a new vocabulary ordering.
    tx_counts, tx_diff = defaultdict(Counter), []
    for match_id, newtx, oldtx in pair_groups(paths["new_transactions"], paths["old_transactions"]):
        old_by_id = {row["transaction_id"]: row for row in oldtx}
        audit.check(
            "transaction_identity_unchanged",
            set(old_by_id) == {row["transaction_id"] for row in newtx},
            match_id=match_id,
        )
        for tx in newtx:
            old = old_by_id[tx["transaction_id"]]
            audit.check(
                "transaction_action_identity",
                tx["ordered_token_record_ids"] == old["ordered_token_record_ids"],
                transaction_id=tx["transaction_id"],
            )
            for scope in ["all_descriptive"] + (
                ["main_observation"] if tx["main_observation_eligible"] else []
            ):
                c = tx_counts[(tx["header_variant"], tx["split"], scope)]
                c["transactions"] += 1
                c["old_common"] += old["common_eligible"]
                c["new_common"] += tx["common_eligible"]
                c["lost_common"] += old["common_eligible"] and not tx["common_eligible"]
                c["gained_common"] += tx["common_eligible"] and not old["common_eligible"]
                c["common_in_both"] += old["common_eligible"] and tx["common_eligible"]
            if old["common_eligible"] != tx["common_eligible"]:
                tx_diff.append(
                    {
                        "transaction_id": tx["transaction_id"],
                        "episode_id": tx["episode_id"],
                        "match_id": match_id,
                        "header_variant": tx["header_variant"],
                        "split": tx["split"],
                        "main_observation_eligible": tx["main_observation_eligible"],
                        "old_common": old["common_eligible"],
                        "new_common": tx["common_eligible"],
                        "old_reasons": old["common_ineligibility_reasons"],
                        "new_reasons": tx["common_ineligibility_reasons"],
                        "new_barrier_token_record_ids": tx["barrier_token_record_ids"],
                    }
                )
    audit.check("entry_context_groups_exhausted", next_entries is None)
    audit.check("finite_path_example_found", bool(cases))
    audit.check("preanchor_middle_to_final_example_found", entry_case is not None)
    transition_rows = []
    for (split, start, end), count in sorted(transitions.items()):
        denominator = sum(n for (side, _, _), n in transitions.items() if side == split)
        transition_rows.append(
            {
                "header_variant": "primary",
                "scope": "main_observation_unique_original_events",
                "split": split,
                "start_depth": start,
                "end_depth": end,
                "depth_delta_steps": RANK[end] - RANK[start]
                if start in RANK and end in RANK
                else None,
                "events": count,
                "split_event_denominator": denominator,
                "event_share": count / denominator,
            }
        )
    refinement_rows = []
    coarse_degrees = Counter()
    for coarse, token in refinements:
        coarse_degrees[coarse] += 1
    for (coarse, token), count in sorted(refinements.items()):
        example = refinement_example[(coarse, token)]
        refinement_rows.append(
            {
                "former_coarse_token": coarse,
                "depth_token": token,
                "development_primary_main_events": count,
                "depth_variants_for_former_token": coarse_degrees[coarse],
                "start_depth": example["start_depth"],
                "end_depth": example["end_depth"],
                "depth_delta_steps": example["depth_delta_steps"],
                "example_event_id": example["event_id"],
                "example_token_record_id": example["token_record_id"],
            }
        )
    coverage_rows = []
    for key in sorted(set(counts) | set(tx_counts)):
        c, tx = counts[key], tx_counts[key]
        audit.check(
            "old_token_known_barrier_partition",
            c["old_known_tokens"] + c["old_barrier_events"] == c["events"],
            group=key,
        )
        audit.check(
            "new_token_known_barrier_partition",
            c["new_known_tokens"] + c["new_barrier_events"] == c["events"],
            group=key,
        )
        audit.check(
            "common_difference_reconciles",
            tx["new_common"] == tx["old_common"] - tx["lost_common"] + tx["gained_common"],
            group=key,
        )
        coverage_rows.append(
            {"header_variant": key[0], "split": key[1], "scope": key[2], **dict(c), **dict(tx)}
        )
    new_vocab = {item["token"] for item in newdict["vocabulary"]}
    audit.check(
        "refinements_equal_development_vocabulary", {token for _, token in refinements} == new_vocab
    )
    audit.check(
        "vocabulary_frequency_reconciles",
        sum(refinements.values()) == newdict["fit"]["known_in_chain_progression_events"],
    )
    audit.check(
        "source_inputs_unchanged",
        before
        == {name: (path.stat().st_size, path.stat().st_mtime_ns) for name, path in paths.items()},
    )
    source_manifest = {
        "schema_version": "depth_representation_sources_v1",
        "sources": {name: fingerprint(path) for name, path in paths.items()},
        "raw_event_sources": list(raw_sources.values()),
        "report_script": fingerprint(Path(__file__).resolve()),
    }
    write_json(out / "depth_representation_sources.json", source_manifest)
    summary = {
        "schema_version": "depth_representation_report_v1",
        "stage": "preprocessing_longitudinal_encoding_no_mining",
        "models_fitted": False,
        "patterns_mined": False,
        "passed": not audit.errors,
        "checks": sum(audit.checks.values()),
        "error_count": sum(audit.errors.values()),
        "check_counts": dict(audit.checks),
        "error_counts": dict(audit.errors),
        "error_examples": audit.examples,
        "vocabulary": {
            "old_size": olddict["vocabulary_size"],
            "new_size": newdict["vocabulary_size"],
            "old_template_space": olddict["raw_template_space_size"],
            "new_template_space": newdict["raw_template_space_size"],
            "former_coarse_tokens_observed_in_new_fit": len(coarse_degrees),
            "former_coarse_tokens_split_by_depth": sum(
                degree > 1 for degree in coarse_degrees.values()
            ),
            "max_depth_refinements_of_one_former_token": max(coarse_degrees.values(), default=0),
        },
        "feature_representation": {
            "old_columns": len(oldcols),
            "new_columns": len(newcols),
            "added_columns": [column for column in newcols if column not in oldcols],
            "removed_columns": [column for column in oldcols if column not in newcols],
        },
        "coverage": coverage_rows,
        "primary_main_unique_events": len(unique_primary_events),
        "common_sample_changes": tx_diff,
        "cases": list(cases.values()) + ([entry_case] if entry_case else []),
        "source_manifest": "depth_representation_sources.json",
        "interpretation_limits": [
            "Recorded region endpoints do not establish intended targets, successful reception or strict box arrival.",
            "Depth tiers are ordinal, unequal spatial categories; dx is retained separately in metres.",
            "Counts are event representation coverage, not discovered high-frequency paths or tactical effectiveness.",
            "Only complete main chains without semantic/OOV barriers enter common exact mining support; all other observations remain in ledgers.",
            "The two segmentation variants represent the same season, not independent samples.",
        ],
    }
    write_json(out / "depth_representation_summary.json", summary)
    write_json(out / "depth_representation_cases.json", summary["cases"])
    coverage_fields = [
        "header_variant",
        "split",
        "scope",
        "events",
        "old_known_tokens",
        "new_known_tokens",
        "old_barrier_events",
        "new_barrier_events",
        "old_oov_events",
        "new_oov_events",
        "new_unknown_depth_events",
        "known_depth_events",
        "known_to_barrier_events",
        "barrier_to_known_events",
        "transactions",
        "old_common",
        "new_common",
        "lost_common",
        "gained_common",
        "common_in_both",
    ]
    for row in coverage_rows:
        for field in coverage_fields[3:]:
            row.setdefault(field, 0)
    write_csv(out / "depth_representation_coverage.csv", coverage_rows, coverage_fields)
    write_csv(
        out / "depth_representation_transitions.csv",
        transition_rows,
        [
            "header_variant",
            "scope",
            "split",
            "start_depth",
            "end_depth",
            "depth_delta_steps",
            "events",
            "split_event_denominator",
            "event_share",
        ],
    )
    write_csv(
        out / "depth_representation_refinements.csv",
        refinement_rows,
        [
            "former_coarse_token",
            "depth_token",
            "development_primary_main_events",
            "depth_variants_for_former_token",
            "start_depth",
            "end_depth",
            "depth_delta_steps",
            "example_event_id",
            "example_token_record_id",
        ],
    )
    report = [
        "# 纵深表示更新与覆盖核验",
        "",
        f"核验：{summary['checks']:,} 项，错误 {summary['error_count']:,} 项。",
        "",
        f"开发字典从 {olddict['vocabulary_size']} 词变为 {newdict['vocabulary_size']} 词；理论模板从 {olddict['raw_template_space_size']} 变为 {newdict['raw_template_space_size']}。行为矩阵从 {len(oldcols)} 列变为 {len(newcols)} 列。",
        "",
        "纵深采用原始 start/end.pitchPosition 的五层级，并保存起止层级、符号跨度和真实 dx。层级不是等距米数。",
        "",
        "| 表示 | 数据侧 | 统计范围 | 旧 OOV 事件 | 新 OOV 事件 | 旧共同链 | 新共同链 | 减少 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in coverage_rows:
        report.append(
            f"| {row['header_variant']} | {row['split']} | {row['scope']} | {row['old_oov_events']:,} | {row['new_oov_events']:,} | {row['old_common']:,} | {row['new_common']:,} | {row['lost_common']:,} |"
        )
    report += [
        "",
        "all_descriptive 包含全部首次前场描述观察，main_observation 才是主研究条件。两种表示不能相加成独立样本。",
        "",
        "## 同一个旧编码怎样被纵深细分",
        "",
        "下表只展示编码覆盖实例，没有开展频繁模式挖掘。",
        "",
        "| 原粗编码 | 新纵深编码 | 开发主样本事件数 | 原编码共分成几类纵深 |",
        "|---|---|---:|---:|",
    ]
    selected_coarse = sorted(coarse_degrees, key=lambda token: (-coarse_degrees[token], token))[:2]
    for coarse in selected_coarse:
        items = sorted(
            (row for row in refinement_rows if row["former_coarse_token"] == coarse),
            key=lambda row: (-row["development_primary_main_events"], row["depth_token"]),
        )[:5]
        for row in items:
            report.append(
                f"| `{coarse}` | `{row['depth_token']}` | {row['development_primary_main_events']:,} | {row['depth_variants_for_former_token']} |"
            )
    report += [
        "",
        "完整细分和原事件 ID 保存在 depth_representation_refinements.csv。纵深转换频数按主口径主观察的原事件去重，分开发/验证保存在 depth_representation_transitions.csv；分母包括未知层级事件。",
        "",
        "## 有限真实片段：检查表示能力",
        "",
        "以下每段都是同一 local 内连续3—6次传带动作，无未知屏障。它们仅用于检查编码是否保存真实纵深变化，不代表已发现套路或优劣。",
        "",
    ]
    for case in cases.values():
        report += [
            f"### {case['case_type']}",
            "",
            f"比赛 {case['match_id']}，episode `{case['episode_id']}`，local `{case['chain_id']}`。",
            "",
            "| 原事件 ID | 半场秒 | 动作 | 起点纵深→终点纵深 | 层级差 | dx米 | 接收联接状态 |",
            "|---:|---:|---|---|---:|---:|---|",
        ]
        for action in case["actions"]:
            report.append(
                f"| {action['event_id']} | {action['period_elapsed_s']} | {action['raw_action']} | {action['start_depth']} → {action['end_depth']} | {action['depth_delta_steps']} | {action['dx_adjusted_m']} | {action['contact_status'] or '不适用'} |"
            )
        report.append("")
    if entry_case:
        entry = entry_case["incoming_context"]
        anchor = entry_case["first_after_arrival_behaviour"]
        report += [
            "### 入口上下文不回填为到达后行为",
            "",
            f"比赛 {entry_case['match_id']}，episode `{entry_case['episode_id']}`：事件 {entry['event_id']} 于半场 {entry['period_elapsed_s']} 秒记录 {entry['start_depth']} → {entry['end_depth']}，dx={entry['dx_adjusted_m']}米；它在严格锚点以前，保留为入口上下文。到达后行为从事件 {anchor['event_id']} 开始；入口动作没有加回 token 序列。",
            "",
        ]
    report += [
        "记录端点落在禁区不等于确认队友接球或严格禁区到达；接收联接状态单独保留。未知接收不等于失败。",
        "",
    ]
    (out / "depth_representation_report.md").write_text("\n".join(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "passed": summary["passed"],
                "checks": summary["checks"],
                "error_count": summary["error_count"],
                "vocabulary": summary["vocabulary"],
                "coverage": coverage_rows,
                "cases": [
                    {"type": case["case_type"], "match_id": case["match_id"]}
                    for case in summary["cases"]
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if audit.errors:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[1])
    run(parser.parse_args().base)
