#!/usr/bin/env python3
"""Independent structural post-audit of saved representation_v0_1 tables.

This module never imports/re-runs the builder's segmentation functions.
Sensitivity compares actual event/shot memberships, never primary/alternative
parent ID strings.  It creates no arrival anchors, features, tokens or mining.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path


TABLES = (
    "event_assignment",
    "standard_action",
    "parent_attack",
    "local_chain",
    "sensitivity_parent_attack",
    "sensitivity_event_assignment",
)
BALL_ACTION_TYPES = {
    "PASS",
    "RECEPTION",
    "DRIBBLE",
    "SHOT",
    "GK_CATCH",
    "KICK_OFF",
    "THROW_IN",
    "FREE_KICK",
    "GOAL_KICK",
    "CORNER",
}
CONTACT_STATE_TYPES = {"RECEPTION", "INTERCEPTION", "LOOSE_BALL_REGAIN", "GROUND_DUEL", "GK_CATCH"}
STANDARD_TYPES = BALL_ACTION_TYPES | {
    "INTERCEPTION",
    "LOOSE_BALL_REGAIN",
    "GROUND_DUEL",
    "BLOCK",
    "CLEARANCE",
    "GK_SAVE",
}


def grouped_jsonl(path):
    # gzip EOF/CRC errors propagate; a partially written file is never accepted.
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        records = (json.loads(line) for line in handle if line.strip())
        for match_id, group in itertools.groupby(records, key=lambda row: row["match_id"]):
            yield match_id, list(group)


def snapshot(paths):
    return {
        name: {"bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
        for name, path in paths.items()
    }


def parent_aggregate(parents):
    counts = Counter()
    source_front = Counter()
    ends = Counter()
    for parent in parents:
        counts["parents"] += 1
        counts["with_shots"] += bool(parent["shot_ids"])
        counts["shot_memberships"] += len(parent["shot_ids"])
        counts["with_observed_front_start"] += bool(parent["has_observed_front_start"])
        counts["left_censored"] += bool(parent["left_censored"])
        counts["right_censored"] += bool(parent["right_censored"])
        counts["no_own_ball_action"] += not parent["own_ball_action_ids"]
        source_front[(parent["source_label"], bool(parent["has_observed_front_start"]))] += 1
        ends[parent["end_reason"]] += 1
    return counts, source_front, ends


def counter_rows(counter, labels):
    return [
        {**dict(zip(labels, key if isinstance(key, tuple) else (key,))), "count": count}
        for key, count in sorted(counter.items(), key=lambda item: str(item[0]))
    ]


def audit(directory: Path, out: Path):
    paths = {name: directory / f"{name}.jsonl.gz" for name in TABLES}
    summary_path = directory / "representation_summary.json"
    missing = [str(path) for path in [*paths.values(), summary_path] if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing complete representation outputs: " + ", ".join(missing))
    before = snapshot(paths)
    if summary_path.stat().st_mtime_ns < max(row["mtime_ns"] for row in before.values()):
        raise RuntimeError(
            "Builder completion summary is older than a gzip table; wait until build closes all tables"
        )
    builder_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    global_events, global_parent_ids, global_chain_ids = set(), set(), set()
    counts, action_counts, standard_actions, contact_states, pass_links, assignment_roles = (
        Counter() for _ in range(6)
    )
    main_totals, alt_totals, main_sources, alt_sources, main_ends, alt_ends = (
        Counter() for _ in range(6)
    )
    (
        sensitivity_counts,
        shot_source_transitions,
        shared_parent_transitions,
        shared_event_transitions,
    ) = (Counter() for _ in range(4))
    errors, match_rows = [], []

    def problem(code, **details):
        errors.append({"code": code, **details})

    def unique_map(rows, key, label, mid):
        mapped = {}
        for row in rows:
            rid = row[key]
            if rid in mapped:
                problem("DUPLICATE_" + label, match_id=mid, record_id=rid)
            mapped[rid] = row
        return mapped

    shot_fields = [
        "match_id",
        "shot_id",
        "primary_parent_id",
        "alternative_parent_id",
        "parent_shot_set_changed",
        "parent_context_event_set_changed",
        "parent_own_handling_set_changed",
        "parent_own_ball_action_set_changed",
        "source_label_changed",
        "has_observed_front_start_changed",
        "primary_source_label",
        "alternative_source_label",
        "primary_has_observed_front_start",
        "alternative_has_observed_front_start",
        "primary_parent_shot_count",
        "alternative_parent_shot_count",
        "primary_parent_event_count",
        "alternative_parent_event_count",
        "removed_shot_ids",
        "added_shot_ids",
        "removed_context_event_ids",
        "added_context_event_ids",
    ]
    shot_path = out / "representation_shot_sensitivity.csv"
    groups = [grouped_jsonl(paths[name]) for name in TABLES]
    last_match_id = None
    with shot_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=shot_fields)
        writer.writeheader()
        for bundle in itertools.zip_longest(*groups):
            if any(group is None for group in bundle):
                problem("TABLE_MATCH_GROUP_COUNT_MISMATCH")
                break
            mids = [group[0] for group in bundle]
            if len(set(mids)) != 1:
                problem("TABLE_MATCH_ORDER_MISMATCH", match_ids=mids)
                break
            mid = mids[0]
            if last_match_id is not None and mid <= last_match_id:
                problem("NONINCREASING_MATCH_GROUP_ORDER", match_id=mid)
            last_match_id = mid
            E, S, P, L, A, W = [group[1] for group in bundle]
            event_map = unique_map(E, "event_id", "EVENT_ASSIGNMENT", mid)
            standard_map = unique_map(S, "event_id", "STANDARD_ACTION", mid)
            parent_map = unique_map(P, "parent_id", "PRIMARY_PARENT", mid)
            chain_map = unique_map(L, "chain_id", "LOCAL_CHAIN", mid)
            alt_parent_map = unique_map(A, "parent_id", "ALTERNATIVE_PARENT", mid)
            wide_map = unique_map(W, "event_id", "ALTERNATIVE_ASSIGNMENT", mid)
            if set(event_map) != set(wide_map):
                problem("PRIMARY_ALTERNATIVE_EVENT_IDS_DIFFER", match_id=mid)
            if set(event_map) & global_events:
                problem("CROSS_MATCH_EVENT_ID_DUPLICATION", match_id=mid)
            global_events.update(event_map)
            for ids, global_ids, label in (
                (set(parent_map) | set(alt_parent_map), global_parent_ids, "PARENT"),
                (set(chain_map), global_chain_ids, "CHAIN"),
            ):
                if ids & global_ids:
                    problem("CROSS_MATCH_" + label + "_ID_DUPLICATION", match_id=mid)
                global_ids.update(ids)
            counts.update(
                {
                    "matches": 1,
                    "event_assignment_rows": len(E),
                    "standard_action_rows": len(S),
                    "local_chains": len(L),
                    "sensitivity_event_assignment_rows": len(W),
                }
            )
            expected_standard = {
                eid for eid, e in event_map.items() if e["action_type"] in STANDARD_TYPES
            }
            if expected_standard != set(standard_map):
                problem(
                    "STANDARD_ACTION_INCLUSION_DIFFERS",
                    match_id=mid,
                    missing_count=len(expected_standard - set(standard_map)),
                    extra_count=len(set(standard_map) - expected_standard),
                )
            for event in E:
                action_counts[event["action_type"]] += 1
                assignment_roles[event["assignment_role"]] += 1
            for event in S:
                standard_actions[event["action_type"]] += 1
                original = event_map.get(event["event_id"])
                if original is None:
                    continue
                for field in (
                    "match_id",
                    "period_id",
                    "squad_id",
                    "action_type",
                    "parent_id",
                    "chain_id",
                ):
                    if event.get(field) != original.get(field):
                        problem(
                            "STANDARD_ASSIGNMENT_FIELD_CONFLICT",
                            match_id=mid,
                            event_id=event["event_id"],
                            field=field,
                        )
                if event["is_contact_state_only"]:
                    contact_states[event["action_type"]] += 1
                if event["is_contact_state_only"] != (event["action_type"] in CONTACT_STATE_TYPES):
                    problem(
                        "CONTACT_STATE_TYPE_FLAG_CONFLICT", match_id=mid, event_id=event["event_id"]
                    )
                if event["action_type"] == "PASS":
                    link = event.get("pass_contact_link") or {}
                    pass_links[link.get("status", "MISSING_LINK_OBJECT")] += 1
            chain_from_assignment, parent_from_assignment, alt_parent_from_assignment = (
                defaultdict(list),
                defaultdict(list),
                defaultdict(list),
            )
            for event in E:
                if event["parent_id"] is not None:
                    parent_from_assignment[event["parent_id"]].append(event["event_id"])
                if event["chain_id"] is not None:
                    chain_from_assignment[event["chain_id"]].append(event["event_id"])
            for event in W:
                if event["parent_id"] is not None:
                    alt_parent_from_assignment[event["parent_id"]].append(event["event_id"])
            if set(chain_from_assignment) != set(chain_map):
                problem("LOCAL_CHAIN_KEYS_DIFFER_FROM_ASSIGNMENT", match_id=mid)
            for cid, chain in chain_map.items():
                ids = chain["event_ids"]
                if len(ids) != len(set(ids)) or ids != chain_from_assignment.get(cid, []):
                    problem("CHAIN_EVENT_MEMBERSHIP_CONFLICT", match_id=mid, chain_id=cid)
                evs = [event_map[eid] for eid in ids if eid in event_map]
                if len(evs) != len(ids):
                    problem("CHAIN_EVENT_MISSING", match_id=mid, chain_id=cid)
                if any(e["squad_id"] != chain["squad_id"] for e in evs):
                    problem("CHAIN_CROSSES_TEAM", match_id=mid, chain_id=cid)
                if any(e["period_id"] != chain["period_id"] for e in evs):
                    problem("CHAIN_CROSSES_PERIOD", match_id=mid, chain_id=cid)
                shots = [e["event_id"] for e in evs if e["action_type"] == "SHOT"]
                if len(shots) > 1 or (shots and ids[-1] != shots[0]):
                    problem("CHAIN_CROSSES_SHOT", match_id=mid, chain_id=cid)
                if shots != chain["shot_ids"]:
                    problem("CHAIN_SHOT_LIST_CONFLICT", match_id=mid, chain_id=cid)
                expected_ball = [
                    e["event_id"] for e in evs if e["action_type"] in BALL_ACTION_TYPES
                ]
                if not chain["ball_action_ids"]:
                    problem("CHAIN_EMPTY_BALL_ACTION_IDS", match_id=mid, chain_id=cid)
                if expected_ball != chain["ball_action_ids"]:
                    problem("CHAIN_BALL_ACTION_LIST_CONFLICT", match_id=mid, chain_id=cid)
                if any(e["parent_id"] != chain["parent_id"] for e in evs):
                    problem("CHAIN_PARENT_MEMBERSHIP_CONFLICT", match_id=mid, chain_id=cid)
                if chain["parent_id"] not in parent_map:
                    problem("CHAIN_PARENT_MISSING", match_id=mid, chain_id=cid)
            for label, parents, pmap, grouped in (
                ("primary", P, parent_map, parent_from_assignment),
                ("alternative", A, alt_parent_map, alt_parent_from_assignment),
            ):
                if set(grouped) != set(pmap):
                    problem("PARENT_KEYS_DIFFER_FROM_ASSIGNMENT", match_id=mid, variant=label)
                all_shots = []
                for parent in parents:
                    pid = parent["parent_id"]
                    if parent["event_ids"] != grouped.get(pid, []):
                        problem(
                            "PARENT_EVENT_MEMBERSHIP_CONFLICT",
                            match_id=mid,
                            variant=label,
                            parent_id=pid,
                        )
                    evs = [event_map[eid] for eid in parent["event_ids"] if eid in event_map]
                    if any(e["period_id"] != parent["period_id"] for e in evs):
                        problem("PARENT_CROSSES_PERIOD", match_id=mid, variant=label, parent_id=pid)
                    expected_shots = [
                        e["event_id"]
                        for e in evs
                        if e["action_type"] == "SHOT" and e["squad_id"] == parent["squad_id"]
                    ]
                    if parent["shot_ids"] != expected_shots:
                        problem(
                            "PARENT_SHOT_LIST_CONFLICT", match_id=mid, variant=label, parent_id=pid
                        )
                    all_shots.extend(parent["shot_ids"])
                raw_shots = {
                    eid for eid, event in event_map.items() if event["action_type"] == "SHOT"
                }
                if set(all_shots) != raw_shots or len(all_shots) != len(raw_shots):
                    problem("SHOT_UNIQUE_PARENT_CONSERVATION", match_id=mid, variant=label)
            for parents, totals, sources, ends in (
                (P, main_totals, main_sources, main_ends),
                (A, alt_totals, alt_sources, alt_ends),
            ):
                c, src, end = parent_aggregate(parents)
                totals.update(c)
                sources.update(src)
                ends.update(end)
            # Correspondence is determined from shared event IDs, permitting many-to-many relations.
            pairs = Counter()
            for eid, event in event_map.items():
                old_pid, new_pid = event["parent_id"], wide_map[eid]["parent_id"]
                if old_pid is not None and new_pid is not None:
                    pairs[(old_pid, new_pid)] += 1
            old_to_new, new_to_old = defaultdict(set), defaultdict(set)
            for (old_pid, new_pid), shared_count in pairs.items():
                old, new = parent_map[old_pid], alt_parent_map[new_pid]
                key = (
                    old["source_label"],
                    bool(old["has_observed_front_start"]),
                    new["source_label"],
                    bool(new["has_observed_front_start"]),
                )
                shared_parent_transitions[key] += 1
                shared_event_transitions[key] += shared_count
                old_to_new[old_pid].add(new_pid)
                new_to_old[new_pid].add(old_pid)
            sensitivity_counts["primary_parents_with_multiple_alternative_overlaps"] += sum(
                len(x) > 1 for x in old_to_new.values()
            )
            sensitivity_counts["alternative_parents_with_multiple_primary_overlaps"] += sum(
                len(x) > 1 for x in new_to_old.values()
            )
            local_changed_context = local_changed_group = 0
            for eid, event in event_map.items():
                if event["action_type"] != "SHOT":
                    continue
                old_pid, new_pid = event["parent_id"], wide_map[eid]["parent_id"]
                old, new = parent_map[old_pid], alt_parent_map[new_pid]
                old_shots, new_shots = set(old["shot_ids"]), set(new["shot_ids"])
                old_events, new_events = set(old["event_ids"]), set(new["event_ids"])
                flags = {
                    "parent_shot_set_changed": old_shots != new_shots,
                    "parent_context_event_set_changed": old_events != new_events,
                    "parent_own_handling_set_changed": set(old["own_handling_ids"])
                    != set(new["own_handling_ids"]),
                    "parent_own_ball_action_set_changed": set(old["own_ball_action_ids"])
                    != set(new["own_ball_action_ids"]),
                    "source_label_changed": old["source_label"] != new["source_label"],
                    "has_observed_front_start_changed": old["has_observed_front_start"]
                    != new["has_observed_front_start"],
                }
                for flag, changed in flags.items():
                    sensitivity_counts[flag] += changed
                sensitivity_counts["shots_audited"] += 1
                sensitivity_counts["context_changed_without_shot_group_change"] += (
                    flags["parent_context_event_set_changed"]
                    and not flags["parent_shot_set_changed"]
                )
                local_changed_context += flags["parent_context_event_set_changed"]
                local_changed_group += flags["parent_shot_set_changed"]
                source_key = (
                    old["source_label"],
                    bool(old["has_observed_front_start"]),
                    new["source_label"],
                    bool(new["has_observed_front_start"]),
                )
                shot_source_transitions[source_key] += 1
                writer.writerow(
                    {
                        "match_id": mid,
                        "shot_id": eid,
                        "primary_parent_id": old_pid,
                        "alternative_parent_id": new_pid,
                        **flags,
                        "primary_source_label": old["source_label"],
                        "alternative_source_label": new["source_label"],
                        "primary_has_observed_front_start": old["has_observed_front_start"],
                        "alternative_has_observed_front_start": new["has_observed_front_start"],
                        "primary_parent_shot_count": len(old_shots),
                        "alternative_parent_shot_count": len(new_shots),
                        "primary_parent_event_count": len(old_events),
                        "alternative_parent_event_count": len(new_events),
                        "removed_shot_ids": json.dumps(sorted(old_shots - new_shots)),
                        "added_shot_ids": json.dumps(sorted(new_shots - old_shots)),
                        "removed_context_event_ids": json.dumps(sorted(old_events - new_events)),
                        "added_context_event_ids": json.dumps(sorted(new_events - old_events)),
                    }
                )
            match_rows.append(
                {
                    "match_id": mid,
                    "events": len(E),
                    "standard_actions": len(S),
                    "local_chains": len(L),
                    "primary_parents": len(P),
                    "alternative_parents": len(A),
                    "shots": sum(e["action_type"] == "SHOT" for e in E),
                    "shots_parent_shot_set_changed": local_changed_group,
                    "shots_parent_context_event_set_changed": local_changed_context,
                }
            )
    after = snapshot(paths)
    if before != after:
        problem("INPUT_TABLES_CHANGED_DURING_AUDIT")
    checks = {
        "306_match_groups": counts["matches"] == 306,
        "939200_event_assignment_rows_and_unique_ids": counts["event_assignment_rows"]
        == len(global_events)
        == 939200,
        "903139_standard_action_rows": counts["standard_action_rows"] == 903139,
        "standard_unique_and_exact_expected_event_subset": not any(
            e["code"]
            in {
                "DUPLICATE_STANDARD_ACTION",
                "STANDARD_ACTION_INCLUSION_DIFFERS",
                "STANDARD_ASSIGNMENT_FIELD_CONFLICT",
            }
            for e in errors
        ),
        "sensitivity_assignment_conserves_all_events": counts["sensitivity_event_assignment_rows"]
        == 939200
        and not any(
            e["code"]
            in {"PRIMARY_ALTERNATIVE_EVENT_IDS_DIFFER", "DUPLICATE_ALTERNATIVE_ASSIGNMENT"}
            for e in errors
        ),
        "all_shots_audited": sensitivity_counts["shots_audited"] == 8069,
        "both_variants_conserve_unique_shot_ownership": not any(
            e["code"] == "SHOT_UNIQUE_PARENT_CONSERVATION" for e in errors
        ),
        "local_chains_same_team_period_no_shot_crossing_and_nonempty_ball_actions": not any(
            e["code"].startswith("CHAIN_") or e["code"].startswith("LOCAL_CHAIN_") for e in errors
        ),
        "gzip_inputs_unchanged_while_reading": before == after,
    }
    for check, passed in checks.items():
        if not passed:
            problem("CHECK_FAILED", check=check)
    builder_changed = builder_summary.get("counts", {}).get("shots_with_changed_parent_shot_group")
    if (
        builder_changed is not None
        and builder_changed != sensitivity_counts["parent_shot_set_changed"]
    ):
        problem(
            "BUILDER_CHANGED_SHOT_GROUP_COUNT_DISAGREES",
            builder=builder_changed,
            audited=sensitivity_counts["parent_shot_set_changed"],
        )
    result = {
        "stage": "independent_saved_representation_post_audit_before_anchors_features_tokens_mining",
        "input_directory": str(directory),
        "input_files": before,
        "builder_protocol_version": builder_summary.get("protocol_version"),
        "builder_config_sha256": builder_summary.get("config_sha256"),
        "counts": {
            **dict(counts),
            "event_assignment_unique_event_ids": len(global_events),
            "standard_action_unique_event_ids": counts["standard_action_rows"]
            if checks["standard_unique_and_exact_expected_event_subset"]
            else None,
        },
        "event_assignment_action_counts": dict(action_counts),
        "assignment_roles": dict(assignment_roles),
        "standard_action_type_counts": dict(standard_actions),
        "standard_contact_state_type_counts": dict(contact_states),
        "pass_contact_link_status_counts": dict(pass_links),
        "primary_parents": {
            "counts": dict(main_totals),
            "source_label_x_has_observed_front_start": counter_rows(
                main_sources, ("source_label", "has_observed_front_start")
            ),
            "end_reasons": dict(main_ends),
        },
        "sensitivity_parents": {
            "counts": dict(alt_totals),
            "source_label_x_has_observed_front_start": counter_rows(
                alt_sources, ("source_label", "has_observed_front_start")
            ),
            "end_reasons": dict(alt_ends),
        },
        "sensitivity": {
            "counts": dict(sensitivity_counts),
            "shot_source_transition_counts": counter_rows(
                shot_source_transitions,
                (
                    "primary_source_label",
                    "primary_has_observed_front_start",
                    "alternative_source_label",
                    "alternative_has_observed_front_start",
                ),
            ),
            "shared_parent_pair_source_transition_counts": counter_rows(
                shared_parent_transitions,
                (
                    "primary_source_label",
                    "primary_has_observed_front_start",
                    "alternative_source_label",
                    "alternative_has_observed_front_start",
                ),
            ),
            "shared_event_weighted_source_transition_counts": counter_rows(
                shared_event_transitions,
                (
                    "primary_source_label",
                    "primary_has_observed_front_start",
                    "alternative_source_label",
                    "alternative_has_observed_front_start",
                ),
            ),
            "definitions": {
                "parent_shot_set_changed": "set(primary_parent.shot_ids) differs from set(alternative_parent.shot_ids)",
                "parent_context_event_set_changed": "set(primary_parent.event_ids) differs from set(alternative_parent.event_ids); parent string IDs are never compared",
                "parent_pair_transition_count": "one per primary/alternative parent pair sharing at least one event; may be many-to-many, not a unique parent count",
                "source_label_x_has_observed_front_start": "coarse representation diagnostics only, not formal arrival source or FT-entry denominators",
            },
        },
        "checks": checks,
        "errors": errors,
        "passed": not errors,
        "limits": [
            "No video-ground-truth validation is implied by structural consistency.",
            "Observed-front-start is a representation diagnostic and is not a frozen arrival anchor/source classification.",
            "Shot ownership/context sensitivity changes do not change observed shot totals; unchanged shot groups do not imply unchanged attacking context.",
            "No tactical mining, xG aggregation, game-state construction or model fitting is performed.",
        ],
    }
    (out / "representation_post_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "representation_post_audit_match_rows.json").write_text(
        json.dumps(match_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_report(out, result)
    print(
        json.dumps(
            {
                "passed": result["passed"],
                "counts": result["counts"],
                "sensitivity_counts": result["sensitivity"]["counts"],
                "errors": result["errors"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if errors:
        raise SystemExit(1)
    return result


def write_report(out, result):
    c, s = result["counts"], result["sensitivity"]["counts"]
    lines = [
        "# 已保存表示层的独立后审",
        "",
        f"结构审计结果：{'通过' if result['passed'] else '发现冲突，见JSON错误清单'}。读取六份完整gzip表，不导入或重跑build_representation.py的分段逻辑。",
        "",
        "## 账目与动作",
        "",
        f"{c['matches']}场；event_assignment {c['event_assignment_rows']:,}行、{c['event_assignment_unique_event_ids']:,}唯一事件；standard_action {c['standard_action_rows']:,}行。",
        "",
        "| 标准动作类型 | 数量 |",
        "|---|---:|",
    ]
    for key, value in sorted(result["standard_action_type_counts"].items()):
        lines.append(f"| {key} | {value:,} |")
    lines += ["", "| PASS接触联接状态 | 数量 |", "|---|---:|"]
    for key, value in sorted(result["pass_contact_link_status_counts"].items()):
        lines.append(f"| {key} | {value:,} |")
    lines += [
        "",
        f"局部链{c['local_chains']:,}条；逐条核对队伍、period、首次射门即为链尾、ball_action_ids非空且与事件表一致，另核对父级归属与事件清单。接收/夺回等contact-state记录被保留，不意味着这些记录被重复计为传球推进。",
        "",
        "## 主方案与敏感性父级",
        "",
        "| 指标 | 主方案 | 单次头球改为上下文的敏感性 |",
        "|---|---:|---:|",
    ]
    for key in (
        "parents",
        "with_observed_front_start",
        "with_shots",
        "shot_memberships",
        "left_censored",
        "right_censored",
        "no_own_ball_action",
    ):
        lines.append(
            f"| {key} | {result['primary_parents']['counts'].get(key, 0):,} | {result['sensitivity_parents']['counts'].get(key, 0):,} |"
        )
    lines += [
        "",
        "**两种shot变化必须区分。**",
        "",
        f"- 同父级shot集合变化：{s.get('parent_shot_set_changed', 0):,}个shot。",
        f"- 父级上下文event集合变化：{s.get('parent_context_event_set_changed', 0):,}个shot。",
        f"- 上下文变化但同父级shot集合未变：{s.get('context_changed_without_shot_group_change', 0):,}个shot。",
        "",
        "逐shot输出原/备选parentId作为可追溯标识，变化判断使用实际事件或shot集合，不比较含variant的字符串ID。CSV同时列新增/移除事件、shot及来源/前场标记变化。两方案都应保有相同8,069次射门，不把分组稳定误写成上下文稳定。",
        "",
        "## 粗来源×是否观察到前场动作起点",
        "",
        "此处是表示层来源诊断，**尚不是正式arrival来源，也不是每100次到达的分母**。主/敏感父级可能多对一，JSON另列共享事件确定的父级配对与按共享事件加权的变化，不能把配对数当唯一父级数。",
        "",
        "| 方案 | source_label | has_observed_front_start | 父级数 |",
        "|---|---|---|---:|",
    ]
    for label, key in (("主", "primary_parents"), ("敏感性", "sensitivity_parents")):
        for row in result[key]["source_label_x_has_observed_front_start"]:
            lines.append(
                f"| {label} | {row['source_label']} | {row['has_observed_front_start']} | {row['count']:,} |"
            )
    lines += ["", "## 检查结果", "", "| 检查 | 通过 |", "|---|---|"]
    for key, value in result["checks"].items():
        lines.append(f"| {key} | {value} |")
    lines += [
        "",
        "输出：representation_post_audit.json、representation_post_audit_match_rows.json、representation_shot_sensitivity.csv。没有建立arrival/state、特征/token或进行挖掘；结构一致不证明分段就是录像中的绝对控球真值。",
        "",
    ]
    (out / "representation_post_audit.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    base = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=base / "outputs" / "representation_v0_1")
    parser.add_argument("--output", type=Path, default=base / "audits")
    args = parser.parse_args()
    audit(args.input.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
