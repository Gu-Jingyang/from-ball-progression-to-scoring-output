#!/usr/bin/env python3
"""Report-only saved-table coverage and finite real raw-to-representation traces.

No production-builder imports, refitting, mining, outcome comparison, or gates.
Inputs are joined one match at a time; existing tables/configs are never edited.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def groups(path):
    for mid, items in itertools.groupby(rows(path), key=lambda r: r["match_id"]):
        yield mid, list(items)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(part)
    return value.hexdigest()


class MatchReader:
    def __init__(self, path):
        self.iterator = iter(groups(path))
        self.pending = next(self.iterator, None)

    def at(self, mid):
        while self.pending and self.pending[0] < mid:
            self.pending = next(self.iterator, None)
        if self.pending and self.pending[0] == mid:
            result = self.pending[1]
            self.pending = next(self.iterator, None)
            return result
        return []


COUNTER_COLUMNS = [
    "episodes",
    "main_observations",
    "cluster_eligible",
    "main_no_progression",
    "main_incomplete_window",
    "main_unknown_geometry",
    "main_any_feature_unknown",
    "main_progression_actions",
    "main_unknown_geometry_actions",
    "main_token_barrier_actions",
    "main_oov_actions",
    "main_episodes_with_oov",
    "all_transactions",
    "main_transactions",
    "main_common_transactions",
    "main_observed_empty_transactions",
    "main_common_empty_transactions",
    "main_one_action_transactions",
    "main_common_one_action_transactions",
    "main_partial_unknown_transactions",
    "main_oov_transactions",
    "main_episodes_with_multiple_local_chains",
    "main_null_chain_progression",
    "context_only_pass_dribble_type_events",
    "missing_feature_join",
    "missing_result_join",
    "missing_token_coverage_join",
]


def dimensions(ep):
    state = ep.get("state_at_first_ft") or {}
    return [
        ("overall", "ALL"),
        ("team", str(ep["squad_id"])),
        ("source", str(ep.get("first_ft_source") or "MISSING")),
        ("phase", str(ep.get("first_ft_phase") or "MISSING")),
        ("score_state", str(state.get("score_state") or "UNKNOWN")),
        ("match_team", f"{ep['match_id']}:{ep['squad_id']}"),
    ]


def coverage_counts(ep, feature, result, coverage, transactions, ledger):
    main = bool(ep["main_observation_eligible"])
    denominators = (feature or {}).get("denominators") or {}
    unknowns = (feature or {}).get("unknown_counts") or {}
    n = denominators.get("progression_actions", len(ep["progression_event_ids"]))
    oov = [r for r in ledger if "OUT_OF_DEVELOPMENT_VOCABULARY" in r["barrier_reasons"]]
    oov_tx = {r["transaction_id"] for r in oov if r["transaction_id"] is not None}
    common = [t for t in transactions if t["common_eligible"]]
    return Counter(
        {
            "episodes": 1,
            "main_observations": main,
            "cluster_eligible": bool(feature and feature["cluster_eligible"]),
            "main_no_progression": main and n == 0,
            "main_incomplete_window": main and not ep["window_followup_complete"],
            "main_unknown_geometry": main and unknowns.get("geometry", 0) > 0,
            "main_any_feature_unknown": main and any(unknowns.values()),
            "main_progression_actions": n if main else 0,
            "main_unknown_geometry_actions": unknowns.get("geometry", 0) if main else 0,
            "main_token_barrier_actions": sum(r["is_barrier"] for r in ledger) if main else 0,
            "main_oov_actions": len(oov) if main else 0,
            "main_episodes_with_oov": main and bool(oov),
            "all_transactions": len(transactions),
            "main_transactions": len(transactions) if main else 0,
            "main_common_transactions": len(common),
            "main_observed_empty_transactions": sum(t["is_observed_empty"] for t in transactions)
            if main
            else 0,
            "main_common_empty_transactions": sum(t["is_observed_empty"] for t in common),
            "main_one_action_transactions": sum(t["is_one_action"] for t in transactions)
            if main
            else 0,
            "main_common_one_action_transactions": sum(t["is_one_action"] for t in common),
            "main_partial_unknown_transactions": sum(t["partial_unknown"] for t in transactions)
            if main
            else 0,
            "main_oov_transactions": len(oov_tx) if main else 0,
            "main_episodes_with_multiple_local_chains": main and len(ep["local_chain_refs"]) > 1,
            "main_null_chain_progression": (coverage or {}).get("null_chain_progression_count", 0)
            if main
            else 0,
            "context_only_pass_dribble_type_events": len(
                (coverage or {}).get("context_only_progression_type_event_ids", [])
            ),
            "missing_feature_join": feature is None,
            "missing_result_join": result is None,
            "missing_token_coverage_join": coverage is None,
        }
    )


TRACE_SPECS = [
    (
        "pre_anchor_carry_and_inclusive_pass",
        "先于入口的带球仅作入口背景；入口本身PASS纳入",
        lambda e, f, r, c, t, item_record, ent: (
            e["main_observation_eligible"]
            and e["first_ft_anchor_action_type"] == "PASS"
            and any(x["action_type"] == "DRIBBLE" for x in ent.get("pre_anchor_supply_actions", []))
        ),
    ),
    (
        "pre_anchor_pass_to_reception",
        "入口接收不重复计数，之前供给PASS不搬入窗口",
        lambda e, f, r, c, t, item_record, ent: (
            e["main_observation_eligible"]
            and e["first_ft_anchor_action_type"] == "RECEPTION"
            and any(x["action_type"] == "PASS" for x in ent.get("pre_anchor_supply_actions", []))
        ),
    ),
    (
        "shot_anchor_and_empty_chain",
        "以SHOT首次确认前场：保留射门事实与空行为链",
        lambda e, f, r, c, t, item_record, ent: (
            e["main_observation_eligible"]
            and e["first_ft_anchor_action_type"] == "SHOT"
            and not e["progression_event_ids"]
        ),
    ),
    (
        "one_action_chain",
        "完整单动作链保留共同分母，触球状态不另造一步",
        lambda e, f, r, c, t, item_record, ent: (
            e["main_observation_eligible"]
            and any(x["common_eligible"] and x["is_one_action"] for x in t)
        ),
    ),
    (
        "rightcensored_observed_shot",
        "缺口前已见射门保留；完整窗口总量为null",
        lambda e, f, r, c, t, item_record, ent: bool(
            r
            and e["parent_right_censored"]
            and r["observed_shot_count"] > 0
            and r["xg_if_complete"] is None
        ),
    ),
    (
        "missing_geometry_barrier",
        "未知终点仍占原动作位置，不当作已知失败路径",
        lambda e, f, r, c, t, item_record, ent: (
            e["main_observation_eligible"]
            and any(
                "MISSING_OR_NONFINITE_ADJUSTED_GEOMETRY" in x["barrier_reasons"]
                for x in item_record
            )
        ),
    ),
    (
        "multiple_local_chains",
        "一个episode内多条局部链分别成交易，不能跨边界拼接",
        lambda e, f, r, c, t, item_record, ent: (
            e["main_observation_eligible"]
            and len(e["local_chain_refs"]) > 1
            and bool(e["progression_event_ids"])
        ),
    ),
    (
        "header_context_not_revived",
        "敏感口径孤立头球仅作上下文，不恢复为推进token",
        lambda e, f, r, c, t, item_record, ent: (
            e["header_variant"] == "header_context"
            and bool(c.get("context_only_progression_type_event_ids"))
        ),
    ),
    (
        "holdout_internal_oov_barrier",
        "validation未见词保留UNK；其两侧不能桥接或新增分母",
        lambda e, f, r, c, t, item_record, ent: (
            e["split"] == "validation" and any(len(x["known_segments"]) > 1 for x in t)
        ),
    ),
    (
        "known_stationary_action",
        "零位移是已知动作，保留STATIONARY而不是未知断链",
        lambda e, f, r, c, t, item_record, ent: (
            e["main_observation_eligible"]
            and any(x["direction"] == "STATIONARY" and not x["is_barrier"] for x in item_record)
        ),
    ),
    (
        "carry_only_structural_na",
        "纯带球片段：无传球特征为结构性不适用，分清未知",
        lambda e, f, r, c, t, item_record, ent: bool(
            f
            and f["cluster_eligible"]
            and f["denominators"]["passes"] == 0
            and f["denominators"]["carries"] > 0
        ),
    ),
    (
        "explicit_window_stop",
        "明确后续重启或SET_PIECE截止，窗口外关联只作审计",
        lambda e, f, r, c, t, item_record, ent: e.get("exclusive_stop_event_id") is not None,
    ),
]


def build_trace(
    case_number, category, title, ep, feature, result, cov, transactions, ledger, entry, matrix
):
    return {
        "case_id": f"T{case_number:02d}",
        "category": category,
        "title": title,
        "episode": ep,
        "feature_row": feature,
        "model_vector": matrix,
        "result": result,
        "token_coverage": cov,
        "token_transactions": transactions,
        "token_ledger": ledger,
        "entry_context": entry,
        "selection_purpose": "Finite semantic trace; not a selected discovered pattern, model result, or performance comparison",
    }


def add_raw_traces(traces, base, raw):
    selected_matches = {t["episode"]["match_id"] for t in traces}
    assignments = {}
    for variant, filename in (
        ("primary", "event_assignment"),
        ("header_context", "sensitivity_event_assignment"),
    ):
        by_match = defaultdict(dict)
        for row in rows(base / "outputs/representation_v0_1" / f"{filename}.jsonl.gz"):
            if row["match_id"] in selected_matches:
                by_match[row["match_id"]][row["event_id"]] = row
        assignments[variant] = by_match
    for mid in sorted(selected_matches):
        events = read(raw / "events" / f"events_{mid}.json")
        by_id = {e["id"]: e for e in events}
        positions = {e["id"]: i for i, e in enumerate(events)}
        for trace in (t for t in traces if t["episode"]["match_id"] == mid):
            ep = trace["episode"]
            parent_ids = ep["parent_scope"]["event_ids"]
            context_ids = set()
            for eid in (
                parent_ids[0],
                parent_ids[-1],
                ep.get("exclusive_stop_event_id"),
                ep["parent_scope"].get("boundary_event_id"),
            ):
                if eid in positions:
                    i = positions[eid]
                    context_ids.update(
                        e["id"] for e in events[max(0, i - 2) : min(len(events), i + 3)]
                    )
            context_ids.difference_update(parent_ids)
            trace["raw_parent_events"] = [by_id[eid] for eid in parent_ids]
            trace["additional_context_raw_events"] = sorted(
                (by_id[eid] for eid in context_ids), key=lambda e: e["index"]
            )
            full_ids = set(parent_ids) | context_ids
            trace["saved_event_assignments"] = [
                assignments[ep["header_variant"]][mid][eid]
                for eid in sorted(full_ids, key=lambda x: by_id[x]["index"])
            ]
            trace["references"] = {
                "raw_events": str(raw / "events" / f"events_{mid}.json"),
                "episode_id": ep["episode_id"],
                "parent_id": ep["parent_id"],
                "anchor_id": ep["first_ft_anchor_id"],
                "transaction_ids": [t["transaction_id"] for t in trace["token_transactions"]],
                "event_assignment_source": "event_assignment"
                if ep["header_variant"] == "primary"
                else "sensitivity_event_assignment",
            }


def number(value):
    if value is None:
        return "null"
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def point(value):
    if not value:
        return "缺失"
    xy = value.get("adjCoordinates") or {}
    return f"({xy.get('x', '?')},{xy.get('y', '?')}) {value.get('pitchPosition', '?')}/{value.get('lane', '?')}"


def trace_markdown(traces, absent, summary, columns):
    text = [
        "# 预处理真实回溯例证",
        "",
        "本文件仅展示表示与边界如何从原始事件落实到特征、token和独立结果表，不是战术表现或模式挖掘结论。JSON保存每例完整parent原始事件、边界附近上下文、已保存分段归属、完整特征和模型向量；下表明确裁剪显示的原事件。表中不连续index表示省略显示，不能据此推断事件相邻。adjusted坐标以该行行动球队的进攻方向统一；对手行不能直接与本队行连成球轨迹。",
        "",
        f"共{len(traces)}例；所有输入按match流式连接，覆盖表包含{summary['coverage_rows']}行。特征当前为{len(columns)}列；未选择k、support或模式。",
        "",
    ]
    for trace in traces:
        ep, feat, result = trace["episode"], trace["feature_row"], trace["result"]
        all_raw = sorted(
            trace["raw_parent_events"] + trace["additional_context_raw_events"],
            key=lambda e: e["index"],
        )
        by_id = {e["id"]: e for e in all_raw}
        token_map = {r["event_id"]: r for r in trace["token_ledger"]}
        entry_ids = {
            x["event_id"] for x in trace["entry_context"].get("pre_anchor_supply_actions", [])
        }
        ignored = set(trace["token_coverage"].get("context_only_progression_type_event_ids", []))
        essential = [ep["first_ft_event_id"], *entry_ids, *ignored]
        essential += [
            r["event_id"]
            for r in trace["token_ledger"]
            if r["is_barrier"] or r["direction"] == "STATIONARY"
        ]
        essential += (result or {}).get("window_shot_ids", [])
        essential += [
            ep.get("exclusive_stop_event_id"),
            ep["parent_scope"].get("boundary_event_id"),
        ]
        for tx in trace["token_transactions"]:
            ids = tx["ordered_token_record_ids"]
            reverse = {r["token_record_id"]: r["event_id"] for r in trace["token_ledger"]}
            essential += [reverse[x] for x in (ids[:2] + ids[-2:]) if x in reverse]
        essential += [e["id"] for e in all_raw[:2] + all_raw[-2:]]
        selected = []
        for eid in essential:
            if eid is not None and eid in by_id and eid not in selected and len(selected) < 18:
                selected.append(eid)
        visible = sorted((by_id[eid] for eid in selected), key=lambda e: e["index"])
        text += [
            f"## {trace['case_id']}　{trace['title']}",
            "",
            f"`{ep['episode_id']}`；{ep['split']}；主观察资格={ep['main_observation_eligible']}；窗口index **{ep['behavior_start_index']}–{ep['behavior_end_index']}**，exclusive stop={ep.get('exclusive_stop_index')}。",
            "",
            f"原parent共{len(trace['raw_parent_events'])}行，另存{len(trace['additional_context_raw_events'])}行边界上下文；下表显示{len(visible)}/{len(all_raw)}行，省略{len(all_raw) - len(visible)}行。完整行均见同名JSON的`raw_parent_events`与`additional_context_raw_events`。",
            "",
            "| index / event ID | 半场 / 原始时间 | 原动作 | 起点 → 终点（adjusted） | Token或归属 |",
            "|---|---|---|---|---|",
        ]
        for e in visible:
            r = token_map.get(e["id"])
            if r:
                label = (
                    ("UNK：" + "/".join(r["barrier_reasons"]))
                    if r["is_barrier"]
                    else r["raw_token"].replace("|", "·")
                )
            elif e["id"] in entry_ids:
                label = "入口之前供给；排除token"
            elif e["id"] in ignored:
                label = "敏感口径触球上下文；不恢复token"
            elif e["id"] not in ep["behavior_event_ids"]:
                label = "行为窗口外/边界上下文"
            else:
                label = "状态或结果；不作token"
            text.append(
                f"| {e['index']} / {e['id']} | {e.get('periodId')} / {(e.get('gameTime') or {}).get('gameTime', '?')} | {e.get('actionType')}/{e.get('action')} | {point(e.get('start'))} → {point(e.get('end'))} | {label} |"
            )
        text += [""]
        if feat:
            text += [
                f"特征资格：cluster={feat['cluster_eligible']}；原传带动作={feat['denominators']['progression_actions']}（PASS={feat['denominators']['passes']}、CARRY={feat['denominators']['carries']}）；排除原因={feat['cluster_ineligibility_reasons'] or '无'}。",
                "",
            ]
            vector = (trace.get("model_vector") or {}).get("model_input")
            snippets = []
            for name in [
                "carry_share",
                "forward_share",
                "backward_share",
                "cross_share",
                "end_opponent_box_share",
                "mean_depth_delta_steps",
                "log1p_action_count",
            ]:
                raw_value = number(feat["features"].get(name))
                model_value = (
                    number(vector[columns.index(name)]) if vector is not None else "未入模型"
                )
                snippets.append(f"`{name}` {raw_value}→{model_value}")
            text += [
                "原特征→保存模型向量分量："
                + "；".join(snippets)
                + "。完整特征、适用性标签及向量保存于JSON。",
                "",
            ]
        for tx in trace["token_transactions"]:
            tokens = [
                ("UNK<" + (tok or "missing geometry/form/lane") + ">") if code == "UNK" else tok
                for code, tok in zip(
                    tx["ordered_token_ids_with_barriers"], tx["ordered_raw_tokens_with_unknowns"]
                )
            ]
            if len(tokens) > 10:
                display = tokens[:4] + [f"…省略{len(tokens) - 8}个动作…"] + tokens[-4:]
            else:
                display = tokens
            text += [
                f"链 `{tx['chain_id']}`：{json.dumps(display, ensure_ascii=False)}；common={tx['common_eligible']}，empty={tx['is_observed_empty']}，partial_unknown={tx['partial_unknown']}，known_segments={len(tx['known_segments'])}。",
                "",
            ]
        if result:
            text += [
                f"独立结果：已见SHOT IDs={result['window_shot_ids']}；observed_xg={number(result['observed_xg'])}；xg_if_complete={number(result['xg_if_complete'])}；状态=`{result['outcome_status']}`。这些字段不进入行为向量或token。",
                "",
            ]
    text += [
        "## 未找到的预设例证类别",
        "",
        "无。" if not absent else "；".join(absent) + "。未为补齐类别构造虚拟序列。",
        "",
        "本报告不新增通过/拒绝门槛；独立审计结果由对应审计报告提供。",
    ]
    return "\n".join(text) + "\n"


def run(base):
    out = base / "outputs/preprocessing_v1"
    raw = base.parent / "IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data"
    names = [
        "feature_table",
        "feature_matrix",
        "episode_result",
        "token_episode_coverage",
        "token_transactions",
        "token_ledger",
        "token_entry_context",
    ]
    readers = {name: MatchReader(out / f"{name}.jsonl.gz") for name in names}
    counts, traces, selected_categories, selected_episodes = defaultdict(Counter), [], set(), set()
    matches, episode_total = set(), 0
    for mid, episodes in groups(out / "episode_first_ft.jsonl.gz"):
        matches.add(mid)
        data = {name: reader.at(mid) for name, reader in readers.items()}
        maps = {
            name: {r["episode_id"]: r for r in data[name]}
            for name in names
            if name not in {"token_transactions", "token_ledger"}
        }
        grouped = {name: defaultdict(list) for name in ("token_transactions", "token_ledger")}
        for name in grouped:
            for item in data[name]:
                grouped[name][item["episode_id"]].append(item)
        for ep in episodes:
            eid = ep["episode_id"]
            feature, result, cov = (
                maps[name].get(eid)
                for name in ("feature_table", "episode_result", "token_episode_coverage")
            )
            cov = cov or {}
            tx, ledger = grouped["token_transactions"][eid], grouped["token_ledger"][eid]
            entry = maps["token_entry_context"].get(eid) or {}
            c = coverage_counts(ep, feature, result, cov or None, tx, ledger)
            for dimension, value in dimensions(ep):
                counts[(ep["header_variant"], ep["split"], dimension, value)].update(c)
            episode_total += 1
            for category, title, predicate in TRACE_SPECS:
                if category in selected_categories or eid in selected_episodes:
                    continue
                if predicate(ep, feature, result, cov, tx, ledger, entry):
                    traces.append(
                        build_trace(
                            len(traces) + 1,
                            category,
                            title,
                            ep,
                            feature,
                            result,
                            cov,
                            tx,
                            ledger,
                            entry,
                            maps["feature_matrix"].get(eid),
                        )
                    )
                    selected_categories.add(category)
                    selected_episodes.add(eid)
                    break
    squads = {str(s["id"]): s["name"] for s in read(raw / "squads/squads_743.json")}
    coverage_rows = []
    for (variant, split, dimension, value), c in sorted(counts.items()):
        row = {
            "header_variant": variant,
            "split": split,
            "dimension": dimension,
            "group_value": value,
            "team_name": squads.get(value, "")
            if dimension == "team"
            else squads.get(value.split(":")[-1], "")
            if dimension == "match_team"
            else "",
        }
        row.update({column: int(c[column]) for column in COUNTER_COLUMNS})
        row["cluster_to_main_ratio"] = (
            c["cluster_eligible"] / c["main_observations"] if c["main_observations"] else None
        )
        row["common_to_main_transaction_ratio"] = (
            c["main_common_transactions"] / c["main_transactions"]
            if c["main_transactions"]
            else None
        )
        coverage_rows.append(row)
    csv_path = out / "representation_coverage.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(coverage_rows[0]))
        writer.writeheader()
        writer.writerows(coverage_rows)
    absent = [category for category, _, _ in TRACE_SPECS if category not in selected_categories]
    add_raw_traces(traces, base, raw)
    columns = read(out / "feature_transform.json")["columns"]
    source_paths = [out / f"{n}.jsonl.gz" for n in ["episode_first_ft", *names]]
    summary = {
        "version": "1.0.0",
        "purpose": "report_only_not_new_gate_or_performance_analysis",
        "matches": len(matches),
        "episodes": episode_total,
        "coverage_rows": len(coverage_rows),
        "coverage_dimensions": ["overall", "team", "source", "phase", "score_state", "match_team"],
        "overall": [r for r in coverage_rows if r["dimension"] == "overall"],
        "counter_definition": {
            "episodes": "all first-FT episodes, including nonmain and empty; no-FT parents live in sample_parent_ledger",
            "main_unknown_geometry": "main episodes with >=1 unknown progression geometry; overlaps no-progress/incomplete reasons are not additive",
            "main_transactions": "original local-chain intersections plus explicit no-chain placeholders, never known-segment inflation",
            "common": "exact token common eligibility shared by Apriori and PrefixSpan, including zero/one actions",
            "OOV": "raw semantic token absent from primary main development fitted vocabulary; remains UNK barrier",
            "coverage_groups": "dimensions are alternative partitions; do not sum rows across dimensions",
            "score_state": "before strict first-FT anchor, relative to episode squad",
        },
        "trace_count": len(traces),
        "trace_categories": sorted(selected_categories),
        "unavailable_trace_categories": absent,
        "source_sha256": {str(p): digest(p) for p in source_paths},
        "existing_tables_or_configs_modified": False,
        "mining_performed": False,
        "feature_columns": columns,
        "report_outputs": [
            str(csv_path),
            str(out / "preprocessing_trace_cases.json"),
            str(out / "preprocessing_trace_cases.md"),
        ],
    }
    (out / "preprocessing_coverage_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "preprocessing_trace_cases.json").write_text(
        json.dumps(
            {
                "version": "1.0.0",
                "purpose": summary["purpose"],
                "feature_columns": columns,
                "raw_event_completeness": "Complete saved parent event_ids; separately labelled actual adjacent boundary context, no synthetic rows",
                "cases": traces,
                "unavailable_categories": absent,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (out / "preprocessing_trace_cases.md").write_text(
        trace_markdown(traces, absent, summary, columns), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "purpose",
                    "matches",
                    "episodes",
                    "coverage_rows",
                    "trace_count",
                    "unavailable_trace_categories",
                    "overall",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[1])
    run(parser.parse_args().base)
