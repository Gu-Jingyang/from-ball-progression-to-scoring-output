#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit strict PASS contact observability by raw action and supply form.

Independent raw-event replay validates, but never relaxes or overwrites, the
existing pass-link statuses. Unknown receivers remain unknown. No event result
is used to link a receiver or define success/failure. Main-sample membership
comes from saved primary first-FT episodes, never from cluster eligibility.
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

FORMS = {
    "LOW_PASS": "ground",
    "DIAGONAL_PASS": "ground",
    "CHIPPED_PASS": "aerial",
    "SHORT_AERIAL_PASS": "aerial",
    "LOW_CROSS": "cross",
    "HIGH_CROSS": "cross",
    "HEADER": "header",
}
TEAM_RECEPTION = "VERIFIED_TEAMMATE_RECEPTION"
TEAM_REGAIN = "VERIFIED_TEAMMATE_CONTACT_REGAIN_NOT_RECEPTION"
OPPONENT = {"VERIFIED_OPPONENT_CONTACT_INTERCEPTION", "VERIFIED_OPPONENT_CONTACT_REGAIN"}
KNOWN_TYPES = {"TEAMMATE", "OPPONENT"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decimal_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return Decimal(str(value))


def coords(event, key):
    if event is None:
        return None
    raw = (event.get(key) or {}).get("coordinates") or {}
    x, y = decimal_number(raw.get("x")), decimal_number(raw.get("y"))
    return (x, y) if x is not None and y is not None else None


def replay_status(event, nxt):
    """Independent decision tree from raw evidence, not production imports."""
    receiver = (event.get("pass") or {}).get("receiver") or {}
    rid, kind = receiver.get("playerId"), receiver.get("type")
    if nxt is None:
        return "UNKNOWN_NO_NEXT_EVENT"
    if rid is None or kind is None:
        return "UNKNOWN_RECEIVER_MISSING"
    if kind not in KNOWN_TYPES:
        return "CONFLICT_UNKNOWN_RECEIVER_TYPE"
    if event.get("periodId") != nxt.get("periodId"):
        return "CONFLICT_PERIOD_BOUNDARY"
    if rid != (nxt.get("player") or {}).get("id"):
        return "CONFLICT_NEXT_PLAYER_ID"
    same_team = event.get("squadId") == nxt.get("squadId")
    if not (
        (kind == "TEAMMATE" and same_team)
        or (kind == "OPPONENT" and nxt.get("squadId") is not None and not same_team)
    ):
        return "CONFLICT_RECEIVER_TEAM_TYPE"
    end, start = coords(event, "end"), coords(nxt, "start")
    if end is None or start is None:
        return "UNKNOWN_CONTACT_COORDINATES"
    if end != start:
        return "CONFLICT_CONTACT_COORDINATES"
    t0 = decimal_number((event.get("gameTime") or {}).get("gameTimeInSec"))
    t1 = decimal_number((nxt.get("gameTime") or {}).get("gameTimeInSec"))
    duration = decimal_number(event.get("duration"))
    if t0 is None or t1 is None or duration is None:
        return "UNKNOWN_CONTACT_TIME"
    if t1 - t0 != duration or t1 < t0:
        return "CONFLICT_CONTACT_TIME"
    action = nxt.get("actionType")
    if kind == "TEAMMATE" and action == "RECEPTION":
        return TEAM_RECEPTION
    if kind == "TEAMMATE" and action == "LOOSE_BALL_REGAIN":
        return TEAM_REGAIN
    if kind == "OPPONENT" and action == "INTERCEPTION":
        return "VERIFIED_OPPONENT_CONTACT_INTERCEPTION"
    if kind == "OPPONENT" and action == "LOOSE_BALL_REGAIN":
        return "VERIFIED_OPPONENT_CONTACT_REGAIN"
    return "CONFLICT_UNEXPECTED_NEXT_CONTACT_TYPE"


def iter_episodes_by_match(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for mid, rows in itertools.groupby(
            (json.loads(line) for line in handle), key=lambda r: r["match_id"]
        ):
            yield mid, list(rows)


def distance_band(event):
    value = decimal_number((event.get("pass") or {}).get("distance"))
    if value is None or value < 0:
        return "UNKNOWN_DISTANCE"
    return "LE_15M" if value <= 15 else "GT_15_LE_30M" if value <= 30 else "GT_30M"


def ratios(row):
    n, eligible = row["all_pass_n"], row["named_receiver_eligible_n"]

    def fraction(numerator, denominator):
        return numerator / denominator if denominator else None

    return {
        "receiver_eligible_rate_all_passes": fraction(eligible, n),
        "strict_team_reception_rate_all_passes": fraction(row["verified_teammate_reception_n"], n),
        "verified_team_contact_rate_all_passes": fraction(row["verified_teammate_contact_n"], n),
        "verified_opponent_contact_rate_all_passes": fraction(
            row["verified_opponent_contact_n"], n
        ),
        "verified_any_contact_rate_all_passes": fraction(row["verified_any_contact_n"], n),
        "receiver_missing_rate_all_passes": fraction(row["receiver_fields_missing_n"], n),
        "unverified_rate_all_passes": fraction(row["unverified_n"], n),
        "strict_team_reception_rate_eligible_named_team": fraction(
            row["verified_teammate_reception_n"], row["named_teammate_eligible_n"]
        ),
        "verified_team_contact_rate_eligible_named_team": fraction(
            row["verified_teammate_contact_n"], row["named_teammate_eligible_n"]
        ),
        "verified_opponent_contact_rate_eligible_named_opponent": fraction(
            row["verified_opponent_contact_n"], row["named_opponent_eligible_n"]
        ),
        "verified_any_contact_rate_eligible_named_receiver": fraction(
            row["verified_any_contact_n"], eligible
        ),
        "unmatched_named_receiver_rate_eligible_named_receiver": fraction(
            row["unmatched_named_receiver_n"], eligible
        ),
    }


def run(base):
    audit = base / "audits"
    linkpath = audit / "pass_link_rows.csv.gz"
    oldsummarypath = audit / "pass_link_summary.json"
    eppath = base / "outputs/preprocessing_v1/episode_first_ft.jsonl.gz"
    raw = base.parent / "IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"
    counts, statuses, results = defaultdict(Counter), Counter(), Counter()
    episode_by_mid = iter(iter_episodes_by_match(eppath))
    raw_manifest, check_counts = [], Counter()
    global_ids = set()
    primary_main_ids = set()
    membership_splits = Counter()
    rowpath = audit / "pass_coverage_by_action_rows.csv.gz"
    with (
        gzip.open(linkpath, "rt", encoding="utf-8", newline="") as source,
        gzip.open(rowpath, "wt", encoding="utf-8", newline="") as target,
    ):
        writer = None
        grouped_links = itertools.groupby(csv.DictReader(source), key=lambda r: int(r["match_id"]))
        for mid, group in grouped_links:
            links = list(group)
            epmid, episodes = next(episode_by_mid)
            assert epmid == mid, (epmid, mid)
            split_set = {ep["split"] for ep in episodes}
            assert len(split_set) == 1
            split = next(iter(split_set))
            main_ids = []
            for ep in episodes:
                if ep["header_variant"] == "primary" and ep["main_observation_eligible"]:
                    main_ids.extend(ep["progression_event_ids"])
            assert len(main_ids) == len(set(main_ids)), (
                mid,
                "duplicate primary main progression event",
            )
            main_ids = set(main_ids)
            primary_main_ids.update(main_ids)
            membership_splits[split] += 1
            rawpath = raw / f"events_{mid}.json"
            rawbytes = rawpath.read_bytes()
            events = json.loads(rawbytes)
            raw_manifest.append(
                {
                    "match_id": mid,
                    "path": str(rawpath.resolve()),
                    "sha256": hashlib.sha256(rawbytes).hexdigest(),
                }
            )
            raw_passes = {e["id"] for e in events if e.get("actionType") == "PASS"}
            assert raw_passes == {int(r["pass_id"]) for r in links}
            links_by_id = {int(r["pass_id"]): r for r in links}
            assert len(links_by_id) == len(links)
            for i, event in enumerate(events):
                if event.get("actionType") != "PASS":
                    continue
                eid = event["id"]
                assert eid not in global_ids
                global_ids.add(eid)
                saved = links_by_id[eid]
                nxt = events[i + 1] if i + 1 < len(events) else None
                status = replay_status(event, nxt)
                assert status == saved["status"], (mid, eid, status, saved["status"])
                receiver = (event.get("pass") or {}).get("receiver") or {}
                rid, kind = receiver.get("playerId"), receiver.get("type")
                assert saved["receiver_id"] == (str(rid) if rid is not None else "")
                assert saved["receiver_type"] == (kind if kind is not None else "")
                assert saved["pass_action"] == (event.get("action") or "")
                assert int(saved["pass_index"]) == event["index"]
                assert saved["linked_contact_event_id"] == (
                    str(nxt["id"]) if status.startswith("VERIFIED_") else ""
                )
                form = FORMS.get(event.get("action"), "UNMAPPED_RAW_ACTION")
                eligible = rid is not None and kind in KNOWN_TYPES
                team = status in {TEAM_RECEPTION, TEAM_REGAIN}
                opp = status in OPPONENT
                verified = status.startswith("VERIFIED_")
                assert verified == (team or opp)
                is_main = eid in main_ids
                row = {
                    "match_id": mid,
                    "pass_id": eid,
                    "pass_index": event["index"],
                    "split": split,
                    "raw_action": event.get("action"),
                    "supply_form": form,
                    "raw_pass_distance_m": (event.get("pass") or {}).get("distance"),
                    "ground_distance_band": distance_band(event)
                    if form == "ground"
                    else "NOT_APPLICABLE",
                    "receiver_id_raw": rid,
                    "receiver_type_raw": kind,
                    "receiver_eligible_for_named_contact_check": eligible,
                    "strict_link_status": status,
                    "linked_contact_event_id": saved["linked_contact_event_id"] or None,
                    "primary_main_post_ft_member": is_main,
                    "raw_result_audit_only": event.get("result"),
                    "interpretation": "VERIFIED_TEAMMATE_CONTACT"
                    if team
                    else "VERIFIED_OPPONENT_CONTACT"
                    if opp
                    else "UNKNOWN_OR_UNMATCHED_NOT_FAILURE",
                }
                if writer is None:
                    writer = csv.DictWriter(target, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                scopes = [("whole_season", "all"), ("whole_season", split)]
                if is_main:
                    scopes += [("post_ft_primary_main", "all"), ("post_ft_primary_main", split)]
                dimensions = [
                    ("all", "ALL"),
                    ("raw_action", event.get("action") or "MISSING"),
                    ("supply_form", form),
                ]
                if form == "ground":
                    dimensions.append(("ground_distance_band", distance_band(event)))
                for scope, side in scopes:
                    for level, group_name in dimensions:
                        key = (scope, side, level, group_name)
                        c = counts[key]
                        c["all_pass_n"] += 1
                        c["named_receiver_eligible_n"] += eligible
                        c["named_teammate_eligible_n"] += eligible and kind == "TEAMMATE"
                        c["named_opponent_eligible_n"] += eligible and kind == "OPPONENT"
                        c["receiver_fields_missing_n"] += rid is None or kind is None
                        c["receiver_type_unrecognized_n"] += (
                            kind is not None and kind not in KNOWN_TYPES
                        )
                        c["verified_teammate_reception_n"] += status == TEAM_RECEPTION
                        c["verified_teammate_regain_contact_n"] += status == TEAM_REGAIN
                        c["verified_teammate_contact_n"] += team
                        c["verified_opponent_contact_n"] += opp
                        c["verified_any_contact_n"] += verified
                        c["unverified_n"] += not verified
                        c["unmatched_named_receiver_n"] += eligible and not verified
                        c["unknown_status_n"] += status.startswith("UNKNOWN_")
                        c["conflict_status_n"] += status.startswith("CONFLICT_")
                        statuses[key + (status,)] += 1
                        results[key + (status, event.get("result") or "MISSING")] += 1
                check_counts["raw_pass_status_replays"] += 1
                check_counts["raw_pass_identity_receiver_action_checks"] += 1
        assert next(episode_by_mid, None) is None
    oldsummary = read(oldsummarypath)
    whole = counts[("whole_season", "all", "all", "ALL")]
    assert whole["all_pass_n"] == len(global_ids) == oldsummary["dataset"]["pass_events"] == 297723
    old_counts = Counter(oldsummary["status_counts"])
    new_counts = Counter(
        {k[-1]: n for k, n in statuses.items() if k[:4] == ("whole_season", "all", "all", "ALL")}
    )
    assert new_counts == old_counts
    rows = []
    for key, c in sorted(counts.items()):
        assert (
            c["verified_teammate_contact_n"]
            == c["verified_teammate_reception_n"] + c["verified_teammate_regain_contact_n"]
        )
        assert (
            c["all_pass_n"]
            == c["verified_teammate_contact_n"]
            + c["verified_opponent_contact_n"]
            + c["unverified_n"]
        )
        assert (
            c["named_receiver_eligible_n"]
            == c["named_teammate_eligible_n"] + c["named_opponent_eligible_n"]
        )
        assert (
            c["all_pass_n"]
            == c["unknown_status_n"] + c["conflict_status_n"] + c["verified_any_contact_n"]
        )
        assert sum(v for k, v in statuses.items() if k[:4] == key) == c["all_pass_n"]
        rows.append(
            dict(zip(("scope", "split", "group_level", "group"), key)) | dict(c) | ratios(c)
        )
        check_counts["aggregate_conservation_checks"] += 5
    for scope, split in {(r["scope"], r["split"]) for r in rows}:
        total = counts[(scope, split, "all", "ALL")]["all_pass_n"]
        for level in ("raw_action", "supply_form"):
            assert (
                sum(c["all_pass_n"] for k, c in counts.items() if k[:3] == (scope, split, level))
                == total
            )
            check_counts["dimension_total_checks"] += 1
        if split == "all":
            assert total == sum(
                counts[(scope, s, "all", "ALL")]["all_pass_n"]
                for s in ("development", "validation")
            )
            check_counts["split_conservation_checks"] += 1

    def write_csv(path, data):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    write_csv(audit / "pass_coverage_by_action.csv", rows)
    write_csv(
        audit / "pass_coverage_by_action_status.csv",
        [
            dict(zip(("scope", "split", "group_level", "group", "strict_link_status"), k))
            | {"n": v}
            for k, v in sorted(statuses.items())
        ],
    )
    write_csv(
        audit / "pass_coverage_by_action_raw_result.csv",
        [
            dict(
                zip(
                    (
                        "scope",
                        "split",
                        "group_level",
                        "group",
                        "strict_link_status",
                        "raw_result_audit_only",
                    ),
                    k,
                )
            )
            | {"n": v}
            for k, v in sorted(results.items())
        ],
    )
    summary = {
        "version": "1.0.0",
        "date": "2026-11-25",
        "purpose": "Observation coverage, never a manufactured pass-success label",
        "sources": [
            {"path": str(p.resolve()), "sha256": sha(p)}
            for p in (Path(__file__), linkpath, oldsummarypath, eppath)
        ]
        + raw_manifest,
        "scope_definitions": {
            "whole_season": "Each unique original PASS exactly once; all 306 matches and phases",
            "post_ft_primary_main": "PASS in progression_event_ids of primary main_observation_eligible first-FT windows, regardless of cluster eligibility; no alternate-header duplication",
            "split": "all, development or validation; original episode whole-match split",
        },
        "definitions": {
            "eligible_named_receiver": "raw pass.receiver.playerId present AND receiver.type in TEAMMATE/OPPONENT; not a statement that the pass succeeded",
            "verified_team_contact": "VERIFIED_TEAMMATE_RECEPTION plus the separate 26 LOOSE_BALL_REGAIN contact records",
            "verified_opponent_contact": "INTERCEPTION or LOOSE_BALL_REGAIN with named opponent, identity/team/time/raw coordinates verified",
            "unverified": "Any UNKNOWN_* or CONFLICT_*; raw receiver and exact original status retained, never imputed as failure",
            "strict_check": "Immediate next raw event only; same period, named receiver identity/team, exact published raw coordinates, exact Decimal time minus duration; original matching protocol unchanged",
            "ground": "LOW_PASS or DIAGONAL_PASS; raw action does not imply short distance",
            "ground_distance_band": "Analyst-defined descriptive provider pass.distance bands ≤15 m, >15–30 m, >30 m, unknown; no matching threshold or tactical-quality label",
            "rates": "Unrounded fractions in CSV; all-pass and eligible named-contact denominators explicitly named; zero denominator yields null/empty, not 0",
            "raw_result": "Preserved in a separate audit cross-tab; never used for matching or success/failure imputation",
            "time_caveat": "Provider duration is time until next event: exact equality is structural consistency, not independent ball-flight measurement",
            "coverage_caveat": "Perfect conditional matching of named receivers only establishes consistency of provided fields; it is not proof every real reception is annotated or that unnamed contact failed",
        },
        "whole_season_status_counts": dict(new_counts),
        "unique_raw_passes": len(global_ids),
        "matches_by_split": dict(membership_splits),
        "scope_counts": [r for r in rows if r["group_level"] == "all"],
        "checks": dict(check_counts),
        "errors": 0,
        "passed": True,
        "original_pass_link_summary_reconciled": True,
        "outputs": [
            p.name
            for p in (
                rowpath,
                audit / "pass_coverage_by_action.csv",
                audit / "pass_coverage_by_action_status.csv",
                audit / "pass_coverage_by_action_raw_result.csv",
            )
        ],
    }
    (audit / "pass_coverage_by_action.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    def pct(value):
        return "不适用" if value is None else f"{100 * value:.2f}%"

    lines = [
        "# 分动作供球接触联接覆盖审计",
        "",
        "范围：IMPECT V3 2023/24德甲306场。本审计不修改原联接，不补接收人，不把未知或未匹配当失败。",
        "",
        "## 口径与分母",
        "",
        "- 全季口径：297,723条原始PASS，每条恰好一行，包含所有阶段。",
        "- 主研究口径：主分段、首次前场到达后的合格主观察窗中的PASS；包括不能进入聚类的观察，不叠加头球备选口径。按开发/验证整场拆分。",
        "- 严格队友接收率＝已确认队友RECEPTION/全部该类PASS；已确认队友接触另包含原类型为LOOSE_BALL_REGAIN的接触。",
        "- 任意已确认接触率＝已确认队友接触＋已确认对手接触，再除全部该类PASS。对手触球与队友接收分别显示。",
        "- 条件联接率的分母仅为原始receiver.playerId存在且receiver.type有效的记录；另分命名队友/命名对手。该条件率不能代替全体观测覆盖率。",
        "- 未知/未匹配保留原字段与状态；result独立保存，不用于制造接收或失败标签。",
        "",
        "## 全季按供球形式",
        "",
        "| 形式 | 全部PASS | 队友RECEPTION | 队友夺回接触 | 对手接触 | 未知/未匹配 | 队友RECEPTION/全部 | 任意确认接触/全部 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    selected = [
        r
        for r in rows
        if r["scope"] == "whole_season"
        and r["split"] == "all"
        and r["group_level"] == "supply_form"
    ]
    for r in selected:
        lines.append(
            f"| {r['group']} | {r['all_pass_n']:,} | {r['verified_teammate_reception_n']:,} | {r['verified_teammate_regain_contact_n']:,} | {r['verified_opponent_contact_n']:,} | {r['unverified_n']:,} | {pct(r['strict_team_reception_rate_all_passes'])} | {pct(r['verified_any_contact_rate_all_passes'])} |"
        )
    lines += [
        "",
        "## 全季按原始PASS动作",
        "",
        "| 原始动作 | 全部PASS | 队友接收 | 队友夺回接触 | 对手接触 | 未知/未匹配 | 接收字段齐全且类型有效 | 任意确认接触/全部 | 命名接收条件联接率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if (
            r["scope"] == "whole_season"
            and r["split"] == "all"
            and r["group_level"] == "raw_action"
        ):
            lines.append(
                f"| {r['group']} | {r['all_pass_n']:,} | {r['verified_teammate_reception_n']:,} | {r['verified_teammate_regain_contact_n']:,} | {r['verified_opponent_contact_n']:,} | {r['unverified_n']:,} | {r['named_receiver_eligible_n']:,} | {pct(r['verified_any_contact_rate_all_passes'])} | {pct(r['verified_any_contact_rate_eligible_named_receiver'])} |"
            )
    lines += [
        "",
        "## 主研究观察中的覆盖",
        "",
        "| 数据侧 | 形式 | 全部PASS | 队友接收 | 队友夺回接触 | 对手接触 | 未知/未匹配 | 任意确认接触/全部 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r["scope"] == "post_ft_primary_main" and r["group_level"] == "supply_form":
            lines.append(
                f"| {r['split']} | {r['group']} | {r['all_pass_n']:,} | {r['verified_teammate_reception_n']:,} | {r['verified_teammate_regain_contact_n']:,} | {r['verified_opponent_contact_n']:,} | {r['unverified_n']:,} | {pct(r['verified_any_contact_rate_all_passes'])} |"
            )
    lines += [
        "",
        "## 地面球距离补充分层",
        "",
        "LOW_PASS和DIAGONAL_PASS不自动等于地面短传。此处仅为比较观测覆盖，按供应商pass.distance设置≤15 m、>15–30 m、>30 m、未知。15 m为分析者定义的描述阈值，不改联接规则，不构成训练或战术质量标准。",
        "",
        "| 地面球距离 | 全部PASS | 队友接收 | 队友夺回接触 | 对手接触 | 未知/未匹配 | 任意确认接触/全部 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if (
            r["scope"] == "whole_season"
            and r["split"] == "all"
            and r["group_level"] == "ground_distance_band"
        ):
            lines.append(
                f"| {r['group']} | {r['all_pass_n']:,} | {r['verified_teammate_reception_n']:,} | {r['verified_teammate_regain_contact_n']:,} | {r['verified_opponent_contact_n']:,} | {r['unverified_n']:,} | {pct(r['verified_any_contact_rate_all_passes'])} |"
            )
    lines += [
        "",
        "## 独立验收与解释边界",
        "",
        f"逐条原始PASS独立重放{len(global_ids):,}次：原始ID、动作、receiver字段及联接状态与原pass_link审计一致；全季与开发/验证守恒，原始动作和四种供球形式守恒。错误数为0。",
        "",
        "全部命名接收方通过严格联接，说明这些已提供字段结构一致；不能把条件100%理解为供应商记录了100%的真实接收，更不能理解成传中成功率100%。未知接收可能伴随OUT、BLOCK、GK_SAVE等明确后续事实，这些事实不等于已经知道接收人。",
        "",
        "后续比较不同供球路线的机会生成时，应同时报告该类PASS总量、队友/对手已确认接触和未知比例，避免把不同观测覆盖误当战术效果。传球记录端点可用于有球路径描述；只有核验的接触证据才支持对应接收归属。",
        "",
        "## 输出",
        "",
        "- pass_coverage_by_action_rows.csv.gz：每原始PASS一行，保留接收原值、原严格状态、原result、距离及主观察成员标记。",
        "- pass_coverage_by_action.csv：按全季/主观察、开发/验证、原动作/供球形式/地面球距离分组的计数与显式分母率。",
        "- pass_coverage_by_action_status.csv：原始联接状态长表。",
        "- pass_coverage_by_action_raw_result.csv：原result与原联接状态交叉分布，不参与联接判定。",
        "- pass_coverage_by_action.json：输入哈希、定义、守恒检查与范围账目。",
        "",
    ]
    (audit / "pass_coverage_by_action.md").write_text("\n".join(lines), encoding="utf-8")
    print(
        json.dumps(
            {
                "unique_raw_passes": len(global_ids),
                "scope_counts": summary["scope_counts"],
                "whole_season_forms": selected,
                "checks": dict(check_counts),
                "errors": 0,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    run(args.base.resolve())
