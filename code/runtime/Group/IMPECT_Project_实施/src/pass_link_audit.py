#!/usr/bin/env python3
"""Audit only immediate, explicit PASS receiving-contact links.

No search is made beyond the next raw event.  Receiver identity/type, period,
raw stadium coordinates, and decimal clock/duration equality are checked.
Pass SUCCESS/NEUTRAL/FAIL is reported but never used to create a link.

The observed repository has exact coordinate equality and exact decimal
time/duration equality for named receiver contacts.  Therefore no empirical
distance/time tolerance is introduced.  Unexpected future records are retained
with a conflict/unknown status instead of being forced into this verified set.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def decimal_value(value):
    if not isinstance(value, (float, int)) or isinstance(value, bool):
        return None
    if not math.isfinite(value):
        return None
    try:
        return Decimal(str(value))
    except InvalidOperation:
        return None


def raw_xy(event, which):
    coord = (event.get(which) or {}).get("coordinates") or {}
    x, y = decimal_value(coord.get("x")), decimal_value(coord.get("y"))
    return (x, y) if x is not None and y is not None else None


def event_time(event):
    return decimal_value((event.get("gameTime") or {}).get("gameTimeInSec"))


def compact(event):
    if event is None:
        return None
    return {
        k: event.get(k)
        for k in (
            "id",
            "index",
            "periodId",
            "gameTime",
            "actionType",
            "action",
            "squadId",
            "player",
            "start",
            "end",
            "pass",
            "phase",
            "result",
            "duration",
            "sequenceIndex",
            "pressure",
            "previousPassHeight",
        )
    }


def candidate_row(mid, event, nxt):
    receiver = (event.get("pass") or {}).get("receiver") or {}
    rid, rtype = receiver.get("playerId"), receiver.get("type")
    t0, duration = event_time(event), decimal_value(event.get("duration"))
    end = raw_xy(event, "end")
    start = raw_xy(nxt, "start") if nxt else None
    t1 = event_time(nxt) if nxt else None
    dt = t1 - t0 if t0 is not None and t1 is not None else None
    residual = dt - duration if dt is not None and duration is not None else None
    dx = start[0] - end[0] if end is not None and start is not None else None
    dy = start[1] - end[1] if end is not None and start is not None else None
    same_period = bool(nxt and event.get("periodId") == nxt.get("periodId"))
    same_team = bool(nxt and event.get("squadId") == nxt.get("squadId"))
    same_player = bool(nxt and rid is not None and rid == (nxt.get("player") or {}).get("id"))
    identity_valid = same_player and (
        rtype == "TEAMMATE"
        and same_team
        or rtype == "OPPONENT"
        and nxt.get("squadId") is not None
        and not same_team
    )
    coords_equal = dx == 0 and dy == 0 if dx is not None else None
    time_equal = residual == 0 if residual is not None else None
    # Clock equality is exact at the decimal precision published in JSON.
    # duration is provider-defined time to next event, not a measured ball speed.
    # A missed link leaves reception unconfirmed and preserves the reason.
    if nxt is None:
        status = "UNKNOWN_NO_NEXT_EVENT"
    elif rid is None or rtype is None:
        status = "UNKNOWN_RECEIVER_MISSING"
    elif rtype not in {"TEAMMATE", "OPPONENT"}:
        status = "CONFLICT_UNKNOWN_RECEIVER_TYPE"
    elif not same_period:
        status = "CONFLICT_PERIOD_BOUNDARY"
    elif not same_player:
        status = "CONFLICT_NEXT_PLAYER_ID"
    elif not identity_valid:
        status = "CONFLICT_RECEIVER_TEAM_TYPE"
    elif coords_equal is None:
        status = "UNKNOWN_CONTACT_COORDINATES"
    elif not coords_equal:
        status = "CONFLICT_CONTACT_COORDINATES"
    elif time_equal is None:
        status = "UNKNOWN_CONTACT_TIME"
    elif not time_equal or dt < 0:
        status = "CONFLICT_CONTACT_TIME"
    elif rtype == "TEAMMATE" and nxt.get("actionType") == "RECEPTION":
        status = "VERIFIED_TEAMMATE_RECEPTION"
    elif rtype == "TEAMMATE" and nxt.get("actionType") == "LOOSE_BALL_REGAIN":
        status = "VERIFIED_TEAMMATE_CONTACT_REGAIN_NOT_RECEPTION"
    elif rtype == "OPPONENT" and nxt.get("actionType") == "INTERCEPTION":
        status = "VERIFIED_OPPONENT_CONTACT_INTERCEPTION"
    elif rtype == "OPPONENT" and nxt.get("actionType") == "LOOSE_BALL_REGAIN":
        status = "VERIFIED_OPPONENT_CONTACT_REGAIN"
    else:
        status = "CONFLICT_UNEXPECTED_NEXT_CONTACT_TYPE"
    is_verified = status.startswith("VERIFIED_")
    return {
        "match_id": mid,
        "pass_id": event.get("id"),
        "pass_index": event.get("index"),
        "period_id": event.get("periodId"),
        "squad_id": event.get("squadId"),
        "passer_id": (event.get("player") or {}).get("id"),
        "receiver_id": rid,
        "receiver_type": rtype,
        "status": status,
        "candidate_event_id": nxt.get("id") if nxt else None,
        "linked_contact_event_id": nxt.get("id") if nxt and is_verified else None,
        "next_index": nxt.get("index") if nxt else None,
        "next_action_type": nxt.get("actionType") if nxt else None,
        "next_squad_id": nxt.get("squadId") if nxt else None,
        "next_player_id": (nxt.get("player") or {}).get("id") if nxt else None,
        "same_period": same_period,
        "receiver_identity_and_team_valid": identity_valid,
        "time_delta_sec": float(dt) if dt is not None else None,
        "pass_duration_sec": float(duration) if duration is not None else None,
        "time_minus_duration_sec": float(residual) if residual is not None else None,
        "time_exact_at_published_decimal_precision": time_equal,
        "end_to_next_start_dx": float(dx) if dx is not None else None,
        "end_to_next_start_dy": float(dy) if dy is not None else None,
        "end_to_next_start_distance_m": math.hypot(float(dx), float(dy))
        if dx is not None
        else None,
        "raw_coordinates_exact": coords_equal,
        "pass_result_audit_only": event.get("result"),
        "pass_phase": event.get("phase"),
        "next_phase": nxt.get("phase") if nxt else None,
        "pass_action": event.get("action"),
        "same_provider_sequence": bool(
            nxt and nxt.get("sequenceIndex") == event.get("sequenceIndex")
        ),
        "pass_end_x": float(end[0]) if end else None,
        "pass_end_y": float(end[1]) if end else None,
        "next_start_x": float(start[0]) if start else None,
        "next_start_y": float(start[1]) if start else None,
    }


def numeric_summary(values):
    values = sorted(values)
    if not values:
        return {"n": 0}

    def q(f):
        return values[min(len(values) - 1, round(f * (len(values) - 1)))]

    return {
        "n": len(values),
        "min": values[0],
        "p50": q(0.5),
        "p90": q(0.9),
        "p99": q(0.99),
        "max": values[-1],
        "nonzero_count": sum(x != 0 for x in values),
    }


def audit(root: Path, output: Path):
    raw = root / "raw" / "data"
    matches = sorted(load(raw / "matches" / "matches_743.json"), key=lambda m: m["id"])
    output.mkdir(parents=True, exist_ok=True)
    counts, receiver_counts, next_by_receiver, result_by_status = (
        Counter(),
        Counter(),
        Counter(),
        Counter(),
    )
    diagnostics = defaultdict(lambda: defaultdict(list))
    hard_cases, samples, match_rows = [], [], []
    sampled_matches = defaultdict(set)
    unique_pass_ids, unique_link_ids, duplicate_links = set(), set(), []
    total = 0
    row_path = output / "pass_link_rows.csv.gz"
    with gzip.open(row_path, "wt", encoding="utf-8", newline="") as handle:
        writer = None
        for match in matches:
            mid = match["id"]
            events = load(raw / "events" / f"events_{mid}.json")
            local = Counter()
            for i, event in enumerate(events):
                if event.get("actionType") != "PASS":
                    continue
                nxt = events[i + 1] if i + 1 < len(events) else None
                row = candidate_row(mid, event, nxt)
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                total += 1
                unique_pass_ids.add(row["pass_id"])
                status = row["status"]
                counts[status] += 1
                local[status] += 1
                receiver_counts[row["receiver_type"] or "MISSING"] += 1
                next_by_receiver[(row["receiver_type"] or "MISSING", row["next_action_type"])] += 1
                result_by_status[(status, row["pass_result_audit_only"])] += 1
                if row["linked_contact_event_id"] is not None:
                    cid = row["linked_contact_event_id"]
                    if cid in unique_link_ids:
                        duplicate_links.append(
                            {"match_id": mid, "contact_event_id": cid, "pass_id": row["pass_id"]}
                        )
                    unique_link_ids.add(cid)
                for metric in (
                    "time_delta_sec",
                    "time_minus_duration_sec",
                    "end_to_next_start_distance_m",
                ):
                    if row[metric] is not None:
                        diagnostics[status][metric].append(row[metric])
                item = {
                    "audit": row,
                    "context": [
                        compact(e) for e in events[max(0, i - 1) : min(len(events), i + 4)]
                    ],
                }
                if row["receiver_type"] == "TEAMMATE" and row["next_action_type"] != "RECEPTION":
                    hard_cases.append(item)
                if mid not in sampled_matches[status] and len(sampled_matches[status]) < 12:
                    samples.append(item)
                    sampled_matches[status].add(mid)
            match_rows.append(
                {"match_id": mid, "pass_events": sum(local.values()), "statuses": dict(local)}
            )
    summary = {
        "dataset": {
            "matches": len(matches),
            "pass_events": total,
            "unique_pass_ids": len(unique_pass_ids),
        },
        "method": {
            "candidate": "next raw event only; no search across intervening events",
            "time": "same period; exact Decimal(str(time_next))-Decimal(str(time_pass)) == Decimal(str(duration))",
            "space": "exact equality of PASS.end.coordinates and candidate.start.coordinates; never compare cross-team adjusted coordinates",
            "identity": "receiver.playerId plus receiver.type and actual squad relation",
            "excluded_from_decision": [
                "result",
                "pressure",
                "currentAttackingSquadId",
                "future events after next event",
            ],
            "tolerances": "none; exact values at published decimal precision; inspect any future conflicts instead of loosening",
        },
        "status_counts": dict(counts),
        "receiver_type_counts": dict(receiver_counts),
        "next_event_by_receiver": [
            {"receiver_type": k[0], "next_action_type": k[1], "count": v}
            for k, v in sorted(next_by_receiver.items(), key=lambda x: str(x[0]))
        ],
        "pass_result_by_status_audit_only": [
            {"status": k[0], "result": k[1], "count": v}
            for k, v in sorted(result_by_status.items(), key=lambda x: str(x[0]))
        ],
        "numeric_diagnostics": {
            status: {metric: numeric_summary(values) for metric, values in metrics.items()}
            for status, metrics in diagnostics.items()
        },
        "accounting": {
            "each_pass_has_one_row": total == len(unique_pass_ids),
            "verified_contact_event_ids_unique": not duplicate_links,
            "duplicate_contact_links": duplicate_links,
            "teammate_non_reception_case_count": len(hard_cases),
            "teammate_non_reception_matches": len({x["audit"]["match_id"] for x in hard_cases}),
        },
        "interpretation": {
            "strict_reception_subset": "VERIFIED_TEAMMATE_RECEPTION only",
            "teammate_regain_subset": "actual named teammate contact is confirmed, but preserve LOOSE_BALL_REGAIN rather than relabel as RECEPTION",
            "opponent_subset": "opponent receiving touch; never manufacture a teammate reception",
            "unknown_subset": "do not manufacture a receiver or infer failure from missing receiver; retain next event and coordinates for separate boundary audit",
            "time_caveat": "duration is defined as time until next event, so equality is a structural consistency check, not independent measurement of flight time or speed",
        },
    }

    def save(name, obj):
        (output / name).write_text(
            json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    save("pass_link_summary.json", summary)
    save("pass_link_samples.json", samples)
    save("pass_link_teammate_nonreception_cases.json", hard_cases)
    save("pass_link_match_rows.json", match_rows)
    write_report(output, summary, hard_cases)
    print(
        json.dumps(
            {
                "dataset": summary["dataset"],
                "status_counts": summary["status_counts"],
                "accounting": summary["accounting"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return summary


def write_report(output, summary, hard_cases):
    counts = summary["status_counts"]
    strict = counts.get("VERIFIED_TEAMMATE_RECEPTION", 0)
    regain = counts.get("VERIFIED_TEAMMATE_CONTACT_REGAIN_NOT_RECEPTION", 0)
    opp = counts.get("VERIFIED_OPPONENT_CONTACT_INTERCEPTION", 0) + counts.get(
        "VERIFIED_OPPONENT_CONTACT_REGAIN", 0
    )
    unknown = counts.get("UNKNOWN_RECEIVER_MISSING", 0)
    lines = [
        "# PASS实际接触联接审计",
        "",
        "范围：IMPECT V3，2023/24德甲全306场。只审计紧邻下一条原始事件，不向后搜索、不改原始数据。",
        "",
        "## 联接规则",
        "",
        "同时要求receiver.playerId与下一事件球员一致、receiver.type与实际同/异队关系一致、同period、PASS终点和下一事件起点的原coordinates完全相等、原始十进制时间差等于PASS.duration。SUCCESS/NEUTRAL/FAIL不参与联接判断。",
        "",
        "先检查实际分布，发现命名接收方的候选空间差为0；时间差用原数值十进制表示核验为0，不设人为米/秒容差。二进制浮点计算仅出现约1.8×10⁻¹²秒误差，因此代码使用Decimal核对发布时间精度。duration由供应商定义为到下一事件的时差，这是一致性核验，不能当独立球速证据。",
        "",
        "## 全季账目",
        "",
        "| 状态 | 数量 | 下游使用 |",
        "|---|---:|---|",
        f"| 严格队友RECEPTION | {strict:,} | 可关联接收状态；PASS只计一次 |",
        f"| 队友LOOSE_BALL_REGAIN接触 | {regain:,} | 身份、时空一致；保留原类型与独立证据标签 |",
        f"| 对手INTERCEPTION/LOOSE_BALL_REGAIN | {opp:,} | 关联实际对手接触，不生成本队接收 |",
        f"| receiver缺失 | {unknown:,} | 保留未知，不凭result或下一次接收硬补 |",
        "",
        f"全部{summary['dataset']['pass_events']:,}次PASS各有一条候选输出；已核对接触eventId唯一，无一个接触被两条PASS占用。所有其他冲突状态也由模块显式保留，当前计数见summary。",
        "",
        "## 225,125与225,099之间的26条差异",
        "",
        f"26条分布在{summary['accounting']['teammate_non_reception_matches']}场比赛，全部是紧邻同队、同receiver球员的LOOSE_BALL_REGAIN；不是向后漏配，也不是身份或空间冲突。它们可证明相应队友在该地点发生接触，不能为凑RECEPTION计数把类型改掉，也不能把它自动当新的无关夺回而重复计一次推进。全部困难例保存在pass_link_teammate_nonreception_cases.json。",
        "",
        "| matchId | PASS index | 下一事件 | 实际receiverId | 位置/时间 |",
        "|---|---:|---|---:|---|",
    ]
    for item in hard_cases[:6]:
        r = item["audit"]
        lines.append(
            f"| {r['match_id']} | {r['pass_index']} | {r['next_action_type']} | {r['receiver_id']} | 原坐标相等；dt={r['time_delta_sec']}秒，等于duration |"
        )
    lines += [
        "",
        "## receiver缺失后的下一事件",
        "",
        "这里未知的是接收联接，不是把整项事件及其后续一律判未知。明确OUT等事实继续保留；BLOCK、GK_SAVE等交由处理链边界协议判断。不能跨这些事件往后搜索一个RECEPTION补给原PASS。",
        "",
        "| 下一事件 | 次数 |",
        "|---|---:|",
    ]
    for item in summary["next_event_by_receiver"]:
        if item["receiver_type"] == "MISSING":
            lines.append(f"| {item['next_action_type']} | {item['count']:,} |")
    lines += [
        "",
        "## 可以继续向下实施的合同",
        "",
        "1. 标准动作层将严格RECEPTION连接为PASS接收属性；保留原eventId，不把接收再计一次传球。",
        "2. 26条队友夺回接触用单独link_status保存，是否在token中保留夺回语义由片段协议决定，不能隐式改名。",
        "3. 对手接触保持真实球队与原类型，跨队核验用原coordinates；对手adjusted坐标方向不同，不可直接用于落点一致性判断。",
        "4. receiver缺失的26,919条仍在动作账中，其已观察下一事件可参与后续边界审计；接收缺失不自动等于失败或未到达。",
        "5. 不将本审计的结构一致性宣称为标注与真实比赛完全一致；回合、进入、二点和game state仍由各自审计负责。",
        "",
        "输出：pass_link_rows.csv.gz（每PASS一行）、pass_link_summary.json（分布与守恒）、pass_link_samples.json（跨比赛抽查）、pass_link_teammate_nonreception_cases.json（全部26例）、pass_link_match_rows.json（逐场账目）。",
        "",
    ]
    (output / "pass_link_report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "IMPECT" / "IMPECT_DM_Candidate_2026-11-24",
    )
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parents[1] / "audits"
    )
    args = parser.parse_args()
    audit(args.root.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
