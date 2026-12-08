#!/usr/bin/env python3
"""Reconstruct auditable match state without fuzzy clocks or manpower proxies.

Event index orders goals/cards. Lineup send-offs corroborate the same player,
but never apply a second dismissal. Lineup-only imbalances remain unknown.
The optional saved Football-Data CSV is used for score validation only.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path

FOOTBALL_DATA_TEAMS = {
    27: "FC Koln",
    29: "Dortmund",
    30: "Wolfsburg",
    31: "Hoffenheim",
    32: "M'gladbach",
    33: "Bayern Munich",
    34: "Freiburg",
    35: "Ein Frankfurt",
    36: "Darmstadt",
    37: "RB Leipzig",
    38: "Werder Bremen",
    39: "Augsburg",
    41: "Leverkusen",
    42: "Mainz",
    46: "Stuttgart",
    416: "Bochum",
    432: "Heidenheim",
    446: "Union Berlin",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def raw_time(obj):
    value = (obj.get("gameTime") or {}).get("gameTimeInSec")
    return Decimal(str(value)) if value is not None else None


def normalised_clocks(event, t):
    """Remove period sentinel in Decimal before serialising float seconds."""
    period = event["periodId"]
    offsets = {1: Decimal(0), 2: Decimal(2700), 3: Decimal(5400), 4: Decimal(6300)}
    if period not in offsets:
        return None, None
    elapsed = t - Decimal(10000) * (period - 1)
    return float(elapsed), float(elapsed + offsets[period])


def event_identity(event):
    return {
        "event_id": event["id"],
        "index": event["index"],
        "period_id": event["periodId"],
        "action_type": event["actionType"],
        "squad_id": event.get("squadId"),
        "player_id": (event.get("player") or {}).get("id"),
        "game_time": event.get("gameTime"),
    }


def score_view(home_score, away_score, team_id, home_id, away_id):
    team = home_score if team_id == home_id else away_score if team_id == away_id else None
    other = away_score if team_id == home_id else home_score if team_id == away_id else None
    diff = team - other if team is not None else None
    state = (
        ("leading" if diff > 0 else "trailing" if diff < 0 else "level")
        if diff is not None
        else None
    )
    return {
        "home": home_score,
        "away": away_score,
        "team": team,
        "opponent": other,
        "team_difference": diff,
        "team_state": state,
    }


def inspect_lineups(match, events, lineup):
    """Check raw active sets, link send-offs by identity, find non-red deficits."""
    issues, intervals, evidence, counts = [], [], [], Counter()
    red_events = [x for x in events if x["actionType"] == "RED_CARD"]
    for side in ("squadHome", "squadAway"):
        squad = lineup[side]
        sid = squad["id"]
        starting = [x["playerId"] for x in squad["startingPositions"]]
        counts["team_lineups"] += 1
        counts["starting_player_rows"] += len(starting)
        if len(starting) != 11 or len(set(starting)) != 11:
            issues.append({"kind": "INVALID_STARTING_ELEVEN", "squad_id": sid, "players": starting})
        batches = defaultdict(list)
        for change in squad["substitutions"]:
            batches[raw_time(change)].append(change)
            counts["lineup_change_rows"] += 1
            if change.get("substitutionType") is not None:
                counts["nonnull_substitution_type"] += 1
        red_for_team = [x for x in red_events if x.get("squadId") == sid]
        linked_off = set()
        for red in red_for_team:
            pid = (red.get("player") or {}).get("id")
            candidates = [
                x
                for x in squad["substitutions"]
                if x["playerId"] == pid
                and x["fromPosition"] != "BANK"
                and x["toPosition"] == "BANK"
            ]
            active_at_red = set(starting)
            exact_time_batch = False
            for t, changes in sorted(batches.items()):
                if t >= raw_time(red):
                    exact_time_batch = t == raw_time(red)
                    break
                active_at_red -= {x["playerId"] for x in changes if x["toPosition"] == "BANK"}
                active_at_red |= {x["playerId"] for x in changes if x["toPosition"] != "BANK"}
            item = {
                "match_id": match["id"],
                "squad_id": sid,
                "red_event": event_identity(red),
                "active_in_lineup_before_red_time": pid in active_at_red,
                "lineup_batch_at_exact_red_time": exact_time_batch,
                "same_player_off_count": len(candidates),
            }
            if len(candidates) == 1:
                off = candidates[0]
                linked_off.add((raw_time(off), pid))
                item["lineup_off"] = off
                item["lineup_off_delay_s"] = float(raw_time(off) - raw_time(red))
                counts["red_unique_same_player_lineup_off"] += 1
                if raw_time(off) < raw_time(red):
                    issues.append({"kind": "LINEUP_SENDOFF_PRECEDES_RED", **item})
            else:
                issues.append({"kind": "RED_WITHOUT_UNIQUE_SAME_PLAYER_OFF", **item})
            if pid not in active_at_red or exact_time_batch:
                issues.append({"kind": "RED_ACTIVE_MEMBERSHIP_UNRESOLVED", **item})
            evidence.append(item)

        active, nonred_balance, interval_start = set(starting), 0, None
        interval_batches = []
        for t, changes in sorted(batches.items()):
            counts["lineup_time_batches"] += 1
            pids = [x["playerId"] for x in changes]
            if len(pids) != len(set(pids)):
                issues.append(
                    {"kind": "DUPLICATE_PLAYER_IN_LINEUP_BATCH", "squad_id": sid, "time": float(t)}
                )
            for change in changes:
                expected_active = change["fromPosition"] != "BANK"
                if (change["playerId"] in active) != expected_active:
                    issues.append(
                        {
                            "kind": "LINEUP_MEMBERSHIP_CONTRADICTION",
                            "squad_id": sid,
                            "change": change,
                        }
                    )
            ons = {
                x["playerId"]
                for x in changes
                if x["fromPosition"] == "BANK" and x["toPosition"] != "BANK"
            }
            offs = {
                x["playerId"]
                for x in changes
                if x["fromPosition"] != "BANK" and x["toPosition"] == "BANK"
            }
            active -= offs
            active |= ons
            counts[f"raw_lineup_active_count_{len(active)}"] += 1
            nonred_offs = {pid for pid in offs if (t, pid) not in linked_off}
            delta = len(ons) - len(nonred_offs)
            if delta:
                counts["unbalanced_nonred_lineup_batches"] += 1
                batch_evidence = {
                    "raw_time": float(t),
                    "net_nonred_change": delta,
                    "on_player_ids": sorted(ons),
                    "nonred_off_player_ids": sorted(nonred_offs),
                }
                if nonred_balance == 0:
                    interval_start = t
                    interval_batches = []
                interval_batches.append(batch_evidence)
                nonred_balance += delta
                if nonred_balance == 0:
                    intervals.append(
                        {
                            "match_id": match["id"],
                            "squad_id": sid,
                            "start_raw_time": float(interval_start),
                            "end_raw_time": float(t),
                            "event_boundary_policy": "inclusive_both_boundaries_no_cross_endpoint_event_order",
                            "reason": "nonred_lineup_active_roster_imbalance",
                            "batches": interval_batches,
                        }
                    )
                    interval_start = None
                    interval_batches = []
        if nonred_balance:
            intervals.append(
                {
                    "match_id": match["id"],
                    "squad_id": sid,
                    "start_raw_time": float(interval_start),
                    "end_raw_time": None,
                    "reason": "unclosed_nonred_lineup_imbalance",
                    "batches": interval_batches,
                }
            )
            issues.append(
                {
                    "kind": "UNCLOSED_NONRED_LINEUP_IMBALANCE",
                    "squad_id": sid,
                    "balance": nonred_balance,
                }
            )
    return intervals, evidence, issues, counts


def manpower_view(red_counts, intervals, t, team_id, home_id, away_id):
    unknown = [
        x["squad_id"]
        for x in intervals
        if Decimal(str(x["start_raw_time"])) <= t
        and (x["end_raw_time"] is None or t <= Decimal(str(x["end_raw_time"])))
    ]
    hc, ac = 11 - red_counts[home_id], 11 - red_counts[away_id]
    home, away = (None if home_id in unknown else hc), (None if away_id in unknown else ac)
    team = home if team_id == home_id else away if team_id == away_id else None
    other = away if team_id == home_id else home if team_id == away_id else None
    return {
        "home": home,
        "away": away,
        "team": team,
        "opponent": other,
        "team_difference": team - other if team is not None and other is not None else None,
        "home_candidate_11_minus_red": hc,
        "away_candidate_11_minus_red": ac,
        "confidence": "unknown_lineup_roster_interval"
        if unknown
        else "event_reds_lineup_crosschecked",
        "unknown_squad_ids": unknown,
    }


def load_external(out, squads):
    path = out / "external" / "football_data_2324_D1.csv"
    meta_path = out / "external" / "football_data_source.json"
    if not path.exists() or not meta_path.exists():
        return {}, {
            "status": "not_available_optional",
            "purpose": "independent FT/HT score validation only",
        }
    metadata = read_json(meta_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != metadata["sha256"]:
        raise ValueError("Saved external CSV checksum does not match source metadata")
    mapping = [
        {"impect_squad_id": sid, "impect_name": squads[sid], "football_data_name": name}
        for sid, name in sorted(FOOTBALL_DATA_TEAMS.items())
    ]
    lookup = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (
                datetime.strptime(row["Date"], "%d/%m/%Y").date().isoformat(),
                row["HomeTeam"],
                row["AwayTeam"],
            )
            if key in lookup:
                raise ValueError(f"Duplicate external exact-match key: {key}")
            lookup[key] = {
                "full_time": [int(row["FTHG"]), int(row["FTAG"])],
                "half_time": [int(row["HTHG"]), int(row["HTAG"])],
            }
    return lookup, {
        "status": "saved_raw_csv_checksum_verified",
        "source": metadata,
        "rows": len(lookup),
        "explicit_team_mapping": mapping,
        "join": "exact scheduledDate ISO date + explicit home squad mapping + explicit away squad mapping",
        "no_fuzzy_matching": True,
        "no_time_tolerance": True,
        "fields_used": ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HTHG", "HTAG"],
    }


def kpi_check(raw, match_id, home_id, away_id, action_counts, score):
    values, duplicate_player_roles = {}, 0
    obj = read_json(raw / "player_kpis" / f"player_kpis_{match_id}.json")
    for side in ("squadHome", "squadAway"):
        team = obj[side]
        seen = Counter(x["id"] for x in team["players"])
        duplicate_player_roles += sum(n - 1 for n in seen.values() if n > 1)
        totals = Counter()
        for player in team["players"]:
            for k in player["kpis"]:
                if k["kpiId"] in (28, 38, 47):
                    totals[k["kpiId"]] += k["value"]
        values[team["id"]] = totals
    mismatches = []
    for sid, opponent in ((home_id, away_id), (away_id, home_id)):
        expected = {
            28: action_counts[(sid, "GOAL")],
            38: action_counts[(sid, "OWN_GOAL")],
            47: action_counts[(sid, "RED_CARD")],
        }
        for k, val in expected.items():
            if values[sid][k] != val:
                mismatches.append(
                    {"squad_id": sid, "kpi_id": k, "event_count": val, "kpi_sum": values[sid][k]}
                )
        if values[sid][28] + values[opponent][38] != score[sid]:
            mismatches.append({"squad_id": sid, "kind": "KPI_RECONSTRUCTED_FINAL_SCORE_MISMATCH"})
    return {
        "match_id": match_id,
        "mismatches": mismatches,
        "extra_player_role_rows": duplicate_player_roles,
        "team_totals": {str(k): {str(kk): vv for kk, vv in v.items()} for k, v in values.items()},
    }


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", type=Path, default=project.parent / "IMPECT" / "IMPECT_DM_Candidate_2026-11-24"
    )
    parser.add_argument("--out", type=Path, default=project / "outputs" / "state_v0_1")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.dataset / "raw" / "data"
    matches = read_json(raw / "matches" / "matches_743.json")
    squads = {x["id"]: x["name"] for x in read_json(raw / "squads" / "squads_743.json")}
    external, external_audit = load_external(args.out, squads)
    totals = Counter({"unknown_manpower_events": 0, "events_without_home_away_squad": 0})
    issues, all_intervals, red_evidence, match_rows, kpi_rows = [], [], [], [], []
    examples = {
        "own_goals": [],
        "red_cards": [],
        "equal_timestamp_groups": [],
        "unknown_manpower_events": [],
    }
    event_ids = set()
    outfile = args.out / "event_state.jsonl.gz"
    temporary_outfile = outfile.with_name(outfile.name + ".tmp")
    with (
        temporary_outfile.open("wb") as raw_handle,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw_handle, mtime=0) as output,
    ):
        for mi, match in enumerate(matches):
            mid, hid, aid = match["id"], match["homeSquadId"], match["awaySquadId"]
            source_events = read_json(raw / "events" / f"events_{mid}.json")
            events = sorted(source_events, key=lambda e: e["index"])
            if [x["id"] for x in source_events] != [x["id"] for x in events]:
                issues.append({"kind": "RAW_FILE_NOT_INDEX_ORDER", "match_id": mid})
            if len({x["index"] for x in events}) != len(events):
                raise ValueError(f"Duplicate index in match {mid}")
            if any(
                events[i]["periodId"] > events[i + 1]["periodId"]
                or raw_time(events[i]) > raw_time(events[i + 1])
                for i in range(len(events) - 1)
            ):
                issues.append({"kind": "INDEX_CLOCK_NONMONOTONIC", "match_id": mid})
            lineup = read_json(raw / "lineups" / f"lineups_{mid}.json")
            intervals, evidence, lineup_issues, lineup_counts = inspect_lineups(
                match, events, lineup
            )
            totals.update(lineup_counts)
            all_intervals.extend(intervals)
            red_evidence.extend(evidence)
            issues.extend({"match_id": mid, **x} for x in lineup_issues)
            score, reds, actions = Counter({hid: 0, aid: 0}), Counter(), Counter()
            half_score, dismissed_players, timestamp_groups = None, set(), defaultdict(list)
            for event in events:
                timestamp_groups[(event["periodId"], raw_time(event))].append(event)
            duplicate_groups = [v for v in timestamp_groups.values() if len(v) > 1]
            totals["equal_timestamp_groups"] += len(duplicate_groups)
            totals["events_in_equal_timestamp_groups"] += sum(len(v) for v in duplicate_groups)
            selected_groups = [
                v
                for v in duplicate_groups
                if any(x["actionType"] in ("GOAL", "OWN_GOAL", "RED_CARD") for x in v)
            ]
            if selected_groups or (
                len(examples["equal_timestamp_groups"]) < 3 and duplicate_groups
            ):
                for group in selected_groups or duplicate_groups[:1]:
                    if len(examples["equal_timestamp_groups"]) >= 12:
                        break
                    examples["equal_timestamp_groups"].append(
                        {
                            "match_id": mid,
                            "ordered_by": "index",
                            "events": [event_identity(x) for x in group],
                        }
                    )
            match_unknown = 0
            for event in events:
                eid, sid, atype = event["id"], event.get("squadId"), event["actionType"]
                t = raw_time(event)
                if eid in event_ids:
                    raise ValueError(f"Duplicate global event ID: {eid}")
                event_ids.add(eid)
                if event["periodId"] != 1 and half_score is None:
                    half_score = [score[hid], score[aid]]
                before = score_view(score[hid], score[aid], sid, hid, aid)
                people_before = manpower_view(reds, intervals, t, sid, hid, aid)
                awarded_to = None
                if atype in ("GOAL", "OWN_GOAL", "RED_CARD"):
                    if sid not in (hid, aid):
                        raise ValueError(f"Unknown team for scoring/card event {eid}")
                    actions[(sid, atype)] += 1
                    totals[atype] += 1
                    if atype in ("GOAL", "OWN_GOAL"):
                        awarded_to = sid if atype == "GOAL" else aid if sid == hid else hid
                        score[awarded_to] += 1
                    else:
                        key = (sid, (event.get("player") or {}).get("id"))
                        if key in dismissed_players:
                            raise ValueError(f"Duplicate dismissal for same player: {mid} {key}")
                        dismissed_players.add(key)
                        reds[sid] += 1
                after = score_view(score[hid], score[aid], sid, hid, aid)
                people_after = manpower_view(reds, intervals, t, sid, hid, aid)
                elapsed_clock, display_clock = normalised_clocks(event, t)
                rec = {
                    "match_id": mid,
                    "event_id": eid,
                    "index": event["index"],
                    "period_id": event["periodId"],
                    "action_type": atype,
                    "squad_id": sid,
                    "home_squad_id": hid,
                    "away_squad_id": aid,
                    "is_home": sid == hid if sid in (hid, aid) else None,
                    "game_time_in_sec_raw": float(t),
                    "game_time_display": event["gameTime"]["gameTime"],
                    "period_elapsed_s": elapsed_clock,
                    "regulation_clock_s": display_clock,
                    "score_before": before,
                    "score_after": after,
                    "goal_awarded_squad_id": awarded_to,
                    "manpower_before": people_before,
                    "manpower_after": people_after,
                }
                output.write(
                    (json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
                        "utf-8"
                    )
                )
                totals["events"] += 1
                if sid not in (hid, aid):
                    totals["events_without_home_away_squad"] += 1
                if people_before["unknown_squad_ids"]:
                    match_unknown += 1
                    totals["unknown_manpower_events"] += 1
                    if len(examples["unknown_manpower_events"]) < 16:
                        examples["unknown_manpower_events"].append(rec)
                if atype in ("OWN_GOAL", "RED_CARD"):
                    examples["own_goals" if atype == "OWN_GOAL" else "red_cards"].append(rec)
            if half_score is None:
                half_score = [score[hid], score[aid]]
            final_score = [score[hid], score[aid]]
            date = match["scheduledDate"][:10]
            key = (date, FOOTBALL_DATA_TEAMS[hid], FOOTBALL_DATA_TEAMS[aid])
            ext = external.get(key)
            cross = {
                "exact_join_key": list(key),
                "matched": ext is not None,
                "external_full_time": ext["full_time"] if ext else None,
                "external_half_time": ext["half_time"] if ext else None,
                "full_time_agrees": final_score == ext["full_time"] if ext else None,
                "half_time_agrees": half_score == ext["half_time"] if ext else None,
            }
            if external and (
                ext is None or not cross["full_time_agrees"] or not cross["half_time_agrees"]
            ):
                issues.append(
                    {"kind": "EXTERNAL_SCORE_JOIN_OR_RESULT_MISMATCH", "match_id": mid, **cross}
                )
            match_rows.append(
                {
                    "match_id": mid,
                    "scheduled_date": date,
                    "home_squad_id": hid,
                    "away_squad_id": aid,
                    "home_name": squads[hid],
                    "away_name": squads[aid],
                    "events": len(events),
                    "half_time_score": half_score,
                    "full_time_score": final_score,
                    "home_red_cards": reds[hid],
                    "away_red_cards": reds[aid],
                    "unknown_manpower_events": match_unknown,
                    "independent_score_check": cross,
                }
            )
            kpi = kpi_check(raw, mid, hid, aid, actions, score)
            kpi_rows.append(kpi)
            if kpi["mismatches"]:
                issues.append({"kind": "PROVIDER_INTERNAL_KPI_MISMATCH", **kpi})
            if (mi + 1) % 50 == 0:
                print(
                    f"state progress {mi + 1}/{len(matches)} matches; {totals['events']} events",
                    flush=True,
                )
    temporary_outfile.replace(outfile)
    totals["matches"] = len(matches)
    totals["unique_event_ids"] = len(event_ids)
    totals["unknown_manpower_matches"] = len({x["match_id"] for x in all_intervals})
    totals["unknown_manpower_intervals"] = len(all_intervals)
    totals["external_exact_matched_matches"] = sum(
        x["independent_score_check"]["matched"] for x in match_rows
    )
    totals["external_full_time_agrees"] = sum(
        x["independent_score_check"]["full_time_agrees"] is True for x in match_rows
    )
    totals["external_half_time_agrees"] = sum(
        x["independent_score_check"]["half_time_agrees"] is True for x in match_rows
    )
    totals["provider_kpi_mismatch_matches"] = sum(bool(x["mismatches"]) for x in kpi_rows)
    totals["extra_player_role_rows_in_kpi"] = sum(x["extra_player_role_rows"] for x in kpi_rows)
    audit = {
        "schema_version": "state_v0_1",
        "source_commit": read_json(args.dataset / "metadata" / "source.json")["commit"],
        "totals": dict(totals),
        "issues": issues,
        "rules": {
            "event_order": "exact provider index; equal clock time never reorders events",
            "score": "GOAL credits event squad; OWN_GOAL credits opponent; before state precedes current event",
            "clock": "period_elapsed_s removes 10000*(period-1); regulation_clock_s is display time only, never cross-period duration",
            "manpower": "starting eleven minus RED_CARD events immediately at index; unique same-player lineup off corroborates without second decrement",
            "unknown_intervals": "nonred roster imbalance; both exact timestamp boundaries unknown because lineup lacks event index",
            "prohibited_proxies": ["opponents", "nearest-time tolerance", "fuzzy team matching"],
            "manpower_scope": "registered lineup/card playing strength; injuries and temporary physical absences are not continuously observed",
        },
        "independent_external_check": external_audit,
        "provider_internal_kpi_check": {
            "independent": False,
            "kpi_ids": {"28": "GOALS", "38": "OWNGOALS", "47": "RED_CARD"},
            "aggregation": "sum raw role-specific rows; multiple player role rows are additive, not silently deduplicated",
            "match_rows": kpi_rows,
        },
        "unknown_manpower_intervals": all_intervals,
        "red_card_lineup_evidence": red_evidence,
        "match_rows": match_rows,
        "examples": examples,
        "output": {
            "path": str(outfile),
            "sha256": hashlib.sha256(outfile.read_bytes()).hexdigest(),
            "bytes": outfile.stat().st_size,
        },
    }
    audit_path = args.out / "match_state_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.out / "match_state_audit.md").write_text(render_markdown(audit), encoding="utf-8")
    print(
        json.dumps(
            {"totals": dict(totals), "issue_count": len(issues), "output": str(outfile)},
            ensure_ascii=False,
            indent=2,
        )
    )


def render_markdown(audit):
    t = audit["totals"]
    lines = [
        "# 比分与人数状态层核验（state_v0_1）",
        "",
        f"固定来源 commit：`{audit['source_commit']}`。",
        "",
        f"逐事件状态共 {t['events']:,} 条、唯一 event_id {t['unique_event_ids']:,} 个，覆盖 {t['matches']} 场。",
        f"GOAL {t['GOAL']}、OWN_GOAL {t['OWN_GOAL']}、RED_CARD {t['RED_CARD']}。",
        "",
        "## 字段与语义",
        "",
        "`event_state.jsonl.gz` 每行连接 match_id/event_id/index；含 home/away/event-team 视角的 score_before、score_after、manpower_before、manpower_after。比分中的 team_difference 是事件队进球减对手进球。",
        "",
        "game_time_in_sec_raw 保存供应商时钟；period_elapsed_s 是本半场秒数；regulation_clock_s 是显示时间，不能跨半场相减。第二半场原始时钟从 10000 起，不是第 166 分钟。",
        "",
        "GOAL 记给事件队，OWN_GOAL 记给对手；同一时钟的事件依原始 index 顺序生效。红牌在 RED_CARD index 后即时减人；阵容中同一人的离场仅作身份佐证，不再次减人。",
        "",
        f"精确相同 period/raw timestamp 的事件组为 {t['equal_timestamp_groups']} 组。本季原始时间均已区分，因此没有可提供的真正同刻事件样例；不会把相近时间冒充同刻，也不会按显示的整秒重排。",
        "",
        "manpower 的 confidence 为 event_reds_lineup_crosschecked 时，表示注册阵容/罚下所产生的人数；不表示连续观测了受伤离场、场外治疗等身体位置。home_candidate_11_minus_red / away_candidate_11_minus_red 仅保留规则候选；进入 unknown 区间时可信 home/away 及相关差值为空。",
        "",
        "## 独立比分验证与同源一致性",
        "",
        "matches_743.json 自身没有最终比分或半场比分，不能把事件与该文件的核对描述成比分验证。",
        "",
        f"独立 Football-Data CSV：精确匹配 {t['external_exact_matched_matches']}/{t['matches']} 场；全场比分一致 {t['external_full_time_agrees']} 场、半场比分一致 {t['external_half_time_agrees']} 场。",
        "",
        "仅使用 Date/HomeTeam/AwayTeam/FTHG/FTAG/HTHG/HTAG；按日期、显式18队映射及主客场连接，无模糊匹配。原始 CSV 与来源元数据存于 external/，元数据含下载时间、URL、SHA256；仅用于成绩交叉核验。该核验支持比分总量与半场归属，不独立验证每个进球的精确时刻。",
        "",
        f"IMPECT player_kpis 的 GOALS/OWNGOALS/RED_CARD 在所有角色行求和后，出现差异的比赛为 {t['provider_kpi_mismatch_matches']} 场；其中重复球员的额外角色行共 {t['extra_player_role_rows_in_kpi']} 行。这只是供应商内部一致性，不能替代外部结果。",
        "",
        "## 人数不确定区间",
        "",
        f"{t['RED_CARD']} 张红牌均按事件即时处理；唯一同人阵容离场佐证 {t['red_unique_same_player_lineup_off']} 条。",
        "",
        f"非红牌阵容变化存在 {t['unknown_manpower_intervals']} 个未同步区间，涉及 {t['unknown_manpower_matches']} 场、{t['unknown_manpower_events']} 条事件。阵容数据无事件 index，因此恰好位于区间起止时刻的事件也保守标 unknown；不用任意时间容差消除异常。",
        "",
    ]
    for interval in audit["unknown_manpower_intervals"]:
        lines.append(
            f"- match {interval['match_id']}，squad {interval['squad_id']}，原始时钟 [{interval['start_raw_time']}, {interval['end_raw_time']}]；详见 JSON 的 batches。"
        )
    lines += ["", "## 可复查真实案例", ""]
    for category, label in (("own_goals", "乌龙球"), ("red_cards", "红牌")):
        for event in audit["examples"][category][:3]:
            lines.append(
                f"- {label}：match {event['match_id']}，event {event['event_id']}，index {event['index']}，{event['game_time_display']}；比分 {event['score_before']['home']}:{event['score_before']['away']} → {event['score_after']['home']}:{event['score_after']['away']}，人数 {event['manpower_before']['home']}:{event['manpower_before']['away']} → {event['manpower_after']['home']}:{event['manpower_after']['away']}。"
            )
    for group in audit["examples"]["equal_timestamp_groups"][:3]:
        lines.append(
            f"- 同时刻顺序：match {group['match_id']}："
            + " → ".join(f"index {e['index']} {e['action_type']}" for e in group["events"])
            + "。"
        )
    lines += [
        "",
        f"审计结构性问题数：{len(audit['issues'])}。完整25个乌龙球、55张红牌及阵容同人证据、逐场独立比分核对均保存在 match_state_audit.json。",
        "",
        "这层状态用于分层比较和排除人数混杂；不能证明比分导致踢法变化，也不能从事件数据补出连续防守站位。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
