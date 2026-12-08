#!/usr/bin/env python3
"""Foundation audit before tactical feature construction.

This audit is deliberately structural and semantic.  It does not build parent
attacks, clusters, association rules, or sequential patterns.  Its outputs
freeze the evidence needed before those steps: event ordering, clock
normalisation, shot/KPI accounting, PASS/RECEPTION linkage candidates, and a
small reviewable boundary/counterexample library.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def period_elapsed_s(event):
    """Elapsed provider clock within a period; never subtract across periods."""
    g = event.get("gameTime") or {}
    value = g.get("gameTimeInSec")
    period = event.get("periodId")
    if (
        period not in (1, 2, 3, 4)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        return None
    return float(value) - 10000.0 * (period - 1)


def regulation_clock_s(event):
    """Display clock with regulation offsets, not continuous elapsed match time.

    Period 2 adds 2700 seconds.  First-half added time and second-half clocks
    can overlap; this display clock must not be used for cross-period duration.
    """
    elapsed = period_elapsed_s(event)
    offset = {1: 0.0, 2: 2700.0, 3: 5400.0, 4: 6300.0}.get(event.get("periodId"))
    return elapsed + offset if elapsed is not None and offset is not None else None


def flat_time(event):
    """Compatibility alias; explicitly returns period_elapsed_s, not match time."""
    return period_elapsed_s(event)


def within_period_duration_s(previous, current):
    """A derived duration is undefined across a period boundary."""
    if previous.get("periodId") != current.get("periodId"):
        return None
    start, end = period_elapsed_s(previous), period_elapsed_s(current)
    return end - start if start is not None and end is not None else None


def compact_event(event):
    player = event.get("player") or {}
    start = event.get("start") or {}
    end = event.get("end") or {}

    def coord(obj):
        c = obj.get("adjCoordinates") or obj.get("coordinates")
        return None if not c else {"x": c.get("x"), "y": c.get("y")}

    def specific_coord(obj, kind):
        c = obj.get(kind)
        return None if not c else {"x": c.get("x"), "y": c.get("y")}

    return {
        "event_id": event.get("id"),
        "index": event.get("index"),
        "period_id": event.get("periodId"),
        "time": (event.get("gameTime") or {}).get("gameTime"),
        "game_time_in_sec_raw": (event.get("gameTime") or {}).get("gameTimeInSec"),
        "period_elapsed_s": period_elapsed_s(event),
        "regulation_clock_s": regulation_clock_s(event),
        "duration": event.get("duration"),
        "action_type": event.get("actionType"),
        "action": event.get("action"),
        "squad_id": event.get("squadId"),
        "player_id": player.get("id"),
        "sequence_index": event.get("sequenceIndex"),
        "result": event.get("result"),
        "start": coord(start),
        "end": coord(end),
        "start_coordinates": specific_coord(start, "coordinates"),
        "start_adj_coordinates": specific_coord(start, "adjCoordinates"),
        "end_coordinates": specific_coord(end, "coordinates"),
        "end_adj_coordinates": specific_coord(end, "adjCoordinates"),
        "current_attacking_squad_id": event.get("currentAttackingSquadId"),
        "body_part": event.get("bodyPart"),
        "body_part_extended": event.get("bodyPartExtended"),
        "receiver": (event.get("pass") or {}).get("receiver"),
        "phase": event.get("phase"),
        "set_piece": event.get("setPiece"),
    }


def add_case(cases, seen, code, match_id, events, pos, note, evidence=None):
    key = (code, match_id, events[pos].get("id"))
    if key in seen or len([x for x in cases if x["case"] == code]) >= 12:
        return
    # Keep the review library spread across matches rather than filling it
    # with the first clean match in the season.
    if sum(1 for x in cases if x["case"] == code and x["match_id"] == match_id) >= 1:
        return
    seen.add(key)
    lo, hi = max(0, pos - 2), min(len(events), pos + 3)
    cases.append(
        {
            "case": code,
            "match_id": match_id,
            "anchor": compact_event(events[pos]),
            "note": note,
            "context": [compact_event(x) for x in events[lo:hi]],
            "subsequent_observed_evidence": compact_event(evidence) if evidence else None,
        }
    )


def foul_observation(events, pos):
    """Find observed evidence for review; this does not infer a foul boundary."""
    current = events[pos]
    evidence_types = {
        "FREE_KICK",
        "THROW_IN",
        "CORNER",
        "GOAL_KICK",
        "KICK_OFF",
        "NO_VIDEO",
        "FINAL_WHISTLE",
        "OUT",
        "OFFSIDE",
        "GOAL",
        "OWN_GOAL",
    }
    ball_actions = 0
    for nxt in events[pos + 1 :]:
        if nxt.get("periodId") != current.get("periodId"):
            return "FOUL后先遇period改变；不能跨半场推断连续处理或计算duration。", nxt
        if nxt.get("actionType") in evidence_types:
            note = (
                f"FOUL之后实际观察到{nxt.get('actionType')}，index={nxt.get('index')}；"
                f"此前有{ball_actions}条PASS/RECEPTION/DRIBBLE/SHOT记录。"
                "仅保存这些顺序证据，不由FOUL标签推断已停表；NO_VIDEO仅证明观察缺口。"
            )
            return note, nxt
        if nxt.get("actionType") in {"PASS", "RECEPTION", "DRIBBLE", "SHOT"}:
            ball_actions += 1
    return "FOUL后到文件结束未见重启、死球或观察缺口证据；边界未由此确定。", None


def inspect_source_and_hashes(root: Path, out: Path, freeze):
    """Compare current raw bytes with fixed-source metadata and emit SHA256s.

    This verifies the locally recorded provenance, without claiming a fresh
    remote fetch or adding unsigned/unlisted local files to the provider scope.
    """
    metadata = root / "metadata"
    sources, issues = {}, []
    for name, key in (
        ("source.json", "commit"),
        ("head.json", "sha"),
        ("tree.json", "sha"),
        ("download_status.json", "commit"),
    ):
        path = metadata / name
        if not path.exists():
            sources[name] = None
            issues.append({"kind": "MISSING_SOURCE_METADATA", "file": name})
            continue
        value = load(path).get(key)
        sources[name] = value
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{40}", value) is None:
            issues.append({"kind": "INVALID_COMMIT", "file": name, "value": value})
    fixed_commit = sources.get("source.json")
    for name, value in sources.items():
        if value != fixed_commit:
            issues.append({"kind": "SOURCE_COMMIT_MISMATCH", "file": name, "value": value})
    expected_config_commit = freeze.get("dataset_commit")
    if expected_config_commit is not None and expected_config_commit != fixed_commit:
        issues.append(
            {
                "kind": "CONFIG_COMMIT_MISMATCH",
                "config": expected_config_commit,
                "source": fixed_commit,
            }
        )

    manifest_path = metadata / "download_manifest.csv"
    expected = {}
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                rel = Path(row["path"])
                if rel.is_absolute() or ".." in rel.parts:
                    issues.append({"kind": "INVALID_MANIFEST_PATH", "path": row["path"]})
                    continue
                if row["path"] in expected:
                    issues.append({"kind": "DUPLICATE_MANIFEST_PATH", "path": row["path"]})
                expected[row["path"]] = row
                if fixed_commit and f"/{fixed_commit}/" not in row.get("source", ""):
                    issues.append({"kind": "MANIFEST_SOURCE_COMMIT_MISMATCH", "path": row["path"]})
    else:
        issues.append({"kind": "MISSING_DOWNLOAD_MANIFEST"})
    actual_paths = {
        str(p.relative_to(root / "raw")): p for p in (root / "raw").rglob("*") if p.is_file()
    }
    rows, hash_mismatches, missing_files, unlisted_files = [], [], [], []
    for rel in sorted(set(expected) | set(actual_paths)):
        origin = expected.get(rel)
        path = actual_paths.get(rel)
        current_sha = None
        nbytes = None
        if path is not None:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            current_sha = digest.hexdigest()
            nbytes = path.stat().st_size
        expected_sha = origin.get("sha256") if origin else None
        expected_size = int(origin["bytes"]) if origin and origin.get("bytes") else None
        if origin and path is None:
            state = "MISSING_EXPECTED_FILE"
            missing_files.append(rel)
        elif origin and (current_sha != expected_sha or nbytes != expected_size):
            state = "HASH_OR_SIZE_MISMATCH"
            hash_mismatches.append(rel)
        elif origin:
            state = "MATCHES_FIXED_DOWNLOAD_MANIFEST"
        else:
            state = "UNLISTED_LOCAL_FILE"
            unlisted_files.append(rel)
        rows.append(
            {
                "path": rel,
                "bytes": nbytes,
                "sha256": current_sha,
                "expected_bytes": expected_size,
                "expected_sha256": expected_sha,
                "source_commit": fixed_commit,
                "verification_status": state,
            }
        )
    out.mkdir(parents=True, exist_ok=True)
    manifest_output = out / "foundation_raw_file_manifest.csv"
    with manifest_output.open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "path",
            "bytes",
            "sha256",
            "expected_bytes",
            "expected_sha256",
            "source_commit",
            "verification_status",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return {
        "source_commit": fixed_commit,
        "metadata_commit_values": sources,
        "config_dataset_commit": expected_config_commit,
        "metadata_issues": issues,
        "expected_provider_files": len(expected),
        "current_raw_files": len(actual_paths),
        "verified_provider_files": sum(
            x["verification_status"] == "MATCHES_FIXED_DOWNLOAD_MANIFEST" for x in rows
        ),
        "missing_expected_files": missing_files,
        "hash_or_size_mismatches": hash_mismatches,
        "unlisted_local_files": unlisted_files,
        "unlisted_file_policy": "hash and disclose; outside fixed provider manifest and not silently attributed to provider",
        "sha256_manifest": manifest_output.name,
        "fixed_source_bytes_verified": bool(expected)
        and not (issues or missing_files or hash_mismatches),
    }


def audit(root: Path, out: Path, sample_limit: int = 12, freeze_path: Path | None = None):
    freeze_path = (
        freeze_path or Path(__file__).resolve().parents[1] / "configs" / "foundation_freeze.json"
    )
    freeze = load(freeze_path) if freeze_path.exists() else {}
    gate_lookup = {g.get("id"): g.get("status", "unreviewed") for g in freeze.get("gates", [])}
    rule_status = {
        gid: gate_lookup.get(gid, "unreviewed")
        for gid in ("G3_PASS_RECEPTION_SEMANTICS", "G4_BOUNDARY_CASES")
    }
    provenance = inspect_source_and_hashes(root, out, freeze)
    raw = root / "raw" / "data"
    matches = load(raw / "matches" / "matches_743.json")
    definitions = {x["id"]: x.get("name") for x in load(raw / "kpi_definitions.json")}

    event_count = 0
    global_ids = set()
    first_match_by_event_id = {}
    duplicate_within = []
    duplicate_across = []
    order_issues = []
    half_clock_issues = []
    shot_events = {}
    kpi82_by_event = Counter()
    kpi_joined = 0
    kpi_rows = 0
    action_counts = Counter()
    pass_rows = 0
    pass_receiver = Counter()
    pass_next = Counter()
    pass_samples = []
    cases, seen_cases = [], set()
    boundary_types = (
        "NO_VIDEO",
        "BLOCK",
        "CLEARANCE",
        "GK_SAVE",
        "FOUL",
        "FREE_KICK",
        "SHOT",
        "GOAL",
        "OWN_GOAL",
        "FINAL_WHISTLE",
    )
    boundary_seen = Counter()
    match_rows = []

    for match in matches:
        mid = match["id"]
        event_path = raw / "events" / f"events_{mid}.json"
        kpi_path = raw / "events_kpis" / f"events_kpis_{mid}.json"
        events = load(event_path)
        event_count += len(events)
        by_id = {}
        last_index = None
        last_period = None
        last_time = None
        local_order = 0
        for pos, event in enumerate(events):
            eid = event.get("id")
            repeated_within_match = eid in by_id
            if repeated_within_match:
                duplicate_within.append({"match_id": mid, "event_id": eid})
            by_id[eid] = event
            first_match = first_match_by_event_id.get(eid)
            if first_match is not None and first_match != mid and not repeated_within_match:
                duplicate_across.append(
                    {"match_id": mid, "event_id": eid, "first_match_id": first_match}
                )
            if eid not in first_match_by_event_id:
                first_match_by_event_id[eid] = mid
            global_ids.add(eid)
            action = event.get("actionType")
            action_counts[action] += 1
            period = event.get("periodId")
            index = event.get("index")
            clock = period_elapsed_s(event)
            if last_index is not None and (period, index) < (last_period, last_index):
                order_issues.append(
                    {
                        "match_id": mid,
                        "position": pos,
                        "previous": [last_period, last_index],
                        "current": [period, index],
                    }
                )
            if (
                period == last_period
                and clock is not None
                and last_time is not None
                and clock + 1e-8 < last_time
            ):
                half_clock_issues.append(
                    {
                        "match_id": mid,
                        "position": pos,
                        "period": period,
                        "previous_time": last_time,
                        "current_time": clock,
                    }
                )
            last_index, last_period, last_time = index, period, clock

            if action == "SHOT":
                shot_events[eid] = {"match_id": mid, "event": event}
            if action == "PASS":
                pass_rows += 1
                receiver = (event.get("pass") or {}).get("receiver") or {}
                rtype = receiver.get("type") or "MISSING"
                pass_receiver[rtype] += 1
                nxt = events[pos + 1] if pos + 1 < len(events) else None
                if nxt is None:
                    relation = "END_OF_MATCH"
                elif (
                    nxt.get("actionType") == "RECEPTION"
                    and nxt.get("squadId") == event.get("squadId")
                    and (nxt.get("player") or {}).get("id") == receiver.get("playerId")
                ):
                    relation = "IMMEDIATE_SAME_TEAM_PLAYER_RECEPTION"
                elif nxt.get("actionType") == "RECEPTION" and nxt.get("squadId") == event.get(
                    "squadId"
                ):
                    relation = "IMMEDIATE_TEAM_RECEPTION_OTHER_PLAYER"
                elif nxt.get("squadId") != event.get("squadId"):
                    relation = "IMMEDIATE_OPPONENT_OR_NULL"
                else:
                    relation = "NO_IMMEDIATE_RECEPTION"
                pass_next[relation] += 1
                if (
                    len(pass_samples) < sample_limit * 4
                    and relation != "IMMEDIATE_SAME_TEAM_PLAYER_RECEPTION"
                ):
                    pass_samples.append(
                        {
                            "match_id": mid,
                            "relation": relation,
                            "pass": compact_event(event),
                            "next": compact_event(nxt) if nxt else None,
                        }
                    )
                if relation != "IMMEDIATE_SAME_TEAM_PLAYER_RECEPTION":
                    add_case(
                        cases,
                        seen_cases,
                        "PASS_RECEPTION_EDGE",
                        mid,
                        events,
                        pos,
                        f"PASS receiver与下一事件关系为{relation}；不能只取下一条RECEPTION",
                    )

            if action == "RECEPTION":
                previous = events[pos - 1] if pos else None
                if not previous or previous.get("actionType") != "PASS":
                    add_case(
                        cases,
                        seen_cases,
                        "RECEPTION_WITHOUT_ADJACENT_PASS",
                        mid,
                        events,
                        pos,
                        "RECEPTION前无相邻PASS；检查接收联接而不强配",
                    )

            if action == "DRIBBLE":
                start_zone = (event.get("start") or {}).get("pitchPosition")
                end_zone = (event.get("end") or {}).get("pitchPosition")
                deep = {"FINAL_THIRD", "OPPONENT_BOX"}
                if start_zone not in deep and end_zone in deep:
                    add_case(
                        cases,
                        seen_cases,
                        "DRIBBLE_CROSS_ZONE",
                        mid,
                        events,
                        pos,
                        "携球跨区；保留起终点和时间区间，不伪造精确跨线时刻",
                    )

            if period == 2 and (pos == 0 or events[pos - 1].get("periodId") != 2):
                add_case(
                    cases,
                    seen_cases,
                    "SECOND_PERIOD_CLOCK",
                    mid,
                    events,
                    pos,
                    "下半场原始数值钟可能带10000偏移；按period归一化",
                )

            if action in boundary_types:
                boundary_seen[action] += 1
                if action == "NO_VIDEO":
                    add_case(
                        cases,
                        seen_cases,
                        "NO_VIDEO_GAP",
                        mid,
                        events,
                        pos,
                        "观察缺口；不能跨此处拼接动作链",
                    )
                elif action in ("BLOCK", "CLEARANCE", "GK_SAVE"):
                    add_case(
                        cases,
                        seen_cases,
                        "DEFENSIVE_INTERVENTION",
                        mid,
                        events,
                        pos,
                        "防守处理/扑救；检查父级与二点边界",
                    )
                elif action in ("SHOT", "GOAL", "OWN_GOAL"):
                    add_case(
                        cases,
                        seen_cases,
                        "SHOT_OR_GOAL_BOUNDARY",
                        mid,
                        events,
                        pos,
                        "射门或进球；局部链边界与shotId归属",
                    )
                elif action == "FOUL":
                    note, evidence = foul_observation(events, pos)
                    add_case(
                        cases,
                        seen_cases,
                        "FOUL_OR_RESTART",
                        mid,
                        events,
                        pos,
                        note,
                        evidence=evidence,
                    )
                elif action == "FREE_KICK":
                    add_case(
                        cases,
                        seen_cases,
                        "FOUL_OR_RESTART",
                        mid,
                        events,
                        pos,
                        "本事件是实际FREE_KICK重启标签；与此前FOUL/死球/观察缺口分别保留，不能由FOUL单条代替此证据。",
                        evidence=event,
                    )
                elif action == "FINAL_WHISTLE":
                    add_case(
                        cases,
                        seen_cases,
                        "PERIOD_OR_FINAL_WHISTLE",
                        mid,
                        events,
                        pos,
                        "半场/终场边界",
                    )

        match_rows.append(
            {
                "match_id": mid,
                "events": len(events),
                "duplicate_event_ids": len(events) - len(by_id),
                "periods": sorted(
                    {e.get("periodId") for e in events if e.get("periodId") is not None}
                ),
            }
        )

        if kpi_path.exists():
            kpis = load(kpi_path)
            kpi_rows += len(kpis)
            for row in kpis:
                if row.get("kpiId") == 82:
                    kpi82_by_event[row.get("eventId")] += 1
                    if row.get("eventId") in by_id:
                        kpi_joined += 1

    shot_kpi_duplicates = {str(k): v for k, v in kpi82_by_event.items() if v > 1}
    shot_kpi_missing = sorted(str(eid) for eid in shot_events if kpi82_by_event[eid] == 0)
    shot_kpi_extra = sorted(str(eid) for eid in kpi82_by_event if eid not in shot_events)

    structural_passed = provenance["fixed_source_bytes_verified"] and not (
        duplicate_within
        or duplicate_across
        or order_issues
        or half_clock_issues
        or shot_kpi_duplicates
        or shot_kpi_missing
        or shot_kpi_extra
    )
    config_rule_checks_passed = all(status == "passed" for status in rule_status.values())
    feature_prerequisites = ("G5B_ARRIVAL_STATE_COVERAGE", "G5C_ANALYTIC_SAMPLE_POLICY")
    feature_blockers = [gid for gid in feature_prerequisites if gate_lookup.get(gid) != "passed"]
    summary = {
        "audit_stage": "foundation_before_features",
        "provenance": provenance,
        "dataset": {
            "matches": len(matches),
            "events": event_count,
            "global_unique_event_ids": len(global_ids),
            "event_kpi_rows": kpi_rows,
        },
        "ordering": {
            "duplicate_within_match": len(duplicate_within),
            "duplicate_across_match": len(duplicate_across),
            "duplicate_within_match_unique_event_ids": len(
                {x["event_id"] for x in duplicate_within}
            ),
            "duplicate_across_match_unique_event_ids": len(
                {x["event_id"] for x in duplicate_across}
            ),
            "index_order_issues": len(order_issues),
            "within_period_clock_issues": len(half_clock_issues),
            "duplicate_count_semantics": "within counts repeated occurrences in one match; across counts each additional (eventId, matchId) once, excluding further repeats within that match",
        },
        "clock_contract": {
            "period_elapsed_s": "raw numeric clock - 10000*(periodId-1); order/duration comparisons only within same period",
            "regulation_clock_s": "period elapsed plus regulation offset (period2 +2700); display/game-state clock, never a continuous elapsed-time axis across periods",
            "flat_time_compatibility": "alias for period_elapsed_s",
            "derived_cross_period_duration": "undefined (None); do not subtract across halves",
        },
        "shot_accounting": {
            "shot_events": len(shot_events),
            "kpi82_name": definitions.get(82),
            "shot_kpi82_joined_rows": kpi_joined,
            "shot_kpi82_unique_events": len(kpi82_by_event),
            "shot_kpi82_duplicate_events": shot_kpi_duplicates,
            "shot_events_without_kpi82": shot_kpi_missing,
            "kpi82_events_not_shot": shot_kpi_extra,
        },
        "pass_reception_candidates": {
            "pass_events": pass_rows,
            "receiver_type": dict(pass_receiver),
            "next_event_relation": dict(pass_next),
        },
        "boundary_counts": dict(boundary_seen),
        "checks": {
            "automatic_structural_checks_passed": structural_passed,
            "ready_for_standard_representation": structural_passed and config_rule_checks_passed,
            "ready_for_feature_table": structural_passed
            and config_rule_checks_passed
            and not feature_blockers,
            "blocking_gates": [gid for gid, status in rule_status.items() if status != "passed"],
            "feature_blocking_gates": feature_blockers,
            "rule_status_from_config": rule_status,
            "rule_status_source": str(freeze_path),
            "rule_status_source_exists": freeze_path.exists(),
            "note": "This script reports structural evidence. G3/G4 states are read from config (missing = unreviewed); no completion or manual-signoff status is inferred from audit samples.",
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "foundation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "foundation_cases.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "pass_reception_samples.json").write_text(
        json.dumps(pass_samples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "match_foundation_rows.json").write_text(
        json.dumps(match_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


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
    parser.add_argument(
        "--freeze",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "foundation_freeze.json",
    )
    args = parser.parse_args()
    audit(args.root.resolve(), args.output.resolve(), freeze_path=args.freeze.resolve())


if __name__ == "__main__":
    main()
