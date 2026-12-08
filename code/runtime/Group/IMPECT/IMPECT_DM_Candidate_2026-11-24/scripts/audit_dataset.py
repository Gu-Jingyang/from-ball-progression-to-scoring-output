#!/usr/bin/env python3
"""Audit local IMPECT files. Standard library only; never downloads data.

The raw layout must retain the upstream filenames under raw/data/. This is a
structural audit, not an assertion that vendor annotations are ground truth.
No modelling features or proposed eight-second labels are generated here.
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import json
import math
from pathlib import Path


FIXED_COMMIT = "d412b35943340d50867a48deddf64fb7b65c6191"
FAMILIES = ("events", "events_kpis", "lineups", "player_kpis")
SPECIAL_KPIS = (0, 1399, 1400, 1404, 1412, 1783)
EXPECTED_TOP_KEYS = ("id", "index", "gameTime", "squadId", "player", "actionType", "periodId")


def load(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def csv_write(path, rows, fields=None):
    if fields is None:
        fields = sorted({key for row in rows for key in row})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def at(obj, path):
    for part in path.split("."):
        if not isinstance(obj, dict) or part not in obj:
            return None
        obj = obj[part]
    return obj


def number(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def kind(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    if isinstance(value, (int, float)):
        return "number"
    return type(value).__name__


def leaves(obj, prefix=""):
    for key, value in obj.items():
        path = prefix + "." + key if prefix else key
        yield path, value
        if isinstance(value, dict):
            yield from leaves(value, path)


def counter_json(counter):
    return dict(sorted(((str(k), v) for k, v in counter.items()), key=lambda x: x[0]))


def audit(args):
    root = args.root.resolve()
    raw = root / "raw" / "data"
    out = args.output_dir.resolve() if args.output_dir else root / "audit"
    matches = load(raw / "matches" / "matches_743.json")
    players = load(raw / "players" / "players_743.json")
    squads = load(raw / "squads" / "squads_743.json")
    definitions = load(raw / "kpi_definitions.json")
    player_ids = {x["id"] for x in players}
    squad_ids = {x["id"] for x in squads}
    kpi_names = {x["id"]: x["name"] for x in definitions}
    source = load(root / "metadata" / "source.json")
    if source.get("commit") != FIXED_COMMIT:
        raise ValueError("metadata/source.json does not match the audited fixed commit")

    selected = matches[: args.limit] if args.limit else matches
    needed = [raw / family / f"{family}_{m['id']}.json" for m in selected for family in FAMILIES]
    missing = [str(p.relative_to(root)) for p in needed if not p.is_file()]
    if missing and not args.allow_incomplete:
        raise SystemExit(
            f"{len(missing)} required local files absent. Wait for download completion or use --allow-incomplete."
        )
    out.mkdir(parents=True, exist_ok=True)

    action_counts = collections.Counter()
    schemas = collections.defaultdict(collections.Counter)
    action_schemas = collections.defaultdict(collections.Counter)
    distributions = collections.defaultdict(collections.Counter)
    kpi_stats = {}
    player_kpi_stats = {}
    per_match = []
    examples = []
    example_counts = collections.Counter()
    parse_errors = []
    global_event_ids = set()
    seen_event_players = set()
    global_duplicate_ids = 0

    def example(mid, code, detail, event_id=None):
        if example_counts[code] < 20:
            examples.append(
                {"match_id": mid, "event_id": event_id, "check": code, "detail": detail}
            )
            example_counts[code] += 1

    for match_number, match in enumerate(selected, 1):
        mid = match["id"]
        row = collections.Counter()
        row.update(
            {
                "match_id": mid,
                "matchday": match["matchDay"]["index"] + 1,
                "home_squad_id": match["homeSquadId"],
                "away_squad_id": match["awaySquadId"],
            }
        )
        expected_squads = {match["homeSquadId"], match["awaySquadId"]}
        objects = {}
        for family in FAMILIES:
            path = raw / family / f"{family}_{mid}.json"
            if not path.is_file():
                row["missing_files"] += 1
                continue
            try:
                objects[family] = load(path)
            except (ValueError, OSError) as exc:
                row["parse_errors"] += 1
                parse_errors.append({"path": str(path.relative_to(root)), "error": str(exc)})
        events = objects.get("events")
        if not isinstance(events, list):
            row["events_unavailable"] += 1
            per_match.append(dict(row))
            continue
        row["events"] = len(events)
        event_by_id = {e.get("id"): e for e in events if isinstance(e, dict)}
        row["duplicate_event_ids_within_match"] = len(events) - len(event_by_id)
        this_ids = set(event_by_id)
        duplicate_here = len(this_ids & global_event_ids)
        row["duplicate_event_ids_across_matches"] = duplicate_here
        global_duplicate_ids += duplicate_here
        global_event_ids.update(this_ids)
        event_type = {e.get("id"): e.get("actionType") for e in events if isinstance(e, dict)}

        lineup = objects.get("lineups")
        rosters = {}
        roster_all = set()
        if isinstance(lineup, dict):
            if lineup.get("id") != mid:
                row["lineup_match_id_mismatch"] += 1
            for side in ("squadHome", "squadAway"):
                team = lineup.get(side, {})
                sid = team.get("id")
                roster = [p.get("id") for p in team.get("players", [])]
                roster_set = set(roster)
                rosters[sid] = roster_set
                roster_all.update(roster_set)
                row["lineup_roster_entries"] += len(roster)
                row["lineup_duplicate_roster_ids"] += len(roster) - len(roster_set)
                row["lineup_unknown_player_ids"] += len(roster_set - player_ids)
                if sid not in expected_squads:
                    row["lineup_unknown_match_squad"] += 1
                starts = team.get("startingPositions", [])
                if len(starts) != 11:
                    row["lineup_start_count_not_11"] += 1
                for p in starts + team.get("substitutions", []):
                    pid = p.get("playerId")
                    if pid is not None and pid not in roster_set:
                        row["lineup_position_or_substitution_unknown_roster_player"] += 1

        last_time_by_period = {}
        last_index = None
        last_period = None
        ids_to_actor = {}
        for i, event in enumerate(events):
            if not isinstance(event, dict):
                row["non_object_events"] += 1
                continue
            typ = event.get("actionType") or "<null>"
            eid = event.get("id")
            pid = at(event, "player.id")
            sid = event.get("squadId")
            ids_to_actor[eid] = pid
            action_counts[typ] += 1
            row[f"action_{typ}"] += 1
            for path, value in leaves(event):
                for bucket in (schemas[path], action_schemas[(typ, path)]):
                    bucket["present"] += 1
                    bucket[kind(value)] += 1
                    if value is not None:
                        bucket["non_null"] += 1
            for key in EXPECTED_TOP_KEYS:
                if key not in event:
                    row["core_top_key_absent"] += 1
                    example(mid, "core_top_key_absent", key, eid)
            for path in ("id", "index", "gameTime.gameTimeInSec", "actionType", "periodId"):
                if at(event, path) is None:
                    row["core_scalar_missing"] += 1
                    example(mid, "core_scalar_missing", path, eid)
            if pid is not None:
                seen_event_players.add(pid)
                if pid not in player_ids:
                    row["actor_player_id_not_in_metadata"] += 1
                    example(mid, "actor_player_id_not_in_metadata", str(pid), eid)
                if rosters and pid not in roster_all:
                    row["actor_player_id_not_in_lineup"] += 1
                    example(mid, "actor_player_id_not_in_lineup", str(pid), eid)
                if sid in rosters and pid not in rosters[sid]:
                    row["actor_player_team_lineup_mismatch"] += 1
                    example(mid, "actor_player_team_lineup_mismatch", f"{pid} / {sid}", eid)
            else:
                row["actor_player_null"] += 1
            if sid is not None and sid not in expected_squads:
                row["event_squad_not_in_match"] += 1
                example(mid, "event_squad_not_in_match", str(sid), eid)
            if sid is not None and sid not in squad_ids:
                row["event_squad_not_in_metadata"] += 1
            for path in (
                "pass.receiver.playerId",
                "duel.playerId",
                "pressingPlayerId",
                "fouledPlayerId",
            ):
                ref = at(event, path)
                if ref is not None:
                    row["referenced_player_ids"] += 1
                    if ref not in player_ids:
                        row["referenced_player_not_in_metadata"] += 1
                        example(mid, "referenced_player_not_in_metadata", f"{path}: {ref}", eid)
                    if rosters and ref not in roster_all:
                        row["referenced_player_not_in_lineup"] += 1

            index = event.get("index")
            if isinstance(index, int):
                if index != i:
                    row["index_not_equal_array_position"] += 1
                if last_index is not None and index <= last_index:
                    row["index_non_increasing"] += 1
                last_index = index
            period = event.get("periodId")
            timestamp = at(event, "gameTime.gameTimeInSec")
            if period not in (1, 2, 3, 4):
                row["invalid_period_id"] += 1
            if last_period is not None and isinstance(period, int) and period < last_period:
                row["period_order_regression"] += 1
            if isinstance(period, int):
                last_period = period
            if not number(timestamp):
                row["invalid_time_number"] += 1
            else:
                if period in last_time_by_period and timestamp < last_time_by_period[period] - 1e-9:
                    row["time_regressions_within_period"] += 1
                    example(
                        mid,
                        "time_regressions_within_period",
                        f"{last_time_by_period[period]} -> {timestamp}",
                        eid,
                    )
                last_time_by_period[period] = timestamp
            for field, lower, upper in (("pressure", 0, 100), ("opponents", 0, 11)):
                val = event.get(field)
                if val is None:
                    row[field + "_null"] += 1
                elif not number(val) or not lower <= val <= upper:
                    row[field + "_invalid_range_or_type"] += 1
                    example(mid, field + "_invalid_range_or_type", str(val), eid)
                else:
                    distributions[field][str(val)] += 1
            duration = event.get("duration")
            if duration is not None and (not number(duration) or duration < 0):
                row["duration_invalid"] += 1
            for field in ("phase", "bodyPart", "bodyPartExtended", "distanceToOpponent", "result"):
                distributions[field][str(event.get(field))] += 1
            control_sid = event.get("currentAttackingSquadId")
            if control_sid is not None and sid is not None and control_sid != sid:
                row["actor_squad_differs_from_control_squad"] += 1
            for location in ("start", "end"):
                for coord in ("coordinates", "adjCoordinates"):
                    point = at(event, location + "." + coord)
                    if point is None:
                        row[f"{location}_{coord}_null"] += 1
                        continue
                    x, y = point.get("x"), point.get("y")
                    if not number(x) or not number(y):
                        row["coordinates_invalid_number"] += 1
                        example(
                            mid, "coordinates_invalid_number", f"{location}.{coord}: {point}", eid
                        )
                    elif abs(x) > 52.5 + 1e-8 or abs(y) > 34 + 1e-8:
                        row[f"{location}_{coord}_outside_standard_pitch"] += 1
                        example(
                            mid,
                            "coordinate_soft_boundary_flag",
                            f"{location}.{coord}: {point}; out-of-play may be legitimate",
                            eid,
                        )
            if typ == "PASS":
                row["passes"] += 1
                if at(event, "start.adjCoordinates") is None:
                    row["pass_start_adj_coordinates_null"] += 1
                if at(event, "end.adjCoordinates") is None:
                    row["pass_end_adj_coordinates_null"] += 1
                if event.get("pass") is None:
                    row["pass_detail_null"] += 1
                if event.get("result") is None:
                    row["pass_result_null"] += 1
            if typ == "RECEPTION":
                row["receptions"] += 1
                if number(event.get("pressure")) and event["pressure"] >= 80:
                    row["receptions_pressure_ge_80"] += 1

        kpis = objects.get("events_kpis")
        actor_kpis = collections.defaultdict(dict)
        ambiguous_actor_pairs = set()
        if isinstance(kpis, list):
            row["event_kpi_rows"] = len(kpis)
            seen_rows = {}
            for item in kpis:
                eid, kid, pid, val = (
                    item.get("eventId"),
                    item.get("kpiId"),
                    item.get("playerId"),
                    item.get("value"),
                )
                if eid not in event_by_id:
                    row["event_kpi_event_id_join_failed"] += 1
                    example(mid, "event_kpi_event_id_join_failed", str(eid))
                if pid not in player_ids:
                    row["event_kpi_player_id_join_failed"] += 1
                if rosters and pid not in roster_all:
                    row["event_kpi_player_not_in_lineup"] += 1
                if kid not in kpi_names:
                    row["event_kpi_unknown_definition_id"] += 1
                if not number(val):
                    row["event_kpi_value_invalid_number"] += 1
                identity = (eid, kid, pid, item.get("position"))
                if identity in seen_rows:
                    row["event_kpi_duplicate_key_rows"] += 1
                    if seen_rows[identity] == val:
                        row["event_kpi_duplicate_key_identical_value_rows"] += 1
                    else:
                        row["event_kpi_duplicate_key_conflicting_value_rows"] += 1
                        example(
                            mid,
                            "event_kpi_duplicate_key_conflicting_value_rows",
                            f"{identity}: {seen_rows[identity]} vs {val}",
                            eid,
                        )
                    if kid in SPECIAL_KPIS:
                        row[f"kpi_{kid}_duplicate_actor_or_defender_key_rows"] += 1
                seen_rows[identity] = val
                stats = kpi_stats.setdefault(
                    kid,
                    {
                        "name": kpi_names.get(kid, "<undefined>"),
                        "rows": 0,
                        "matches": set(),
                        "events": set(),
                        "actor_pass_events": set(),
                        "types": collections.Counter(),
                        "zero_rows": 0,
                        "nonzero_rows": 0,
                        "fractional_rows": 0,
                        "minimum": None,
                        "maximum": None,
                    },
                )
                stats["rows"] += 1
                stats["matches"].add(mid)
                stats["events"].add(eid)
                stats["types"][event_type.get(eid, "<unjoined>")] += 1
                if number(val):
                    stats["zero_rows"] += val == 0
                    stats["nonzero_rows"] += val != 0
                    stats["fractional_rows"] += abs(val - round(val)) > 1e-8
                    stats["minimum"] = (
                        val if stats["minimum"] is None else min(stats["minimum"], val)
                    )
                    stats["maximum"] = (
                        val if stats["maximum"] is None else max(stats["maximum"], val)
                    )
                if pid == ids_to_actor.get(eid):
                    if kid in actor_kpis[eid]:
                        ambiguous_actor_pairs.add((eid, kid))
                        row["event_kpi_multiple_actor_contribution_rows"] += 1
                    else:
                        actor_kpis[eid][kid] = val
                    if event_type.get(eid) == "PASS":
                        stats["actor_pass_events"].add(eid)
            for kid in SPECIAL_KPIS:
                matched = [
                    (eid, vals[kid])
                    for eid, vals in actor_kpis.items()
                    if kid in vals
                    and event_type.get(eid) == "PASS"
                    and (eid, kid) not in ambiguous_actor_pairs
                ]
                row[f"kpi_{kid}_ambiguous_actor_pass_events"] = sum(
                    event_type.get(eid) == "PASS" and key == kid
                    for eid, key in ambiguous_actor_pairs
                )
                row[f"kpi_{kid}_actor_pass_rows"] = len(matched)
                row[f"kpi_{kid}_actor_pass_nonzero"] = sum(number(v) and v != 0 for _, v in matched)
                row[f"kpi_{kid}_actor_pass_zero"] = sum(v == 0 for _, v in matched)
            for event in events:
                if event.get("actionType") != "PASS":
                    continue
                vals = actor_kpis.get(event.get("id"), {})
                result = str(event.get("result"))
                if (event.get("id"), 1399) in ambiguous_actor_pairs:
                    row[f"raw1399_ambiguous_pass_result_{result}"] += 1
                elif 1399 not in vals:
                    row[f"raw1399_absent_pass_result_{result}"] += 1
                else:
                    row[f"raw1399_present_pass_result_{result}"] += 1
                    val = vals[1399]
                    if number(val) and val >= 2:
                        row[f"raw1399_ge2_pass_result_{result}"] += 1
                if (
                    0 in vals
                    and 1399 in vals
                    and number(vals[0])
                    and number(vals[1399])
                    and (event.get("id"), 0) not in ambiguous_actor_pairs
                    and (event.get("id"), 1399) not in ambiguous_actor_pairs
                ):
                    row["pass_both_adjusted_and_raw_packing"] += 1
                    row["pass_adjusted_packing_differs_from_raw"] += (
                        abs(vals[0] - vals[1399]) > 1e-8
                    )
                    row["pass_adjusted_packing_greater_than_raw"] += vals[0] > vals[1399] + 1e-8

        aggregates = objects.get("player_kpis")
        if isinstance(aggregates, dict):
            if aggregates.get("matchId") != mid:
                row["player_kpi_match_id_mismatch"] += 1
            for side in ("squadHome", "squadAway"):
                team = aggregates.get(side, {})
                if team.get("id") not in expected_squads:
                    row["player_kpi_squad_id_join_failed"] += 1
                for entry in team.get("players", []):
                    row["player_kpi_player_position_rows"] += 1
                    pid = entry.get("id")
                    if pid not in player_ids:
                        row["player_kpi_player_id_join_failed"] += 1
                    if rosters and pid not in roster_all:
                        row["player_kpi_player_not_in_lineup"] += 1
                    for item in entry.get("kpis", []):
                        row["player_kpi_value_rows"] += 1
                        kid, val = item.get("kpiId"), item.get("value")
                        if kid not in kpi_names:
                            row["player_kpi_unknown_definition_id"] += 1
                        if not number(val):
                            row["player_kpi_value_invalid_number"] += 1
                        stats = player_kpi_stats.setdefault(
                            kid,
                            {
                                "rows": 0,
                                "matches": set(),
                                "players": set(),
                                "zero_rows": 0,
                                "minimum": None,
                                "maximum": None,
                            },
                        )
                        stats["rows"] += 1
                        stats["matches"].add(mid)
                        stats["players"].add(pid)
                        if number(val):
                            stats["zero_rows"] += val == 0
                            stats["minimum"] = (
                                val if stats["minimum"] is None else min(stats["minimum"], val)
                            )
                            stats["maximum"] = (
                                val if stats["maximum"] is None else max(stats["maximum"], val)
                            )
        per_match.append(dict(row))
        if match_number % 25 == 0 or match_number == len(selected):
            print(f"Audited {match_number}/{len(selected)} matches", flush=True)

    identifier_columns = {"match_id", "matchday", "home_squad_id", "away_squad_id"}
    totals = collections.Counter()
    for row in per_match:
        for key, val in row.items():
            if key not in identifier_columns:
                totals[key] += val
    schema_rows = []
    for path, stats in sorted(schemas.items()):
        schema_rows.append(
            {
                "path": path,
                "events": totals["events"],
                "present": stats["present"],
                "non_null": stats["non_null"],
                "null": stats["null"],
                "absent": totals["events"] - stats["present"],
                "types": json.dumps(
                    {k: v for k, v in stats.items() if k not in ("present", "non_null")},
                    sort_keys=True,
                ),
            }
        )
    action_schema_rows = [
        {
            "action_type": typ,
            "path": path,
            "action_events": action_counts[typ],
            "present": stats["present"],
            "non_null": stats["non_null"],
            "null": stats["null"],
            "absent": action_counts[typ] - stats["present"],
        }
        for (typ, path), stats in sorted(action_schemas.items())
    ]
    kpi_rows = []
    for kid in sorted(kpi_stats):
        stats = kpi_stats[kid]
        kpi_rows.append(
            {
                "kpi_id": kid,
                "name": stats["name"],
                "rows": stats["rows"],
                "matches_with_rows": len(stats["matches"]),
                "events_with_rows": len(stats["events"]),
                "actor_pass_events_with_rows": len(stats["actor_pass_events"]),
                "actor_pass_event_coverage": len(stats["actor_pass_events"]) / totals["passes"]
                if totals["passes"]
                else None,
                "zero_rows": stats["zero_rows"],
                "nonzero_rows": stats["nonzero_rows"],
                "fractional_rows": stats["fractional_rows"],
                "minimum": stats["minimum"],
                "maximum": stats["maximum"],
                "event_types": json.dumps(counter_json(stats["types"])),
            }
        )
    rounds = collections.Counter(m["matchDay"]["index"] + 1 for m in matches)
    player_kpi_rows = [
        {
            "kpi_id": kid,
            "name": kpi_names.get(kid, "<undefined>"),
            "player_position_rows": stats["rows"],
            "matches_with_rows": len(stats["matches"]),
            "players_with_rows": len(stats["players"]),
            "zero_rows": stats["zero_rows"],
            "minimum": stats["minimum"],
            "maximum": stats["maximum"],
        }
        for kid, stats in sorted(player_kpi_stats.items())
    ]
    pairs = collections.Counter((m["homeSquadId"], m["awaySquadId"]) for m in matches)
    summary = {
        "audit_created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source": source,
        "fixed_commit": FIXED_COMMIT,
        "scope": "all indexed matches"
        if not args.limit
        else f"preview of first {args.limit} indexed matches",
        "metadata": {
            "matches": len(matches),
            "players": len(players),
            "squads": len(squads),
            "kpi_definitions": len(definitions),
            "match_ids_unique": len({m["id"] for m in matches}),
            "round_sizes": counter_json(rounds),
            "unique_home_away_pairs": len(pairs),
            "pair_multiplicities": sorted(set(pairs.values())),
            "matches_marked_available": sum(m.get("available") is True for m in matches),
        },
        "selected_matches": len(selected),
        "matches_with_event_arrays": sum("events" in r for r in per_match),
        "complete_local_input_files": not missing,
        "missing_input_file_count": len(missing),
        "json_parse_errors": len(parse_errors),
        "totals": counter_json(totals),
        "action_types": counter_json(action_counts),
        "unique_event_ids": len(global_event_ids),
        "duplicate_event_ids_across_matches": global_duplicate_ids,
        "unique_primary_actor_players": len(seen_event_players),
        "kpi_ids_with_observed_event_rows": len(kpi_stats),
        "kpi_ids_defined_but_not_observed": sorted(set(kpi_names) - set(kpi_stats)),
        "kpi_ids_with_observed_player_aggregate_rows": len(player_kpi_stats),
        "kpi_ids_defined_but_not_observed_in_player_aggregates": sorted(
            set(kpi_names) - set(player_kpi_stats)
        ),
        "interpretation": [
            "Null and absent fields must be interpreted conditionally by action type; they are not all defects.",
            "Outside-standard-pitch coordinate flags are soft observations: out-of-play locations can legitimately cross the boundary.",
            "gameTimeInSec has period offsets (second half starts at 10000); time regressions are checked within each period.",
            "Player currentSquadId is deliberately not used to validate historical match-team membership; lineups are used.",
            "KPI availability means an explicitly observed row, not annotation completeness. Sparse absent rows are not automatically zero.",
            "KPI1399 may be sparse by design; inspect its observed zero counts and result-specific presence before deriving labels.",
            "Repeated event/player/position/KPI tuples may be multiple accounting contributions, not accidental duplicates; do not drop or pivot-last without checking semantics.",
            "Special-KPI paired value diagnostics exclude repeated actor-event-KPI pairs rather than silently choosing one contribution.",
            "KPI0 is an adjusted potentially fractional packing measure; KPI1399 is a separate raw measure with a reception-to-reception window.",
            "No eight-second breakout labels or model feature tables are generated by this script.",
            "Structural checks cannot establish agreement with video ground truth or current paid-product parity.",
        ],
    }
    csv_write(out / "per_match_quality.csv", per_match)
    csv_write(out / "schema_presence.csv", schema_rows)
    csv_write(out / "schema_by_action.csv", action_schema_rows)
    csv_write(out / "kpi_availability.csv", kpi_rows)
    csv_write(out / "player_kpi_availability.csv", player_kpi_rows)
    csv_write(out / "flag_examples.csv", examples, ["match_id", "event_id", "check", "detail"])
    dump(out / "summary.json", summary)
    dump(out / "distributions.json", {k: counter_json(v) for k, v in distributions.items()})
    dump(out / "missing_files.json", missing)
    dump(out / "parse_errors.json", parse_errors)
    print(
        json.dumps(
            {
                "out": str(out),
                "matches": len(per_match),
                "events": totals["events"],
                "passes": totals["passes"],
                "parse_errors": len(parse_errors),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--limit", type=int, help="Audit a preview only; never present this as a full audit"
    )
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    audit(args)


if __name__ == "__main__":
    main()
