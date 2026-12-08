#!/usr/bin/env python3
"""Versioned observed-handling segmentation, before feature/token construction.

This is an event representation, not ground truth possession.  It preserves
defensive context separately from a team's handling, and never uses xG,
pressure thresholds or SUCCESS to select boundaries.  Run the separate field,
foundation and PASS audits first.  Outputs are gzip JSONL, one match at a time.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from pass_link_audit import candidate_row

HANDLING = {"PASS", "RECEPTION", "DRIBBLE", "SHOT", "GK_CATCH"}
TOUCH = {"INTERCEPTION", "LOOSE_BALL_REGAIN", "GROUND_DUEL", "BLOCK", "CLEARANCE", "GK_SAVE"}
INTERRUPTION = {"BLOCK", "CLEARANCE", "GK_SAVE"}
RESTART = {"KICK_OFF", "THROW_IN", "FREE_KICK", "GOAL_KICK", "CORNER"}
DEAD = {"OUT", "OFFSIDE", "GOAL", "OWN_GOAL", "FINAL_WHISTLE"}
SHOT_RESTART = {"PENALTY_KICK", "DIRECT_FREE_KICK"}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def restart(e):
    return e.get("actionType") in RESTART or (
        e.get("actionType") == "SHOT" and e.get("action") in SHOT_RESTART
    )


def clock(e):
    sec = (e.get("gameTime") or {}).get("gameTimeInSec")
    return sec - (10000 if e.get("periodId") == 2 else 0) if sec is not None else None


def zone(e):
    return (e.get("start") or {}).get("pitchPosition")


def backdated_starts(events, ignored):
    """Only adjacent same-team touch context can be backdated to a handler."""
    confirmed = {}
    for i, e in enumerate(events):
        if e.get("actionType") not in HANDLING or i in ignored or restart(e):
            continue
        j = i - 1
        while j >= 0:
            p = events[j]
            if (
                p.get("actionType") not in TOUCH
                or p.get("squadId") != e.get("squadId")
                or p.get("periodId") != e.get("periodId")
            ):
                break
            j -= 1
        for k in range(j + 1, i):
            confirmed[k] = i
    return confirmed


def segment(mid, events, ignored=frozenset(), variant="primary"):
    n = len(events)
    rows = [
        {
            "event_id": e["id"],
            "parent_id": None,
            "chain_id": None,
            "assignment_role": "UNASSIGNED_CONTEXT",
        }
        for e in events
    ]
    parents, chains = [], []
    confirmed = backdated_starts(events, ignored)
    active, chain = None, None
    pending_start = "FILE_START_OBSERVATION"

    def close_chain(reason):
        nonlocal chain
        if chain is not None:
            chain["end_reason"] = reason
            chain = None

    def close_parent(reason, boundary_i, censored=False):
        nonlocal active
        close_chain(reason)
        if active is not None:
            active["end_reason"] = reason
            active["boundary_event_id"] = events[boundary_i]["id"] if boundary_i < n else None
            active["boundary_period_elapsed_s"] = (
                clock(events[boundary_i]) if boundary_i < n else None
            )
            active["right_censored"] = censored
            active = None

    def make_parent(i, reason, evidence_i=None):
        nonlocal active
        e = events[i]
        pid = f"{mid}:{variant}:P{len(parents) + 1}"
        active = {
            "parent_id": pid,
            "match_id": mid,
            "period_id": e.get("periodId"),
            "squad_id": e.get("squadId"),
            "start_event_id": e["id"],
            "start_index": e.get("index"),
            "start_period_elapsed_s": clock(e),
            "start_reason": reason,
            "start_evidence_event_id": events[evidence_i]["id"]
            if evidence_i is not None
            else e["id"],
            "left_censored": reason
            in {
                "AFTER_NO_VIDEO",
                "FILE_START_OBSERVATION",
                "AFTER_REFEREE_INTERRUPTION",
                "AFTER_UNRESOLVED_FOUL",
            },
            "end_reason": None,
            "right_censored": False,
        }
        parents.append(active)

    def assign(i, owned, allow_chain):
        nonlocal chain
        e, r = events[i], rows[i]
        if active is None:
            return
        r["parent_id"] = active["parent_id"]
        r["assignment_role"] = "OWN_HANDLING_OR_TOUCH" if owned else "BOUNDARY_OR_DEFENSIVE_CONTEXT"
        if not allow_chain:
            return
        if chain is None:
            cid = f"{mid}:{variant}:L{len(chains) + 1}"
            previous = next(
                (c["chain_id"] for c in reversed(chains) if c["parent_id"] == active["parent_id"]),
                None,
            )
            chain = {
                "chain_id": cid,
                "parent_id": active["parent_id"],
                "match_id": mid,
                "squad_id": active["squad_id"],
                "period_id": e.get("periodId"),
                "start_event_id": e["id"],
                "previous_chain_same_parent": previous,
                "end_reason": None,
            }
            chains.append(chain)
        r["chain_id"] = chain["chain_id"]

    for i, e in enumerate(events):
        a, team = e.get("actionType"), e.get("squadId")
        if i and e.get("periodId") != events[i - 1].get("periodId"):
            close_parent("PERIOD_CHANGE", i)
            pending_start = "PERIOD_START_OBSERVATION"
        if a == "NO_VIDEO":
            close_parent("NO_VIDEO_RIGHT_CENSOR", i, True)
            pending_start = "AFTER_NO_VIDEO"
            continue
        if a == "FOUL":
            assign(i, False, False)
            j = i + 1
            while j < n and events[j].get("actionType") == "RED_CARD":
                j += 1
            resolved = j < n and (
                restart(events[j]) or events[j].get("actionType") == "FINAL_WHISTLE"
            )
            close_parent(
                "FOUL_CONFIRMED_STOP" if resolved else "FOUL_UNRESOLVED_END", i, not resolved
            )
            pending_start = "AFTER_CONFIRMED_FOUL" if resolved else "AFTER_UNRESOLVED_FOUL"
            continue
        if a == "REFEREE_INTERCEPTION":
            assign(i, False, False)
            close_parent("REFEREE_INTERRUPTION_UNRESOLVED", i, True)
            pending_start = "AFTER_REFEREE_INTERRUPTION"
            continue
        if a in DEAD:
            assign(i, False, False)
            close_parent(a, i)
            pending_start = "AFTER_" + a
            continue
        if restart(e):
            close_parent("EXPLICIT_RESTART", i)
            make_parent(i, "EXPLICIT_RESTART")
            assign(i, True, True)
            if a == "SHOT":
                close_chain("SHOT")
            continue

        is_handler = a in HANDLING and i not in ignored
        is_confirmed_touch = i in confirmed
        evidence_i = confirmed.get(i, i)
        if team is not None and (is_handler or is_confirmed_touch):
            if active is None:
                make_parent(i, pending_start, evidence_i)
            elif team != active["squad_id"]:
                close_parent("OPPONENT_OBSERVED_HANDLING", i)
                make_parent(i, "OBSERVED_TEAM_CHANGE", evidence_i)
        own = active is not None and team == active["squad_id"]

        # Any opposing touch or defensive intervention prevents a continuous
        # combination.  Even a backdated BLOCK never becomes a pass-chain token.
        if a in INTERRUPTION or (a in TOUCH and not own) or i in ignored:
            close_chain("DISPUTED_TOUCH_OR_DEFENSIVE_INTERVENTION")
            assign(i, False, False)
            continue
        if a in {"INTERCEPTION", "LOOSE_BALL_REGAIN", "GROUND_DUEL"}:
            # Verified teammate loose-ball contacts are contact metadata, not
            # new transitions.  Every other regain opens a local continuation.
            prev = events[i - 1] if i else None
            linked_teammate = bool(
                prev
                and prev.get("actionType") == "PASS"
                and candidate_row(mid, prev, e)["status"]
                == "VERIFIED_TEAMMATE_CONTACT_REGAIN_NOT_RECEPTION"
            )
            if not linked_teammate:
                close_chain("REGAIN_CONTACT")
            uninterrupted_to_handler = is_confirmed_touch and not any(
                events[k].get("actionType") in INTERRUPTION for k in range(i + 1, evidence_i)
            )
            assign(i, own, own and uninterrupted_to_handler)
            continue
        assign(i, own, own and a in HANDLING)
        if a == "SHOT":
            close_chain("SHOT")
    close_parent("FILE_END_RIGHT_CENSOR", n, True)

    by_parent = {p["parent_id"]: p for p in parents}
    by_chain = {c["chain_id"]: c for c in chains}
    for obj in parents:
        obj.update(
            event_ids=[],
            own_handling_ids=[],
            own_ball_action_ids=[],
            shot_ids=[],
            provider_sequences=[],
            observed_front_start_ids=[],
            own_phase_counts={},
        )
    for obj in chains:
        obj.update(event_ids=[], handling_ids=[], ball_action_ids=[], shot_ids=[])
    for i, (e, r) in enumerate(zip(events, rows)):
        p = by_parent.get(r["parent_id"])
        if p is not None:
            p["event_ids"].append(e["id"])
            if e.get("sequenceIndex") not in p["provider_sequences"]:
                p["provider_sequences"].append(e.get("sequenceIndex"))
            if (
                e.get("squadId") == p["squad_id"]
                and e.get("actionType") in HANDLING | RESTART
                and i not in ignored
            ):
                p["own_ball_action_ids"].append(e["id"])
            if (
                e.get("squadId") == p["squad_id"]
                and e.get("actionType") in HANDLING
                and i not in ignored
            ):
                p["own_handling_ids"].append(e["id"])
                phase = e.get("phase") or "MISSING"
                p["own_phase_counts"][phase] = p["own_phase_counts"].get(phase, 0) + 1
                if zone(e) in {"FINAL_THIRD", "OPPONENT_BOX"}:
                    p["observed_front_start_ids"].append(e["id"])
                if e.get("actionType") == "SHOT":
                    p["shot_ids"].append(e["id"])
        c = by_chain.get(r["chain_id"])
        if c is not None:
            c["event_ids"].append(e["id"])
            if e.get("actionType") in HANDLING:
                c["handling_ids"].append(e["id"])
            if e.get("actionType") in HANDLING | RESTART:
                c["ball_action_ids"].append(e["id"])
            if e.get("actionType") == "SHOT":
                c["shot_ids"].append(e["id"])
    for p in parents:
        p["last_assigned_event_id"] = p["event_ids"][-1]
        p["handling_count"] = len(p["own_handling_ids"])
        p["has_observed_front_start"] = bool(p["observed_front_start_ids"])
        p["source_label"] = (
            "RESTART_ORIGIN"
            if p["start_reason"] == "EXPLICIT_RESTART"
            else "OBSERVED_REGAIN_OR_HANDLING_CHANGE"
            if p["start_reason"] == "OBSERVED_TEAM_CHANGE"
            else "OBSERVATION_START_UNCERTAIN"
        )
    return rows, parents, chains


def isolated_headers(events, parents):
    by_id = {e["id"]: (i, e) for i, e in enumerate(events)}
    found = set()
    for p in parents:
        ids = p["own_handling_ids"]
        if p["start_reason"] == "OBSERVED_TEAM_CHANGE" and len(ids) == 1:
            i, e = by_id[ids[0]]
            if e.get("actionType") == "PASS" and e.get("action") == "HEADER":
                found.add(i)
    return found


def standard(e, mid, assignment, link, next_event, isolated):
    a = e.get("actionType")
    body, ext = e.get("bodyPart"), e.get("bodyPartExtended")
    coarse = "FOOT" if body and body.startswith("FOOT") else body
    return {
        "match_id": mid,
        **assignment,
        "index": e.get("index"),
        "period_id": e.get("periodId"),
        "raw_clock": e.get("gameTime"),
        "period_elapsed_s": clock(e),
        "regulation_clock_s": clock(e) + (2700 if e.get("periodId") == 2 else 0)
        if clock(e) is not None
        else None,
        "duration_to_next_event_s": e.get("duration"),
        "action_type": a,
        "action": e.get("action"),
        "squad_id": e.get("squadId"),
        "player": e.get("player"),
        "start_raw_and_adjusted": e.get("start"),
        "end_raw_and_adjusted": e.get("end"),
        "provider_sequence": e.get("sequenceIndex"),
        "provider_attacking_squad": e.get("currentAttackingSquadId"),
        "phase": e.get("phase"),
        "set_piece_raw": e.get("setPiece"),
        "inferred_set_piece": e.get("inferredSetPiece"),
        "phase_is_set_piece": e.get("phase") == "SET_PIECE",
        "has_set_piece_id": (e.get("setPiece") or {}).get("id") is not None,
        "result_raw": e.get("result"),
        "bodyPart_raw": body,
        "bodyPartExtended_raw": ext,
        "shot_body_coarse_conflict": a == "SHOT"
        and coarse is not None
        and ext is not None
        and coarse != ext,
        "shot_foot_side": body if a == "SHOT" and body in {"FOOT_LEFT", "FOOT_RIGHT"} else None,
        "pressure": e.get("pressure"),
        "opponents": e.get("opponents"),
        "distance_to_opponent": e.get("distanceToOpponent"),
        "previous_pass_height": e.get("previousPassHeight"),
        "pressing_player_id": e.get("pressingPlayerId"),
        "duel_raw": e.get("duel"),
        "formation_raw": e.get("formation"),
        "pass_raw": e.get("pass"),
        "shot_raw": e.get("shot"),
        "pass_contact_link": link,
        "is_progression_unit": a in {"PASS", "DRIBBLE"},
        "is_contact_state_only": a
        in {"RECEPTION", "INTERCEPTION", "LOOSE_BALL_REGAIN", "GROUND_DUEL", "GK_CATCH"},
        "isolated_header_boundary_ambiguous": isolated,
        "next_event_is_no_video": bool(next_event and next_event.get("actionType") == "NO_VIDEO"),
        "action_completion_unobserved_before_gap": bool(
            next_event and next_event.get("actionType") == "NO_VIDEO" and a in {"PASS", "DRIBBLE"}
        ),
    }


def write_row(f, row):
    f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def run(root, output, config):
    cfg = load(config)
    if cfg.get("status") != "reviewed_v0.1_for_representation":
        raise ValueError(
            "Segmentation evidence must be reviewed and versioned before building representation"
        )
    for key, expected in (
        ("handling", HANDLING),
        ("backdate_adjacent_same_team_touch_context", TOUCH),
        ("defensive_intervention_local_null", INTERRUPTION),
        ("explicit_restarts", RESTART),
        ("shot_restart_actions", SHOT_RESTART),
    ):
        if set(cfg[key]) != expected:
            raise ValueError("Config/code rule drift: " + key)
    raw = root / "raw" / "data"
    matches = sorted(load(raw / "matches" / "matches_743.json"), key=lambda m: m["id"])
    output.mkdir(parents=True, exist_ok=True)
    streams = {
        name: gzip.open(output / (name + ".jsonl.gz"), "wt", encoding="utf-8")
        for name in (
            "event_assignment",
            "standard_action",
            "parent_attack",
            "local_chain",
            "sensitivity_parent_attack",
            "sensitivity_event_assignment",
        )
    }
    counts, ends, errors, match_rows, golden = Counter(), Counter(), [], [], {}
    case_ids = {122838, 122839, 122932}
    for match in matches:
        mid = match["id"]
        events = load(raw / "events" / f"events_{mid}.json")
        primary, parents, chains = segment(mid, events)
        confirmed_starts = backdated_starts(events, frozenset())
        headers = isolated_headers(events, parents)
        wide, alt_parents, alt_chains = segment(mid, events, headers, "header_context")
        pmap = {p["parent_id"]: p for p in parents}
        amap = {p["parent_id"]: p for p in alt_parents}
        parent_to_alt, alt_to_parent = {}, {}
        for r, alt in zip(primary, wide):
            if r["parent_id"] and alt["parent_id"]:
                parent_to_alt.setdefault(r["parent_id"], set()).add(alt["parent_id"])
                alt_to_parent.setdefault(alt["parent_id"], set()).add(r["parent_id"])
        shots = [e["id"] for e in events if e.get("actionType") == "SHOT"]
        owned_shots = [s for p in parents for s in p["shot_ids"]]
        if sorted(shots) != sorted(owned_shots) or len(owned_shots) != len(set(owned_shots)):
            errors.append({"match_id": mid, "error": "SHOT_CONSERVATION"})
        for e, r, alt in zip(events, primary, wide):
            if r["chain_id"] and (
                not r["parent_id"] or e.get("squadId") != pmap[r["parent_id"]]["squad_id"]
            ):
                errors.append(
                    {"match_id": mid, "event_id": e["id"], "error": "FOREIGN_TEAM_IN_CHAIN"}
                )
        for c in chains:
            if len(c["shot_ids"]) > 1:
                errors.append({"chain_id": c["chain_id"], "error": "CHAIN_CROSSES_SHOT"})
            if not c["ball_action_ids"]:
                errors.append(
                    {"chain_id": c["chain_id"], "error": "CHAIN_WITHOUT_OBSERVED_BALL_ACTION"}
                )
        changed_shot_groups = 0
        for e, r, alt in zip(events, primary, wide):
            if e.get("actionType") == "SHOT":
                old_group = set(pmap[r["parent_id"]]["shot_ids"])
                new_group = set(amap[alt["parent_id"]]["shot_ids"])
                changed_shot_groups += old_group != new_group
        for i, (e, r, alt) in enumerate(zip(events, primary, wide)):
            assignment = {
                "match_id": mid,
                **r,
                "index": e.get("index"),
                "period_id": e.get("periodId"),
                "squad_id": e.get("squadId"),
                "action_type": e.get("actionType"),
                "isolated_header_boundary_ambiguous": i in headers,
                "candidate_start_confirmed_by": events[confirmed_starts[i]]["id"]
                if i in confirmed_starts
                else None,
            }
            write_row(streams["event_assignment"], assignment)
            write_row(
                streams["sensitivity_event_assignment"],
                {"match_id": mid, **alt, "event_index": e.get("index")},
            )
            a = e.get("actionType")
            if a in HANDLING | TOUCH | RESTART:
                link = (
                    candidate_row(mid, e, events[i + 1] if i + 1 < len(events) else None)
                    if a == "PASS"
                    else None
                )
                write_row(
                    streams["standard_action"],
                    standard(
                        e,
                        mid,
                        assignment,
                        link,
                        events[i + 1] if i + 1 < len(events) else None,
                        i in headers,
                    ),
                )
                counts["standard_action_rows"] += 1
            if mid in case_ids:
                golden[(mid, e["index"])] = {**r, "sensitivity_parent_id": alt["parent_id"]}
        for p in parents:
            p["boundary_ambiguous"] = any(events[i]["id"] in p["own_handling_ids"] for i in headers)
            write_row(streams["parent_attack"], p)
            ends[p["end_reason"]] += 1
        for c in chains:
            write_row(streams["local_chain"], c)
        for p in alt_parents:
            write_row(streams["sensitivity_parent_attack"], p)
        row = {
            "match_id": mid,
            "events": len(events),
            "parents_primary": len(parents),
            "chains_primary": len(chains),
            "parents_header_context": len(alt_parents),
            "isolated_header_candidates": len(headers),
            "parents_with_observed_front_start_primary": sum(
                p["has_observed_front_start"] for p in parents
            ),
            "parents_with_observed_front_start_header_context": sum(
                p["has_observed_front_start"] for p in alt_parents
            ),
            "primary_parents_merged_in_sensitivity": sum(
                len(v) > 1 for v in alt_to_parent.values()
            ),
            "primary_parents_split_in_sensitivity": sum(len(v) > 1 for v in parent_to_alt.values()),
            "shots_with_changed_parent_shot_group": changed_shot_groups,
            "shots": len(shots),
            "right_censored_primary": sum(p["right_censored"] for p in parents),
            "left_censored_primary": sum(p["left_censored"] for p in parents),
        }
        match_rows.append(row)
        counts.update({k: v for k, v in row.items() if k != "match_id"})
    for f in streams.values():
        f.close()

    checks = []

    def check(label, condition):
        checks.append({"case": label, "passed": bool(condition)})
        if not condition:
            errors.append({"error": "GOLDEN_CASE", "case": label})

    def p(mid, idx):
        return golden[(mid, idx)]["parent_id"]

    def c(mid, idx):
        return golden[(mid, idx)]["chain_id"]

    check(
        "B02_failed_pass_is_opponent_handling",
        p(122839, 19) != p(122839, 20) == p(122839, 21)
        and p(122839, 21) != p(122839, 22) == p(122839, 23),
    )
    check(
        "B04_failed_dribble_needs_no_regain",
        p(122839, 1445) != p(122839, 1446) == p(122839, 1447) and c(122839, 1446) is None,
    )
    check(
        "B04_clearance_alone_not_new_handling",
        p(122839, 1447) == p(122839, 1448) == p(122839, 1449) and c(122839, 1448) is None,
    )
    check(
        "B01_clearance_second_ball_retains_parent",
        p(122932, 227) == p(122932, 228) == p(122932, 230) == p(122932, 231)
        and c(122932, 227) != c(122932, 231),
    )
    check(
        "B01_header_explicit_primary_boundary",
        p(122932, 231) != p(122932, 232) == p(122932, 233) and p(122932, 233) != p(122932, 234),
    )
    check(
        "B01_block_only_breaks_local",
        p(122932, 240) == p(122932, 241) == p(122932, 243)
        and c(122932, 241) is None
        and c(122932, 240) != c(122932, 243),
    )
    check(
        "B01_header_context_sensitivity_merges",
        golden[(122932, 231)]["sensitivity_parent_id"]
        == golden[(122932, 233)]["sensitivity_parent_id"]
        == golden[(122932, 235)]["sensitivity_parent_id"],
    )
    check("ALL_shot_conservation", counts["shots"] == 8069)
    summary = {
        "protocol_version": cfg["version"],
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "stage": "representation_before_anchors_features_tokens_mining",
        "counts": dict(counts),
        "end_reasons": dict(ends),
        "errors": errors,
        "golden_cases": checks,
        "passed": not errors,
        "limits": [
            "Event handling parents are not video-verified possession truth.",
            "Front-start counts are representation diagnostics, not frozen arrival denominators.",
            "Header-context sensitivity changes membership, not observed shot totals.",
            "No arrival/state/xG aggregation, feature dictionary, tokens or mining is completed by this stage.",
        ],
    }
    (output / "representation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "representation_match_rows.json").write_text(
        json.dumps(match_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "golden_case_assignments.json").write_text(
        json.dumps(
            [{"match_id": m, "index": i, **v} for (m, i), v in golden.items()], ensure_ascii=False
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    base = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--root", type=Path, default=base.parent / "IMPECT" / "IMPECT_DM_Candidate_2026-11-24"
    )
    parser.add_argument("--output", type=Path, default=base / "outputs" / "representation_v0_1")
    parser.add_argument("--config", type=Path, default=base / "configs" / "segmentation_v0_1.json")
    args = parser.parse_args()
    run(args.root, args.output, args.config)


if __name__ == "__main__":
    main()
