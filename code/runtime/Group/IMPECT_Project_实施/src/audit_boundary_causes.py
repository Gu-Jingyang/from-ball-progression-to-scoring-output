#!/usr/bin/env python3
"""Audit frozen development chain boundaries from raw evidence; never resegment.

All primary main-development observations remain in accounting. Original local
endings, episode truncation and token-field barriers are separate dimensions.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

HANDLING = {"PASS", "RECEPTION", "DRIBBLE", "SHOT", "GK_CATCH"}
TOUCH = {"INTERCEPTION", "LOOSE_BALL_REGAIN", "GROUND_DUEL", "BLOCK", "CLEARANCE", "GK_SAVE"}
INTERVENTION = {"BLOCK", "CLEARANCE", "GK_SAVE"}
RESTART = {"KICK_OFF", "THROW_IN", "FREE_KICK", "GOAL_KICK", "CORNER"}
DEAD = {"OUT", "OFFSIDE", "GOAL", "OWN_GOAL", "FINAL_WHISTLE"}
UNKNOWN_END = {
    "NO_VIDEO_RIGHT_CENSOR",
    "FILE_END_RIGHT_CENSOR",
    "FOUL_UNRESOLVED_END",
    "REFEREE_INTERRUPTION_UNRESOLVED",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def write_csv(path, values):
    if not values:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def elapsed(event):
    value = (event.get("gameTime") or {}).get("gameTimeInSec")
    return value - (10000 if event.get("periodId") == 2 else 0) if value is not None else None


def compact(event):
    if event is None:
        return None
    return {
        "event_id": event["id"],
        "index": event["index"],
        "period_id": event.get("periodId"),
        "raw_clock": event.get("gameTime"),
        "period_elapsed_s": elapsed(event),
        "action_type": event.get("actionType"),
        "action": event.get("action"),
        "squad_id": event.get("squadId"),
        "phase": event.get("phase"),
        "result": event.get("result"),
        "provider_sequence": event.get("sequenceIndex"),
    }


def restart(event):
    return (
        event.get("actionType") in RESTART
        or event.get("actionType") == "SHOT"
        and event.get("action") in {"PENALTY_KICK", "DIRECT_FREE_KICK"}
    )


def linked_teammate_regain(prev, event):
    if (
        not prev
        or prev.get("actionType") != "PASS"
        or event.get("actionType") != "LOOSE_BALL_REGAIN"
    ):
        return False
    receiver = (prev.get("pass") or {}).get("receiver") or {}
    if not (
        receiver.get("type") == "TEAMMATE"
        and receiver.get("playerId") == (event.get("player") or {}).get("id")
        and prev.get("squadId") == event.get("squadId")
        and prev.get("periodId") == event.get("periodId")
    ):
        return False
    p, q = (
        ((prev.get("end") or {}).get("coordinates") or {}),
        ((event.get("start") or {}).get("coordinates") or {}),
    )
    vals = [
        (prev.get("gameTime") or {}).get("gameTimeInSec"),
        (event.get("gameTime") or {}).get("gameTimeInSec"),
        prev.get("duration"),
    ]
    if not all(isinstance(v, (int, float)) for v in vals) or not all(
        axis in p and axis in q for axis in ["x", "y"]
    ):
        return False
    return all(Decimal(str(p[axis])) == Decimal(str(q[axis])) for axis in ["x", "y"]) and Decimal(
        str(vals[1])
    ) - Decimal(str(vals[0])) == Decimal(str(vals[2]))


def confirming_handler(events, pos):
    event, j = events[pos], pos
    while (
        j < len(events)
        and events[j].get("periodId") == event.get("periodId")
        and events[j].get("squadId") == event.get("squadId")
        and events[j].get("actionType") in TOUCH
    ):
        j += 1
    if (
        j < len(events)
        and events[j].get("periodId") == event.get("periodId")
        and events[j].get("squadId") == event.get("squadId")
        and events[j].get("actionType") in HANDLING
        and not restart(events[j])
    ):
        return events[j]
    return None


def first_terminator(events, last_pos, own, period):
    for i in range(last_pos + 1, len(events)):
        e = events[i]
        a, team = e.get("actionType"), e.get("squadId")
        if e.get("periodId") != period:
            return "PERIOD_CHANGE", e, None
        if a == "NO_VIDEO":
            return "NO_VIDEO_RIGHT_CENSOR", e, None
        if a == "FOUL":
            j = i + 1
            while j < len(events) and events[j].get("actionType") == "RED_CARD":
                j += 1
            resolved = j < len(events) and (
                restart(events[j]) or events[j].get("actionType") == "FINAL_WHISTLE"
            )
            return (
                "FOUL_CONFIRMED_STOP" if resolved else "FOUL_UNRESOLVED_END",
                e,
                events[j] if j < len(events) else None,
            )
        if a == "REFEREE_INTERCEPTION":
            return "REFEREE_INTERRUPTION_UNRESOLVED", e, None
        if a in DEAD:
            return a, e, None
        if restart(e):
            return "EXPLICIT_RESTART", e, None
        proof = confirming_handler(events, i) if a in TOUCH else None
        if team is not None and team != own and (a in HANDLING or proof is not None):
            return "OPPONENT_OBSERVED_HANDLING", e, proof
        if a in INTERVENTION or a in TOUCH and team != own:
            return "DISPUTED_TOUCH_OR_DEFENSIVE_INTERVENTION", e, None
        if a in {"INTERCEPTION", "LOOSE_BALL_REGAIN", "GROUND_DUEL"} and not linked_teammate_regain(
            events[i - 1] if i else None, e
        ):
            return "REGAIN_CONTACT", e, None
    return "FILE_END_RIGHT_CENSOR", None, None


def length_bin(n):
    return "0" if n == 0 else "1" if n == 1 else "2-3" if n <= 3 else "4-6" if n <= 6 else "7+"


def main():
    base = Path(__file__).resolve().parents[1]
    out = base / "outputs/boundary_cause_audit_v1"
    out.mkdir(parents=True, exist_ok=True)
    pre = base / "outputs/preprocessing_v1"
    rep = base / "outputs/representation_v0_1"
    raw = base.parent / "IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"
    split = read(base / "configs/match_split_v1.json")
    development = set(split["development"]["match_ids"])
    episodes = {
        r["episode_id"]: r
        for r in rows(pre / "episode_first_ft.jsonl.gz")
        if r["header_variant"] == "primary"
        and r["split"] == "development"
        and r["main_observation_eligible"]
    }
    transactions = [
        r
        for r in rows(pre / "token_transactions.jsonl.gz")
        if r["header_variant"] == "primary"
        and r["split"] == "development"
        and r["main_observation_eligible"]
    ]
    by_episode, by_match = defaultdict(list), defaultdict(list)
    for tx in transactions:
        by_episode[tx["episode_id"]].append(tx)
        by_match[tx["match_id"]].append(tx)
    team_names = {
        r["squad_id"]: r["team_name"]
        for r in rows(pre / "cluster_assignment_ledger.jsonl.gz")
        if r["split"] == "development" and r["header_variant"] == "primary"
    }
    wanted_chains = {r["chain_id"] for r in transactions if r["chain_id"] is not None}
    chains = {
        r["chain_id"]: r
        for r in rows(rep / "local_chain.jsonl.gz")
        if r["chain_id"] in wanted_chains
    }
    errors, checks = [], Counter()

    def check(condition, name, **detail):
        checks[name] += 1
        if not condition:
            errors.append({"check": name, **detail})

    check(len(episodes) == 16266, "main_observation_count")
    check(len(by_match) == 216 and set(by_match) == development, "development_matches")
    check(
        len({r["transaction_id"] for r in transactions}) == len(transactions),
        "unique_transaction_ids",
    )
    boundary_rows, episode_rows, evidence = [], [], []
    group_counts = defaultdict(Counter)
    raw_hashes, internal_scan_counts = {}, Counter()
    empty_action_sets, barrier_reasons, barrier_records = Counter(), Counter(), []
    for mid in sorted(by_match):
        path = raw / f"events_{mid}.json"
        raw_hashes[str(mid)] = sha(path)
        events = read(path)
        by_id = {e["id"]: e for e in events}
        check(
            all(e["index"] == i for i, e in enumerate(events)),
            "raw_indices_contiguous",
            match_id=mid,
        )
        for tx in by_match[mid]:
            eid, tid = tx["episode_id"], tx["transaction_id"]
            ep = episodes[eid]
            refs = {r["chain_id"]: r for r in ep["local_chain_refs"]}
            ref = refs.get(tx["chain_id"])
            n = tx["original_progression_count"]
            check(ref is not None, "real_local_intersection", transaction_id=tid)
            if ref is None:
                continue
            chain = chains[tx["chain_id"]]
            check(
                ref["event_ids"] == tx["intersection_event_ids"],
                "intersection_exact",
                transaction_id=tid,
            )
            check(
                chain["end_reason"] == tx["raw_chain_end_reason"] == ref["end_reason"],
                "raw_end_reason_exact",
                transaction_id=tid,
            )
            check(
                set(ref["event_ids"]).issubset(chain["event_ids"]),
                "intersection_subset_of_original",
                transaction_id=tid,
            )
            check(
                chain["ball_action_ids"],
                "original_chain_has_ball_action",
                chain_id=chain["chain_id"],
            )
            check(
                tx["local_window_observation_complete"] == ref["window_followup_complete"],
                "window_completeness_exact",
                transaction_id=tid,
            )
            expected_progression = [
                x for x in ref["event_ids"] if x in set(ep["progression_event_ids"])
            ]
            check(
                [int(x.rsplit(":E", 1)[1]) for x in tx["ordered_token_record_ids"]]
                == expected_progression,
                "token_actions_exact_original_order",
                transaction_id=tid,
            )
            check(
                n
                == len(tx["ordered_token_record_ids"])
                == len(tx["original_raw_indices"])
                == len(tx["period_elapsed_s"]),
                "count_time_identity",
                transaction_id=tid,
            )
            check(
                tx["known_token_count"] + tx["barrier_count"] == n,
                "known_plus_barrier_conservation",
                transaction_id=tid,
            )
            check(
                tx["common_eligible"]
                == bool(ref["window_followup_complete"] and tx["barrier_count"] == 0),
                "common_eligibility",
                transaction_id=tid,
            )
            c_first, c_last = by_id[chain["event_ids"][0]], by_id[chain["event_ids"][-1]]
            check(
                all(
                    by_id[x]["squadId"] == ep["squad_id"]
                    and by_id[x]["periodId"] == ep["period_id"]
                    for x in ref["event_ids"]
                ),
                "same_squad_period",
                transaction_id=tid,
            )
            # Audit the original open-chain interval, including unassigned context.
            for i in range(c_first["index"], c_last["index"] + 1):
                e, a = events[i], events[i]["actionType"]
                at_start, at_end = i == c_first["index"], i == c_last["index"]
                bad = (
                    e["periodId"] != chain["period_id"]
                    or a in DEAD | {"FOUL", "NO_VIDEO", "REFEREE_INTERCEPTION"}
                    or restart(e)
                    and not at_start
                    or a == "SHOT"
                    and not at_end
                    or a in INTERVENTION
                    or a in TOUCH | HANDLING
                    and e.get("squadId") != ep["squad_id"]
                    or a in {"INTERCEPTION", "LOOSE_BALL_REGAIN", "GROUND_DUEL"}
                    and not at_start
                    and not linked_teammate_regain(events[i - 1] if i else None, e)
                )
                internal_scan_counts[a] += 1
                check(
                    not bad,
                    "no_required_break_inside_original_chain",
                    chain_id=chain["chain_id"],
                    event_id=e["id"],
                    action_type=a,
                )
            if chain["end_reason"] == "SHOT":
                actual_reason, trigger, proof = "SHOT", c_last, None
                check(
                    c_last["actionType"] == "SHOT",
                    "shot_terminal_is_last_event",
                    chain_id=chain["chain_id"],
                )
            else:
                actual_reason, trigger, proof = first_terminator(
                    events, c_last["index"], ep["squad_id"], ep["period_id"]
                )
            check(
                actual_reason == chain["end_reason"],
                "first_raw_terminator_agrees",
                chain_id=chain["chain_id"],
                expected=chain["end_reason"],
                actual=actual_reason,
                trigger_event_id=trigger["id"] if trigger else None,
            )
            if n == 0:
                kinds = "+".join(sorted({by_id[x]["actionType"] for x in ref["event_ids"]}))
                empty_action_sets[kinds] += 1
            effective_reason = (
                chain["end_reason"]
                if ref["window_includes_chain_end"]
                else "EPISODE_EXCLUSIVE_WINDOW_STOP"
            )
            row = {
                "transaction_id": tid,
                "episode_id": eid,
                "chain_id": chain["chain_id"],
                "match_id": mid,
                "squad_id": ep["squad_id"],
                "team": team_names[ep["squad_id"]],
                "state": ep["state_at_first_ft"]["score_state"],
                "phase": ep["first_ft_phase"],
                "source": ep["first_ft_source"],
                "action_count": n,
                "length_bin": length_bin(n),
                "common_eligible": tx["common_eligible"],
                "raw_chain_end_reason": chain["end_reason"],
                "effective_window_end_reason": effective_reason,
                "trigger_action": trigger["actionType"] if trigger else "FILE_END",
                "trigger_event_id": trigger["id"] if trigger else None,
                "trigger_period_elapsed_s": elapsed(trigger) if trigger else None,
                "confirming_handler_event_id": proof["id"]
                if proof and proof.get("actionType") in HANDLING
                else None,
                "original_chain_action_count": sum(
                    by_id[x]["actionType"] in {"PASS", "DRIBBLE"} for x in chain["ball_action_ids"]
                ),
                "starts_at_ft_truncation": ref["window_start_truncated_at_anchor"],
                "window_includes_chain_end": ref["window_includes_chain_end"],
                "window_complete": tx["local_window_observation_complete"],
                "barrier_count": tx["barrier_count"],
                "known_token_count": tx["known_token_count"],
            }
            boundary_rows.append(row)
            evidence.append(
                {
                    **row,
                    "raw_original_start": compact(c_first),
                    "raw_original_last": compact(c_last),
                    "window_start": compact(by_id[ref["event_ids"][0]]),
                    "window_last": compact(by_id[ref["event_ids"][-1]]),
                    "terminating_event": compact(trigger),
                    "confirmation_or_foul_followup": compact(proof),
                    "parent_boundary_event_id": ep["parent_scope"]["boundary_event_id"],
                    "exclusive_stop_event_id": ep["exclusive_stop_event_id"],
                    "raw_progression_event_ids": expected_progression,
                    "original_local_event_ids": chain["event_ids"],
                }
            )
            for cohort in ["ALL_MAIN_LOCAL", "COMMON" if tx["common_eligible"] else "NOT_COMMON"]:
                dims = {
                    "overall": "ALL",
                    "team": row["team"],
                    "state": row["state"],
                    "phase": row["phase"],
                    "source": row["source"],
                    "end_reason": row["raw_chain_end_reason"],
                    "effective_end_reason": effective_reason,
                    "trigger_action": row["trigger_action"],
                    "length_bin": row["length_bin"],
                    "start_truncated_at_ft": str(row["starts_at_ft_truncation"]),
                    "barrier_present": str(tx["barrier_count"] > 0),
                }
                for dimension, value in dims.items():
                    c = group_counts[(cohort, dimension, value)]
                    c["chains"] += 1
                    c["empty"] += n == 0
                    c["one_action"] += n == 1
                    c["two_or_more"] += n >= 2
                    c["actions"] += n
                    c["actions_in_two_or_more"] += n if n >= 2 else 0
                    c["known_tokens"] += tx["known_token_count"]
                    c["barriers"] += tx["barrier_count"]
        print(
            json.dumps(
                {"match_completed": mid, "matches_processed": len(raw_hashes)}, ensure_ascii=False
            )
        ) if len(raw_hashes) % 72 == 0 else None
    for record in rows(pre / "token_ledger.jsonl.gz"):
        if record["episode_id"] not in episodes or not record["is_barrier"]:
            continue
        barrier_records.append(
            {
                "token_record_id": record["token_record_id"],
                "episode_id": record["episode_id"],
                "transaction_id": record["transaction_id"],
                "match_id": record["match_id"],
                "event_id": record["event_id"],
                "raw_index": record["raw_index"],
                "action_type": record["action_type"],
                "raw_action": record["raw_action"],
                "reasons": record["barrier_reasons"],
            }
        )
        barrier_reasons.update(record["barrier_reasons"])
    for eid, ep in episodes.items():
        txs = by_episode[eid]
        action_ids = [
            int(x.rsplit(":E", 1)[1]) for tx in txs for x in tx["ordered_token_record_ids"]
        ]
        check(
            sorted(action_ids) == sorted(ep["progression_event_ids"])
            and len(action_ids) == len(set(action_ids)),
            "episode_action_conservation",
            episode_id=eid,
        )
        check(
            len(txs) == len(ep["local_chain_refs"]),
            "one_transaction_per_local_intersection",
            episode_id=eid,
        )
        common = [tx for tx in txs if tx["common_eligible"]]
        episode_rows.append(
            {
                "episode_id": eid,
                "match_id": ep["match_id"],
                "squad_id": ep["squad_id"],
                "team": team_names[ep["squad_id"]],
                "state": ep["state_at_first_ft"]["score_state"],
                "phase": ep["first_ft_phase"],
                "source": ep["first_ft_source"],
                "local_count": len(txs),
                "common_local_count": len(common),
                "empty_local_count": sum(tx["original_progression_count"] == 0 for tx in txs),
                "single_local_count": sum(tx["original_progression_count"] == 1 for tx in txs),
                "action_count": len(ep["progression_event_ids"]),
                "actions_in_ge2_local": sum(
                    tx["original_progression_count"]
                    for tx in txs
                    if tx["original_progression_count"] >= 2
                ),
                "common_action_count": sum(tx["original_progression_count"] for tx in common),
                "raw_parent_end_reason": ep["parent_scope"]["end_reason"],
                "window_end_reason": ep["window_end_reason"],
                "exclusive_window_stop": ep["exclusive_stop_event_id"] is not None,
                "window_right_censored": ep["window_right_censored"],
            }
        )
    aggregates = []
    for (cohort, dimension, value), c in sorted(group_counts.items()):
        aggregates.append(
            {
                "cohort": cohort,
                "dimension": dimension,
                "value": value,
                **dict(c),
                "share_actions_in_two_or_more": c["actions_in_two_or_more"] / c["actions"]
                if c["actions"]
                else None,
            }
        )
    write_csv(out / "boundary_cause_by_dimension.csv", aggregates)
    write_csv(out / "transaction_boundary_ledger.csv", boundary_rows)
    write_csv(out / "episode_fragmentation_ledger.csv", episode_rows)
    with gzip.open(out / "raw_boundary_evidence.jsonl.gz", "wt", encoding="utf-8") as handle:
        for r in evidence:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    save(
        out / "semantic_barriers.json",
        {
            "counts_nonexclusive": dict(barrier_reasons),
            "records": barrier_records,
            "meaning": "Token-field obstacles do not create a new local chain or transaction.",
        },
    )
    common_rows = [r for r in boundary_rows if r["common_eligible"]]

    def summarize(items):
        actions = sum(r["action_count"] for r in items)
        return {
            "chains": len(items),
            "empty": sum(r["action_count"] == 0 for r in items),
            "one_action": sum(r["action_count"] == 1 for r in items),
            "two_or_more": sum(r["action_count"] >= 2 for r in items),
            "actions": actions,
            "actions_in_two_or_more": sum(
                r["action_count"] for r in items if r["action_count"] >= 2
            ),
            "end_reason_counts": dict(Counter(r["raw_chain_end_reason"] for r in items)),
            "effective_end_reason_counts": dict(
                Counter(r["effective_window_end_reason"] for r in items)
            ),
        }

    check(len(common_rows) == 16759, "common_denominator")
    check(
        summarize(common_rows)["empty"] == 694 and summarize(common_rows)["one_action"] == 5281,
        "common_short_counts",
    )
    check(summarize(common_rows)["actions"] == 70656, "common_action_denominator")
    sources = [
        base / "configs/segmentation_v0_1.json",
        base / "configs/sample_policy_v1.json",
        base / "configs/match_split_v1.json",
        pre / "episode_first_ft.jsonl.gz",
        pre / "token_transactions.jsonl.gz",
        pre / "token_ledger.jsonl.gz",
        rep / "local_chain.jsonl.gz",
        rep / "event_assignment.jsonl.gz",
        rep / "parent_attack.jsonl.gz",
        pre / "preprocessing_freeze_v1.json",
    ]
    summary = {
        "version": "boundary_cause_audit_v1",
        "date": "2026-11-25",
        "status": "NUMERICAL_CHECKS_PASS_PENDING_SEMANTIC_REVIEW"
        if not errors
        else "REQUIRES_INVESTIGATION",
        "scope": "primary main development only; raw216 match files; no validation analysis or mining",
        "main_observations": len(episodes),
        "development_matches": len(development),
        "all_main_local": summarize(boundary_rows),
        "common": summarize(common_rows),
        "not_common": summarize([r for r in boundary_rows if not r["common_eligible"]]),
        "episode_local_count_distribution": dict(
            sorted(Counter(r["local_count"] for r in episode_rows).items())
        ),
        "episodes_with_multiple_locals": sum(r["local_count"] > 1 for r in episode_rows),
        "episodes_without_common_chain": sum(r["common_local_count"] == 0 for r in episode_rows),
        "window_exclusive_stops": sum(r["exclusive_window_stop"] for r in episode_rows),
        "window_right_censored": sum(r["window_right_censored"] for r in episode_rows),
        "empty_intersection_action_sets": dict(empty_action_sets),
        "semantic_barrier_action_count": len(barrier_records),
        "semantic_barrier_reasons_nonexclusive": dict(barrier_reasons),
        "checks": sum(checks.values()),
        "check_counts": dict(checks),
        "error_count": len(errors),
        "errors": errors,
        "source_sha256": {str(p.relative_to(base)): sha(p) for p in sources},
        "raw_match_file_sha256": raw_hashes,
        "script_sha256": sha(Path(__file__).resolve()),
        "limits": [
            "Original boundary semantics are operational definitions, not video possession truth.",
            "Short and empty chains alone do not establish oversegmentation.",
            "No production inputs or segmentation rules are changed by this audit.",
            "Final revision decision requires the separately reviewed raw cases and independent counts.",
        ],
    }
    save(out / "boundary_cause_summary.json", summary)
    print(
        json.dumps(
            {
                "checks": summary["checks"],
                "errors": len(errors),
                "all_main_local": summary["all_main_local"],
                "common": summary["common"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
