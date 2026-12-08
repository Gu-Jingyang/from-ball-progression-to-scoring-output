# Resolve portable paths before importing local analysis modules.
# ruff: noqa: E402
# PORTABLE_RUNTIME_ROOT_V1
from pathlib import Path as _PortablePath


def _portable_runtime_root():
    for _candidate in _PortablePath(__file__).resolve().parents:
        if (_candidate / "Group/IMPECT_Project_实施").is_dir() and (_candidate / "output").is_dir():
            return _candidate
    raise FileNotFoundError("Cannot find packaged code/runtime containing Group and output")


_PORTABLE_RUNTIME_ROOT_TEXT = str(_portable_runtime_root())
from pathlib import Path
import json
import gzip
import csv
import collections
import statistics
import hashlib
import html

B = Path(_PORTABLE_RUNTIME_ROOT_TEXT)
P = B / "Group/IMPECT_Project_实施/outputs"
R = B / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"
OUTPUT_DIR = Path(__file__).parent
A = B / "output/outcome_causal_audit_2026-11-26"


def jl(p):
    with gzip.open(p, "rt") as f:
        for item_record in f:
            yield json.loads(item_record)


def save(name, obj):
    (OUTPUT_DIR / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def table(name, rows):
    save(name + ".json", rows)
    with (OUTPUT_DIR / (name + ".csv")).open("w") as f:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


patterns = json.loads(
    (P / "joint_pattern_freeze_v2/evidence/display_pattern_registry.json").read_text()
)["patterns"]
registry = {p["pattern_id"]: p for p in patterns}
outcomes = {
    e["episode_id"]: e
    for e in jl(A / "style_preshot_v2_outcomes/style_outcome_episode_ledger.jsonl.gz")
}
episodes = {
    e["episode_id"]: e
    for e in jl(P / "preprocessing_v1/episode_first_ft.jsonl.gz")
    if e["representation_variant"] == "primary" and e["main_observation_eligible"]
}
arrivals = {
    e["episode_id"]: e for e in jl(P / "opportunity_state_v1/all_main_arrival_portraits.jsonl.gz")
}
labels = {
    e["episode_id"]: e
    for e in jl(
        B
        / "output/football_value_redesign_2026-11-26/style_preshot_v2/episode_assignments.jsonl.gz"
    )
}
shots = {s["shot_id"]: s for s in jl(P / "analysis_join_v0_1/shot_outcome.jsonl.gz")}
teams = {
    t["squad_id"]: t["team_name"]
    for t in json.loads((A / "team_season_decomposition.json").read_text())
}
assert set(outcomes) == set(episodes) == set(labels) == set(arrivals)
groups = ["C0", "C1", "C2", "SINGLE", "NO_PAIR", "ARRIVAL_SHOT", "OTHER_UNASSIGNED"]
earliest, rawcounts = {}, collections.Counter()
rawtiming = collections.defaultdict(collections.Counter)
rawsets = collections.defaultdict(lambda: collections.defaultdict(set))
for c in jl(P / "opportunity_state_v1/first_completion_opportunity_ledger.jsonl.gz"):
    assert c["pattern_id"] in registry and c["episode_id"] in outcomes
    key = (c["episode_id"], c["pattern_id"])
    rawcounts[c["pattern_id"]] += 1
    fs = outcomes[c["episode_id"]]["first_shot_id"]
    fi = shots[fs]["index"] if fs is not None else None
    rel = (
        "NO_OBSERVED_FIRST_SHOT"
        if fi is None
        else ("BEFORE_FIRST_SHOT" if c["completion_raw_index"] < fi else "AT_OR_AFTER_FIRST_SHOT")
    )
    rawtiming[c["pattern_id"]][rel] += 1
    for k in ["chain_id", "parent_id", "match_id"]:
        rawsets[c["pattern_id"]][k].add(c[k])
    if key not in earliest or c["completion_raw_index"] < earliest[key]["completion_raw_index"]:
        earliest[key] = c

presence = collections.defaultdict(dict)
link_ledger = []
timing = collections.defaultdict(collections.Counter)
for (eid, pid), c in earliest.items():
    o = outcomes[eid]
    fs = o["first_shot_id"]
    fi = shots[fs]["index"] if fs is not None else None
    pre = fi is None or c["completion_raw_index"] < fi
    rel = (
        "NO_OBSERVED_FIRST_SHOT"
        if fi is None
        else ("BEFORE_FIRST_SHOT" if pre else "AT_OR_AFTER_FIRST_SHOT")
    )
    timing[pid][rel] += 1
    if pre:
        presence[pid][eid] = c
    link_ledger.append(
        {
            "episode_id": eid,
            "pattern_id": pid,
            "split": o["split"],
            "squad_id": o["squad_id"],
            "style_group": o["style_group"],
            "first_completion_event_id": c["completion_event_id"],
            "first_completion_index": c["completion_raw_index"],
            "first_shot_id": fs,
            "first_shot_index": fi,
            "timing_relation": rel,
            "valid_for_first_shot_profile": pre,
            "first_shot_assessable": o["first_shot_assessable"],
            "first_shot_np": o["first_shot_np"] if pre and o["first_shot_assessable"] else None,
            "first_shot_npxg": o["first_shot_npxg"] if pre and o["first_shot_assessable"] else None,
            "chain_id": c["chain_id"],
            "parent_id": c["parent_id"],
        }
    )
with gzip.open(OUTPUT_DIR / "all48_episode_preshot_link_ledger.jsonl.gz", "wt") as f:
    for r in link_ledger:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
audit = []
for p in patterns:
    pid = p["pattern_id"]
    t = timing[pid]
    rt = rawtiming[pid]
    audit.append(
        {
            "pattern_id": pid,
            "method": p["method"],
            "representation": p["representation"],
            "interpretation_class": p["interpretation_class"],
            "all_completion_records": rawcounts[pid],
            "unique_chain_count_all": len(rawsets[pid]["chain_id"]),
            "unique_parent_count_all": len(rawsets[pid]["parent_id"]),
            "unique_match_count_all": len(rawsets[pid]["match_id"]),
            "episode_pattern_pairs_all": sum(t.values()),
            "valid_preshot_episode_pairs": len(presence[pid]),
            "first_completion_before_first_shot": t["BEFORE_FIRST_SHOT"],
            "first_completion_at_or_after_first_shot_excluded": t["AT_OR_AFTER_FIRST_SHOT"],
            "no_observed_first_shot_pairs": t["NO_OBSERVED_FIRST_SHOT"],
            "all_records_after_first_shot": rt["AT_OR_AFTER_FIRST_SHOT"],
        }
    )
table("all48_first_shot_timing_audit", audit)


def metrics(eids):
    oo = [outcomes[e] for e in eids]
    known = [o for o in oo if o["first_shot_assessable"]]
    count = sum(o["first_shot_np"] for o in known)
    xg = sum(o["first_shot_npxg"] for o in known)
    return {
        "episodes": len(oo),
        "matches": len({o["match_id"] for o in oo}),
        "parents": len({o["parent_id"] for o in oo}),
        "first_shot_assessable": len(known),
        "first_shot_unknown": len(oo) - len(known),
        "first_np_shots": count,
        "first_npxg": xg,
        "first_np_goals": sum(o["first_shot_np_goal"] for o in known),
        "first_np_shots_per100": 100 * count / len(known) if known else None,
        "first_npxg_per100": 100 * xg / len(known) if known else None,
        "first_xg_per_np_shot": xg / count if count else None,
    }


buckets = collections.defaultdict(set)
for eid, o in outcomes.items():
    for tm in ["league", str(o["squad_id"])]:
        for sp in ["season", o["split"]]:
            buckets[tm, sp, o["style_group"]].add(eid)
rows = []
for p in patterns:
    pid = p["pattern_id"]
    pp = set(presence[pid])
    for tm in ["league", "41", "432"]:
        for sp in ["development", "validation", "season"]:
            for g in groups:
                base = buckets[tm, sp, g]
                present = base & pp
                absent = base - pp
                mp = metrics(present)
                ma = metrics(absent)
                rows.append(
                    {
                        "pattern_id": pid,
                        "method": p["method"],
                        "representation": p["representation"],
                        "interpretation_class": p["interpretation_class"],
                        "token_strings": " → ".join(p["token_strings"])
                        if p["method"] == "prefixspan"
                        else " + ".join(p["token_strings"]),
                        "squad_id": tm,
                        "team_name": "league" if tm == "league" else teams[int(tm)],
                        "split": sp,
                        "style_group": g,
                        "all_style_episodes": len(base),
                        "pattern_preshot_episode_share": len(present) / len(base) if base else None,
                        **{"present_" + k: v for k, v in mp.items()},
                        **{"absent_" + k: v for k, v in ma.items()},
                        "descriptive_shot_rate_difference_pp": mp["first_np_shots_per100"]
                        - ma["first_np_shots_per100"]
                        if present
                        and absent
                        and mp["first_np_shots_per100"] is not None
                        and ma["first_np_shots_per100"] is not None
                        else None,
                        "descriptive_xg_per100_difference": mp["first_npxg_per100"]
                        - ma["first_npxg_per100"]
                        if present
                        and absent
                        and mp["first_npxg_per100"] is not None
                        and ma["first_npxg_per100"] is not None
                        else None,
                    }
                )
table("all48_pattern_by_style_first_shot", rows)
coverage = []
for tm in ["league", "41", "432"]:
    for sp in ["development", "validation", "season"]:
        for g in groups:
            ss = buckets[tm, sp, g]
            union = set().union(*(set(v) & ss for v in presence.values()))
            coverage.append(
                {
                    "squad_id": tm,
                    "split": sp,
                    "style_group": g,
                    **metrics(ss),
                    "at_least_one_frozen48_before_first_shot_episodes": len(union),
                    "no_frozen48_before_first_shot_episodes": len(ss - union),
                    "covered_share": len(union) / len(ss) if ss else None,
                }
            )
table("all_population_coverage", coverage)

# Load the unmodified action ledger after timing and full-pattern reporting rules have been applied.
actions = collections.defaultdict(list)
for a in jl(P / "preprocessing_v1/behavior_action_ledger.jsonl.gz"):
    if a["episode_id"] in outcomes:
        actions[a["episode_id"]].append(a)
for aa in actions.values():
    aa.sort(key=lambda a: a["index"])
rawcache = {}


def rawmatch(mid):
    if mid not in rawcache:
        rawcache[mid] = json.loads((R / f"events_{mid}.json").read_text())
    return rawcache[mid]


def rawsimple(e):
    return {
        "event_id": e["id"],
        "index": e["index"],
        "squad_id": e.get("squadId"),
        "player_id": (e.get("player") or {}).get("id"),
        "action_type": e.get("actionType"),
        "action": e.get("action"),
        "period": e.get("periodId"),
        "game_time": e.get("gameTime"),
        "start": e.get("start"),
        "end": e.get("end"),
        "body": e.get("bodyPart"),
        "result": e.get("result"),
        "phase": e.get("phase"),
    }


mechanisms = json.loads((OUTPUT_DIR / "protocol_before_analysis.json").read_text())[
    "mechanisms_selected_without_xg"
]
mechanism_rows = []
cases = []
for mm in mechanisms:
    pid = mm["pattern_id"]
    for tm in ["league", "41", "432"]:
        for g in groups:
            r = next(
                r
                for r in rows
                if r["pattern_id"] == pid
                and r["squad_id"] == tm
                and r["split"] == "season"
                and r["style_group"] == g
            )
            mechanism_rows.append({"mechanism": mm["mechanism"], **r})
    for sid in [41, 432]:
        ee = [
            eid
            for eid in presence[pid]
            if outcomes[eid]["squad_id"] == sid and outcomes[eid]["first_shot_assessable"]
        ]
        for wanted in ["FIRST_NP_SHOT", "COMPLETE_NO_SHOT"]:
            eligible = (
                [eid for eid in ee if outcomes[eid]["first_shot_np"]]
                if wanted == "FIRST_NP_SHOT"
                else [
                    eid
                    for eid in ee
                    if outcomes[eid]["first_shot_id"] is None and outcomes[eid]["complete"]
                ]
            )
            if not eligible:
                continue
            med = statistics.median(labels[eid]["action_count"] for eid in eligible)
            eid = min(
                eligible,
                key=lambda e: (
                    abs(labels[e]["action_count"] - med),
                    outcomes[e]["match_id"],
                    presence[pid][e]["completion_raw_index"],
                ),
            )
            o = outcomes[eid]
            ep = episodes[eid]
            c = presence[pid][eid]
            fs = o["first_shot_id"]
            fi = shots[fs]["index"] if fs else None
            pre = [a for a in actions[eid] if fi is None or a["index"] < fi]
            end = fi if fi is not None else ep["window_context_end_index"]
            rr = [e for e in rawmatch(o["match_id"]) if ep["first_ft_index"] <= e["index"] <= end]
            raw_by = {e["index"]: e for e in rr}
            matched = [raw_by[i] for i in c["matched_raw_index_tuple"]]
            assert all(e["squadId"] == sid for e in matched)
            assert all(e["actionType"] in ["PASS", "DRIBBLE"] for e in matched)
            assert [e["id"] for e in matched][-1] == c["completion_event_id"]
            if fi is not None:
                assert c["completion_raw_index"] < fi
            case = {
                "mechanism": mm["mechanism"],
                "pattern_id": pid,
                "type": wanted,
                "selection_stratum_candidates": len(eligible),
                "selection_median_preshot_action_count": med,
                "episode_id": eid,
                "match_id": o["match_id"],
                "team": teams[sid],
                "squad_id": sid,
                "split": o["split"],
                "opponent": teams[c["state"]["opponent_id"]],
                "opponent_id": c["state"]["opponent_id"],
                "score_at_completion_difference": c["state"]["score_difference"],
                "score_state": c["state"]["score_state"],
                "completion_minute": c["state"]["regulation_clock_s"] / 60,
                "arrival_state": arrivals[eid]["state"],
                "style_group": o["style_group"],
                "action_count": labels[eid]["action_count"],
                "matched_raw_indices": c["matched_raw_index_tuple"],
                "matched_raw_actions": [rawsimple(e) for e in matched],
                "pre_first_shot_behavior_actions": [
                    {
                        "event_id": a["event_id"],
                        "index": a["index"],
                        "action_type": a["action_type"],
                        "raw_action": a["raw_action"],
                        "form": a["form"],
                        "geometry": a["geometry"],
                        "start": a["start"],
                        "end": a["end"],
                        "chain_id": a["chain_id"],
                        "reception_status": a["pass_contact_link"]["status"]
                        if a.get("pass_contact_link")
                        else None,
                    }
                    for a in pre
                ],
                "first_shot": shots[fs] if fs else None,
                "first_shot_np_goal": o["first_shot_np_goal"] if fs else None,
                "window_end_reason": ep["window_end_reason"],
                "raw_context_events": [rawsimple(e) for e in rr],
                "boundary_event_excluded_from_episode": next(
                    (
                        rawsimple(e)
                        for e in rawmatch(o["match_id"])
                        if e["index"] == ep["parent_scope"].get("boundary_index")
                    ),
                    None,
                ),
                "raw_events_checked": len(rr),
                "all_matched_actions_verified": True,
            }
            cases.append(case)
table("three_mechanism_by_style", mechanism_rows)
save("representative_and_counterexample_cases.json", cases)

# Diagnose actual preceding supply for the two teams' C1 and C2 first nonpenalty shots.
supply = []
for eid, o in outcomes.items():
    if (
        o["squad_id"] not in [41, 432]
        or o["style_group"] not in ["C1", "C2"]
        or not o["first_shot_np"]
    ):
        continue
    s = shots[o["first_shot_id"]]
    fi = s["index"]
    ep = episodes[eid]
    chain = next(
        (c["chain_id"] for c in ep["local_chain_refs"] if s["shot_id"] in c["shot_ids"]), None
    )
    aa = [a for a in actions[eid] if a["index"] < fi and a["chain_id"] == chain]
    pa = [a for a in aa if a["action_type"] == "PASS"]
    la = aa[-1] if aa else None
    lp = pa[-1] if pa else None
    raw = next(e for e in rawmatch(o["match_id"]) if e["id"] == s["shot_id"])
    assert raw["actionType"] == "SHOT"
    link = lp.get("pass_contact_link") if lp else None
    foot = s["body_part_raw"] in ["FOOT", "FOOT_LEFT", "FOOT_RIGHT", "FOOT_HIGH"] or (
        s["body_part_raw"] is None and s.get("body_part_extended_raw") == "FOOT"
    )
    box = s["start_raw_and_adjusted"]["pitchPosition"] == "OPPONENT_BOX"
    supply.append(
        {
            "episode_id": eid,
            "match_id": o["match_id"],
            "squad_id": o["squad_id"],
            "style_group": o["style_group"],
            "shot_id": s["shot_id"],
            "shot_index": fi,
            "xg": s["xg_pre_shot"],
            "goal": o["first_shot_np_goal"],
            "box_shot": box,
            "foot_shot": foot,
            "box_foot_shot": box and foot,
            "shot_distance_m": s["shot_raw"]["distance"],
            "shot_lane": s["start_raw_and_adjusted"].get("lane"),
            "shot_body_raw": s["body_part_raw"],
            "shot_local_chain": chain,
            "last_behavior_event_id": la["event_id"] if la else None,
            "last_behavior_form": la["form"] if la else "NO_RECORDED_SAME_CHAIN_BEHAVIOR",
            "last_same_chain_pass_id": lp["event_id"] if lp else None,
            "last_same_chain_pass_form": lp["form"] if lp else "NO_RECORDED_SAME_CHAIN_PASS",
            "last_same_chain_pass_raw_action": lp["raw_action"]
            if lp
            else "NO_RECORDED_SAME_CHAIN_PASS",
            "last_same_chain_pass_detail": lp["raw_action"]
            if lp and lp["form"] == "cross"
            else (lp["form"] if lp else "NO_RECORDED_SAME_CHAIN_PASS"),
            "last_pass_reception_status": link["status"] if link else "NO_PASS_OR_NO_LINK",
            "last_pass_receiver_is_shooter": link["receiver_id"] == s["player_id"]
            if link and link.get("receiver_id") is not None
            else None,
            "last_pass_start_zone": lp["start_zone"] if lp else None,
            "last_pass_end_zone": lp["end_zone"] if lp else None,
            "last_pass_start_lane": lp["start_lane"] if lp else None,
            "last_pass_end_lane": lp["end_lane"] if lp else None,
            "last_pass_to_shot_raw_index_gap": fi - lp["index"] if lp else None,
            "same_chain_behavior_count_after_last_pass": sum(a["index"] > lp["index"] for a in aa)
            if lp
            else None,
            "last_pass_onset_seconds": lp["raw_time"] if lp else None,
        }
    )
table("first_shot_last_supply_event_ledger", supply)
summary_supply = []
for sid in [41, 432]:
    for g in ["C1", "C2"]:
        ss = [r for r in supply if r["squad_id"] == sid and r["style_group"] == g]
        for form in sorted({r["last_same_chain_pass_detail"] for r in ss}):
            fs = [r for r in ss if r["last_same_chain_pass_detail"] == form]
            summary_supply.append(
                {
                    "squad_id": sid,
                    "team_name": teams[sid],
                    "style_group": g,
                    "last_same_chain_pass_detail": form,
                    "all_first_np_shots": len(ss),
                    "first_np_shots": len(fs),
                    "share_first_np_shots": len(fs) / len(ss),
                    "box_shots": sum(r["box_shot"] for r in fs),
                    "foot_shots": sum(r["foot_shot"] for r in fs),
                    "box_foot_shots": sum(r["box_foot_shot"] for r in fs),
                    "first_npxg": sum(r["xg"] for r in fs),
                    "verified_reception": sum(
                        r["last_pass_reception_status"] == "VERIFIED_TEAMMATE_RECEPTION" for r in fs
                    ),
                    "receiver_shooter_agreement": sum(
                        r["last_pass_receiver_is_shooter"] is True for r in fs
                    ),
                    "receiver_shooter_unknown": sum(
                        r["last_pass_receiver_is_shooter"] is None for r in fs
                    ),
                }
            )
table("first_shot_last_supply_summary", summary_supply)

# Explicitly appended mechanism audit: observed low/high cross exposure in every C2 entry,
# including no-shot entries. This is a realized-process phenotype, not a causal treatment.
cross_ledger = []
supply_by = {r["episode_id"]: r for r in supply}
for eid, o in outcomes.items():
    if o["style_group"] != "C2":
        continue
    fi = shots[o["first_shot_id"]]["index"] if o["first_shot_id"] is not None else None
    aa = [a for a in actions[eid] if fi is None or a["index"] < fi]
    cc = [a for a in aa if a["form"] == "cross"]
    low = [a for a in cc if a["raw_action"] == "LOW_CROSS"]
    high = [a for a in cc if a["raw_action"] == "HIGH_CROSS"]
    cg = (
        "BOTH"
        if low and high
        else ("LOW_ONLY" if low else ("HIGH_ONLY" if high else "NEITHER_RECORDED"))
    )
    ss = shots[o["first_shot_id"]] if o["first_shot_np"] else None
    foot = ss is not None and (
        ss["body_part_raw"] in ["FOOT", "FOOT_LEFT", "FOOT_RIGHT", "FOOT_HIGH"]
        or (ss["body_part_raw"] is None and ss.get("body_part_extended_raw") == "FOOT")
    )
    box = ss is not None and ss["start_raw_and_adjusted"]["pitchPosition"] == "OPPONENT_BOX"
    cross_ledger.append(
        {
            "episode_id": eid,
            "match_id": o["match_id"],
            "squad_id": o["squad_id"],
            "split": o["split"],
            "observed_preshot_cross_group": cg,
            "observed_low_cross_count": len(low),
            "observed_high_cross_count": len(high),
            "observed_other_cross_raw_action_count": len(cc) - len(low) - len(high),
            "observed_cross_passes": len(cc),
            "verified_cross_receptions": sum(
                a["pass_contact_link"]["status"] == "VERIFIED_TEAMMATE_RECEPTION"
                for a in cc
                if a.get("pass_contact_link")
            ),
            "unknown_cross_receptions": sum(
                a["pass_contact_link"]["status"].startswith("UNKNOWN")
                for a in cc
                if a.get("pass_contact_link")
            ),
            "first_shot_assessable": o["first_shot_assessable"],
            "complete": o["complete"],
            "first_shot_id": o["first_shot_id"],
            "first_shot_np": o["first_shot_np"] if o["first_shot_assessable"] else None,
            "first_shot_npxg": o["first_shot_npxg"] if o["first_shot_assessable"] else None,
            "first_np_box_foot_shot": box and foot if o["first_shot_assessable"] else None,
        }
    )
with gzip.open(OUTPUT_DIR / "C2_cross_type_all_entry_ledger.jsonl.gz", "wt") as f:
    for r in cross_ledger:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
cross_rows = []
for tm in ["league", "41", "432"]:
    for sp in ["development", "validation", "season"]:
        for cg in ["LOW_ONLY", "HIGH_ONLY", "BOTH", "NEITHER_RECORDED"]:
            rr = [
                r
                for r in cross_ledger
                if (tm == "league" or r["squad_id"] == int(tm))
                and (sp == "season" or sp == r["split"])
                and r["observed_preshot_cross_group"] == cg
            ]
            known = [r for r in rr if r["first_shot_assessable"]]
            n = len(known)
            cross_rows.append(
                {
                    "squad_id": tm,
                    "team_name": "league" if tm == "league" else teams[int(tm)],
                    "split": sp,
                    "observed_preshot_cross_group": cg,
                    "entries": len(rr),
                    "complete_entries": sum(r["complete"] for r in rr),
                    "assessable_entries": n,
                    "unknown_first_shot_entries": len(rr) - n,
                    "first_np_shots": sum(r["first_shot_np"] for r in known),
                    "first_npxg": sum(r["first_shot_npxg"] for r in known),
                    "first_np_box_foot_shots": sum(r["first_np_box_foot_shot"] for r in known),
                    "first_np_shots_per100_assessable": 100
                    * sum(r["first_shot_np"] for r in known)
                    / n
                    if n
                    else None,
                    "first_npxg_per100_assessable": 100
                    * sum(r["first_shot_npxg"] for r in known)
                    / n
                    if n
                    else None,
                    "box_foot_first_shots_per100_assessable": 100
                    * sum(r["first_np_box_foot_shot"] for r in known)
                    / n
                    if n
                    else None,
                    "observed_cross_passes": sum(r["observed_cross_passes"] for r in rr),
                    "verified_cross_receptions": sum(r["verified_cross_receptions"] for r in rr),
                    "unknown_cross_receptions": sum(r["unknown_cross_receptions"] for r in rr),
                    "other_cross_raw_action_events": sum(
                        r["observed_other_cross_raw_action_count"] for r in rr
                    ),
                }
            )
table("C2_cross_type_all_entry_profile", cross_rows)

shape = []
for mm in mechanisms:
    pid = mm["pattern_id"]
    for tm in ["league", "41", "432"]:
        cs = [
            c
            for eid, c in presence[pid].items()
            if tm == "league" or outcomes[eid]["squad_id"] == int(tm)
        ]
        matched_carry = []
        matched_pass = []
        for c in cs:
            byidx = {a["index"]: a for a in actions[c["episode_id"]]}
            for idx in c["matched_raw_index_tuple"]:
                a = byidx[idx]
                (matched_carry if a["action_type"] == "DRIBBLE" else matched_pass).append(a)
        shape.append(
            {
                "mechanism": mm["mechanism"],
                "pattern_id": pid,
                "squad_id": tm,
                "preshot_episode_matches": len(cs),
                "matched_carries": len(matched_carry),
                "carry_displacement_median_m": statistics.median(
                    a["geometry"]["displacement"] for a in matched_carry
                )
                if matched_carry
                else None,
                "carry_below1m": sum(a["geometry"]["displacement"] < 1 for a in matched_carry),
                "carry_below3m": sum(a["geometry"]["displacement"] < 3 for a in matched_carry),
                "carry_dx_atleast3m": sum(float(a["geometry"]["dx"]) >= 3 for a in matched_carry),
                "matched_passes": len(matched_pass),
                "pass_dx_median_m": statistics.median(
                    float(a["geometry"]["dx"]) for a in matched_pass
                )
                if matched_pass
                else None,
            }
        )
table("three_mechanism_matched_movement_audit", shape)

# Additional C2 LOW_ONLY cases after aggregate mechanism audit, selected without xG sorting.
cross_cases = []
for sid in [41, 432]:
    for typ in ["FIRST_NP_SHOT", "COMPLETE_NO_SHOT"]:
        ee = [
            r["episode_id"]
            for r in cross_ledger
            if r["squad_id"] == sid
            and r["observed_preshot_cross_group"] == "LOW_ONLY"
            and (
                (r["first_shot_np"] is True)
                if typ == "FIRST_NP_SHOT"
                else (r["first_shot_id"] is None and r["complete"])
            )
        ]
        if not ee:
            continue
        med = statistics.median(labels[e]["action_count"] for e in ee)
        eid = min(
            ee,
            key=lambda e: (
                abs(labels[e]["action_count"] - med),
                outcomes[e]["match_id"],
                episodes[e]["first_ft_index"],
            ),
        )
        o = outcomes[eid]
        ep = episodes[eid]
        s = shots[o["first_shot_id"]] if o["first_shot_id"] else None
        end = s["index"] if s else ep["window_context_end_index"]
        rr = [e for e in rawmatch(o["match_id"]) if ep["first_ft_index"] <= e["index"] <= end]
        cross_cases.append(
            {
                "episode_id": eid,
                "squad_id": sid,
                "team_name": teams[sid],
                "match_id": o["match_id"],
                "split": o["split"],
                "opponent": teams[ep["state_at_first_ft"]["opponent_id"]],
                "arrival_state": arrivals[eid]["state"],
                "first_ft_event_id": ep["first_ft_event_id"],
                "case_type": typ,
                "selection_candidates": len(ee),
                "selection_median_action_count": med,
                "action_count": labels[eid]["action_count"],
                "raw_context_events": [rawsimple(e) for e in rr],
                "first_shot": s,
                "window_end_reason": ep["window_end_reason"],
                "boundary_event_excluded_from_episode": next(
                    (
                        rawsimple(e)
                        for e in rawmatch(o["match_id"])
                        if e["index"] == ep["parent_scope"].get("boundary_index")
                    ),
                    None,
                ),
                "low_cross_passes": [
                    {
                        "event_id": a["event_id"],
                        "index": a["index"],
                        "start": a["start"],
                        "end": a["end"],
                        "pass_contact_link": a.get("pass_contact_link"),
                    }
                    for a in actions[eid]
                    if a["raw_action"] == "LOW_CROSS" and (s is None or a["index"] < s["index"])
                ],
            }
        )
save("C2_low_cross_mechanism_casecards.json", cross_cases)

assert sum(
    r["entries"] for r in cross_rows if r["squad_id"] == "league" and r["split"] == "season"
) == sum(o["style_group"] == "C2" for o in outcomes.values())
for sid in ["league", "41", "432"]:
    rs = [r for r in cross_rows if r["squad_id"] == sid and r["split"] == "season"]
    es = [
        o
        for o in outcomes.values()
        if o["style_group"] == "C2" and (sid == "league" or str(o["squad_id"]) == sid)
    ]
    assert sum(r["first_np_shots"] for r in rs) == sum(
        o["first_shot_np"] for o in es if o["first_shot_assessable"]
    )
    assert (
        abs(
            sum(r["first_npxg"] for r in rs)
            - sum(o["first_shot_npxg"] for o in es if o["first_shot_assessable"])
        )
        < 1e-9
    )
assert len(registry) == 48 and len(rows) == 48 * 3 * 3 * 7
assert all(c["all_matched_actions_verified"] for c in cases)
save(
    "acceptance_checks.json",
    {
        "all48_retained": True,
        "all23102_episodes_retained": len(outcomes) == 23102,
        "all48_style_split_cells": len(rows),
        "C2_four_groups_partition_and_first_shot_conservation": True,
        "case_raw_ids_indices_and_own_team_verified": True,
        "no_post_first_shot_pattern_used_for_first_shot_profile": True,
        "all48_unordered_ordered_interpretations_preserved": True,
        "empty_rates_null_unknown_not_zero": True,
        "frozen_assets_read_only": True,
    },
)

summary = {
    "protocol": "protocol_before_analysis.json",
    "all_population": len(outcomes),
    "unique_patterns": len(patterns),
    "all48_episode_pattern_pairs": len(link_ledger),
    "episode_pattern_pairs_earliest_at_or_after_first_shot_excluded": sum(
        r["first_completion_at_or_after_first_shot_excluded"] for r in audit
    ),
    "valid_episode_pattern_pairs": sum(r["valid_preshot_episode_pairs"] for r in audit),
    "all48_by_style_rows": len(rows),
    "coverage_rows": len(coverage),
    "mechanism_patterns": mechanisms,
    "raw_verified_cases": len(cases),
    "raw_verified_case_matches": len({c["match_id"] for c in cases}),
    "first_shot_supply_audit_count": len(supply),
    "C2_all_entry_cross_type_audit_count": len(cross_ledger),
    "C2_additional_low_cross_casecards": len(cross_cases),
    "raw_matches_read": len(rawcache),
    "source_hashes": {
        str(p.relative_to(B)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            P / "joint_pattern_freeze_v2/evidence/display_pattern_registry.json",
            B
            / "output/football_value_redesign_2026-11-26/style_preshot_v2/episode_assignments.jsonl.gz",
            A / "style_preshot_v2_outcomes/style_outcome_episode_ledger.jsonl.gz",
        ]
    },
    "interpretation": "Retrospective on-ball mechanism and first-shot association, all48 retained and initial supports reported. New K3 is post hoc; previously used 90 games are temporal checks, not a new untouched test. Pattern present/absent comparisons do not establish causal advantage.",
}
save("summary.json", summary)
print(json.dumps(summary, ensure_ascii=False, indent=2))
print("SUPPLY", json.dumps(summary_supply, ensure_ascii=False))
