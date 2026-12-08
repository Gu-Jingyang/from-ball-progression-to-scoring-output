#!/usr/bin/env python3
"""Independently reconstruct depth-followup joins from protected source rows.

Does not import the analysis module. Rebuilds each strict next action/contact,
every selected source SHOT and the aggregate counts; case events are additionally
checked against supplier JSON. Only writes the new module's audit artifacts.
"""

from __future__ import annotations
import csv
import gzip
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs/depth_followup_v1"
CHECKS = Counter()
FAIL = []
DEPTH = {
    v: i
    for i, v in enumerate(("OWN_BOX", "FIRST_THIRD", "MIDDLE_THIRD", "FINAL_THIRD", "OPPONENT_BOX"))
}
HANDLE = {"PASS", "RECEPTION", "DRIBBLE", "SHOT", "GK_CATCH"}
REGAIN = {"INTERCEPTION", "LOOSE_BALL_REGAIN", "GROUND_DUEL"}


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def rows(p):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for s in f:
            if s.strip():
                yield json.loads(s)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check(name, truth, detail=None):
    CHECKS[name] += 1
    if not truth and len(FAIL) < 60:
        FAIL.append({"check": name, "detail": detail})


def region(a):
    return (a.get("start_raw_and_adjusted") or {}).get("pitchPosition")


def eventid(r):
    return r["event_id"] if r else None


def equals_id(saved, a):
    return eventid(saved) == eventid(a)


def clock(a):
    return Decimal(str(a["raw_clock"]["gameTimeInSec"])) - (
        Decimal(10000) if a["period_id"] == 2 else Decimal(0)
    )


def branch(a, complete):
    if a is None:
        return "NO_NEXT_PROGRESS_COMPLETE" if complete else "NO_NEXT_PROGRESS_INCOMPLETE"
    s, e = a.get("start_raw_and_adjusted") or {}, a.get("end_raw_and_adjusted") or {}
    xy0, xy1 = s.get("adjCoordinates") or {}, e.get("adjCoordinates") or {}
    d0, d1 = DEPTH.get(s.get("pitchPosition")), DEPTH.get(e.get("pitchPosition"))
    if d0 is None or d1 is None or any(x.get(k) is None for x in (xy0, xy1) for k in ("x", "y")):
        return "UNKNOWN_ACTION_GEOMETRY"
    dx = Decimal(str(xy1["x"])) - Decimal(str(xy0["x"]))
    dy = Decimal(str(xy1["y"])) - Decimal(str(xy0["y"]))
    direction = (
        "STATIONARY"
        if dx == dy == 0
        else "FORWARD"
        if dx > abs(dy)
        else "BACKWARD"
        if -dx > abs(dy)
        else "LATERAL"
    )
    if d1 > d0:
        return "CROSS_TIER_FORWARD"
    if d1 < d0 or direction == "BACKWARD":
        return "RECYCLE_OR_BACKWARD"
    return {
        "FORWARD": "SAME_TIER_FORWARD",
        "LATERAL": "SAME_TIER_LATERAL",
        "STATIONARY": "SAME_TIER_STATIONARY",
    }[direction]


def audit():
    protocol = read(OUT / "analysis_protocol.json")
    for path, meta in protocol["frozen_inputs"].items():
        check("protected_source_sha", sha(BASE / path) == meta["sha256"], path)
    saved = list(rows(OUT / "all24_anchor_followup_ledger.jsonl.gz"))

    def key(r):
        return (r["split"], r["parent_id"], r["pattern_id"])

    original = {
        key(r): r
        for r in rows(
            BASE / "outputs/opportunity_state_v1/first_completion_opportunity_ledger.jsonl.gz"
        )
        if r["method"] == "prefixspan"
    }
    check("all_original_PS_anchors_retained", set(original) == {key(r) for r in saved})
    check("parent_pattern_keys_unique", len({key(r) for r in saved}) == len(saved))
    wanted_eps = {a["episode_id"] for a in saved}
    eps = {
        r["episode_id"]: r
        for r in rows(BASE / "outputs/preprocessing_v1/episode_first_ft.jsonl.gz")
        if r["episode_id"] in wanted_eps
    }
    shots = {
        r["shot_id"]: r for r in rows(BASE / "outputs/analysis_join_v0_1/shot_outcome.jsonl.gz")
    }
    bymatch = defaultdict(list)
    for r in saved:
        bymatch[r["match_id"]].append(r)
    for mid, group in itertools.groupby(
        rows(BASE / "outputs/representation_v0_1/standard_action.jsonl.gz"), lambda r: r["match_id"]
    ):
        actions = {a["event_id"]: a for a in group}
        for r in bymatch[mid]:
            old = original[key(r)]
            ep = eps[r["episode_id"]]
            a = actions[r["completion_event_id"]]
            ci = a["index"]
            (ref,) = [x for x in ep["local_chain_refs"] if x["chain_id"] == r["chain_id"]]
            ids = set(ref["event_ids"])
            future = [actions[i] for i in ref["event_ids"] if actions[i]["index"] > ci]
            check(
                "original_anchor_identity",
                all(
                    r[k] == old[k]
                    for k in (
                        "match_id",
                        "squad_id",
                        "episode_id",
                        "chain_id",
                        "transaction_id",
                        "completion_event_id",
                        "completion_raw_index",
                    )
                ),
            )
            check(
                "original_window_completeness",
                r["local_followup_complete"]
                == old["local_followup_complete"]
                == ref["window_followup_complete"],
            )
            check(
                "exact_clock_and_period",
                all(x["period_id"] == a["period_id"] and clock(x) >= clock(a) for x in future),
            )
            nextp = next((x for x in future if x["action_type"] in {"PASS", "DRIBBLE"}), None)
            check(
                "first_next_original_progression", equals_id(r["next_progression"], nextp), key(r)
            )
            check(
                "independent_geometry_branch",
                r["next_progression_branch"] == branch(nextp, r["local_followup_complete"]),
                key(r),
            )
            check(
                "next_progression_gap",
                r["next_progression_elapsed_seconds_decimal"]
                == (str(clock(nextp) - clock(a)) if nextp else None),
            )
            check(
                "intervening_event_inventory",
                r["intervening_original_events"]
                == [x["event_id"] for x in future if nextp and x["index"] < nextp["index"]],
            )
            contacts = [
                x
                for x in future
                if x["action_type"] in HANDLE
                or x["action_type"] in REGAIN
                and x.get("candidate_start_confirmed_by")
                in set(ep["parent_scope"]["own_handling_ids"])
            ]
            first = contacts[0] if contacts else None
            later = [x for x in contacts if nextp and x["index"] > nextp["index"]]
            own = [x for x in contacts if x["squad_id"] == ep["squad_id"]]
            deeper = [
                x for x in own if region(a) in DEPTH and DEPTH.get(region(x), -1) > DEPTH[region(a)]
            ]
            boxes = [x for x in own if region(x) == "OPPONENT_BOX"]
            for name, expected in [
                ("first_later_observed_contact", first),
                ("first_contact_after_next_progression", later[0] if later else None),
                ("first_actual_deeper_contact", deeper[0] if deeper else None),
                ("first_later_BOX_contact", boxes[0] if boxes else None),
            ]:
                check(name + "_source_identity", equals_id(r[name], expected), key(r))
                if expected:
                    check(
                        name + "_actual_start_not_endpoint",
                        r[name]["start"]["depth"] == region(expected)
                        and r[name]["start"]["xy"]
                        == (expected.get("start_raw_and_adjusted") or {}).get("adjCoordinates"),
                    )
                    check(
                        name + "_inside_saved_window",
                        expected["event_id"] in ids and expected["index"] > ci,
                    )
            check(
                "all_own_contact_regions",
                r["own_actual_contact_depths"] == [region(x) for x in own],
            )
            stage_index = nextp["index"] if nextp else ci
            stage_contacts = [x for x in contacts if x["index"] > stage_index]
            stage_own = [x for x in stage_contacts if x["squad_id"] == ep["squad_id"]]
            stage_deeper = [
                x
                for x in stage_own
                if region(a) in DEPTH and DEPTH.get(region(x), -1) > DEPTH[region(a)]
            ]
            stage_box = [x for x in stage_own if region(x) == "OPPONENT_BOX"]
            st = r["strict_stage_followup"]
            check(
                "strict_stage_origin",
                st["stage_raw_index"] == stage_index
                and st["entry"]
                == ("NEXT_PROGRESSION_START" if nextp else "COMPLETION_START_NO_NEXT_PROGRESSION"),
            )
            for field, expected in [
                ("actual_contact", stage_contacts[0] if stage_contacts else None),
                ("actual_deeper_contact", stage_deeper[0] if stage_deeper else None),
                ("actual_BOX_contact", stage_box[0] if stage_box else None),
            ]:
                check("strict_stage_" + field, equals_id(st[field], expected), key(r))
                if expected:
                    check(
                        "strict_stage_contact_strictly_after_entry",
                        st[field]["raw_index"] > stage_index,
                    )
            for savedfield, first in [
                ("completion_first_contact_relative_to_next", first),
                ("completion_first_deeper_relative_to_next", deeper[0] if deeper else None),
                ("completion_first_BOX_relative_to_next", boxes[0] if boxes else None),
            ]:
                relation = (
                    "NO_OBSERVED_CONTACT"
                    if first is None
                    else "NO_NEXT_PROGRESS_ANCHOR_RELATIVE_ONLY"
                    if nextp is None
                    else "BEFORE_NEXT"
                    if first["index"] < nextp["index"]
                    else "AT_NEXT_START"
                    if first["index"] == nextp["index"]
                    else "STRICTLY_AFTER_NEXT"
                )
                check("completion_contact_relative_to_next", r[savedfield] == relation)
            check(
                "SHOT_itself_is_deeper_proof_flag",
                st["first_deeper_contact_is_SHOT"]
                == bool(stage_deeper and stage_deeper[0]["action_type"] == "SHOT"),
            )
            check(
                "SHOT_itself_is_BOX_proof_flag",
                st["first_BOX_contact_is_SHOT"]
                == bool(stage_box and stage_box[0]["action_type"] == "SHOT"),
            )
            shotids = [x["event_id"] for x in future if x["action_type"] == "SHOT"]
            check(
                "strict_shots_identical_existing_chance_analysis",
                shotids
                == old["shot_ids_strictly_after_completion"]
                == [s["shot_id"] for s in r["later_shots"]],
            )
            check(
                "strict_stage_shot_identity",
                [s["shot_id"] for s in st["later_shots"]]
                == [s["shot_id"] for s in r["later_shots"] if s["raw_index"] > stage_index],
            )
            for s in r["later_shots"]:
                check(
                    "shot_actual_start_and_pre_shot_xg",
                    s["xg_pre_shot"] == shots[s["shot_id"]]["xg_pre_shot"]
                    and s["start"]["depth"] == region(shots[s["shot_id"]]),
                )
            for field, x in [("completion_pass_link", a), ("next_progression_pass_link", nextp)]:
                if x and x["action_type"] == "PASS":
                    item_record = x.get("pass_contact_link") or {}
                    sid = item_record.get("linked_contact_event_id")
                    scope = (
                        "INSIDE_ORIGINAL_LOCAL_EPISODE"
                        if sid in ids
                        else "OUTSIDE_WINDOW_CONTEXT_ONLY"
                        if sid
                        else "UNKNOWN_OR_UNMATCHED"
                    )
                    check(
                        "strict_link_status_preserved",
                        r[field]["status"] == item_record.get("status", "UNKNOWN_NO_LINK_RECORD"),
                    )
                    check("strict_link_scope_preserved", r[field]["linked_contact_scope"] == scope)
            boundary = r["first_excluded_raw_event_context_only"]
            check(
                "terminal_context_not_inside_followup",
                boundary is None or boundary["raw_index"] > r["local_last_index"],
            )
    # Aggregate summaries rebuilt without using the analysis summarizer.
    groups = defaultdict(list)
    fields = [
        "split",
        "alias",
        "representation",
        "interpretation_class",
        "pure_lateral_same_tier_focus",
        "completion_start_depth",
    ]
    for r in saved:
        groups[tuple(str(r[k]) for k in fields)].append(r)
    with (OUT / "all24_followup_summary.csv").open(encoding="utf-8-sig", newline="") as f:
        table = list(csv.DictReader(f))
    check("all24_summary_keys", set(groups) == {tuple(r[k] for k in fields) for r in table})
    for t in table:
        rs = groups[tuple(t[k] for k in fields)]
        sc = {s["shot_id"]: s for r in rs for s in r["later_shots"]}
        expected = {
            "anchors": len(rs),
            "parents": len({r["parent_id"] for r in rs}),
            "matches": len({r["match_id"] for r in rs}),
            "complete_anchors": sum(r["local_followup_complete"] for r in rs),
            "actual_deeper_observed": sum(bool(r["first_actual_deeper_contact"]) for r in rs),
            "later_BOX_observed": sum(bool(r["first_later_BOX_contact"]) for r in rs),
            "unique_later_shots": len(sc),
            "observed_any_shot_anchors": sum(bool(r["later_shots"]) for r in rs),
            "shot_BOX": sum(s["start"]["depth"] == "OPPONENT_BOX" for s in sc.values()),
            "unique_later_nonpenalty_xg_sum": sum(
                s["xg_pre_shot"] for s in sc.values() if not s["is_penalty"]
            ),
        }
        expected.update(Counter(r["next_progression_branch"] for r in rs))
        for k, v in expected.items():
            check("all24_summary_" + k, abs(float(t[k]) - v) < 1e-8)
    unions = list(rows(OUT / "horizontal_focus_parent_union.jsonl.gz"))
    grouped = defaultdict(list)
    for r in saved:
        if r["pure_lateral_same_tier_focus"]:
            grouped[
                (r["split"], r["representation"], r["completion_start_depth"], r["parent_id"])
            ].append(r)

    def uk(r):
        return (r["split"], r["representation"], r["completion_start_depth"], r["parent_id"])

    check(
        "focus_union_complete_unique", len(unions) == len(grouped) == len({uk(r) for r in unions})
    )
    for r in unions:
        candidates = grouped[uk(r)]
        first = min(candidates, key=lambda x: (x["completion_raw_index"], x["alias"]))
        check(
            "focus_union_earliest_anchor",
            key(first) == key(r) and first["completion_raw_index"] == r["completion_raw_index"],
        )
        check(
            "focus_union_aliases_not_support_sum",
            r["focus_overlapping_aliases"] == sorted({x["alias"] for x in candidates}),
        )
    spec = read(OUT / "additive_table_spec.json")
    joint = []
    for r in unions:
        st = r["strict_stage_followup"]
        c = st["actual_contact"]
        ss = st["later_shots"]
        depths = [s["start"]["depth"] for s in ss]
        disposition = (
            (
                "NO_OBSERVED_SHOT_COMPLETE"
                if r["local_followup_complete"]
                else "NO_OBSERVED_SHOT_INCOMPLETE"
            )
            if not ss
            else "UNKNOWN_SHOT_REGION"
            if any(d not in DEPTH for d in depths)
            else "MIXED_BOX_AND_OUTSIDE"
            if any(d == "OPPONENT_BOX" for d in depths) and any(d != "OPPONENT_BOX" for d in depths)
            else "BOX_ONLY"
            if depths[0] == "OPPONENT_BOX"
            else "OUTSIDE_BOX_ONLY"
        )
        joint.append(
            {
                **r,
                "joint_stage_entry": st["entry"],
                "first_later_observed_contact_relation": c["team_relation"]
                if c
                else "NONE_COMPLETE"
                if r["local_followup_complete"]
                else "NONE_INCOMPLETE",
                "first_later_observed_contact_type": c["action_type"] if c else "NONE",
                "first_later_observed_contact_depth": (c["start"]["depth"] or "UNKNOWN")
                if c
                else "NONE",
                "deeper_observation_status": st["deeper_observation_status"],
                "BOX_observation_status": st["BOX_observation_status"],
                "deeper_proof_is_SHOT": st["first_deeper_contact_is_SHOT"],
                "BOX_proof_is_SHOT": st["first_BOX_contact_is_SHOT"],
                "shot_location_disposition": disposition,
                "later_shots": ss,
            }
        )
    for name, keys in [
        ("full", spec["full_joint_grouping"]),
        ("compact", spec["compact_joint_grouping"]),
    ]:
        groups = defaultdict(list)
        for r in joint:
            groups[tuple(str(r[k]) for k in keys)].append(r)
        with (OUT / f"horizontal_focus_joint_{name}.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            tab = list(csv.DictReader(f))
        check(
            "joint_" + name + "_exact_key_set",
            set(groups) == {tuple(r[k] for k in keys) for r in tab},
        )
        for t in tab:
            rs = groups[tuple(t[k] for k in keys)]
            ss = {s["shot_id"]: s for r in rs for s in r["later_shots"]}
            nps = [s for s in ss.values() if not s["is_penalty"]]
            values = {
                "anchors": len(rs),
                "parents": len({r["parent_id"] for r in rs}),
                "matches": len({r["match_id"] for r in rs}),
                "unique_later_shots": len(ss),
                "unique_later_nonpenalty_shots": len(nps),
                "unique_later_nonpenalty_xg_sum": sum(s["xg_pre_shot"] for s in nps),
                "shot_BOX": sum(s["start"]["depth"] == "OPPONENT_BOX" for s in ss.values()),
                "shot_OUTSIDE_BOX": sum(
                    s["start"]["depth"] in DEPTH and s["start"]["depth"] != "OPPONENT_BOX"
                    for s in ss.values()
                ),
            }
            for k, v in values.items():
                check("joint_" + name + "_" + k, abs(float(t[k]) - v) < 1e-8)
        check(
            "joint_" + name + "_anchor_conservation",
            sum(int(t["anchors"]) for t in tab) == len(unions),
        )
    with (OUT / "focus_cross_depth_parent_overlap.csv").open(encoding="utf-8-sig", newline="") as f:
        for t in csv.DictReader(f):
            rs = [
                r
                for r in unions
                if r["split"] == t["split"] and r["representation"] == t["representation"]
            ]
            membership = Counter(r["parent_id"] for r in rs)
            check(
                "cross_depth_parent_overlap",
                int(t["depth_group_anchor_rows"]) == len(rs)
                and int(t["unique_parents_across_depths"]) == len(membership)
                and int(t["parents_in_multiple_depth_groups"])
                == sum(n > 1 for n in membership.values()),
            )
    # Inspect selected case actions directly against supplier JSON.
    cases = list(rows(OUT / "deterministic_review_cases.jsonl.gz"))
    needed = defaultdict(set)
    for c in cases:
        if c["found"]:
            r = c["anchor"]
            needed[r["match_id"]].add(r["completion_event_id"])
            for field in (
                "next_progression",
                "first_later_observed_contact",
                "first_actual_deeper_contact",
                "first_later_BOX_contact",
            ):
                if r[field]:
                    needed[r["match_id"]].add(r[field]["event_id"])
            needed[r["match_id"]].update(s["shot_id"] for s in r["later_shots"])
    raw_dir = BASE.parent / "IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"
    raw_checked = 0
    for mid, ids in needed.items():
        raw = read(raw_dir / f"events_{mid}.json")
        events = raw if isinstance(raw, list) else raw.get("events", raw.get("data", []))
        byid = {r["id"]: r for r in events}
        check("raw_case_event_inventory", ids <= set(byid), mid)
        for c in cases:
            if not c["found"] or c["anchor"]["match_id"] != mid:
                continue
            r = c["anchor"]
            for field in (
                "completion_action",
                "next_progression",
                "first_later_observed_contact",
                "first_actual_deeper_contact",
                "first_later_BOX_contact",
            ):
                s = r[field]
                if not s:
                    continue
                a = byid[s["event_id"]]
                raw_checked += 1
                check(
                    "raw_case_action_index_clock",
                    s["raw_index"] == a["index"]
                    and s["action_type"] == a["actionType"]
                    and s["raw_clock"] == a["gameTime"],
                )
                check(
                    "raw_case_start_region",
                    s["start"]["depth"] == (a.get("start") or {}).get("pitchPosition")
                    and s["start"]["xy"] == (a.get("start") or {}).get("adjCoordinates"),
                )
    result = {
        "status": "PASS" if not FAIL else "FAIL",
        "independent_of_analysis_import": True,
        "checks": sum(CHECKS.values()),
        "check_categories": dict(CHECKS),
        "failures": FAIL,
        "raw_case_matches": len(needed),
        "raw_case_action_checks": raw_checked,
        "all_original_PS_anchors_retained": len(saved),
        "input_hashes_unchanged": all(
            sha(BASE / f) == m["sha256"] for f, m in protocol["frozen_inputs"].items()
        ),
    }
    (OUT / "independent_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    artifacts = [
        {"path": p.name, "bytes": p.stat().st_size, "sha256": sha(p)}
        for p in sorted(OUT.iterdir())
        if p.is_file() and p.name != "artifact_manifest.json"
    ]
    bindings = [
        {"path_from_group": str(p.relative_to(BASE.parent)), "sha256": sha(p)}
        for p in (
            Path(__file__),
            BASE / "src/analyze_depth_followup_v1.py",
            BASE.parent / "成果报告/13_横向至纵深后续分析.html",
        )
    ]
    (OUT / "artifact_manifest.json").write_text(
        json.dumps(
            {
                "status": result["status"],
                "artifacts": artifacts,
                "code_and_report": bindings,
                "original_inputs_unchanged": result["input_hashes_unchanged"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("status", "checks", "raw_case_matches", "raw_case_action_checks")
            },
            ensure_ascii=False,
        )
    )
    if FAIL:
        raise SystemExit(json.dumps(FAIL[:10], ensure_ascii=False))


if __name__ == "__main__":
    audit()
