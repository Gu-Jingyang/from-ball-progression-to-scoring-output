#!/usr/bin/env python3
"""Independent read-only numerical audit; run only after authorized opportunity run.

Does not import the implementation under review. Reconstructs same-local SHOT,
BOX, completion-state and overlap facts from the saved frozen source tables.
"""

from __future__ import annotations
import argparse
import gzip
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parents[3]
OUT = BASE / "outputs/opportunity_state_v1"


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def rows(p):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def bymatch(p):
    return itertools.groupby(rows(p), lambda r: r["match_id"])


def eq(a, b):
    if isinstance(a, (float, int)) and isinstance(b, (float, int)):
        return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)
    return a == b


def original_seconds(r):
    raw = (r.get("raw_clock") or {}).get("gameTimeInSec", r.get("game_time_in_sec_raw"))
    return Decimal(str(raw)) - (Decimal(10000) if r["period_id"] == 2 else Decimal(0))


def optional_ticks(seconds):
    value = seconds * 10000
    return int(value) if value == value.to_integral_value() else None


def original_ticks(r):
    value = optional_ticks(original_seconds(r))
    if value is None:
        raise ValueError("Atomic completion clock not representable at published tick precision")
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--authorized-output-review", action="store_true")
    args = parser.parse_args()
    if not args.authorized_output_review:
        raise SystemExit("Require explicit post-execution audit authorization flag")
    report_path = OUT / "independent_review/final_opportunity_independent_audit.json"
    checks = Counter()
    errors = []

    def check(name, ok, context=None):
        checks[name] += 1
        if not ok and len(errors) < 100:
            errors.append({"check": name, "context": context})

    def equal(name, a, b, ctx=None):
        check(
            name, eq(a, b), {"context": ctx, "actual": a, "expected": b} if not eq(a, b) else None
        )

    delivery = load(OUT / "delivery_manifest.json")
    for a in delivery["artifacts"]:
        path = OUT / a["path"]
        equal("author_delivery_manifest_sha", sha(path), a["sha256"], a["path"])
        equal("author_delivery_manifest_bytes", path.stat().st_size, a["bytes"], a["path"])
    source_record = load(OUT / "source_bindings_at_start.json")
    clock_review = load(OUT / "independent_review/full_source_clock_precision_review.json")
    check("independent_clock_precision_review_pass", clock_review["status"] == "PASS")
    preexecution = load(OUT / "independent_review/preexecution_review.json")
    equal(
        "review_bound_to_final_author_sha",
        preexecution["bindings"]["author_script"]["sha256"],
        sha(BASE / "src/analyze_opportunity_state_v1.py"),
    )
    check(
        "after_partial_precision_repair_disclosed",
        preexecution["preexecution_scope"]
        == "AFTER_PARTIAL_EXPOSURE_ARITHMETIC_ONLY_REPAIR; not a claim of pristine pre-outcome design",
    )
    for attempt in clock_review["preserved_attempt_exposure_counts"]:
        directory = OUT / "execution_attempts" / attempt["attempt"]
        for filename, expected in attempt["observed_saved_partial_row_counts"].items():
            equal(
                "preserved_attempt_partial_exposure_counts",
                dict(Counter(r["split"] for r in rows(directory / filename))),
                expected,
                (attempt["attempt"], filename),
            )
        equal(
            "preserved_attempt_author_sha",
            sha(directory / "analyze_opportunity_state_v1.py"),
            attempt["script_sha256"],
            attempt["attempt"],
        )
        equal(
            "preserved_attempt_preexecution_sha",
            sha(directory / "preexecution_review.json"),
            attempt["preserved_preexecution_review_sha256"],
            attempt["attempt"],
        )
    for b in source_record["sources"]:
        equal(
            "source_sha_unchanged",
            sha(BASE.parent / b["path_from_group"]),
            b["sha256"],
            b["path_from_group"],
        )
    ledger = list(rows(OUT / "first_completion_opportunity_ledger.jsonl.gz"))
    portraits = list(rows(OUT / "all_main_arrival_portraits.jsonl.gz"))
    relations = list(rows(OUT / "pattern_shot_links.jsonl.gz"))
    facts = list(rows(OUT / "unique_shot_facts.jsonl.gz"))
    registry = load(
        BASE / "outputs/joint_pattern_freeze_v2/evidence/display_pattern_registry.json"
    )["patterns"]
    pids = {r["pattern_id"] for r in registry}
    check("all48_registry", len(pids) == 48)
    by_mid = defaultdict(list)
    portrait_mid = defaultdict(list)
    for r in ledger:
        by_mid[r["match_id"]].append(r)
    for r in portraits:
        portrait_mid[r["match_id"]].append(r)
    equal(
        "parent_pattern_unique",
        len({(r["parent_id"], r["pattern_id"]) for r in ledger}),
        len(ledger),
    )
    equal("portrait_episode_unique", len({r["episode_id"] for r in portraits}), len(portraits))
    expected_rel = set()
    expected_facts = set()
    shotfacts = {r["shot_id"]: r for r in facts}
    equal("global_shot_fact_unique", len(shotfacts), len(facts))
    names = {
        "episodes": "preprocessing_v1/episode_first_ft.jsonl.gz",
        "actions": "representation_v0_1/standard_action.jsonl.gz",
        "states": "state_v0_1/event_state.jsonl.gz",
        "shots": "analysis_join_v0_1/shot_outcome.jsonl.gz",
        "arrivals": "arrival_v0_1/arrival_anchor.jsonl.gz",
    }
    grouped = [bymatch(BASE / "outputs" / p) for p in names.values()]
    expected_counts = Counter()
    matching_keys = set()
    for bundle in itertools.zip_longest(*grouped):
        check(
            "match_group_alignment",
            not any(x is None for x in bundle) and len({x[0] for x in bundle}) == 1,
        )
        if any(x is None for x in bundle):
            break
        mid = bundle[0][0]
        tables = {n: list(g[1]) for n, g in zip(names, bundle)}
        episodes = {
            r["episode_id"]: r
            for r in tables["episodes"]
            if r["header_variant"] == "primary" and r["main_observation_eligible"]
        }
        actions = {r["event_id"]: r for r in tables["actions"]}
        states = {r["event_id"]: r for r in tables["states"]}
        shots = {r["shot_id"]: r for r in tables["shots"]}
        equal("source_actions_unique", len(actions), len(tables["actions"]), mid)
        equal("source_shots_unique", len(shots), len(tables["shots"]), mid)
        equal(
            "all_main_portrait_ids",
            set(r["episode_id"] for r in portrait_mid[mid]),
            set(episodes),
            mid,
        )
        for r in portrait_mid[mid]:
            ep = episodes[r["episode_id"]]
            expected_counts[ep["split"] + "_main_arrivals"] += 1
            equal("portrait_parent", r["parent_id"], ep["parent_id"], r["episode_id"])
            equal(
                "portrait_shot_ids", set(r["shot_ids"]), set(ep["window_shot_ids"]), r["episode_id"]
            )
            arrival_state = states[ep["first_ft_event_id"]]
            home = ep["squad_id"] == arrival_state["home_squad_id"]
            own, opp = ("home", "away") if home else ("away", "home")
            equal(
                "arrival_before_score",
                r["state"]["score_difference"],
                arrival_state["score_before"][own] - arrival_state["score_before"][opp],
                r["episode_id"],
            )
            equal(
                "arrival_before_manpower_own",
                r["state"]["team_players"],
                arrival_state["manpower_before"][own],
                r["episode_id"],
            )
            equal(
                "arrival_before_manpower_opp",
                r["state"]["opponent_players"],
                arrival_state["manpower_before"][opp],
                r["episode_id"],
            )
            equal(
                "arrival_clock",
                r["state"]["regulation_clock_s"],
                arrival_state["regulation_clock_s"],
                r["episode_id"],
            )
            equal(
                "arrival_exact_raw_seconds",
                Decimal(r["state"]["exact_period_elapsed_seconds_decimal"]),
                original_seconds(arrival_state),
                r["episode_id"],
            )
            equal(
                "arrival_optional_100us_ticks",
                r["state"]["exact_period_elapsed_ticks"],
                optional_ticks(original_seconds(arrival_state)),
                r["episode_id"],
            )
            equal(
                "arrival_sub100us_contact_flag",
                r["state"]["nonprogression_contact_finer_than_100us"],
                optional_ticks(original_seconds(arrival_state)) is None,
                r["episode_id"],
            )
            for sid in r["shot_ids"]:
                check("global_fact_unique_across_main_episodes", sid not in expected_facts, sid)
                expected_facts.add(sid)
                check("global_fact_exists", sid in shotfacts, sid)
                if sid in shotfacts:
                    for col in [
                        "index",
                        "period_id",
                        "squad_id",
                        "xg_pre_shot",
                        "is_penalty",
                        "xg_kpi_id",
                    ]:
                        equal(
                            "global_fact_matches_original_" + col,
                            shotfacts[sid][col],
                            shots[sid][col],
                            sid,
                        )
        for r in by_mid[mid]:
            ep = episodes[r["episode_id"]]
            ci = r["completion_raw_index"]
            action = actions[r["completion_event_id"]]
            ctx = (r["parent_id"], r["pattern_id"])
            matching_keys.add(ctx)
            equal("completion_raw_index", ci, action["index"], ctx)
            for col in ["parent_id", "match_id", "squad_id", "split"]:
                equal("completion_metadata_" + col, r[col], ep[col], ctx)
            check("completion_action_onset", action["action_type"] in {"PASS", "DRIBBLE"}, ctx)
            refs = [x for x in ep["local_chain_refs"] if x["chain_id"] == r["chain_id"]]
            equal("single_frozen_local_ref", len(refs), 1, ctx)
            if len(refs) != 1:
                continue
            ref = refs[0]
            local = set(ref["event_ids"])
            equal(
                "shot_membership_both_directions",
                set(ref["shot_ids"]),
                {eid for eid in local if actions[eid]["action_type"] == "SHOT"},
                ctx,
            )
            check("completion_in_saved_local", r["completion_event_id"] in local, ctx)
            check("saved_window_no_extension", local <= set(ep["behavior_event_ids"]), ctx)
            if ep["exclusive_stop_index"] is not None:
                check(
                    "exclusive_stop_respected",
                    max(ref["indices"]) < ep["exclusive_stop_index"],
                    ctx,
                )
            localshots = [shots[sid] for sid in ref["shot_ids"]]
            expected = {
                "BEFORE_COMPLETION_NOT_ATTRIBUTED": sorted(
                    s["shot_id"] for s in localshots if s["index"] < ci
                ),
                "AT_COMPLETION": sorted(s["shot_id"] for s in localshots if s["index"] == ci),
                "STRICTLY_AFTER_COMPLETION": sorted(
                    s["shot_id"] for s in localshots if s["index"] > ci
                ),
            }
            for relation, field in [
                ("BEFORE_COMPLETION_NOT_ATTRIBUTED", "shot_ids_before_completion"),
                ("AT_COMPLETION", "shot_ids_at_completion"),
                ("STRICTLY_AFTER_COMPLETION", "shot_ids_strictly_after_completion"),
            ]:
                equal("strict_time_" + relation, sorted(r[field]), expected[relation], ctx)
                for sid in expected[relation]:
                    expected_rel.add((r["split"], r["parent_id"], r["pattern_id"], sid, relation))
            later = [s for s in localshots if s["index"] > ci]
            np_later = [s for s in later if not s["is_penalty"]]
            complete = bool(ref["window_followup_complete"])
            equal("local_complete_only", r["local_followup_complete"], complete, ctx)
            equal(
                "observed_xg_exact_source_sum",
                r["observed_xg_sum"],
                sum(float(s["xg_pre_shot"]) for s in later),
                ctx,
            )
            equal(
                "observed_npxg_exact_source_sum",
                r["observed_nonpenalty_xg_sum"],
                sum(float(s["xg_pre_shot"]) for s in np_later),
                ctx,
            )
            equal(
                "complete_xg_zero_or_null",
                r["complete_nonpenalty_xg"],
                sum(float(s["xg_pre_shot"]) for s in np_later) if complete else None,
                ctx,
            )
            equal(
                "complete_anyshot_zero_or_null",
                r["complete_any_shot"],
                bool(later) if complete else None,
                ctx,
            )
            check(
                "all_finishing_null",
                r["goals_per_completion"] is None
                and r["goals_minus_xg"] is None
                and r["goal_link_status"] == "NOT_AUDITED",
                ctx,
            )
            state = states[r["completion_event_id"]]
            home = ep["squad_id"] == state["home_squad_id"]
            a, b = ("home", "away") if home else ("away", "home")
            diff = state["score_before"][a] - state["score_before"][b]
            equal("completion_before_score", r["state"]["score_difference"], diff, ctx)
            equal(
                "completion_before_score_label",
                r["state"]["score_state"],
                "behind" if diff < 0 else "ahead" if diff > 0 else "level",
                ctx,
            )
            clock = state["regulation_clock_s"]
            equal(
                "completion_time_band",
                r["state"]["time_band"],
                "0_30" if clock < 1800 else "30_60" if clock < 3600 else "60_plus",
                ctx,
            )
            equal("completion_home", r["state"]["is_home"], home, ctx)
            equal(
                "completion_before_manpower_own",
                r["state"]["team_players"],
                state["manpower_before"][a],
                ctx,
            )
            equal(
                "completion_before_manpower_opp",
                r["state"]["opponent_players"],
                state["manpower_before"][b],
                ctx,
            )
            equal(
                "completion_exact_ticks",
                r["state"]["exact_period_elapsed_ticks"],
                original_ticks(state),
                ctx,
            )
            equal(
                "completion_exact_raw_seconds",
                Decimal(r["state"]["exact_period_elapsed_seconds_decimal"]),
                original_seconds(state),
                ctx,
            )
            remaining = original_seconds(actions[ref["event_ids"][-1]]) - original_seconds(
                actions[r["completion_event_id"]]
            )
            equal(
                "remaining_exact_raw_seconds",
                Decimal(r["remaining_observed_local_seconds_decimal"]),
                remaining,
                ctx,
            )
            equal(
                "remaining_optional_exact_raw_ticks",
                r["remaining_observed_local_ticks"],
                optional_ticks(remaining),
                ctx,
            )
            equal(
                "remaining_float_seconds",
                r["remaining_observed_local_seconds"],
                float(remaining),
                ctx,
            )
            boxes = [
                x
                for x in tables["arrivals"]
                if x["target"] == "BOX"
                and x["parent_id"] == ep["parent_id"]
                and x["squad_id"] == ep["squad_id"]
            ]
            before = [x for x in boxes if x["observed_contact_index"] < ci]
            at = [x for x in boxes if x["observed_contact_index"] == ci]
            after = [
                x
                for x in boxes
                if x["observed_contact_index"] > ci and x["observed_contact_event_id"] in local
            ]
            equal("BOX_prior_full_parent", r["observed_BOX_before_completion"], bool(before), ctx)
            equal("BOX_at_completion", r["observed_BOX_at_completion"], bool(at), ctx)
            original_contacts = [
                actions[eid] for eid in ep["parent_scope"]["own_handling_ids"] if eid in actions
            ]
            controls = set(ep["parent_scope"]["own_handling_ids"])
            for action_record in actions.values():
                if (
                    action_record.get("parent_id") == ep["parent_id"]
                    and action_record.get("squad_id") == ep["squad_id"]
                    and action_record.get("action_type")
                    in {"INTERCEPTION", "LOOSE_BALL_REGAIN", "GROUND_DUEL"}
                    and action_record.get("candidate_start_confirmed_by") in controls
                ):
                    original_contacts.append(action_record)
            history_unknown = any(
                (a.get("start_raw_and_adjusted") or {}).get("pitchPosition") is None
                for a in original_contacts
                if a["index"] <= ci
            )
            later_unknown = any(
                (actions[eid].get("start_raw_and_adjusted") or {}).get("pitchPosition") is None
                for eid in local
                if actions[eid]["index"] > ci
                and actions[eid]["action_type"]
                in {"PASS", "RECEPTION", "DRIBBLE", "SHOT", "GK_CATCH"}
            )
            equal(
                "BOX_history_unknown_recomputed",
                r["history_contact_region_unknown"],
                history_unknown,
                ctx,
            )
            equal(
                "BOX_later_unknown_recomputed",
                r["later_contact_region_unknown"],
                later_unknown,
                ctx,
            )
            risk = not before and not at and not history_unknown and not ep["left_censored"]
            equal("BOX_risk_recomputed", r["first_BOX_risk_set"], risk, ctx)
            equal(
                "BOX_known_outcome_recomputed",
                r["first_BOX_known_outcome"],
                bool(risk and (after or (complete and not later_unknown))),
                ctx,
            )
            equal(
                "BOX_positive_from_actual_contact",
                r["first_BOX_positive"],
                bool(r["first_BOX_risk_set"] and after),
                ctx,
            )
    equal("global_fact_exact_union", set(shotfacts), expected_facts)
    actual_rel = {
        (r["split"], r["parent_id"], r["pattern_id"], r["shot_id"], r["time_relation"])
        for r in relations
    }
    equal("many_to_many_relation_unique", len(actual_rel), len(relations))
    equal("many_to_many_relation_exact_union", actual_rel, expected_rel)
    summaries = list(rows(OUT / "all48_pattern_opportunity_summary.jsonl.gz"))
    weights = np.load(OUT / "whole_match_bootstrap_weights.npz")
    split = load(BASE / "configs/match_split_v1.json")
    rng = np.random.default_rng(20261126)
    for s in ["development", "validation"]:
        mids = split[s]["match_ids"]
        draws = rng.integers(0, len(mids), size=(1000, len(mids)))
        expected = np.stack([np.bincount(d, minlength=len(mids)) for d in draws])
        check("bootstrap_prespecified_whole_match_weights", np.array_equal(weights[s], expected), s)
        selected = [r for r in summaries if r["split"] == s]
        equal("all48_retained", set(r["pattern_id"] for r in selected), pids, s)
        for report in selected:
            pid = report["pattern_id"]
            rs = [r for r in ledger if r["split"] == s and r["pattern_id"] == pid]
            ctx = (s, pid)
            equal("summary_completion_count", report["completion_arrivals"], len(rs), ctx)
            equal(
                "summary_match_count",
                report["unique_matches"],
                len({r["match_id"] for r in rs}),
                ctx,
            )
            complete = [r for r in rs if r["local_followup_complete"]]
            known = [r for r in rs if r["first_BOX_known_outcome"]]
            equal(
                "summary_actual_complete_count",
                report["complete_followup_completions"],
                len(complete),
                ctx,
            )
            equal(
                "summary_actual_BOX_count", report["first_BOX_known_outcome_count"], len(known), ctx
            )
            metrics = [
                ("complete_any_shot_rate", complete, lambda r: int(r["observed_any_shot"])),
                (
                    "complete_nonpenalty_xg_per_completion",
                    complete,
                    lambda r: r["observed_nonpenalty_xg_sum"],
                ),
                ("first_BOX_known_rate", known, lambda r: int(r["first_BOX_positive"])),
            ]
            lookup = {mid: j for j, mid in enumerate(mids)}
            for field, actual, numerator in metrics:
                permitted = len(actual) >= 100 and len({r["match_id"] for r in actual}) >= 5
                if not permitted:
                    equal("sparse_metric_is_null", report[field], None, (ctx, field))
                    continue
                nums = np.zeros(len(mids))
                dens = np.zeros(len(mids))
                for r in actual:
                    nums[lookup[r["match_id"]]] += numerator(r)
                    dens[lookup[r["match_id"]]] += 1
                vnums, vdens = weights[s] @ nums, weights[s] @ dens
                okay = vdens > 0
                equal(
                    "raw_rate_point_recomputed",
                    report[field]["estimate"],
                    float(nums.sum() / dens.sum()),
                    (ctx, field),
                )
                interval = np.quantile(vnums[okay] / vdens[okay], [0.025, 0.975])
                for j, x in enumerate(interval):
                    equal(
                        "raw_rate_match_CI_recomputed",
                        report[field]["ci95"][j],
                        float(x),
                        (ctx, field, j),
                    )
    usage = list(rows(OUT / "all18_teams_all48_usage.jsonl.gz"))
    chances = list(rows(OUT / "all18_teams_all48_opportunities.jsonl.gz"))
    team_cohorts = defaultdict(list)
    pattern_cohorts = defaultdict(list)
    for r in ledger:
        team_cohorts[(r["split"], r["squad_id"], r["pattern_id"])].append(r)
        pattern_cohorts[(r["split"], r["pattern_id"])].append(r)
    for s in ["development", "validation"]:
        mids = split[s]["match_ids"]
        lookup = {mid: j for j, mid in enumerate(mids)}
        us = [r for r in usage if r["split"] == s]
        cs = [r for r in chances if r["split"] == s]
        equal("all18x48_usage", len(us), 18 * 48, s)
        equal("all18x48_chances", len(cs), 18 * 48, s)
        equal("all18_teams_usage", len({r["squad_id"] for r in us}), 18, s)
        for r in us:
            league = [
                e for e in portraits if e["split"] == s and e["state"]["manpower_group"] == "11v11"
            ]

            def strat(e):
                return (
                    e["state"]["score_state"],
                    e["state"]["time_band"],
                    e["state"]["is_home"],
                )

            reference = Counter(strat(e) for e in league)
            positive = {
                e["episode_id"]
                for e in ledger
                if e["split"] == s and e["pattern_id"] == r["pattern_id"]
            }
            for field in [
                "direct_standardization_observed_use",
                "direct_standardization_whole_episode_known",
            ]:
                d = r[field]
                cells = d["cells"]
                included = [c for c in cells if c["included_common_support"]]
                selected = [
                    e
                    for e in league
                    if field == "direct_standardization_observed_use"
                    or e["whole_episode_absence_determinable"]
                ]
                own = Counter(strat(e) for e in selected if e["squad_id"] == r["squad_id"])
                other = Counter(strat(e) for e in selected if e["squad_id"] != r["squad_id"])
                pa = Counter(
                    strat(e)
                    for e in selected
                    if e["squad_id"] == r["squad_id"] and e["episode_id"] in positive
                )
                pb = Counter(
                    strat(e)
                    for e in selected
                    if e["squad_id"] != r["squad_id"] and e["episode_id"] in positive
                )
                common = set(own) & set(other)
                kept = sum(reference[x] for x in common)
                equal("standardization_all18_cells", len(cells), 18, (s, r["squad_id"], field))
                if included:
                    equal(
                        "standardization_weights_sum1",
                        sum(c["weight"] for c in included),
                        1.0,
                        (s, r["squad_id"], field),
                    )
                for c in cells:
                    cell = (c["score_state"], c["time_band"], c["is_home"])
                    equal(
                        "standardization_original_reference_count",
                        c["original_league_reference_count"],
                        reference[cell],
                    )
                    equal(
                        "standardization_original_reference_weight",
                        c["original_league_weight"],
                        reference[cell] / len(league),
                    )
                    equal("standardization_actual_team_cell_count", c["team_arrivals"], own[cell])
                    equal(
                        "standardization_actual_other_cell_count", c["other_arrivals"], other[cell]
                    )
                    equal("standardization_team_positive_count", c["team_positives"], pa[cell])
                    equal("standardization_other_positive_count", c["other_positives"], pb[cell])
                    equal(
                        "standardization_common_cell_flag",
                        c["included_common_support"],
                        cell in common,
                    )
                    if cell in common:
                        equal(
                            "standardization_actual_common_reference_weight",
                            c["weight"],
                            reference[cell] / kept,
                        )
                    if c["included_common_support"]:
                        check(
                            "standardization_no_empty_cell_zero_fill",
                            c["team_arrivals"] > 0 and c["other_arrivals"] > 0,
                        )
                    else:
                        check("standardization_excluded_weight_null", c["weight"] is None)
                if d["team_standardized_use_per100"] is not None:
                    equal(
                        "standardization_team_rate_exact",
                        d["team_standardized_use_per100"],
                        100
                        * sum(
                            c["weight"] * c["team_positives"] / c["team_arrivals"] for c in included
                        ),
                    )
                    equal(
                        "standardization_other_rate_exact",
                        d["other17_standardized_use_per100"],
                        100
                        * sum(
                            c["weight"] * c["other_positives"] / c["other_arrivals"]
                            for c in included
                        ),
                    )
        for r in cs:
            actual = team_cohorts[(s, r["squad_id"], r["pattern_id"])]
            equal("team_summary_actual_completion_count", r["completion_arrivals"], len(actual))
            equal(
                "team_summary_actual_match_count",
                r["unique_matches"],
                len({a["match_id"] for a in actual}),
            )
            complete = [a for a in actual if a["local_followup_complete"]]
            known = [a for a in actual if a["first_BOX_known_outcome"]]
            equal(
                "team_summary_actual_complete_denominator",
                r["complete_followup_completions"],
                len(complete),
            )
            equal(
                "team_summary_actual_known_BOX_denominator",
                r["first_BOX_known_outcome_count"],
                len(known),
            )
            for field, cohort, numerator in [
                ("complete_any_shot_rate", complete, lambda a: int(a["observed_any_shot"])),
                (
                    "complete_nonpenalty_xg_per_completion",
                    complete,
                    lambda a: a["observed_nonpenalty_xg_sum"],
                ),
                ("first_BOX_known_rate", known, lambda a: int(a["first_BOX_positive"])),
            ]:
                permitted = len(cohort) >= 100 and len({a["match_id"] for a in cohort}) >= 5
                if not permitted:
                    equal(
                        "team_actual_metric_low_sample_null",
                        r[field],
                        None,
                        (s, r["squad_id"], r["pattern_id"], field),
                    )
                    continue
                nums = np.zeros(len(mids))
                dens = np.zeros(len(mids))
                for a in cohort:
                    nums[lookup[a["match_id"]]] += numerator(a)
                    dens[lookup[a["match_id"]]] += 1
                equal(
                    "team_raw_rate_point_recomputed",
                    r[field]["estimate"],
                    float(nums.sum() / dens.sum()),
                    (s, r["squad_id"], r["pattern_id"], field),
                )
                vnums, vdens = weights[s] @ nums, weights[s] @ dens
                okay = vdens > 0
                for j, x in enumerate(np.quantile(vnums[okay] / vdens[okay], [0.025, 0.975])):
                    equal(
                        "team_raw_rate_CI_recomputed",
                        r[field]["ci95"][j],
                        float(x),
                        (s, r["squad_id"], r["pattern_id"], field, j),
                    )
            if r["completion_arrivals"] < 100 or r["unique_matches"] < 5:
                check(
                    "low_sample_team_rates_null",
                    r["complete_any_shot_rate"] is None
                    and r["complete_nonpenalty_xg_per_completion"] is None
                    and r["first_BOX_known_rate"] is None,
                    (s, r["squad_id"], r["pattern_id"]),
                )
            standardized = r["completion_state_standardization"]
            cells = standardized["cells"]
            eligible = [
                a
                for a in pattern_cohorts[(s, r["pattern_id"])]
                if a["state"]["manpower_group"] == "11v11" and a["local_followup_complete"]
            ]
            actual_own = [a for a in eligible if a["squad_id"] == r["squad_id"]]
            actual_other = [a for a in eligible if a["squad_id"] != r["squad_id"]]

            def key(a):
                return (
                    a["state"]["score_state"],
                    a["state"]["time_band"],
                    a["state"]["is_home"],
                )

            ac = Counter(key(a) for a in actual_own)
            bc = Counter(key(a) for a in actual_other)
            shared = set(ac) & set(bc)
            equal(
                "opportunity_standardized_exact_common_cell_set",
                {(c["score_state"], c["time_band"], c["is_home"]) for c in cells},
                shared,
            )
            equal(
                "opportunity_standardized_actual_shared_matches",
                standardized["team_shared_matches"],
                len({a["match_id"] for a in actual_own if key(a) in shared}),
            )
            for c in cells:
                cell = (c["score_state"], c["time_band"], c["is_home"])
                ca = [a for a in actual_own if key(a) == cell]
                cb = [a for a in actual_other if key(a) == cell]
                equal(
                    "opportunity_standardized_actual_team_cell_count",
                    c["team_completions"],
                    len(ca),
                )
                equal(
                    "opportunity_standardized_actual_other_cell_count",
                    c["other_completions"],
                    len(cb),
                )
                equal(
                    "opportunity_standardized_actual_team_cell_xg",
                    c["team_nonpenalty_xg"],
                    sum(a["observed_nonpenalty_xg_sum"] for a in ca),
                )
                equal(
                    "opportunity_standardized_actual_other_cell_xg",
                    c["other_nonpenalty_xg"],
                    sum(a["observed_nonpenalty_xg_sum"] for a in cb),
                )
            common_n = sum(c["team_completions"] for c in cells)
            other_n = sum(c["other_completions"] for c in cells)
            equal(
                "opportunity_standardized_common_denominator",
                standardized["team_shared_completions"],
                common_n,
            )
            if cells:
                equal(
                    "opportunity_standardized_shared_weights_sum1",
                    sum(c["weight"] for c in cells),
                    1.0,
                )
                for c in cells:
                    check(
                        "opportunity_standardized_no_empty_cell",
                        c["team_completions"] > 0 and c["other_completions"] > 0,
                    )
                    equal(
                        "opportunity_standardized_common_reference_weight",
                        c["weight"],
                        (c["team_completions"] + c["other_completions"]) / (common_n + other_n),
                    )
            allowed = (
                standardized["team_shared_completions"] >= 100
                and standardized["team_shared_matches"] >= 5
            )
            if allowed:
                equal(
                    "opportunity_standardized_team_point",
                    standardized["team_standardized_np_xg_per_completion"],
                    sum(
                        c["weight"] * c["team_nonpenalty_xg"] / c["team_completions"] for c in cells
                    ),
                )
                equal(
                    "opportunity_standardized_other_point",
                    standardized["other_standardized_np_xg_per_completion"],
                    sum(
                        c["weight"] * c["other_nonpenalty_xg"] / c["other_completions"]
                        for c in cells
                    ),
                )
            else:
                check(
                    "opportunity_standardized_low_cohort_null",
                    standardized["team_standardized_np_xg_per_completion"] is None
                    and standardized["other_standardized_np_xg_per_completion"] is None,
                )
    bindings = {
        key: {"path_from_implementation": str(path.relative_to(BASE)), "sha256": sha(path)}
        for key, path in {
            "author_script": BASE / "src/analyze_opportunity_state_v1.py",
            "delivery_manifest": OUT / "delivery_manifest.json",
            "contract": OUT / "execution_contract.json",
            "clarifications": OUT / "preexecution_clarifications.json",
            "preexecution_review": OUT / "independent_review/preexecution_review.json",
            "source_bindings": OUT / "source_bindings_at_start.json",
            "runtime_repair_log": OUT / "runtime_repair_log.json",
            "full_source_clock_precision_review": OUT
            / "independent_review/full_source_clock_precision_review.json",
            "auditor_script": Path(__file__),
        }.items()
    }
    report = {
        "schema_version": "independent_opportunity_numerical_review_v1",
        "status": "PASS" if not errors else "FAIL",
        "checks": dict(checks),
        "check_count": sum(checks.values()),
        "errors": errors,
        "error_count": len(errors),
        "all_main_arrivals": dict(expected_counts),
        "first_parent_pattern_completions": len(ledger),
        "global_unique_shots": len(facts),
        "shot_pattern_relations": len(relations),
        "author_runner_sha256": sha(BASE / "src/analyze_opportunity_state_v1.py"),
        "auditor_sha256": sha(Path(__file__)),
        "no_fitting_or_reselection": True,
        "independent_implementation_not_imported": True,
        "bindings": bindings,
        "runtime_precision_repair_review": {
            "scope": preexecution["preexecution_scope"],
            "preserved_attempt_exposure_counts": clock_review["preserved_attempt_exposure_counts"],
            "second_attempt_validation_rows_already_read": True,
            "no_reset_to_pristine_validation_claimed": True,
        },
        "scope": {
            "all_completion_rows_from_raw_local_shots_states_BOX": True,
            "all_96_pattern_summary_and_raw_rate_CIs": True,
            "all_1728_team_pattern_actual_denominators_raw_rate_CIs_and_low_sample_nulls": True,
            "all_1728_usage_rows_x_two_standardization_views_x18_cells_recomputed": True,
            "standardized_opportunity_cells": "Exact common-cell membership, original ledger counts/xG, weight sums/weighted point arithmetic and actual-cohort null checked for all team rows; excluded opportunity cells are not all retained by producer. No standardized opportunity CI claimed.",
            "raw_state_strata_summary": "Per-completion score/time reconstructed for all rows; state-stratum output aggregate rows not all separately recomputed in this audit.",
        },
    }
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "check_count": report["check_count"],
                "errors": errors[:5],
            },
            ensure_ascii=False,
            default=str,
        )
    )
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
