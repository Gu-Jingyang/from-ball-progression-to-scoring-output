#!/usr/bin/env python3
"""Freeze observable episode samples; retain every parent and unknown outcome.

No features are fitted and no patterns are mined. The frozen header segmenter
is replayed only to recover unsaved alternative-chain terminal metadata; its
parent/chain assignment must match every saved alternative event assignment.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from decimal import Decimal
from pathlib import Path

from build_representation import isolated_headers, segment


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def groups(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for mid, rows in itertools.groupby(
            (json.loads(s) for s in handle), key=lambda x: x["match_id"]
        ):
            yield mid, list(rows)


def write(handle, row):
    handle.write(
        (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    )


def actual_restart(event, cfg):
    rules = cfg["behavior_window"]
    return (
        event["actionType"] in rules["explicit_restart_types"]
        or event["actionType"] == "SHOT"
        and event.get("action") in rules["explicit_shot_restart_actions"]
    )


def main_reasons(pa, cfg):
    if pa["first_ft_anchor_id"] is None:
        return ["NO_OBSERVED_FT_ANCHOR"]
    reasons = []
    if pa["left_censored"]:
        reasons.append("PARENT_LEFT_TRUNCATED_TRUE_FIRST_ARRIVAL_UNKNOWN")
    phase = pa["first_ft_phase"]
    if phase == "SET_PIECE":
        reasons.append("ANCHOR_PHASE_SET_PIECE")
    elif phase is None:
        reasons.append("ANCHOR_PHASE_UNKNOWN")
    elif phase not in cfg["main_observation"]["allowed_anchor_phases"]:
        reasons.append("ANCHOR_PHASE_OUTSIDE_MAIN_ATTACKING_PHASES")
    return reasons


def stratum(pa, cfg):
    if pa["first_ft_anchor_id"] is None:
        return "NO_OBSERVED_FT"
    if pa["left_censored"]:
        return "LEFT_TRUNCATED_OBSERVED_FT"
    if pa["first_ft_phase"] == "SET_PIECE":
        return "SET_PIECE_PHASE_OBSERVED_FT"
    if pa["first_ft_phase"] is None:
        return "UNKNOWN_PHASE_OBSERVED_FT"
    if pa["first_ft_phase"] not in cfg["main_observation"]["allowed_anchor_phases"]:
        return "OTHER_PHASE_OBSERVED_FT"
    return "MAIN_NON_SET_PIECE_PHASE_OBSERVED_FT"


def parent_scope(parent, by_id):
    boundary = by_id.get(parent.get("boundary_event_id"))
    return {
        "start_event_id": parent["start_event_id"],
        "start_index": parent["start_index"],
        "start_reason": parent["start_reason"],
        "left_censored": parent["left_censored"],
        "end_reason": parent["end_reason"],
        "right_censored": parent["right_censored"],
        "boundary_event_id": parent.get("boundary_event_id"),
        "boundary_index": boundary["index"] if boundary else None,
        "last_assigned_event_id": parent["last_assigned_event_id"],
        "last_assigned_index": by_id[parent["last_assigned_event_id"]]["index"],
        "event_ids": parent["event_ids"],
        "own_handling_ids": parent["own_handling_ids"],
        "own_ball_action_ids": parent["own_ball_action_ids"],
        "shot_ids": parent["shot_ids"],
    }


def build_episode(
    parent,
    pa,
    anchor,
    anchor_state,
    anchors,
    assignments,
    chains,
    by_id,
    shots,
    split,
    variant,
    header_variant,
    cfg,
):
    pid, own = parent["parent_id"], parent["squad_id"]
    start_index = anchor["observed_contact_index"]
    context = [by_id[eid] for eid in parent["event_ids"] if by_id[eid]["index"] >= start_index]
    stops = [
        e
        for e in context
        if e["index"] > start_index
        and ((e.get("squadId") == own and e.get("phase") == "SET_PIECE") or actual_restart(e, cfg))
    ]
    stop = stops[0] if stops else None
    if stop:
        context = [e for e in context if e["index"] < stop["index"]]
    own_events = [e for e in context if e.get("squadId") == own]
    assert own_events and own_events[0]["id"] == anchor["observed_contact_event_id"]
    context_ids, own_ids = [e["id"] for e in context], [e["id"] for e in own_events]
    own_id_set, context_set = set(own_ids), set(context_ids)
    # Keep each local chain distinct even when several overlap this entry window.
    refs, parent_chains = (
        [],
        sorted(
            (c for c in chains.values() if c["parent_id"] == pid),
            key=lambda c: by_id[c["event_ids"][0]]["index"],
        ),
    )
    last_chain = parent_chains[-1]["chain_id"] if parent_chains else None
    unknown_ends = set(cfg["model_base_eligibility"]["chain_unknown_end_reasons"])
    for chain in parent_chains:
        inside = [eid for eid in chain["event_ids"] if eid in own_id_set]
        if not inside:
            continue
        original_last = by_id[chain["event_ids"][-1]]["index"]
        includes_end = stop is None or original_last < stop["index"]
        complete = chain["end_reason"] not in unknown_ends
        refs.append(
            {
                "chain_id": chain["chain_id"],
                "event_ids": inside,
                "indices": [by_id[eid]["index"] for eid in inside],
                "handling_ids": [eid for eid in chain["handling_ids"] if eid in own_id_set],
                "ball_action_ids": [eid for eid in chain["ball_action_ids"] if eid in own_id_set],
                "shot_ids": [eid for eid in chain["shot_ids"] if eid in own_id_set],
                "contains_anchor": anchor["observed_contact_event_id"] in inside,
                "is_last_parent_chain": chain["chain_id"] == last_chain,
                "chain_end_reason": chain["end_reason"],
                "end_reason": chain["end_reason"],
                "chain_observation_complete": complete,
                "terminal_observation_unknown": not complete,
                "terminal_unknown_reasons": [chain["end_reason"]] if not complete else [],
                "window_followup_complete": bool(not includes_end or complete),
                "window_includes_chain_end": includes_end,
                "window_start_truncated_at_anchor": by_id[chain["event_ids"][0]]["index"]
                < start_index,
                "original_start_index": by_id[chain["event_ids"][0]]["index"],
                "original_last_index": original_last,
                "metadata_source": "saved_primary_local_chain"
                if variant == "primary"
                else "frozen_header_segmenter_replay_exact_saved_assignment_checked",
            }
        )
    null_ids = [eid for eid in own_ids if assignments[eid]["chain_id"] is None]
    reasons = main_reasons(pa, cfg)
    main = not reasons
    progression_ids = [
        e["id"]
        for e in own_events
        if e["actionType"] in {"PASS", "DRIBBLE"} and e["id"] in set(parent["own_handling_ids"])
    ]
    actual_phase_stop = bool(
        stop and stop.get("squadId") == own and stop.get("phase") == "SET_PIECE"
    )
    actual_restart_stop = bool(stop and actual_restart(stop, cfg))
    complete_window = bool(stop is not None or not parent["right_censored"])
    eid = pid + ":FT:EP1"
    boxes = [
        a for a in anchors if a["target"] == "BOX" and a["observed_contact_event_id"] in context_set
    ]
    box_ids = [a["anchor_id"] for a in boxes]
    shot_ids = [sid for sid in parent["shot_ids"] if sid in context_set]
    at_anchor = [sid for sid in shot_ids if by_id[sid]["index"] == start_index]
    strictly_after = [sid for sid in shot_ids if by_id[sid]["index"] > start_index]
    observed_xg = sum((Decimal(str(shots[sid]["xg_pre_shot"])) for sid in shot_ids), Decimal(0))
    nonpenalty_ids = [sid for sid in shot_ids if not shots[sid]["is_penalty"]]
    npxg = sum((Decimal(str(shots[sid]["xg_pre_shot"])) for sid in nonpenalty_ids), Decimal(0))
    status = (
        "OBSERVED_SHOTS_TO_DEFINED_WINDOW_END"
        if shot_ids and complete_window
        else "OBSERVED_SHOTS_CONTINUATION_UNKNOWN"
        if shot_ids
        else "NO_SHOT_WITHIN_COMPLETE_DEFINED_WINDOW"
        if complete_window
        else "NO_OBSERVED_SHOT_CONTINUATION_UNKNOWN"
    )
    stop_rule = (
        "OWN_SET_PIECE_AND_ACTUAL_RESTART"
        if actual_phase_stop and actual_restart_stop
        else "OWN_PHASE_SET_PIECE"
        if actual_phase_stop
        else "ACTUAL_EXPLICIT_RESTART"
        if stop
        else "RECORDED_PARENT_END"
    )
    episode = {
        "schema_version": "preprocessing_v1",
        "sample_policy_version": cfg["version"],
        "episode_id": eid,
        "parent_id": pid,
        "match_id": parent["match_id"],
        "period_id": parent["period_id"],
        "squad_id": own,
        "split": split,
        "representation_variant": variant,
        "header_variant": header_variant,
        "first_ft_anchor_id": anchor["anchor_id"],
        "first_ft_event_id": anchor["observed_contact_event_id"],
        "first_ft_index": start_index,
        "first_ft_phase": anchor["phase"],
        "first_ft_source": anchor["arrival_source"],
        "first_ft_has_set_piece_id": anchor["has_set_piece_id"],
        "first_ft_strict_period_elapsed_s": anchor["strict_period_elapsed_s"],
        "first_ft_strict_regulation_clock_s": anchor["strict_regulation_clock_s"],
        "first_ft_observation_relation": anchor["observation_relation"],
        "entry_context_event_ids": anchor["event_ids_for_evidence"],
        "pre_anchor_carry_evidence_event_id": anchor["carry_evidence_event_id"],
        "carry_evidence_event_id": anchor["carry_evidence_event_id"],
        "first_ft_anchor_action_type": by_id[anchor["observed_contact_event_id"]]["actionType"],
        "main_observation_eligible": main,
        "main_observation_reasons": reasons,
        "observation_stratum": stratum(pa, cfg),
        "restart_origin": parent["start_reason"] == "EXPLICIT_RESTART",
        "main_without_restart_origin_eligible": main
        and parent["start_reason"] != "EXPLICIT_RESTART",
        "parent_scope": parent_scope(parent, by_id),
        "behavior_start_index": start_index,
        "behavior_end_index": own_events[-1]["index"],
        "behavior_start_event_id": own_ids[0],
        "behavior_end_event_id": own_ids[-1],
        "behavior_event_ids": own_ids,
        "behavior_event_indices": [e["index"] for e in own_events],
        "window_context_event_ids": context_ids,
        "window_context_event_indices": [e["index"] for e in context],
        "window_context_end_index": context[-1]["index"],
        "exclusive_stop_event_id": stop["id"] if stop else None,
        "exclusive_stop_index": stop["index"] if stop else None,
        "exclusive_stop_action_type": stop["actionType"] if stop else None,
        "exclusive_stop_action": stop.get("action") if stop else None,
        "exclusive_stop_phase": stop.get("phase") if stop else None,
        "exclusive_stop_squad_id": stop.get("squadId") if stop else None,
        "stop_rule": stop_rule,
        "window_end_reason": stop_rule if stop else parent["end_reason"],
        "parent_right_censored": parent["right_censored"],
        "left_censored": parent["left_censored"],
        "right_censored": parent["right_censored"],
        "window_right_censored": not complete_window,
        "followup_complete_to_window_end": complete_window,
        "window_followup_complete": complete_window,
        "window_shot_ids": shot_ids,
        "shots_at_anchor_ids": at_anchor,
        "shots_strictly_after_anchor_ids": strictly_after,
        "behavior_phase_values": sorted(
            {e["phase"] for e in own_events if e.get("phase") is not None}
        ),
        "behavior_unknown_phase_event_ids": [e["id"] for e in own_events if e.get("phase") is None],
        "local_chain_refs": refs,
        "has_local_chain": bool(refs),
        "null_chain_event_ids": null_ids,
        "null_chain_event_indices": [by_id[x]["index"] for x in null_ids],
        "progression_event_ids": progression_ids,
        "has_pass_dribble_behavior": bool(progression_ids),
        "kmeans_base_eligible": main and bool(progression_ids),
        "kmeans_base_ineligible_reasons": reasons
        + ([] if progression_ids else ["NO_OBSERVED_PASS_OR_DRIBBLE"]),
        "apriori_base_eligible": main,
        "prefixspan_base_eligible": main,
        "sequence_base_ineligible_reasons": reasons,
        "sequence_final_eligibility_policy": "Token layer evaluates original-chain completeness and token applicability; preserve empty/single/unknown ledger rows; no segment-level denominator inflation.",
        "state_at_first_ft": anchor_state["state_before_contact"],
        "carry_interval_state": anchor_state["carry_interval_state"],
        "episode_result_id": eid,
    }
    result = {
        "episode_id": eid,
        "parent_id": pid,
        "match_id": parent["match_id"],
        "split": split,
        "header_variant": header_variant,
        "representation_variant": variant,
        "squad_id": own,
        "main_observation_eligible": main,
        "window_shot_ids": shot_ids,
        "shots_at_anchor_ids": at_anchor,
        "shots_strictly_after_anchor_ids": strictly_after,
        "window_nonpenalty_shot_ids": nonpenalty_ids,
        "observed_shot_count": len(shot_ids),
        "observed_nonpenalty_shot_count": len(nonpenalty_ids),
        "observed_xg": float(observed_xg),
        "observed_nonpenalty_xg": float(npxg),
        "shot_count_if_complete": len(shot_ids) if complete_window else None,
        "xg_if_complete": float(observed_xg) if complete_window else None,
        "nonpenalty_xg_if_complete": float(npxg) if complete_window else None,
        "followup_complete_to_window_end": complete_window,
        "window_right_censored": not complete_window,
        "parent_right_censored": parent["right_censored"],
        "outcome_status": status,
        "window_end_reason": episode["window_end_reason"],
        "window_box_anchor_ids": box_ids,
        "first_box_anchor_id_in_window": box_ids[0] if box_ids else None,
        "box_observation": "OBSERVED"
        if box_ids
        else "NOT_OBSERVED_WITHIN_COMPLETE_WINDOW"
        if complete_window
        else "UNKNOWN_CONTINUATION",
        "true_first_arrival_unknown_left_truncation": parent["left_censored"],
        "scope": "Observed facts within frozen first-FT episode; complete totals only for complete defined window; no causal or full-possession claim.",
    }
    return episode, result


def main():
    base = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=base)
    args = parser.parse_args()
    base = args.base
    cfg_path, split_path = (
        base / "configs/sample_policy_v1.json",
        base / "configs/match_split_v1.json",
    )
    cfg, split_cfg = read(cfg_path), read(split_path)
    assert cfg["status"] == "frozen_before_feature_token_tuning"
    split_by_match = {
        mid: name for name in ("development", "validation") for mid in split_cfg[name]["match_ids"]
    }
    assert len(split_by_match) == 306
    raw = base.parent / "IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data"
    rep, arr, joins = [
        base / "outputs" / x for x in ("representation_v0_1", "arrival_v0_1", "analysis_join_v0_1")
    ]
    out = base / "outputs/preprocessing_v1"
    out.mkdir(parents=True, exist_ok=True)
    paths = {"shot": joins / "shot_outcome.jsonl.gz", "local": rep / "local_chain.jsonl.gz"}
    for prefix, variant in (("", "primary"), ("sensitivity_", "sensitivity")):
        for key, folder, stem in (
            ("parents", rep, "parent_attack"),
            ("assignments", rep, "event_assignment"),
            ("arrivals", arr, "parent_arrival"),
            ("anchors", arr, "arrival_anchor"),
            ("anchor_states", joins, "state_at_anchor"),
        ):
            paths[variant + "_" + key] = folder / f"{prefix}{stem}.jsonl.gz"
    keys = list(paths)
    iterators = [groups(paths[key]) for key in keys]
    counts, coverage, examples, samples, issues = Counter(), Counter(), defaultdict(list), {}, []
    all_parents, all_episodes = set(), set()
    names = ("sample_parent_ledger", "episode_first_ft", "episode_result")
    temp_paths = {name: out / (name + ".jsonl.gz.tmp") for name in names}
    with ExitStack() as stack:
        streams = {}
        for name in names:
            handle = stack.enter_context(temp_paths[name].open("wb"))
            streams[name] = stack.enter_context(
                gzip.GzipFile(filename="", fileobj=handle, mode="wb", mtime=0)
            )
        for number, bundle in enumerate(itertools.zip_longest(*iterators), 1):
            if any(x is None for x in bundle) or len({x[0] for x in bundle}) != 1:
                raise ValueError("Input table match-order/cardinality mismatch")
            mid = bundle[0][0]
            data = {key: b[1] for key, b in zip(keys, bundle)}
            events = read(raw / "events" / f"events_{mid}.json")
            by_id = {e["id"]: e for e in events}
            shot_map = {s["shot_id"]: s for s in data["shot"]}
            assert set(shot_map) == {e["id"] for e in events if e["actionType"] == "SHOT"}
            ignored = isolated_headers(events, data["primary_parents"])
            replay_assignments, replay_parents, replay_chains = segment(
                mid, events, ignored, "header_context"
            )
            saved_alt = data["sensitivity_assignments"]
            assert len(replay_assignments) == len(saved_alt) == len(events)
            for saved, replay in zip(saved_alt, replay_assignments):
                assert all(saved[k] == replay[k] for k in ("event_id", "parent_id", "chain_id"))
            assert [p["parent_id"] for p in replay_parents] == [
                p["parent_id"] for p in data["sensitivity_parents"]
            ]
            counts["header_replay_exact_assignment_events"] += len(events)
            for variant, header_variant, chain_rows in (
                ("primary", "primary", data["local"]),
                ("sensitivity", "header_context", replay_chains),
            ):
                parents, assignments = (
                    data[variant + "_parents"],
                    {a["event_id"]: a for a in data[variant + "_assignments"]},
                )
                arrivals = {a["parent_id"]: a for a in data[variant + "_arrivals"]}
                anchors = {a["anchor_id"]: a for a in data[variant + "_anchors"]}
                states = {a["anchor_id"]: a for a in data[variant + "_anchor_states"]}
                chains = {c["chain_id"]: c for c in chain_rows}
                anchors_by_parent = defaultdict(list)
                for a in anchors.values():
                    anchors_by_parent[a["parent_id"]].append(a)
                assert set(arrivals) == {p["parent_id"] for p in parents}
                for parent in parents:
                    pid, split = parent["parent_id"], split_by_match[mid]
                    assert pid not in all_parents
                    all_parents.add(pid)
                    pa = arrivals[pid]
                    reasons = main_reasons(pa, cfg)
                    main = not reasons
                    ledger = {
                        "schema_version": "preprocessing_v1",
                        "sample_policy_version": cfg["version"],
                        "parent_id": pid,
                        "match_id": mid,
                        "squad_id": parent["squad_id"],
                        "period_id": parent["period_id"],
                        "split": split,
                        "header_variant": header_variant,
                        "representation_variant": variant,
                        "parent_scope": parent_scope(parent, by_id),
                        "first_ft_anchor_id": pa["first_ft_anchor_id"],
                        "first_ft_event_id": pa["first_ft_event_id"],
                        "first_ft_phase": pa["first_ft_phase"],
                        "first_ft_source": pa["first_ft_source"],
                        "first_ft_has_set_piece_id": pa["first_ft_has_set_piece_id"],
                        "main_observation_eligible": main,
                        "main_observation_reasons": reasons,
                        "observation_stratum": stratum(pa, cfg),
                        "episode_id": pid + ":FT:EP1" if pa["first_ft_anchor_id"] else None,
                    }
                    write(streams["sample_parent_ledger"], ledger)
                    counts[variant + ":" + split + ":parents"] += 1
                    coverage[
                        (
                            variant,
                            split,
                            "parent",
                            ledger["observation_stratum"],
                            pa["first_ft_source"] or "NO_FT",
                            pa["first_ft_phase"] or "NO_FT",
                            str(main),
                        )
                    ] += 1
                    if pa["first_ft_anchor_id"] is None:
                        continue
                    anchor = anchors[pa["first_ft_anchor_id"]]
                    episode, result = build_episode(
                        parent,
                        pa,
                        anchor,
                        states[anchor["anchor_id"]],
                        anchors_by_parent[pid],
                        assignments,
                        chains,
                        by_id,
                        shot_map,
                        split,
                        variant,
                        header_variant,
                        cfg,
                    )
                    assert episode["episode_id"] not in all_episodes
                    all_episodes.add(episode["episode_id"])
                    assert episode["main_observation_eligible"] == main
                    write(streams["episode_first_ft"], episode)
                    write(streams["episode_result"], result)
                    for label, value in (
                        ("episodes", 1),
                        ("main_observations", int(main)),
                        ("kmeans_base", int(episode["kmeans_base_eligible"])),
                        (
                            "main_no_pass_dribble",
                            int(main and not episode["has_pass_dribble_behavior"]),
                        ),
                        ("main_restart_origin", int(main and episode["restart_origin"])),
                        (
                            "main_shot_anchor",
                            int(main and episode["first_ft_anchor_action_type"] == "SHOT"),
                        ),
                        ("main_right_censored", int(main and episode["window_right_censored"])),
                        (
                            "main_internal_stop",
                            int(main and episode["exclusive_stop_event_id"] is not None),
                        ),
                        ("main_set_piece_id", int(main and episode["first_ft_has_set_piece_id"])),
                        (
                            "main_null_chain_anchor",
                            int(
                                main
                                and assignments[episode["first_ft_event_id"]]["chain_id"] is None
                            ),
                        ),
                        (
                            "main_complete_chains_in_right_censored_parent",
                            sum(
                                ref["chain_observation_complete"]
                                for ref in episode["local_chain_refs"]
                            )
                            if main and parent["right_censored"]
                            else 0,
                        ),
                    ):
                        counts[variant + ":" + split + ":" + label] += value
                    category_checks = (
                        ("shot_at_anchor", main and bool(result["shots_at_anchor_ids"])),
                        ("right_censored", main and episode["window_right_censored"]),
                        ("restart_origin_non_sp", main and episode["restart_origin"]),
                        (
                            "null_chain_anchor",
                            main and assignments[episode["first_ft_event_id"]]["chain_id"] is None,
                        ),
                        ("internal_window_stop", episode["exclusive_stop_event_id"] is not None),
                        ("left_truncated_separate", parent["left_censored"]),
                        ("set_piece_phase_separate", pa["first_ft_phase"] == "SET_PIECE"),
                    )
                    for category, condition in category_checks:
                        if condition and split == "development" and len(examples[category]) < 4:
                            examples[category].append({"episode": episode, "result": result})
                    if main and variant not in samples:
                        samples[variant] = {"ledger": ledger, "episode": episode, "result": result}
            if number % 50 == 0:
                print(
                    f"analytic samples {number}/306 matches, {len(all_episodes)} episodes",
                    flush=True,
                )
    for name in names:
        temp_paths[name].replace(out / (name + ".jsonl.gz"))
    manifest = {
        str(path.relative_to(base)): {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
        }
        for path in [
            cfg_path,
            split_path,
            base / "configs/segmentation_v0_1.json",
            base / "src/build_representation.py",
            *paths.values(),
        ]
    }
    (out / "sample_policy_input_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    outputs = {
        name: {
            "path": str(out / (name + ".jsonl.gz")),
            "sha256": hashlib.sha256((out / (name + ".jsonl.gz")).read_bytes()).hexdigest(),
            "bytes": (out / (name + ".jsonl.gz")).stat().st_size,
        }
        for name in names
    }
    summary = {
        "schema_version": "preprocessing_v1",
        "sample_policy_version": cfg["version"],
        "passed_accounting": not issues,
        "issues": issues,
        "counts": dict(counts),
        "all_parent_rows": len(all_parents),
        "all_episode_rows": len(all_episodes),
        "inputs": "sample_policy_input_manifest.json",
        "outputs": outputs,
        "policy_selected_using": "Frozen semantic rules and development coverage; validation receives unchanged application.",
        "no_models_fitted": True,
        "no_patterns_mined": True,
    }
    (out / "sample_policy_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "sample_policy_examples.json").write_text(
        json.dumps(examples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "episode_schema_sample.json").write_text(
        json.dumps(samples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (out / "sample_policy_coverage.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "representation_variant",
                "split",
                "unit",
                "observation_stratum",
                "source",
                "anchor_phase",
                "main_observation_eligible",
                "count",
            ]
        )
        for key, value in sorted(coverage.items()):
            writer.writerow([*key, value])
    report = base / "样本政策与分析片段冻结_v1.md"
    report.write_text(render_report(summary, cfg), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def render_report(summary, cfg):
    lines = [
        "# 主样本政策与分析片段冻结 v1",
        "",
        "日期：2026-11-24。未运行聚类、关联或序列挖掘。",
        "",
        f"保留两种头球分段下全部 {summary['all_parent_rows']:,} 个parent；有首次严格已观察前场到达者建立 {summary['all_episode_rows']:,} 个episode。每个parent一行账本，每个有FT parent一行episode和一行独立窗口结果。",
        "",
        "主观察总体固定为：首次严格已观察FT、parent非左截断，anchor phase属于IN_POSSESSION / ATTACKING_TRANSITION / SECOND_BALL。SET_PIECE、左截断与未知phase另层保留；setPiece.id独立记录，不单独用于排除。重启来源若进入时已非SP可以保留，并提供排除该来源的敏感性flag。",
        "",
        "行为窗口从strict FT index起（包含起点已在FT的合法PASS/DRIBBLE），只取同队；parent内首次后续同队SET_PIECE或任意实际重启动作之前截止。实际重启同时识别五种restart actionType及SHOT的点球/直接任意球action。到达元数据及先于anchor的供给/跨区carry不伪造为新增行为。父级全体事件ID、窗口全队context、窗口同队事件ID分别保留。",
        "",
        "SHOT正好位于anchor仍保留观察总体；没有PASS/DRIBBLE只单列K-means基础不适用原因，不改变总体。Apriori/PrefixSpan的原local链交集及空/一动作记录保留，最终共同资格由token层的链完整性/可判定性决定；内部segments不得增加support分母。",
        "",
        "local_chain_refs保留原chain_id、窗口事件/handling/ball IDs与终点原因；链完整性独立于父级，因此右删失parent里早先SHOT结束的链仍可完整。primary读取保存local表；header_context仅在内存重放冻结segmenter恢复未保存链终点，逐事件parent_id与chain_id必须和保存的敏感性assignment完全一致。",
        "",
        "结果在episode_result独立按新窗口重新计算SHOT列表与供应商xG，分at-anchor与strictly-after。observed_*是已观察事实；*_if_complete在未知后续时为空，不能把未观察到射门解释为完整零产出。主张限于定义窗口与已发生过程；没有补造左截断历史或未知后续。",
        "",
        "## 冻结及覆盖",
        "",
        "开发/验证整场划分继承match_split_v1（216/90）；只在开发侧做政策语义覆盖复核，未使用xG或结果选规则，验证侧仅应用冻结规则。",
        "",
        "| 变体 | split | parent账本 | 有FT episode | 主观察总体 | K-means基础 | 无PASS/DRIBBLE主观察 | 主总体右删失 | 主总体重启来源 | SHOT恰在anchor |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    c = summary["counts"]
    for variant in ("primary", "sensitivity"):
        for split in ("development", "validation"):

            def get(name):
                return c.get(variant + ":" + split + ":" + name, 0)

            lines.append(
                "| "
                + " | ".join(
                    map(
                        str,
                        [
                            variant,
                            split,
                            get("parents"),
                            get("episodes"),
                            get("main_observations"),
                            get("kmeans_base"),
                            get("main_no_pass_dribble"),
                            get("main_right_censored"),
                            get("main_restart_origin"),
                            get("main_shot_anchor"),
                        ],
                    )
                )
                + " |"
            )
    lines += [
        "",
        "完整分母按variant/split/source/phase及资格写入sample_policy_coverage.csv；开发侧真实SHOT起点、右删失、重启来源、左截断、SP案例写入sample_policy_examples.json。",
        "",
        "## 文件与连接",
        "",
        "- sample_parent_ledger.jsonl.gz：parent_id唯一，所有parent留账。",
        "- episode_first_ft.jsonl.gz：episode_id唯一，含split/state/行为窗口/原local引用/所有基础资格原因。",
        "- episode_result.jsonl.gz：episode_id一对一，窗口SHOT/xG与完整性。",
        "- episode_schema_sample.json：两变体真实样例。",
        "- sample_policy_input_manifest.json：政策、split、冻结分段代码和所有输入表SHA256。",
        "",
        "参数、特征缩放、token字典与模型选参仍属后续开发层；本政策不按验证表现重选样本。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
