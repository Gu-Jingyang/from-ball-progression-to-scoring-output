#!/usr/bin/env python3
"""Build traceable behavior vectors and primary-development transforms; no mining."""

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

HANDLING = {"PASS", "RECEPTION", "DRIBBLE", "SHOT", "GK_CATCH"}
DEPTH_REGIONS = ["OWN_BOX", "FIRST_THIRD", "MIDDLE_THIRD", "FINAL_THIRD", "OPPONENT_BOX"]
DEPTH_RANK = {region: rank for rank, region in enumerate(DEPTH_REGIONS)}
ZONES = set(DEPTH_REGIONS)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def groups(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for mid, rows in itertools.groupby((json.loads(s) for s in f), key=lambda r: r["match_id"]):
            yield mid, list(rows)


def write(f, r):
    f.write(json.dumps(r, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def dtime(e):
    return Decimal(str(e["gameTime"]["gameTimeInSec"]))


def geometry(e):
    try:
        s = e["start"]["adjCoordinates"]
        t = e["end"]["adjCoordinates"]
        dx, dy = (
            Decimal(str(t["x"])) - Decimal(str(s["x"])),
            Decimal(str(t["y"])) - Decimal(str(s["y"])),
        )
        if not dx.is_finite() or not dy.is_finite():
            return None
    except (KeyError, TypeError, ArithmeticError):
        return None
    direction = (
        "STATIONARY"
        if dx == 0 and dy == 0
        else "FORWARD"
        if dx > abs(dy)
        else "BACKWARD"
        if -dx > abs(dy)
        else "LATERAL"
    )
    return {
        "direction": direction,
        "dx": str(dx),
        "dy": str(dy),
        "displacement": math.hypot(float(dx), float(dy)),
        "lateral_displacement": float(abs(dy)),
    }


def ratio(n, d):
    return n / d if d else None


def build_episode(ep, by_id, standard, cfg):
    refs = {eid: ref["chain_id"] for ref in ep["local_chain_refs"] for eid in ref["event_ids"]}
    actions = [by_id[eid] for eid in ep["progression_event_ids"]]
    actions.sort(key=lambda e: e["index"])
    forms = {a: name for name, values in cfg["pass_forms"].items() for a in values}
    n, dircounts, lanes, endzones, formcounts, numerators = (
        len(actions),
        Counter(),
        Counter(),
        Counter(),
        Counter(),
        Counter(),
    )
    startzones, transitions, depth_deltas = Counter(), Counter(), []
    ledger, disp, lateral, bychain = [], [], [], defaultdict(list)
    n_pass = n_carry = unknown_geometry = unknown_lane = unknown_pass_end_lane = unknown_zone = (
        unknown_start_zone
    ) = unknown_form = unknown_local = 0
    window_ids = set(ep["behavior_event_ids"])
    for e in actions:
        g = geometry(e)
        start, end = e.get("start") or {}, e.get("end") or {}
        sl, el, sz, ez = (
            start.get("lane"),
            end.get("lane"),
            start.get("pitchPosition"),
            end.get("pitchPosition"),
        )
        sr, er = DEPTH_RANK.get(sz), DEPTH_RANK.get(ez)
        depth_delta = er - sr if sr is not None and er is not None else None
        chain = refs.get(e["id"])
        form = forms.get(e.get("action")) if e["actionType"] == "PASS" else "carry"
        n_pass += e["actionType"] == "PASS"
        n_carry += e["actionType"] == "DRIBBLE"
        unknown_local += chain is None
        unknown_geometry += g is None
        unknown_lane += sl not in cfg["lanes"]
        unknown_pass_end_lane += e["actionType"] == "PASS" and el not in cfg["lanes"]
        unknown_zone += ez not in ZONES
        unknown_start_zone += sz not in ZONES
        unknown_form += e["actionType"] == "PASS" and form is None
        if g:
            dircounts[g["direction"]] += 1
            disp.append(g["displacement"])
            lateral.append(g["lateral_displacement"])
        if sl in cfg["lanes"]:
            lanes[sl] += 1
        if ez in ZONES:
            endzones[ez] += 1
        if sz in ZONES:
            startzones[sz] += 1
        if depth_delta is not None:
            transitions[sz + ">" + ez] += 1
            depth_deltas.append(depth_delta)
        if e["actionType"] == "PASS" and form:
            formcounts[form] += 1
        if e["actionType"] == "PASS" and sl in cfg["lanes"] and el in cfg["lanes"]:
            numerators["pass_known_two_lanes"] += 1
            numerators["opposite_flank_pass"] += (
                sl.startswith("LEFT_") and el.startswith("RIGHT_")
            ) or (sl.startswith("RIGHT_") and el.startswith("LEFT_"))
        contact_link = (
            standard[e["id"]].get("pass_contact_link") if e["actionType"] == "PASS" else None
        )
        contact_id = (contact_link or {}).get("linked_contact_event_id")
        row = {
            "match_id": ep["match_id"],
            "episode_id": ep["episode_id"],
            "parent_id": ep["parent_id"],
            "header_variant": ep["header_variant"],
            "split": ep["split"],
            "event_id": e["id"],
            "index": e["index"],
            "period_id": e["periodId"],
            "chain_id": chain,
            "raw_time": e["gameTime"]["gameTimeInSec"],
            "action_type": e["actionType"],
            "raw_action": e.get("action"),
            "form": form,
            "geometry": g,
            "start": e.get("start"),
            "end": e.get("end"),
            "start_lane": sl,
            "end_lane": el,
            "start_zone": sz,
            "end_zone": ez,
            "start_depth_rank": sr,
            "end_depth_rank": er,
            "depth_delta_steps": depth_delta,
            "pass_contact_link": contact_link,
            "linked_contact_in_episode_window": contact_id in window_ids
            if contact_id is not None
            else None,
            "linked_contact_in_same_local_chain": (
                refs.get(contact_id) == chain and chain is not None
            )
            if contact_id is not None
            else None,
            "at_first_ft_contact": e["id"] == ep["first_ft_event_id"],
        }
        ledger.append(row)
        if chain is not None:
            bychain[chain].append(row)
    valid_pairs, candidate_pairs, back_forward, lateral_forward = 0, 0, 0, 0
    for chain_rows in bychain.values():
        for a, b in zip(chain_rows, chain_rows[1:]):
            candidate_pairs += 1
            if a["geometry"] is None or b["geometry"] is None:
                continue
            valid_pairs += 1
            back_forward += (
                a["geometry"]["direction"] == "BACKWARD" and b["geometry"]["direction"] == "FORWARD"
            )
            lateral_forward += (
                a["geometry"]["direction"] == "LATERAL" and b["geometry"]["direction"] == "FORWARD"
            )
    own_handling = [
        by_id[eid] for eid in ep["parent_scope"]["own_handling_ids"] if eid in window_ids
    ]
    span = float(
        max((dtime(e) for e in own_handling), default=dtime(by_id[ep["first_ft_event_id"]]))
        - dtime(by_id[ep["first_ft_event_id"]])
    )
    if span < 0:
        raise ValueError("Negative observed span")
    values = {}
    for lane in cfg["lanes"]:
        values["start_" + lane.lower() + "_share"] = ratio(lanes[lane], sum(lanes.values()))
    for direction in ("FORWARD", "BACKWARD", "LATERAL", "STATIONARY"):
        values[direction.lower() + "_share"] = ratio(dircounts[direction], len(disp))
    for region in DEPTH_REGIONS:
        values["start_" + region.lower() + "_share"] = ratio(
            startzones[region], sum(startzones.values())
        )
        values["end_" + region.lower() + "_share"] = ratio(endzones[region], sum(endzones.values()))
    values.update(
        {
            "depth_advance_share": ratio(sum(d > 0 for d in depth_deltas), len(depth_deltas)),
            "depth_retreat_share": ratio(sum(d < 0 for d in depth_deltas), len(depth_deltas)),
            "depth_same_share": ratio(sum(d == 0 for d in depth_deltas), len(depth_deltas)),
            "mean_depth_delta_steps": ratio(sum(depth_deltas), len(depth_deltas)),
            "mean_abs_depth_delta_steps": ratio(
                sum(abs(d) for d in depth_deltas), len(depth_deltas)
            ),
            "log1p_mean_displacement": math.log1p(math.fsum(disp) / len(disp)) if disp else None,
            "log1p_mean_lateral_displacement": math.log1p(math.fsum(lateral) / len(lateral))
            if lateral
            else None,
            "carry_share": ratio(n_carry, n),
            "back_then_forward_share": ratio(back_forward, valid_pairs),
            "lateral_then_forward_share": ratio(lateral_forward, valid_pairs),
            "opposite_flank_pass_share": ratio(
                numerators["opposite_flank_pass"], numerators["pass_known_two_lanes"]
            ),
            "log1p_action_count": math.log1p(n),
            "log1p_observed_span_s": math.log1p(span),
        }
    )
    for form in ("ground", "aerial", "cross", "header"):
        values[form + ("_pass_share" if form in {"ground", "aerial", "header"} else "_share")] = (
            ratio(formcounts[form], sum(formcounts.values()))
        )
    reasons = []
    if not ep["main_observation_eligible"]:
        reasons.append("OUTSIDE_MAIN_OBSERVATION_POPULATION")
    if n == 0:
        reasons.append("NO_PASS_DRIBBLE_BEHAVIOR")
    if not ep["window_followup_complete"]:
        reasons.append("INCOMPLETE_WINDOW_ENDING")
    for count, reason in (
        (unknown_geometry, "UNKNOWN_PROGRESSION_GEOMETRY"),
        (unknown_lane, "UNKNOWN_START_LANE"),
        (unknown_pass_end_lane, "UNKNOWN_PASS_END_LANE"),
        (unknown_start_zone, "UNKNOWN_RECORDED_START_ZONE"),
        (unknown_zone, "UNKNOWN_RECORDED_END_ZONE"),
        (unknown_form, "UNKNOWN_PASS_FORM"),
        (unknown_local, "NO_LOCAL_CHAIN_MEMBERSHIP"),
    ):
        if count:
            reasons.append(reason)
    denominators = {
        "progression_actions": n,
        "passes": n_pass,
        "carries": n_carry,
        "known_start_lane": sum(lanes.values()),
        "known_geometry": len(disp),
        "known_start_zone": sum(startzones.values()),
        "known_end_zone": sum(endzones.values()),
        "known_depth_pair": len(depth_deltas),
        "recognized_pass_form": sum(formcounts.values()),
        "valid_consecutive_progression_pairs": valid_pairs,
        "candidate_consecutive_progression_pairs": candidate_pairs,
        "passes_with_two_known_lanes": numerators["pass_known_two_lanes"],
    }
    applicability = {}
    for key, value in values.items():
        if value is not None:
            applicability[key] = (
                "OBSERVED_KNOWN_SUBSET"
                if any(
                    (
                        unknown_geometry,
                        unknown_lane,
                        unknown_pass_end_lane,
                        unknown_start_zone,
                        unknown_zone,
                        unknown_form,
                        unknown_local,
                    )
                )
                else "OBSERVED"
            )
        elif key in {
            "ground_pass_share",
            "aerial_pass_share",
            "cross_share",
            "header_pass_share",
            "opposite_flank_pass_share",
        }:
            applicability[key] = "STRUCTURAL_NA" if n_pass == 0 else "UNKNOWN"
        elif key in {"back_then_forward_share", "lateral_then_forward_share"}:
            applicability[key] = (
                "STRUCTURAL_NA" if candidate_pairs == 0 and unknown_local == 0 else "UNKNOWN"
            )
        else:
            applicability[key] = "STRUCTURAL_NA" if n == 0 else "UNKNOWN"
    row = {
        "match_id": ep["match_id"],
        "episode_id": ep["episode_id"],
        "parent_id": ep["parent_id"],
        "header_variant": ep["header_variant"],
        "split": ep["split"],
        "squad_id": ep["squad_id"],
        "main_observation_eligible": ep["main_observation_eligible"],
        "cluster_eligible": not reasons,
        "cluster_ineligibility_reasons": reasons,
        "window_followup_complete": ep["window_followup_complete"],
        "behavior_event_ids": [e["id"] for e in actions],
        "features": values,
        "denominators": denominators,
        "numerators": {
            "start_lanes": dict(lanes),
            "directions": dict(dircounts),
            "start_zones": dict(startzones),
            "end_zones": dict(endzones),
            "depth_transitions": dict(transitions),
            "depth_advance": sum(d > 0 for d in depth_deltas),
            "depth_retreat": sum(d < 0 for d in depth_deltas),
            "depth_same": sum(d == 0 for d in depth_deltas),
            "depth_delta_sum": sum(depth_deltas),
            "depth_abs_delta_sum": sum(abs(d) for d in depth_deltas),
            "pass_forms": dict(formcounts),
            "back_then_forward": back_forward,
            "lateral_then_forward": lateral_forward,
            "opposite_flank_pass": numerators["opposite_flank_pass"],
        },
        "observed_span_s": span,
        "applicability": applicability,
        "unknown_counts": {
            "geometry": unknown_geometry,
            "start_lane": unknown_lane,
            "start_zone": unknown_start_zone,
            "end_zone": unknown_zone,
            "pass_end_lane": unknown_pass_end_lane,
            "pass_form": unknown_form,
            "local_chain": unknown_local,
        },
        "note": "Partial descriptive ratios retained; unknown exclusions are explicit. Only whitelisted features enter model_input.",
    }
    return row, ledger


def run(base):
    cfgpath = base / "configs" / "feature_dictionary_v1.json"
    cfg = read(cfgpath)
    out = base / "outputs" / "preprocessing_v1"
    epfile = out / "episode_first_ft.jsonl.gz"
    standard_iter = iter(
        groups(base / "outputs" / "representation_v0_1" / "standard_action.jsonl.gz")
    )
    raw = base.parent / "IMPECT" / "IMPECT_DM_Candidate_2026-11-24" / "raw" / "data" / "events"
    columns = [c for group in cfg["feature_groups"].values() for c in group["columns"]]
    assert len(columns) == len(set(columns)) == 36
    counts, reasons, fit_values = Counter(), Counter(), {c: [] for c in columns}
    with (
        gzip.open(out / "feature_table.jsonl.gz", "wt", encoding="utf-8") as table,
        gzip.open(out / "behavior_action_ledger.jsonl.gz", "wt", encoding="utf-8") as ledger,
    ):
        for mid, episodes in groups(epfile):
            smid, standard_rows = next(standard_iter)
            if mid != smid:
                raise ValueError("Episode/standard match ordering mismatch")
            std = {r["event_id"]: r for r in standard_rows}
            events = read(raw / f"events_{mid}.json")
            by_id = {e["id"]: e for e in events}
            for ep in episodes:
                row, action_rows = build_episode(ep, by_id, std, cfg)
                if set(row["features"]) != set(columns):
                    raise ValueError("Unexpected feature columns")
                write(table, row)
                for a in action_rows:
                    write(ledger, a)
                key = ep["header_variant"] + ":" + ep["split"]
                counts[key + ":episodes"] += 1
                counts[key + ":main_observations"] += ep["main_observation_eligible"]
                counts[key + ":cluster_eligible"] += row["cluster_eligible"]
                counts[key + ":actions"] += len(action_rows)
                counts[key + ":one_action_cluster_eligible"] += (
                    row["cluster_eligible"] and len(action_rows) == 1
                )
                for reason in row["cluster_ineligibility_reasons"]:
                    reasons[(key, reason)] += 1
                if (
                    ep["header_variant"] == "primary"
                    and ep["split"] == "development"
                    and row["cluster_eligible"]
                ):
                    counts["fit_episodes"] += 1
                    for c, v in row["features"].items():
                        if v is not None:
                            fit_values[c].append(v)
    if next(standard_iter, None) is not None:
        raise ValueError("Unconsumed standard matches")
    stats = {}
    for c in columns:
        values = fit_values[c]
        mean = math.fsum(values) / len(values) if values else None
        std = (
            math.sqrt(math.fsum((v - mean) ** 2 for v in values) / len(values)) if values else None
        )
        stats[c] = {
            "n_applicable": len(values),
            "mean": mean,
            "population_std": std,
            "active": std is not None and std > 1e-12,
            "structural_na_impute": mean,
        }
    group_indices = {}
    for name, group in cfg["feature_groups"].items():
        active = sum(stats[c]["active"] for c in group["columns"])
        group_indices[name] = [columns.index(c) for c in group["columns"]]
        for c in group["columns"]:
            stats[c]["group"] = name
            stats[c]["group_factor"] = (
                math.sqrt(group["weight"] / active) if stats[c]["active"] else 0.0
            )
    fit = {
        "version": "feature_transform_v1.1_depth",
        "fit_variant": "primary",
        "fit_split": "development",
        "fit_episodes": counts["fit_episodes"],
        "columns": columns,
        "statistics": stats,
        "z_clip_abs": 4,
        "group_indices": group_indices,
        "scale_only_indices": group_indices["scale"],
        "without_scale_indices": [
            i for i in range(len(columns)) if i not in group_indices["scale"]
        ],
        "no_applicable_policy": "mean/std remain null; inactive zero matrix column, not an invented fitted mean",
        "config_sha256": hashlib.sha256(cfgpath.read_bytes()).hexdigest(),
    }
    (out / "feature_transform.json").write_text(
        json.dumps(fit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    sample_ids, clips = defaultdict(list), Counter()
    with (
        gzip.open(out / "feature_table.jsonl.gz", "rt", encoding="utf-8") as table,
        gzip.open(out / "feature_matrix.jsonl.gz", "wt", encoding="utf-8") as matrix,
    ):
        for line in table:
            row = json.loads(line)
            if not row["cluster_eligible"]:
                continue
            vector, imputed = [], []
            for c in columns:
                stat, value = stats[c], row["features"][c]
                if value is None:
                    if row["applicability"][c] != "STRUCTURAL_NA":
                        raise ValueError("Unknown feature cannot enter clustering matrix")
                    imputed.append(c)
                if not stat["active"]:
                    vector.append(0.0)
                    continue
                z = 0.0 if value is None else (value - stat["mean"]) / stat["population_std"]
                if abs(z) > 4:
                    clips[(row["header_variant"], row["split"], c)] += 1
                vector.append(max(-4, min(4, z)) * stat["group_factor"])
            write(
                matrix,
                {
                    "match_id": row["match_id"],
                    "episode_id": row["episode_id"],
                    "parent_id": row["parent_id"],
                    "header_variant": row["header_variant"],
                    "split": row["split"],
                    "model_input": vector,
                    "structural_na_columns": imputed,
                    "transform_version": "feature_transform_v1.1_depth",
                },
            )
            sample_ids[row["header_variant"] + ":" + row["split"]].append(row["episode_id"])
    (out / "feature_model_samples.json").write_text(
        json.dumps(dict(sample_ids), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "stage": "behavior_feature_preprocessing_no_models_fitted",
        "feature_count": len(columns),
        "groups": cfg["feature_groups"],
        "counts": dict(counts),
        "ineligibility_counts": [
            {"population": a, "reason": b, "count": n} for (a, b), n in reasons.items()
        ],
        "clipped_values": [
            {"variant": a, "split": b, "feature": c, "count": n} for (a, b, c), n in clips.items()
        ],
        "model_input_columns": columns,
        "fit": "primary-development cluster-eligible only; one transform applied unchanged to all variants/sides",
        "audit_contract": "Read separate preprocessing_post_audit and freeze manifest for final readiness; no clustering or mining in this builder",
    }
    (out / "feature_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"feature_count": len(columns), "counts": dict(counts)}, ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[1])
    run(p.parse_args().base)
