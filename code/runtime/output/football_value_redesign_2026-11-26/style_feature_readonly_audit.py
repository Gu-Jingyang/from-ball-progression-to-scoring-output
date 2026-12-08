# Resolve portable paths before importing local analysis modules.
# ruff: noqa: E402
#!/usr/bin/env python3

# PORTABLE_RUNTIME_ROOT_V1
from pathlib import Path as _PortablePath


def _portable_runtime_root():
    for _candidate in _PortablePath(__file__).resolve().parents:
        if (_candidate / "Group/IMPECT_Project_实施").is_dir() and (_candidate / "output").is_dir():
            return _candidate
    raise FileNotFoundError("Cannot find packaged code/runtime containing Group and output")


_PORTABLE_RUNTIME_ROOT_TEXT = str(_portable_runtime_root())
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(_PORTABLE_RUNTIME_ROOT_TEXT)
PRE = ROOT / "Group/IMPECT_Project_实施/outputs/preprocessing_v1"
OUT = ROOT / "output/football_value_redesign_2026-11-26"


def rows(name):
    with gzip.open(PRE / (name + ".jsonl.gz"), "rt", encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


f = {}
totals = defaultdict(Counter)
evidence = defaultdict(Counter)
for x in rows("feature_table"):
    if x["header_variant"] != "primary":
        continue
    s = x["split"]
    c = totals[s]
    c["all_first_ft_episodes"] += 1
    if not x["main_observation_eligible"]:
        continue
    c["main"] += 1
    n = x["denominators"]["progression_actions"]
    c["no_progression"] += n == 0
    c["eligible"] += x["cluster_eligible"]
    c["eligible_one"] += x["cluster_eligible"] and n == 1
    c["eligible_ge2"] += x["cluster_eligible"] and n >= 2
    c["eligible_ge3"] += x["cluster_eligible"] and n >= 3
    c["eligible_ge4"] += x["cluster_eligible"] and n >= 4
    if x["cluster_eligible"]:
        f[x["episode_id"]] = x
        c["any_structural_na"] += any(a == "STRUCTURAL_NA" for a in x["applicability"].values())
        c["pass_form_structural_na"] += x["applicability"]["ground_pass_share"] == "STRUCTURAL_NA"
        c["pair_structural_na"] += x["applicability"]["back_then_forward_share"] == "STRUCTURAL_NA"
actions = defaultdict(list)
for a in rows("behavior_action_ledger"):
    if a["header_variant"] == "primary" and a["episode_id"] in f:
        actions[a["episode_id"]].append(a)
for eid, aa in actions.items():
    x = f[eid]
    s = x["split"]
    c = evidence[s]
    aa.sort(key=lambda a: a["index"])
    c["episodes"] += 1
    chains = defaultdict(list)
    for a in aa:
        chains[a["chain_id"]].append(a)
    c["one_local_chain"] += len(chains) == 1
    c["multiple_local_chains"] += len(chains) > 1
    flags = {
        "any_cross": any(a["form"] == "cross" for a in aa),
        "any_ground_to_box": any(
            a["form"] == "ground"
            and a["end_zone"] == "OPPONENT_BOX"
            and a["start_zone"] != "OPPONENT_BOX"
            for a in aa
        ),
        "any_carry_to_box": any(
            a["form"] == "carry"
            and a["end_zone"] == "OPPONENT_BOX"
            and a["start_zone"] != "OPPONENT_BOX"
            for a in aa
        ),
        "any_opposite_flank_pass": any(
            a["action_type"] == "PASS"
            and (
                (
                    str(a["start_lane"]).startswith("LEFT_")
                    and str(a["end_lane"]).startswith("RIGHT_")
                )
                or (
                    str(a["start_lane"]).startswith("RIGHT_")
                    and str(a["end_lane"]).startswith("LEFT_")
                )
            )
            for a in aa
        ),
        "any_wide_to_inside_ground": any(
            a["form"] == "ground"
            and a["start_lane"] in {"LEFT_WING", "RIGHT_WING"}
            and a["end_lane"] in {"LEFT_HALF_SPACE", "CENTER", "RIGHT_HALF_SPACE"}
            for a in aa
        ),
        "box_endpoint_first_two_progressions": any(a["end_zone"] == "OPPONENT_BOX" for a in aa[:2]),
    }
    for k, v in flags.items():
        c[k] += v
    recycle = False
    for chain in chains.values():
        seen_retreat = False
        for a in chain:
            if (
                a["start_depth_rank"] == 3
                and a["end_depth_rank"] is not None
                and a["end_depth_rank"] < 3
            ):
                seen_retreat = True
            if (
                seen_retreat
                and a["start_depth_rank"] is not None
                and a["start_depth_rank"] < 3
                and a["end_depth_rank"] is not None
                and a["end_depth_rank"] >= 3
            ):
                recycle = True
        for a, b in zip(chain, chain[1:]):
            dt = b["raw_time"] - a["raw_time"]
            c["within_chain_start_pairs"] += 1
            c["start_pair_positive_dt"] += dt > 0
            c["start_pair_zero_dt"] += dt == 0
            c["start_pair_negative_dt"] += dt < 0
    c["retreat_then_return_same_local_chain"] += recycle
    for a in aa:
        c["actions"] += 1
        c["geometry_known"] += a["geometry"] is not None
        c["five_lane_pair_known"] += a["start_lane"] is not None and a["end_lane"] is not None
        c["depth_pair_known"] += (
            a["start_depth_rank"] is not None and a["end_depth_rank"] is not None
        )
        c["raw_action_" + str(a["raw_action"])] += 1
for ep in rows("episode_first_ft"):
    if ep["header_variant"] != "primary" or not ep["main_observation_eligible"]:
        continue
    c = totals[ep["split"]]
    c["shot_at_anchor"] += ep["first_ft_anchor_action_type"] == "SHOT"
    c["anchors_already_box"] += (
        ep["first_ft_event_id"] in {ep["first_ft_event_id"]}
        and ep["first_ft_source"] is not None
        and any(
            r.get("contains_anchor") and ep["first_ft_event_id"] in r.get("shot_ids", [])
            for r in ep["local_chain_refs"]
        )
    )
    c["first_ft_source_" + str(ep["first_ft_source"])] += 1
report = {
    "scope": "Read-only availability audit; no clustering, no outcome-based selection; overlapping flags are not style classes or proportions that sum to 1.",
    "original_feature_groups": json.loads(
        (ROOT / "Group/IMPECT_Project_实施/configs/feature_dictionary_v1.json").read_text()
    )["feature_groups"],
    "population_counts": {k: dict(v) for k, v in totals.items()},
    "raw_derivable_geometry_and_tempo_evidence": {k: dict(v) for k, v in evidence.items()},
    "interpretation": "Current full first-FT episode unit cannot be renamed to full-attack or season-wide tactical style. Derived path families may be developed on eligible multi-action subset and simple/short processes retained separately; no new eligibility rule frozen here.",
}
# Remove an uninformative check accidentally equivalent to shot-at-anchor; original source uses no explicit start-zone on episode.
for c in report["population_counts"].values():
    c.pop("anchors_already_box", None)
(OUT / "style_feature_readonly_audit.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2) + "\n"
)
with (OUT / "style_signal_availability.csv").open("w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh)
    w.writerow(["signal", "development", "validation"])
    for k in sorted(set(evidence["development"]) | set(evidence["validation"])):
        w.writerow([k, evidence["development"][k], evidence["validation"][k]])
print(
    json.dumps(
        {
            "population": report["population_counts"],
            "evidence": report["raw_derivable_geometry_and_tempo_evidence"],
        },
        ensure_ascii=False,
        indent=2,
    )
)
