#!/usr/bin/env python3
"""Independent read-only-source reconstruction of frozen cluster/path joins.

Reads the original label, local ledger and frozen pattern match-set artifacts.
Does not import the analysis module, fit models, or mine new patterns. The
separate audit also checks every selected review action against supplier events.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs/cluster_pattern_cross_v1"
OUTPUT_DIR = BASE / "outputs"
T = OUTPUT_DIR / "temporal_recheck_v1/patterns"
RAW = BASE.parent / "IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"
CHECKS, FAILURES = [], []


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def check(label, truth, detail=None):
    (CHECKS if truth else FAILURES).append({"check": label, "detail": detail})


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def group(row):
    return {0: "C0", 1: "C1", None: "UNASSIGNED"}[row["cluster_label"]]


def percent(n, d):
    return 100 * n / d if d else None


def compare_csv(name, expected, keys):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as f:
        got = list(csv.DictReader(f))

    def key(r):
        return tuple(str(r[k]) for k in keys)

    want = {key(r): r for r in expected}
    actual = {key(r): r for r in got}
    check(name + ": unique row keys", len(actual) == len(got))
    check(
        name + ": exact row key set",
        want.keys() == actual.keys(),
        {"expected": len(want), "actual": len(actual)},
    )
    mismatches = []
    for k in want.keys() & actual.keys():
        for field, value in want[k].items():
            text = actual[k].get(field)
            if value is None:
                good = text == ""
            elif isinstance(value, (int, float)):
                try:
                    good = abs(float(text) - value) < 1e-10
                except (TypeError, ValueError):
                    good = False
            else:
                good = text == str(value)
            if not good:
                mismatches.append({"key": k, "field": field, "expected": value, "actual": text})
    check(name + ": independently rebuilt fields", not mismatches, mismatches[:20])


def fine_token(event):
    """Reconstruct semantic token directly from published raw event fields."""
    forms = {
        "LOW_PASS": "GROUND_PASS",
        "DIAGONAL_PASS": "GROUND_PASS",
        "CHIPPED_PASS": "AERIAL_PASS",
        "SHORT_AERIAL_PASS": "AERIAL_PASS",
        "LOW_CROSS": "CROSS",
        "HIGH_CROSS": "CROSS",
        "HEADER": "HEADER",
    }
    sides = {
        "LEFT_WING": "LEFT",
        "LEFT_HALF_SPACE": "LEFT",
        "CENTER": "CENTRE",
        "RIGHT_HALF_SPACE": "RIGHT",
        "RIGHT_WING": "RIGHT",
    }
    form = "CARRY" if event["actionType"] == "DRIBBLE" else forms.get(event["action"])
    start, end = event["start"], event["end"]
    dx = Decimal(str(end["adjCoordinates"]["x"])) - Decimal(str(start["adjCoordinates"]["x"]))
    dy = Decimal(str(end["adjCoordinates"]["y"])) - Decimal(str(start["adjCoordinates"]["y"]))
    if dx == dy == 0:
        direction = "STATIONARY"
    elif dx > abs(dy):
        direction = "FORWARD"
    elif -dx > abs(dy):
        direction = "BACKWARD"
    else:
        direction = "LATERAL"
    return "|".join(
        (
            form,
            direction,
            sides[start["lane"]],
            start["pitchPosition"],
            sides[end["lane"]],
            end["pitchPosition"],
        )
    )


def main():
    registry = read(OUTPUT_DIR / "football_diagnostics_v1/all48_alias_registry.json")
    aliases = {r["pattern_id"]: r["alias"] for r in registry}
    ids = {v: k for k, v in aliases.items()}
    vocab = {
        r["token_id"]: r["token"]
        for r in read(BASE / "configs/token_dictionary_v1.json")["vocabulary"]
    }
    protocol = read(OUT / "analysis_protocol.json")
    hashes = {p: sha(BASE / p) for p in protocol["frozen_inputs"]}
    check(
        "24 protected source files before audit",
        len(hashes) == 24
        and all(
            hashes[p] == meta["sha256"] and (BASE / p).stat().st_size == meta["bytes"]
            for p, meta in protocol["frozen_inputs"].items()
        ),
    )
    coverage, cross, union_rows, contrast, exact = [], [], [], [], []
    expected_review = {}
    independently_joined_episodes, independently_joined_locals = {}, {}
    split_audit = {}
    slot_map = {
        r["transaction_id"]: r
        for r in gz(OUTPUT_DIR / "paired_mining_inputs_v1/common_action_slots.jsonl.gz")
    }
    for split in ("development", "validation"):
        if split == "development":
            assignment = gz(
                OUTPUT_DIR / "kmeans_development_v1/cluster_assignment_development.jsonl.gz"
            )
            local = gz(OUTPUT_DIR / "paired_mining_inputs_v1/main_local_coverage_ledger.jsonl.gz")
            reference_context = gz(OUTPUT_DIR / "paired_mining_inputs_v1/common_context.jsonl.gz")
            frozen = gz(
                OUTPUT_DIR / "joint_pattern_freeze_v2/evidence/display_matched_chain_sets.jsonl.gz"
            )
            matchsets = {r["pattern_id"]: set(r["matched_transaction_ids"]) for r in frozen}
            obs_rows = gz(T / "development_main_episode_observability.jsonl.gz")
            anchor_rows = gz(T / "development_primary_parent_pattern_anchors.jsonl.gz")
            metadata = {
                r["episode_id"]: r
                for r in gz(OUTPUT_DIR / "preprocessing_v1/cluster_assignment_ledger.jsonl.gz")
                if r["split"] == split and r["in_primary_main_denominator"]
            }
        else:
            assignment = [
                r
                for r in gz(
                    OUTPUT_DIR
                    / "temporal_recheck_v1/cluster/cluster_assignments_validation.jsonl.gz"
                )
                if r["header_variant"] == "primary" and r["in_primary_main_denominator"]
            ]
            local = [
                r
                for r in gz(T / "all_local_observability_ledger.jsonl.gz")
                if r["header_variant"] == "primary" and r["main_observation_eligible"]
            ]
            frozen = [
                r
                for r in gz(T / "all48_matched_chain_sets.jsonl.gz")
                if r["header_variant"] == "primary"
            ]
            matchsets = {
                r["pattern_id"]: set(
                    r["matched_transaction_ids_by_constraint"][
                        "unordered" if r["method"] == "apriori" else "primary"
                    ]
                )
                for r in frozen
            }
            obs_rows = gz(T / "main_episode_observability.jsonl.gz")
            anchor_rows = gz(T / "primary_parent_pattern_anchors.jsonl.gz")
            metadata = {r["episode_id"]: r for r in assignment}
        episodes = {r["episode_id"]: r for r in assignment}
        all_local = {r["transaction_id"]: r for r in local}
        common = {k: v for k, v in all_local.items() if v["common_eligible"]}
        obs = {
            r["episode_id"]: r
            for r in obs_rows
            if r["header_variant"] == "primary" and r["main_observation_eligible"]
        }
        if split == "development":
            check(
                "development common context equals ledger set",
                set(common) == {r["transaction_id"] for r in reference_context},
            )
            ordered_context = [r["transaction_id"] for r in reference_context]
            check(
                "development frozen index and ID lists agree",
                all(
                    [ordered_context[i] for i in r["matched_chain_indices"]]
                    == r["matched_transaction_ids"]
                    for r in frozen
                ),
            )
        check(
            split + ": unique arrival/local IDs",
            len(episodes) == len(assignment) and len(all_local) == len(local),
        )
        check(split + ": identical main observability arrival IDs", set(episodes) == set(obs))
        check(
            split + ": all 48 frozen match sets common-only",
            set(matchsets) == set(aliases) and all(v <= set(common) for v in matchsets.values()),
        )
        check(
            split + ": local-to-arrival identity consistent",
            all(
                all(
                    r[f] == episodes[r["episode_id"]][f]
                    for f in ("parent_id", "match_id", "squad_id")
                )
                for r in local
            ),
        )
        excluded = defaultdict(set)
        if split == "validation":
            for r in gz(T / "excluded_known_run_positive_lower_bounds.jsonl.gz"):
                if r["header_variant"] == "primary" and r["episode_id"] in episodes:
                    excluded[r["episode_id"]].add(aliases[r["pattern_id"]])
        by_episode = defaultdict(list)
        hits_by_local = defaultdict(set)
        hits_by_episode = defaultdict(set)
        anchors = defaultdict(list)
        for row in anchor_rows:
            if row["header_variant"] == "primary":
                anchors[row["transaction_id"]].append(row)
        for tid, r in all_local.items():
            by_episode[r["episode_id"]].append(tid)
        for pid, tids in matchsets.items():
            for tid in tids:
                hits_by_local[tid].add(aliases[pid])
                hits_by_episode[common[tid]["episode_id"]].add(aliases[pid])
        for eid, e in episodes.items():
            independently_joined_episodes[split, eid] = {
                "cluster": group(e),
                "episode_id": eid,
                "parent_id": e["parent_id"],
                "match_id": e["match_id"],
                "squad_id": e["squad_id"],
                "team_name": e["team_name"],
                "progression_action_count": metadata[eid]["progression_action_count"],
                "common_chain_count": sum(t in common for t in by_episode[eid]),
                "all_local_count": len(by_episode[eid]),
                "episode_absence_fully_determinable": obs[eid][
                    "episode_absence_fully_determinable"
                ],
                "matched_frozen_aliases_common_only": sorted(hits_by_episode[eid]),
                "all_other_aliases_status": "CONFIRMED_ABSENT"
                if obs[eid]["episode_absence_fully_determinable"]
                else "UNRESOLVED",
                "excluded_known_run_positive_aliases_supplement_only": sorted(excluded[eid]),
                "unassigned_not_zero_padded": group(e) == "UNASSIGNED",
            }
        for tid, r in all_local.items():
            independently_joined_locals[split, tid] = {
                "cluster": group(episodes[r["episode_id"]]),
                **{
                    k: r[k]
                    for k in (
                        "transaction_id",
                        "episode_id",
                        "parent_id",
                        "match_id",
                        "squad_id",
                        "common_eligible",
                        "original_progression_count",
                    )
                },
                "matched_frozen_aliases_common_only": sorted(hits_by_local[tid]),
                "noncommon_not_encoded_as_absent": not r["common_eligible"],
            }
        for cl in ("C0", "C1", "UNASSIGNED", "ALL"):
            ee = {k for k, e in episodes.items() if cl == "ALL" or group(e) == cl}
            ll = {k for k, r in all_local.items() if r["episode_id"] in ee}
            cc = ll & set(common)
            ce = {common[t]["episode_id"] for t in cc}
            row = {
                "split": split,
                "cluster": cl,
                "all_arrivals": len(ee),
                "all_local_intersections": len(ll),
                "common_chains": len(cc),
                "arrivals_with_common_chain": len(ce),
                "arrivals_without_common_chain": len(ee - ce),
                "absence_fully_determinable_arrivals": sum(
                    obs[e]["episode_absence_fully_determinable"] for e in ee
                ),
                "absence_not_fully_determinable_arrivals": sum(
                    not obs[e]["episode_absence_fully_determinable"] for e in ee
                ),
                "known_excluded_positive_arrivals_supplement_only": sum(
                    bool(excluded[e]) for e in ee
                ),
                "match_coverage": len({episodes[e]["match_id"] for e in ee}),
                "parent_coverage": len({episodes[e]["parent_id"] for e in ee}),
            }
            coverage.append(row)
            for p in registry:
                hit = cc & matchsets[p["pattern_id"]]
                he = {common[t]["episode_id"] for t in hit}
                absent = {
                    e for e in ee if e not in he and obs[e]["episode_absence_fully_determinable"]
                }
                unresolved = ee - he - absent
                cross.append(
                    {
                        "split": split,
                        "cluster": cl,
                        "alias": p["alias"],
                        "pattern_id": p["pattern_id"],
                        "method": p["method"],
                        "representation": p["representation"],
                        "all_arrival_denominator": len(ee),
                        "common_chain_denominator": len(cc),
                        "matched_common_chains": len(hit),
                        "chain_support_pct": percent(len(hit), len(cc)),
                        "matched_arrivals": len(he),
                        "arrival_observed_lower_bound_pct": percent(len(he), len(ee)),
                        "confirmed_absent_arrivals": len(absent),
                        "unresolved_arrivals": len(unresolved),
                        "known_excluded_positive_unresolved_arrivals": sum(
                            p["alias"] in excluded[e] for e in unresolved
                        ),
                        "matched_match_count": len({common[t]["match_id"] for t in hit}),
                        "matched_parent_count": len({common[t]["parent_id"] for t in hit}),
                    }
                )
            for family, pids in (
                ("any48", set(matchsets)),
                ("anyPS24", {p["pattern_id"] for p in registry if p["method"] == "prefixspan"}),
            ):
                hit = cc & set().union(*(matchsets[pid] for pid in pids))
                he = {common[t]["episode_id"] for t in hit}
                union_rows.append(
                    {
                        "split": split,
                        "cluster": cl,
                        "family": family,
                        "unique_chains": len(hit),
                        "common_chain_denominator": len(cc),
                        "unique_arrivals": len(he),
                        "all_arrival_denominator": len(ee),
                        "observed_arrival_lower_bound_pct": percent(len(he), len(ee)),
                        "unique_matches": len({common[t]["match_id"] for t in hit}),
                        "unique_parents": len({common[t]["parent_id"] for t in hit}),
                    }
                )
            ap = cc & matchsets[ids["AP-F01"]]
            cat_tids = {
                "ONLY_A": ap & (matchsets[ids["PS-F02"]] - matchsets[ids["PS-F04"]]),
                "ONLY_B": ap & (matchsets[ids["PS-F04"]] - matchsets[ids["PS-F02"]]),
                "BOTH": ap & matchsets[ids["PS-F02"]] & matchsets[ids["PS-F04"]],
                "NEITHER_WITHIN_FROZEN_CONSTRAINT": ap
                - matchsets[ids["PS-F02"]]
                - matchsets[ids["PS-F04"]],
            }
            check(
                split + ": " + cl + " AP-F01 category partition",
                sum(map(len, cat_tids.values())) == len(ap)
                and set().union(*cat_tids.values()) == ap,
            )
            for band in ("ALL", "2", "3_4", "5_8", "9_plus"):

                def in_band(t):
                    n = common[t]["original_progression_count"]
                    return (
                        band == "ALL"
                        or (band == "2" and n == 2)
                        or (band == "3_4" and 3 <= n <= 4)
                        or (band == "5_8" and 5 <= n <= 8)
                        or (band == "9_plus" and n >= 9)
                    )

                selected = {t for t in ap if in_band(t)}
                for category, s in cat_tids.items():
                    hit = s & selected
                    contrast.append(
                        {
                            "split": split,
                            "cluster": cl,
                            "chain_action_band": band,
                            "category": category,
                            "chain_count": len(hit),
                            "AP_F01_chain_denominator": len(selected),
                            "category_pct_within_AP_F01": percent(len(hit), len(selected)),
                            "match_count": len({common[t]["match_id"] for t in hit}),
                            "parent_count": len({common[t]["parent_id"] for t in hit}),
                            "arrival_count": len({common[t]["episode_id"] for t in hit}),
                        }
                    )
            for n in sorted({common[t]["original_progression_count"] for t in ap}):
                selected = {t for t in ap if common[t]["original_progression_count"] == n}
                for category, s in cat_tids.items():
                    hit = s & selected
                    exact.append(
                        {
                            "split": split,
                            "cluster": cl,
                            "original_chain_action_count": n,
                            "category": category,
                            "chain_count": len(hit),
                            "AP_F01_exact_count_denominator": len(selected),
                            "match_count": len({common[t]["match_id"] for t in hit}),
                        }
                    )
            if cl != "ALL":
                for category, s in cat_tids.items():
                    for tid in sorted(s, key=lambda x: (common[x]["match_id"], x))[:2]:
                        expected_review[split, tid] = (
                            cl,
                            category,
                            common[tid],
                            episodes[common[tid]["episode_id"]],
                            anchors[tid],
                            sorted(hits_by_local[tid]),
                        )
        explicit_union_tids = set().union(*matchsets.values())
        explicit_union_eids = {common[tid]["episode_id"] for tid in explicit_union_tids}
        nonempty_hit_eids = {eid for eid, hit_aliases in hits_by_episode.items() if hit_aliases}
        check(
            split + ": any48 explicit arrival union equals nonempty aliases",
            explicit_union_eids == nonempty_hit_eids,
        )
        split_audit[split] = {
            "all_arrivals": len(episodes),
            "all_local_intersections": len(all_local),
            "common_local_chains": len(common),
            "cluster_arrivals": dict(Counter(group(r) for r in episodes.values())),
            "frozen_supports_all48": {aliases[p]: len(t) for p, t in matchsets.items()},
            "any48_unique_chains": len(explicit_union_tids),
            "any48_unique_arrivals": len(explicit_union_eids),
        }
    analysis_summary = read(OUT / "analysis_summary.json")
    for split, counts in split_audit.items():
        for key in ("any48_unique_chains", "any48_unique_arrivals"):
            check(
                split + ": analysis_summary " + key,
                analysis_summary["splits"][split][key] == counts[key],
                {
                    "expected_from_explicit_set_union": counts[key],
                    "actual_summary": analysis_summary["splits"][split][key],
                },
            )
    compare_csv("coverage_by_cluster.csv", coverage, ("split", "cluster"))
    compare_csv("all48_cluster_cross.csv", cross, ("split", "cluster", "alias"))
    compare_csv("overlap_union_coverage.csv", union_rows, ("split", "cluster", "family"))
    compare_csv(
        "fixed_AP_F01_order_contrast.csv",
        contrast,
        ("split", "cluster", "chain_action_band", "category"),
    )
    compare_csv(
        "fixed_AP_F01_exact_action_counts.csv",
        exact,
        ("split", "cluster", "original_chain_action_count", "category"),
    )
    for name, expected, key in (
        ("arrival_cluster_pattern_ledger.jsonl.gz", independently_joined_episodes, "episode_id"),
        ("local_cluster_pattern_ledger.jsonl.gz", independently_joined_locals, "transaction_id"),
    ):
        actual = gz(OUT / name)
        pairs = {(r["split"], r[key]): {k: v for k, v in r.items() if k != "split"} for r in actual}
        check(
            name + ": independently joined ledger", len(actual) == len(pairs) and pairs == expected
        )
    review = gz(OUT / "fixed_contrast_review_targets.jsonl.gz")
    check(
        "review target count and deterministic selection",
        len(review) == 31
        and len(expected_review) == 31
        and set(expected_review) == {(r["split"], r["transaction_id"]) for r in review},
    )
    raw_cache, raw_source_hashes, review_events = {}, {}, 0
    review_errors = []
    for r in review:
        k = r["split"], r["transaction_id"]
        cl, category, local, episode, anchors, aliases_expected = expected_review[k]
        okay = r["cluster"] == cl and r["contrast_category"] == category
        okay &= all(r[f] == local[f] for f in ("episode_id", "parent_id", "match_id", "squad_id"))
        okay &= (
            r["team_name"] == episode["team_name"]
            and r["matched_frozen_aliases"] == aliases_expected
        )
        okay &= (
            r["saved_first_parent_pattern_anchors_on_this_local"] == anchors
            and r["effectiveness_inferred"] is False
        )
        okay &= (
            len(r["progression_actions"])
            == local["original_progression_count"]
            == r["original_chain_action_count"]
        )
        if r["match_id"] not in raw_cache:
            p = RAW / f"events_{r['match_id']}.json"
            events = read(p)
            raw_cache[r["match_id"]] = {e["index"]: e for e in events}
            raw_source_hashes[p.name] = sha(p)
        for i, action in enumerate(r["progression_actions"]):
            event = raw_cache[r["match_id"]][action["raw_index"]]
            okay &= event["squadId"] == r["squad_id"]
            okay &= fine_token(event) == action["token"]
            if r["split"] == "development":
                slot = slot_map[r["transaction_id"]]
                okay &= action["event_id"] == event["id"] == slot["event_ids"][i]
                okay &= action["raw_index"] == slot["raw_indices"][i]
                okay &= action["period_elapsed_ticks"] == slot["period_elapsed_ticks"][i]
                okay &= vocab[action["token_id"]] == action["token"]
                okay &= action["token_id"] == local["fine_sequence_with_unknowns"][i]
            else:
                okay &= action["token_record_id"] == f"{r['episode_id']}:E{event['id']}"
                okay &= action["token_record_id"] == local["ordered_token_record_ids"][i]
                okay &= action["raw_index"] == local["original_raw_indices"][i]
                okay &= action["token"] == local["ordered_raw_tokens_with_unknowns"][i]
            review_events += 1
        for anchor in anchors:
            okay &= all(
                raw_cache[r["match_id"]][i]["id"] == e
                for i, e in zip(anchor["raw_index_tuple"], anchor["event_id_tuple"])
            )
            okay &= all(
                r["progression_actions"][i]["raw_index"] == raw
                for i, raw in zip(anchor["positions_zero_based"], anchor["raw_index_tuple"])
            )
        if not okay:
            review_errors.append(k)
    check(
        "all 31 review targets and raw supplier token/event provenance",
        not review_errors,
        {
            "failed_targets": review_errors,
            "verified_progression_actions": review_events,
            "raw_matches": len(raw_cache),
        },
    )
    check(
        "24 protected source files unchanged after audit",
        all(sha(BASE / p) == h for p, h in hashes.items()),
    )
    check(
        "main cross-table shape 288 cluster + 96 ALL",
        len(cross) == 384 and sum(r["cluster"] != "ALL" for r in cross) == 288,
    )
    limitations = [
        "Cross-cluster differences share behavior/count inputs with clustering and are descriptive; this is not an independent contribution or effectiveness test.",
        "Same coarse cluster does not mean the same full feature vector. Exact action-count strata reduce length ambiguity without removing composition/state confounding.",
        "COMMON-positive / fully observed absent / unresolved are the main three states. Excluded-local known positives are separate supplementary flags and never coded negative.",
        "Arrival means episode_id. Parent coverage uses parent_id separately; local chains and arrivals are not interchangeable denominators.",
        "Review targets reproduce event facts and frozen matches; they do not by themselves establish tactical intent, causal benefit, or optimal training interventions.",
        "The 90-match split was inspected before this post hoc cross-analysis; it is descriptive application, not a newly untouched confirmatory test.",
    ]
    result = {
        "schema": "independent_cluster_pattern_cross_audit_v1",
        "date": "2026-11-25",
        "status": "PASS" if not FAILURES else "FAIL",
        "independent_source_reconstruction": True,
        "analysis_module_imported": False,
        "passed_check_count": len(CHECKS),
        "failed_check_count": len(FAILURES),
        "checks": CHECKS,
        "failures": FAILURES,
        "reconstructed_counts": split_audit,
        "raw_review_source_hashes": raw_source_hashes,
        "interpretation_limits": limitations,
        "source_sha256": sha(Path(__file__)),
    }
    (OUT / "independent_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {k: result[k] for k in ("status", "passed_check_count", "failed_check_count")},
            ensure_ascii=False,
        )
    )
    if FAILURES:
        print(json.dumps(FAILURES, ensure_ascii=False, indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
