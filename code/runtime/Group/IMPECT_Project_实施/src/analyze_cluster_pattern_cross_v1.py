#!/usr/bin/env python3
"""Post hoc descriptive join of frozen clusters and all 48 frozen patterns.

Standard library only. No fitting, rematching, vocabulary changes, or outcome use.
The independently saved analysis_protocol.json predates this run's results.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs/cluster_pattern_cross_v1"
TEMP = BASE / "outputs/temporal_recheck_v1"
CLUSTERS = ("C0", "C1", "UNASSIGNED")
CATEGORIES = ("ONLY_A", "ONLY_B", "BOTH", "NEITHER_WITHIN_FROZEN_CONSTRAINT")
BANDS = ("ALL", "2", "3_4", "5_8", "9_plus")


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def save_rows(path, data):
    with path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as f:
            for row in data:
                f.write(
                    (
                        json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                        + "\n"
                    ).encode()
                )


def save_csv(name, data):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def keyed(data, key):
    result = {r[key]: r for r in data}
    assert len(result) == len(data), (key, "duplicate ID")
    return result


def cluster(row):
    value = row["cluster_label"]
    assert value in (None, 0, 1)
    return "UNASSIGNED" if value is None else f"C{value}"


def main_row(row):
    return row["header_variant"] == "primary" and row["main_observation_eligible"]


def pct(n, d):
    return 100 * n / d if d else None


def band(n):
    assert n >= 2
    return "2" if n == 2 else "3_4" if n <= 4 else "5_8" if n <= 8 else "9_plus"


def category(tid, matches, by_alias):
    a = tid in matches[by_alias["PS-F02"]]
    b = tid in matches[by_alias["PS-F04"]]
    return (
        "BOTH"
        if a and b
        else "ONLY_A"
        if a
        else "ONLY_B"
        if b
        else "NEITHER_WITHIN_FROZEN_CONSTRAINT"
    )


def load_split(split):
    if split == "development":
        assignments = rows(
            BASE / "outputs/kmeans_development_v1/cluster_assignment_development.jsonl.gz"
        )
        metadata = keyed(
            [
                r
                for r in rows(BASE / "outputs/preprocessing_v1/cluster_assignment_ledger.jsonl.gz")
                if r["split"] == split and r["in_primary_main_denominator"]
            ],
            "episode_id",
        )
        for r in assignments:
            r["progression_action_count"] = metadata[r["episode_id"]]["progression_action_count"]
        local = rows(BASE / "outputs/paired_mining_inputs_v1/main_local_coverage_ledger.jsonl.gz")
        common_context = rows(BASE / "outputs/paired_mining_inputs_v1/common_context.jsonl.gz")
        common_order = [r["transaction_id"] for r in common_context]
        match_rows = rows(
            BASE / "outputs/joint_pattern_freeze_v2/evidence/display_matched_chain_sets.jsonl.gz"
        )
        for r in match_rows:
            assert [common_order[i] for i in r["matched_chain_indices"]] == r[
                "matched_transaction_ids"
            ]
        matches = {r["pattern_id"]: set(r["matched_transaction_ids"]) for r in match_rows}
        obs = rows(TEMP / "patterns/development_main_episode_observability.jsonl.gz")
        anchors = rows(TEMP / "patterns/development_primary_parent_pattern_anchors.jsonl.gz")
    else:
        assignments = [
            r
            for r in rows(TEMP / "cluster/cluster_assignments_validation.jsonl.gz")
            if r["in_primary_main_denominator"]
        ]
        assert all(main_row(r) for r in assignments)
        local = [
            r
            for r in rows(TEMP / "patterns/all_local_observability_ledger.jsonl.gz")
            if main_row(r)
        ]
        match_rows = [
            r
            for r in rows(TEMP / "patterns/all48_matched_chain_sets.jsonl.gz")
            if r["header_variant"] == "primary"
        ]
        matches = {
            r["pattern_id"]: set(
                r["matched_transaction_ids_by_constraint"][
                    "unordered" if r["method"] == "apriori" else "primary"
                ]
            )
            for r in match_rows
        }
        obs = rows(TEMP / "patterns/main_episode_observability.jsonl.gz")
        anchors = rows(TEMP / "patterns/primary_parent_pattern_anchors.jsonl.gz")
    episodes = keyed(assignments, "episode_id")
    locals_by_id = keyed(local, "transaction_id")
    common = {k: r for k, r in locals_by_id.items() if r["common_eligible"]}
    observability = keyed([r for r in obs if main_row(r)], "episode_id")
    assert set(episodes) == set(observability)
    assert len(matches) == 48
    assert all(s <= common.keys() for s in matches.values())
    for r in local:
        e = episodes[r["episode_id"]]
        for field in ("parent_id", "match_id", "squad_id"):
            assert r[field] == e[field], (split, field)
    if split == "development":
        assert set(common) == set(common_order)
    return episodes, locals_by_id, common, matches, observability, anchors


def heatmap(table, registry):
    lookup = {(r["split"], r["cluster"], r["alias"]): r for r in table}
    col_width, row_height = 125, 23
    width, height = 1020, 1320
    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f7f9fc"/>',
        '<style>text{font-family:Arial,"PingFang SC",sans-serif;fill:#14283b}.t{font-size:12px}.h{font-size:13px;font-weight:700}</style>',
        '<text x="25" y="33" font-size="22" font-weight="700">All 48 frozen patterns × frozen coarse clusters</text>',
        '<text x="25" y="58" class="t">Confirmed common-chain matches / ALL arrivals in cluster (%). Overlapping columns; not style shares.</text>',
        '<text x="25" y="78" class="t">Coverage-sensitive lower bound: unknown/unassigned retained. Separate 216/90 views; post hoc description.</text>',
    ]
    for c, (split, label) in enumerate(
        (s, c) for s in ("development", "validation") for c in CLUSTERS
    ):
        x = 165 + c * col_width
        pieces.append(
            f'<text x="{x + 4}" y="111" class="h">{216 if split == "development" else 90} / {label}</text>'
        )
    for i, p in enumerate(registry):
        y = 125 + i * row_height
        pieces.append(f'<text x="25" y="{y + 16}" class="h">{p["alias"]}</text>')
        for c, (split, label) in enumerate(
            (s, c) for s in ("development", "validation") for c in CLUSTERS
        ):
            r = lookup[split, label, p["alias"]]
            value = r["arrival_observed_lower_bound_pct"]
            # Fixed 0–40% scale across both splits. This is not within-row normalization.
            alpha = min(value / 40, 1)
            rgb = tuple(round(239 + alpha * (target - 239)) for target in (50, 135, 170))
            x = 165 + c * col_width
            pieces.append(
                f'<rect x="{x}" y="{y}" width="{col_width - 5}" height="{row_height - 2}" fill="rgb{rgb}"/>'
            )
            pieces.append(
                f'<text x="{x + 8}" y="{y + 15}" class="t">{value:.2f}% ({r["matched_arrivals"]})</text>'
            )
    pieces += [
        '<text x="25" y="1260" class="t">C0/C1 are composition/scale groups, not two complete tactical styles. Carry-related mechanical dependence is expected.</text>',
        '<text x="25" y="1283" class="t">All 48 retained. AP = unordered combinations; PS = frozen constrained ordered continuations. See CSV for denominators.</text>',
        "</svg>",
    ]
    (OUT / "all48_cluster_heatmap.svg").write_text("\n".join(pieces), encoding="utf-8")


def run():
    protocol = read(OUT / "analysis_protocol.json")
    assert protocol["methods"]["fitting"] is False
    frozen = protocol["frozen_inputs"]
    for name, metadata in frozen.items():
        assert digest(BASE / name) == metadata["sha256"], ("input changed", name)
    registry = read(BASE / "outputs/football_diagnostics_v1/all48_alias_registry.json")
    by_alias = {r["alias"]: r["pattern_id"] for r in registry}
    alias_by_id = {v: k for k, v in by_alias.items()}
    assert len(by_alias) == 48
    vocabulary = {
        r["token_id"]: r["token"]
        for r in read(BASE / "configs/token_dictionary_v1.json")["vocabulary"]
    }
    dev_slots = keyed(
        rows(BASE / "outputs/paired_mining_inputs_v1/common_action_slots.jsonl.gz"),
        "transaction_id",
    )
    coverage, cross, unions, contrast, exact, review = [], [], [], [], [], []
    arrival_join, local_join = [], []
    summary = {
        "analysis_status": protocol["analysis_status"],
        "original_denominators_changed": False,
        "splits": {},
    }
    for split in ("development", "validation"):
        episodes, local, common, matches, obs, anchors = load_split(split)
        assert set(matches) == set(by_alias.values())
        present_by_local = defaultdict(set)
        present_by_episode = defaultdict(set)
        for pid, tids in matches.items():
            for tid in tids:
                present_by_local[tid].add(alias_by_id[pid])
                present_by_episode[common[tid]["episode_id"]].add(alias_by_id[pid])
        anchors_by_local = defaultdict(list)
        for a in anchors:
            if a["header_variant"] == "primary":
                anchors_by_local[a["transaction_id"]].append(a)
        excluded_known = defaultdict(set)
        if split == "validation":
            for a in rows(TEMP / "patterns/excluded_known_run_positive_lower_bounds.jsonl.gz"):
                if a["header_variant"] == "primary" and a["episode_id"] in episodes:
                    excluded_known[a["episode_id"]].add(alias_by_id[a["pattern_id"]])
        # A positive on an excluded local cannot occur in a fully observed negative arrival.
        for eid in excluded_known:
            assert not obs[eid]["episode_absence_fully_determinable"]
        local_by_episode = defaultdict(list)
        for tid, r in local.items():
            local_by_episode[r["episode_id"]].append(tid)
            local_join.append(
                {
                    "split": split,
                    "cluster": cluster(episodes[r["episode_id"]]),
                    **{
                        k: r[k]
                        for k in (
                            "transaction_id",
                            "episode_id",
                            "parent_id",
                            "match_id",
                            "squad_id",
                        )
                    },
                    "common_eligible": r["common_eligible"],
                    "original_progression_count": r["original_progression_count"],
                    "matched_frozen_aliases_common_only": sorted(present_by_local[tid]),
                    "noncommon_not_encoded_as_absent": not r["common_eligible"],
                }
            )
        for eid, e in episodes.items():
            observed = present_by_episode[eid]
            fully = obs[eid]["episode_absence_fully_determinable"]
            arrival_join.append(
                {
                    "split": split,
                    "cluster": cluster(e),
                    **{
                        k: e[k]
                        for k in (
                            "episode_id",
                            "parent_id",
                            "match_id",
                            "squad_id",
                            "team_name",
                            "progression_action_count",
                        )
                    },
                    "common_chain_count": sum(t in common for t in local_by_episode[eid]),
                    "all_local_count": len(local_by_episode[eid]),
                    "episode_absence_fully_determinable": fully,
                    "matched_frozen_aliases_common_only": sorted(observed),
                    "all_other_aliases_status": "CONFIRMED_ABSENT" if fully else "UNRESOLVED",
                    "excluded_known_run_positive_aliases_supplement_only": sorted(
                        excluded_known[eid]
                    ),
                    "unassigned_not_zero_padded": cluster(e) == "UNASSIGNED",
                }
            )
        split_summary = {
            "all_arrivals": len(episodes),
            "all_local_intersections": len(local),
            "common_chains": len(common),
            "sum_overlapping_pattern_chain_supports": sum(map(len, matches.values())),
            "any48_unique_chains": len(set().union(*matches.values())),
            "any48_unique_arrivals": sum(bool(v) for v in present_by_episode.values()),
            "by_cluster": {},
        }
        for label in (*CLUSTERS, "ALL"):
            eids = {eid for eid, r in episodes.items() if label == "ALL" or cluster(r) == label}
            tids = {tid for tid, r in common.items() if r["episode_id"] in eids}
            lids = {tid for tid, r in local.items() if r["episode_id"] in eids}
            common_eids = {common[tid]["episode_id"] for tid in tids}
            n, d = len(eids), len(tids)
            cov = {
                "split": split,
                "cluster": label,
                "all_arrivals": n,
                "all_local_intersections": len(lids),
                "common_chains": d,
                "arrivals_with_common_chain": len(common_eids),
                "arrivals_without_common_chain": n - len(common_eids),
                "absence_fully_determinable_arrivals": sum(
                    obs[e]["episode_absence_fully_determinable"] for e in eids
                ),
                "absence_not_fully_determinable_arrivals": sum(
                    not obs[e]["episode_absence_fully_determinable"] for e in eids
                ),
                "known_excluded_positive_arrivals_supplement_only": sum(
                    bool(excluded_known[e]) for e in eids
                ),
                "match_coverage": len({episodes[e]["match_id"] for e in eids}),
                "parent_coverage": len({episodes[e]["parent_id"] for e in eids}),
            }
            coverage.append(cov)
            if label != "ALL":
                split_summary["by_cluster"][label] = cov
            for p in registry:
                hit = matches[p["pattern_id"]] & tids
                hit_e = {common[t]["episode_id"] for t in hit}
                absent = {e for e in eids - hit_e if obs[e]["episode_absence_fully_determinable"]}
                unresolved = eids - hit_e - absent
                assert len(hit_e) + len(absent) + len(unresolved) == n
                cross.append(
                    {
                        "split": split,
                        "cluster": label,
                        "alias": p["alias"],
                        "pattern_id": p["pattern_id"],
                        "method": p["method"],
                        "representation": p["representation"],
                        "all_arrival_denominator": n,
                        "common_chain_denominator": d,
                        "matched_common_chains": len(hit),
                        "chain_support_pct": pct(len(hit), d),
                        "matched_arrivals": len(hit_e),
                        "arrival_observed_lower_bound_pct": pct(len(hit_e), n),
                        "confirmed_absent_arrivals": len(absent),
                        "unresolved_arrivals": len(unresolved),
                        "known_excluded_positive_unresolved_arrivals": len(
                            {e for e in unresolved if p["alias"] in excluded_known[e]}
                        ),
                        "matched_match_count": len({common[t]["match_id"] for t in hit}),
                        "matched_parent_count": len({common[t]["parent_id"] for t in hit}),
                    }
                )
            for family, pids in (
                ("any48", set(matches)),
                ("anyPS24", {p["pattern_id"] for p in registry if p["method"] == "prefixspan"}),
            ):
                hit = set().union(*(matches[p] for p in pids)) & tids
                hit_e = {common[t]["episode_id"] for t in hit}
                unions.append(
                    {
                        "split": split,
                        "cluster": label,
                        "family": family,
                        "unique_chains": len(hit),
                        "common_chain_denominator": d,
                        "unique_arrivals": len(hit_e),
                        "all_arrival_denominator": n,
                        "observed_arrival_lower_bound_pct": pct(len(hit_e), n),
                        "unique_matches": len({common[t]["match_id"] for t in hit}),
                        "unique_parents": len({common[t]["parent_id"] for t in hit}),
                    }
                )
            # Fixed same-ingredient contrast; do not interpret complements as all other tactical paths.
            candidates = matches[by_alias["AP-F01"]] & tids
            for stratum in BANDS:
                selected = {
                    t
                    for t in candidates
                    if stratum == "ALL" or band(common[t]["original_progression_count"]) == stratum
                }
                counts = Counter(category(t, matches, by_alias) for t in selected)
                for cat in CATEGORIES:
                    hit = {t for t in selected if category(t, matches, by_alias) == cat}
                    contrast.append(
                        {
                            "split": split,
                            "cluster": label,
                            "chain_action_band": stratum,
                            "category": cat,
                            "chain_count": counts[cat],
                            "AP_F01_chain_denominator": len(selected),
                            "category_pct_within_AP_F01": pct(counts[cat], len(selected)),
                            "match_count": len({common[t]["match_id"] for t in hit}),
                            "parent_count": len({common[t]["parent_id"] for t in hit}),
                            "arrival_count": len({common[t]["episode_id"] for t in hit}),
                        }
                    )
            for count in sorted({common[t]["original_progression_count"] for t in candidates}):
                selected = {
                    t for t in candidates if common[t]["original_progression_count"] == count
                }
                for cat in CATEGORIES:
                    hit = {t for t in selected if category(t, matches, by_alias) == cat}
                    exact.append(
                        {
                            "split": split,
                            "cluster": label,
                            "original_chain_action_count": count,
                            "category": cat,
                            "chain_count": len(hit),
                            "AP_F01_exact_count_denominator": len(selected),
                            "match_count": len({common[t]["match_id"] for t in hit}),
                        }
                    )
            if label == "ALL":
                continue
            for cat in CATEGORIES:
                selected = sorted(
                    (t for t in candidates if category(t, matches, by_alias) == cat),
                    key=lambda t: (common[t]["match_id"], t),
                )[:2]
                for tid in selected:
                    r, e = common[tid], episodes[common[tid]["episode_id"]]
                    if split == "development":
                        slots = dev_slots[tid]
                        actions = [
                            {
                                "token_id": token,
                                "token": vocabulary[token],
                                "event_id": event,
                                "raw_index": index,
                                "period_elapsed_ticks": tick,
                            }
                            for token, event, index, tick in zip(
                                r["fine_sequence_with_unknowns"],
                                slots["event_ids"],
                                slots["raw_indices"],
                                slots["period_elapsed_ticks"],
                            )
                        ]
                    else:
                        actions = [
                            {"token_record_id": token, "token": text, "raw_index": index}
                            for token, text, index in zip(
                                r["ordered_token_record_ids"],
                                r["ordered_raw_tokens_with_unknowns"],
                                r["original_raw_indices"],
                            )
                        ]
                    assert len(actions) == r["original_progression_count"]
                    review.append(
                        {
                            "split": split,
                            "cluster": label,
                            "contrast_category": cat,
                            **{
                                k: r[k]
                                for k in (
                                    "transaction_id",
                                    "episode_id",
                                    "parent_id",
                                    "match_id",
                                    "squad_id",
                                )
                            },
                            "team_name": e["team_name"],
                            "original_chain_action_count": len(actions),
                            "matched_frozen_aliases": sorted(present_by_local[tid]),
                            "progression_actions": actions,
                            "saved_first_parent_pattern_anchors_on_this_local": anchors_by_local[
                                tid
                            ],
                            "selection_rule": "first_two_sorted_match_id_transaction_id_per_split_cluster_category_no_outcomes",
                            "review_question": "Check ordering, local context, and omitted intervening actions. Neither means no A/B within frozen constraints, not no organization or failed attack.",
                            "effectiveness_inferred": False,
                        }
                    )
        summary["splits"][split] = split_summary
    save_csv("coverage_by_cluster.csv", coverage)
    save_csv("all48_cluster_cross.csv", cross)
    save_csv("overlap_union_coverage.csv", unions)
    save_csv("fixed_AP_F01_order_contrast.csv", contrast)
    save_csv("fixed_AP_F01_exact_action_counts.csv", exact)
    save_rows(OUT / "arrival_cluster_pattern_ledger.jsonl.gz", arrival_join)
    save_rows(OUT / "local_cluster_pattern_ledger.jsonl.gz", local_join)
    save_rows(OUT / "fixed_contrast_review_targets.jsonl.gz", review)
    heatmap(cross, registry)
    for name, metadata in frozen.items():
        assert digest(BASE / name) == metadata["sha256"], ("input modified during analysis", name)
    summary.update(
        {
            "all48_cross_rows": len(cross),
            "primary_cluster_rows_excluding_ALL": sum(r["cluster"] != "ALL" for r in cross),
            "review_target_count": len(review),
            "protected_input_count": len(frozen),
            "protected_inputs_unchanged": True,
            "protocol_sha256": digest(OUT / "analysis_protocol.json"),
            "code_sha256": digest(Path(__file__)),
            "overlap_handled_by_sets": True,
            "not_a_new_independent_holdout_test": True,
            "excluded_known_positives": "Application known-run positives retained separately from common support and marked on UNRESOLVED arrivals. Development excluded-known-positive supplementary matches were not separately frozen; no absence inferred there.",
        }
    )
    write(OUT / "analysis_summary.json", summary)
    write(
        OUT / "change_log.json",
        {
            "date": "2026-11-25",
            "change": "Add post hoc frozen cluster × frozen path description and auditable review targets",
            "reason": "Quantify complementary roles of existing models and improve the observation-to-football interpretation chain.",
            "denominators_before": {
                "development_arrivals": 16266,
                "validation_arrivals": 6836,
                "development_common_chains": 16759,
                "validation_common_chains": 6911,
            },
            "denominators_after": {
                "development_arrivals": 16266,
                "validation_arrivals": 6836,
                "development_common_chains": 16759,
                "validation_common_chains": 6911,
            },
            "refit_or_remine": False,
            "new_data": False,
            "narrative_change": "Preserve original question; label lateral-to-depth as post hoc interpretation focus. Human interpretation never substitutes missing effect evidence.",
            "slides_status": "Earlier slides are personal previews, not a submission draft or evidence source.",
        },
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()
