#!/usr/bin/env python3
"""Make every descriptive episode's pre-model assignment status explicit.

This script does not fit a model, repair missing observations, or create a
vector for an excluded episode.  It independently checks the saved feature
matrix against the full episode/feature ledgers and the fitted transform.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


STATUS_ORDER = [
    "OUTSIDE_MAIN_POPULATION",
    "ELIGIBLE_PENDING_MODEL",
    "NOT_ASSIGNABLE_NO_BEHAVIOR",
    "NOT_ASSIGNABLE_INCOMPLETE_WINDOW",
    "NOT_ASSIGNABLE_MISSING_FEATURE_INFORMATION",
    "NOT_ASSIGNABLE_OTHER_FEATURE_POLICY",
]


def grouped(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for match_id, rows in itertools.groupby(
            (json.loads(line) for line in stream if line.strip()),
            key=lambda row: row["match_id"],
        ):
            yield match_id, list(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_write(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


class Audit:
    def __init__(self):
        self.checks = Counter()
        self.errors = Counter()
        self.examples = []

    def check(self, name, condition, **context):
        self.checks[name] += 1
        if not condition:
            self.errors[name] += 1
            if len(self.examples) < 500:
                self.examples.append({"check": name, **context})

    def indexed(self, rows, kind):
        result = {}
        for row in rows:
            episode_id = row["episode_id"]
            self.check(kind + "_unique_episode", episode_id not in result, episode_id=episode_id)
            result[episode_id] = row
        return result


def missing_information(feature):
    """Separate genuine unknowns from mathematically inapplicable ratios."""
    reasons = feature.get("cluster_ineligibility_reasons", [])
    if any(
        reason.startswith("UNKNOWN_") or reason == "NO_LOCAL_CHAIN_MEMBERSHIP" for reason in reasons
    ):
        return True
    if any(value > 0 for value in feature.get("unknown_counts", {}).values()):
        return True
    return any(
        value is None and feature.get("applicability", {}).get(column) != "STRUCTURAL_NA"
        for column, value in feature.get("features", {}).items()
    )


def status_for(episode, feature):
    # Hierarchy supplies mutually exclusive rows; all overlapping causes remain
    # in eligibility_reasons and the separate reason coverage table.
    if not episode["main_observation_eligible"]:
        return "OUTSIDE_MAIN_POPULATION"
    if feature["cluster_eligible"]:
        return "ELIGIBLE_PENDING_MODEL"
    if not episode["progression_event_ids"]:
        return "NOT_ASSIGNABLE_NO_BEHAVIOR"
    if not episode["window_followup_complete"]:
        return "NOT_ASSIGNABLE_INCOMPLETE_WINDOW"
    if missing_information(feature):
        return "NOT_ASSIGNABLE_MISSING_FEATURE_INFORMATION"
    return "NOT_ASSIGNABLE_OTHER_FEATURE_POLICY"


def dimensions(row):
    return [
        ("overall", "ALL"),
        ("team", str(row["squad_id"])),
        ("state", row["score_state"] or "UNKNOWN"),
        ("source", row["first_ft_source"] or "UNKNOWN"),
        ("phase", row["first_ft_phase"] or "UNKNOWN"),
        ("match_team", f"{row['match_id']}:{row['squad_id']}"),
    ]


def csv_write(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(base):
    out = base / "outputs" / "preprocessing_v1"
    paths = {
        "episodes": out / "episode_first_ft.jsonl.gz",
        "features": out / "feature_table.jsonl.gz",
        "matrix": out / "feature_matrix.jsonl.gz",
        "transform": out / "feature_transform.json",
    }
    before = {name: (path.stat().st_size, path.stat().st_mtime_ns) for name, path in paths.items()}
    transform = json.loads(paths["transform"].read_text(encoding="utf-8"))
    columns = transform["columns"]
    stats = transform["statistics"]
    squad_path = (
        base.parent
        / "IMPECT"
        / "IMPECT_DM_Candidate_2026-11-24"
        / "raw"
        / "data"
        / "squads"
        / "squads_743.json"
    )
    teams = {row["id"]: row["name"] for row in json.loads(squad_path.read_text(encoding="utf-8"))}
    audit = Audit()
    audit.check("unique_feature_columns", len(columns) == len(set(columns)))
    coverage, reason_coverage = defaultdict(Counter), Counter()
    samples = defaultdict(list)
    totals = Counter()
    feature_iter = iter(grouped(paths["features"]))
    matrix_iter = iter(grouped(paths["matrix"]))
    next_features, next_matrix = next(feature_iter, None), next(matrix_iter, None)
    ledger_path = out / "cluster_assignment_ledger.jsonl.gz"
    with gzip.open(ledger_path, "wt", encoding="utf-8") as stream:
        for match_id, episode_rows in grouped(paths["episodes"]):
            audit.check(
                "feature_match_group_present",
                next_features is not None and next_features[0] == match_id,
                match_id=match_id,
            )
            if next_features is None or next_features[0] != match_id:
                raise ValueError(f"Missing/misaligned feature group for match {match_id}")
            episodes = audit.indexed(episode_rows, "episode")
            features = audit.indexed(next_features[1], "feature")
            if next_matrix is not None and next_matrix[0] == match_id:
                matrix = audit.indexed(next_matrix[1], "matrix")
                next_matrix = next(matrix_iter, None)
            else:
                matrix = {}
            audit.check(
                "episode_feature_identity", set(episodes) == set(features), match_id=match_id
            )
            expected_matrix = {key for key, value in features.items() if value["cluster_eligible"]}
            audit.check(
                "matrix_exactly_eligible_episodes",
                set(matrix) == expected_matrix,
                match_id=match_id,
                extra=sorted(set(matrix) - expected_matrix),
                missing=sorted(expected_matrix - set(matrix)),
            )
            for episode_id, episode in episodes.items():
                feature = features[episode_id]
                model = matrix.get(episode_id)
                context = {"episode_id": episode_id}
                for key in (
                    "match_id",
                    "parent_id",
                    "header_variant",
                    "split",
                    "squad_id",
                    "main_observation_eligible",
                    "window_followup_complete",
                ):
                    audit.check(
                        "feature_episode_metadata_" + key,
                        feature.get(key) == episode.get(key),
                        **context,
                    )
                reasons = feature["cluster_ineligibility_reasons"]
                n = len(episode["progression_event_ids"])
                audit.check(
                    "action_identity",
                    feature["behavior_event_ids"] == episode["progression_event_ids"],
                    **context,
                )
                audit.check(
                    "action_denominator",
                    feature["denominators"]["progression_actions"] == n,
                    **context,
                )
                audit.check(
                    "eligible_iff_no_reasons",
                    feature["cluster_eligible"] == (len(reasons) == 0),
                    **context,
                )
                audit.check(
                    "all_feature_columns_retained",
                    set(feature["features"]) == set(columns),
                    **context,
                )
                audit.check(
                    "eligible_requires_main",
                    not feature["cluster_eligible"] or episode["main_observation_eligible"],
                    **context,
                )
                audit.check(
                    "eligible_requires_behavior",
                    not feature["cluster_eligible"] or n > 0,
                    **context,
                )
                audit.check(
                    "eligible_requires_complete_window",
                    not feature["cluster_eligible"] or episode["window_followup_complete"],
                    **context,
                )
                audit.check(
                    "eligible_requires_known_information",
                    not feature["cluster_eligible"] or not missing_information(feature),
                    **context,
                )
                structural = [
                    column
                    for column in columns
                    if feature["applicability"][column] == "STRUCTURAL_NA"
                ]
                unknown = [
                    column
                    for column in columns
                    if feature["features"][column] is None and column not in structural
                ]
                status = status_for(episode, feature)
                if model is not None:
                    for key in ("match_id", "parent_id", "header_variant", "split"):
                        audit.check(
                            "matrix_episode_metadata_" + key,
                            model.get(key) == episode.get(key),
                            **context,
                        )
                    vector = model["model_input"]
                    audit.check("matrix_dimension", len(vector) == len(columns), **context)
                    audit.check(
                        "matrix_finite",
                        all(isinstance(x, (int, float)) and math.isfinite(x) for x in vector),
                        **context,
                    )
                    audit.check(
                        "matrix_structural_mask",
                        model["structural_na_columns"] == structural,
                        **context,
                    )
                    expected = []
                    for column in columns:
                        stat, value = stats[column], feature["features"][column]
                        if value is None:
                            audit.check(
                                "no_unknown_feature_imputation",
                                column in structural,
                                column=column,
                                **context,
                            )
                        if not stat["active"]:
                            expected.append(0.0)
                        else:
                            z = (
                                0.0
                                if value is None
                                else (value - stat["mean"]) / stat["population_std"]
                            )
                            clip = transform["z_clip_abs"]
                            expected.append(max(-clip, min(clip, z)) * stat["group_factor"])
                    audit.check(
                        "matrix_matches_observed_transform",
                        len(vector) == len(expected)
                        and all(
                            math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)
                            for a, b in zip(vector, expected)
                        ),
                        **context,
                    )
                    totals["eligible_all_zero_vectors"] += all(value == 0 for value in vector)
                state = episode.get("state_at_first_ft") or {}
                row = {
                    "schema_version": "cluster_assignment_ledger_v1",
                    "episode_id": episode_id,
                    "parent_id": episode["parent_id"],
                    "match_id": match_id,
                    "squad_id": episode["squad_id"],
                    "team_name": teams.get(episode["squad_id"]),
                    "header_variant": episode["header_variant"],
                    "split": episode["split"],
                    "first_ft_source": episode.get("first_ft_source"),
                    "first_ft_phase": episode.get("first_ft_phase"),
                    "score_state": state.get("score_state"),
                    "score_difference": state.get("score_difference"),
                    "team_players": state.get("team_players"),
                    "opponent_players": state.get("opponent_players"),
                    "main_observation_eligible": episode["main_observation_eligible"],
                    "main_observation_reasons": episode.get("main_observation_reasons", []),
                    "cluster_assignment_status": status,
                    "cluster_eligible": feature["cluster_eligible"],
                    "cluster_label": None,
                    "label_status": "NO_CLUSTER_MODEL_FITTED",
                    "eligibility_reasons": reasons,
                    "primary_status_reason": status,
                    "model_matrix_present": model is not None,
                    "progression_action_count": n,
                    "empty_behavior": n == 0,
                    "one_action_behavior": n == 1,
                    "window_followup_complete": episode["window_followup_complete"],
                    "window_end_reason": episode.get("window_end_reason"),
                    "unknown_feature_information": missing_information(feature),
                    "unknown_counts": feature.get("unknown_counts", {}),
                    "structural_na_columns": structural,
                    "unknown_feature_columns": unknown,
                    "feature_column_count": len(columns),
                    "observed_feature_count": sum(
                        value is not None for value in feature["features"].values()
                    ),
                    "in_descriptive_denominator": True,
                    "in_main_denominator": episode["main_observation_eligible"],
                    "in_primary_main_denominator": episode["header_variant"] == "primary"
                    and episode["main_observation_eligible"],
                    "whole_row_padding_applied": False,
                }
                stream.write(
                    json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                    + "\n"
                )
                totals["descriptive_rows"] += 1
                totals["main_rows"] += row["in_main_denominator"]
                totals["matrix_rows"] += model is not None
                totals[status] += 1
                for dimension, value in dimensions(row):
                    key = (row["header_variant"], row["split"], dimension, value)
                    count = coverage[key]
                    count["descriptive_rows"] += 1
                    count["main_rows"] += row["in_main_denominator"]
                    count[status] += 1
                    count["assigned_rows"] += 0
                    count["unassigned_rows"] += 1
                    count["main_unassigned_rows"] += row["in_main_denominator"]
                    count["main_not_assignable_rows"] += (
                        row["in_main_denominator"] and not row["cluster_eligible"]
                    )
                    count["matrix_rows"] += row["model_matrix_present"]
                    count["main_empty_behavior_rows"] += (
                        row["in_main_denominator"] and row["empty_behavior"]
                    )
                    count["main_one_action_rows"] += (
                        row["in_main_denominator"] and row["one_action_behavior"]
                    )
                    count["eligible_one_action_rows"] += (
                        row["cluster_eligible"] and row["one_action_behavior"]
                    )
                    count["main_incomplete_window_rows"] += (
                        row["in_main_denominator"] and not row["window_followup_complete"]
                    )
                    count["main_unknown_information_rows"] += (
                        row["in_main_denominator"] and row["unknown_feature_information"]
                    )
                    for reason in reasons:
                        reason_coverage[key + (reason,)] += 1
                if len(samples[status]) < 3:
                    samples[status].append(episode_id)
            next_features = next(feature_iter, None)
    audit.check("feature_groups_exhausted", next_features is None)
    audit.check("matrix_groups_exhausted", next_matrix is None)
    rows = []
    count_fields = [
        "descriptive_rows",
        "main_rows",
        *STATUS_ORDER,
        "assigned_rows",
        "unassigned_rows",
        "main_unassigned_rows",
        "main_not_assignable_rows",
        "matrix_rows",
        "main_empty_behavior_rows",
        "main_one_action_rows",
        "eligible_one_action_rows",
        "main_incomplete_window_rows",
        "main_unknown_information_rows",
    ]
    for key, counts in sorted(coverage.items()):
        variant, split, dimension, value = key
        audit.check(
            "coverage_status_partition",
            sum(counts[status] for status in STATUS_ORDER) == counts["descriptive_rows"],
            group=key,
        )
        audit.check(
            "coverage_main_partition",
            counts["ELIGIBLE_PENDING_MODEL"] + counts["main_not_assignable_rows"]
            == counts["main_rows"],
            group=key,
        )
        audit.check(
            "coverage_matrix_equals_eligible",
            counts["matrix_rows"] == counts["ELIGIBLE_PENDING_MODEL"],
            group=key,
        )
        audit.check(
            "coverage_unassigned_preserved",
            counts["unassigned_rows"] == counts["descriptive_rows"]
            and counts["main_unassigned_rows"] == counts["main_rows"],
            group=key,
        )
        row = {
            "header_variant": variant,
            "split": split,
            "dimension": dimension,
            "group_value": value,
            "team_name": teams.get(int(value)) if dimension == "team" else None,
            **{field: counts[field] for field in count_fields},
            "eligible_to_main_ratio": counts["ELIGIBLE_PENDING_MODEL"] / counts["main_rows"]
            if counts["main_rows"]
            else None,
        }
        rows.append(row)
    for variant, split in {(key[0], key[1]) for key in coverage}:
        overall = coverage[(variant, split, "overall", "ALL")]
        for dimension in ("team", "state", "source", "phase", "match_team"):
            for field in count_fields:
                actual = sum(
                    count[field]
                    for key, count in coverage.items()
                    if key[:3] == (variant, split, dimension)
                )
                audit.check(
                    "dimension_reconciles_" + field,
                    actual == overall[field],
                    variant=variant,
                    split=split,
                    dimension=dimension,
                )
    csv_write(
        out / "cluster_assignment_coverage.csv",
        rows,
        [
            "header_variant",
            "split",
            "dimension",
            "group_value",
            "team_name",
            *count_fields,
            "eligible_to_main_ratio",
        ],
    )
    reason_rows = [
        {
            "header_variant": variant,
            "split": split,
            "dimension": dimension,
            "group_value": value,
            "reason": reason,
            "rows": count,
            "reason_counts_overlap": True,
        }
        for (variant, split, dimension, value, reason), count in sorted(reason_coverage.items())
    ]
    csv_write(
        out / "cluster_assignment_reason_coverage.csv",
        reason_rows,
        [
            "header_variant",
            "split",
            "dimension",
            "group_value",
            "reason",
            "rows",
            "reason_counts_overlap",
        ],
    )
    after = {name: (path.stat().st_size, path.stat().st_mtime_ns) for name, path in paths.items()}
    audit.check("inputs_unchanged_during_run", before == after)
    summary = {
        "stage": "preprocessing_assignment_eligibility_no_model_fitted",
        "schema_version": "cluster_assignment_ledger_v1",
        "status": "PASS" if not audit.errors else "FAIL",
        "status_hierarchy": STATUS_ORDER,
        "counts_all_representation_variants": dict(totals),
        "overall_by_variant_split": [row for row in rows if row["dimension"] == "overall"],
        "checks": sum(audit.checks.values()),
        "check_counts": dict(audit.checks),
        "error_count": sum(audit.errors.values()),
        "error_counts": dict(audit.errors),
        "error_examples": audit.examples,
        "example_episode_ids": dict(samples),
        "coverage_rows": len(rows),
        "overlapping_reason_coverage_rows": len(reason_rows),
        "source_sha256": {name: sha256(path) for name, path in paths.items()},
        "policy": {
            "labels": "All cluster_label values are null because no cluster model has been fitted.",
            "denominators": "All descriptive episodes retained; main and primary-main membership are explicit. Alternative representations are not independent observations.",
            "no_padding": "Excluded episodes never receive a feature-matrix row or fabricated cluster label.",
            "structural_na": "Only individual mathematically inapplicable feature columns may use the frozen development-mean neutral transform; masks remain explicit. Genuine unknowns do not enter the main matrix.",
            "one_action": "A single observed action is not automatically excluded; eligible single-action episodes remain eligible, while absent adjacency features are structural NA.",
            "overlap": "Primary assignment statuses partition episodes; all exclusion reasons may overlap and must not be summed as disjoint episode counts.",
            "before_model": "All episodes are currently unassigned; ELIGIBLE_PENDING_MODEL distinguishes model-ready observations from observations lacking assignment eligibility.",
        },
    }
    json_write(out / "cluster_assignment_summary.json", summary)
    overview = [
        "# 聚类赋类资格与未赋类分母审计",
        "",
        f"状态：**{summary['status']}**；{summary['checks']:,} 项核对，{summary['error_count']:,} 项错误。",
        "",
        "本表属于预处理与模型输入治理。尚未拟合聚类，所有 cluster_label 均为 null。",
        "",
        "| 表示 | 数据侧 | 全描述观察 | 主分母 | 可入模、待赋类 | 主分母不可赋类 | 单动作可入模 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary["overall_by_variant_split"]:
        overview.append(
            f"| {row['header_variant']} | {row['split']} | {row['descriptive_rows']:,} | {row['main_rows']:,} | {row['ELIGIBLE_PENDING_MODEL']:,} | {row['main_not_assignable_rows']:,} | {row['eligible_one_action_rows']:,} |"
        )
    overview += [
        "",
        "状态优先级依次为：" + " → ".join(STATUS_ORDER) + "。",
        "",
        "全部原因在 eligibility_reasons 中并行保存。空行为、观察不完整和真实缺失可以重叠；原因表不可直接求和为排除人数。",
        "",
        "结构性不适用列与真实未知不同：前者在保留 mask 后应用冻结的开发侧中性转换；后者不得用补零掩盖。排除样本不生成整行零向量。单动作不自动排除。",
        "",
        "后续球队画像必须以总体主分母报告覆盖率，并展示不可赋类部分；不能把聚类矩阵行数作为全部前场进攻分母。",
        "",
        "主口径与头球备选口径是同一赛季的两种表示，不能相加成独立样本。",
        "",
    ]
    (out / "cluster_assignment_audit.md").write_text("\n".join(overview), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": summary["status"],
                "checks": summary["checks"],
                "error_count": summary["error_count"],
                "counts": dict(totals),
                "overall": summary["overall_by_variant_split"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if audit.errors:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[1])
    run(parser.parse_args().base)
