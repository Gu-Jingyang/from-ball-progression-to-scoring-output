#!/usr/bin/env python3
"""Report primary-development selection before K-means, without changing ledgers.

Only primary/development records are retained for analysis.  Mixed-split gzip
files are streamed and filtered before any feature or outcome is inspected.
Input-file SHA256 verification reads bytes, not validation-side observations.
No labels, imputed rows, models, or validation findings are produced here.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_selected(path, main_only=True):
    selected = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("split") != "development" or row.get("header_variant") != "primary":
                continue
            if main_only and not row.get("main_observation_eligible", False):
                continue
            key = row["episode_id"]
            if key in selected:
                raise ValueError(f"duplicate selected episode {key} in {path}")
            selected[key] = row
    return selected


def dump_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def dump_csv(path, rows, fields):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            # Explicit UNKNOWN in categorical fields; quantitative unknown stays blank/null.
            writer.writerow(row)


def ratio(a, b):
    return a / b if b else None


def length_bin(n):
    if n <= 6:
        return str(n)
    return "7-10" if n <= 10 else "11+"


def span_bin(value):
    if value is None:
        return "UNKNOWN"
    if value == 0:
        return "0s"
    if value <= 5:
        return "(0,5]s"
    if value <= 10:
        return "(5,10]s"
    if value <= 20:
        return "(10,20]s"
    if value <= 40:
        return "(20,40]s"
    return ">40s"


def distribution(values):
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return {
            "known_n": 0,
            "mean": None,
            "min": None,
            "q25": None,
            "median": None,
            "q75": None,
            "max": None,
        }

    def quantile(q):
        pos = (len(vals) - 1) * q
        lo, hi = math.floor(pos), math.ceil(pos)
        return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)

    return {
        "known_n": len(vals),
        "mean": statistics.fmean(vals),
        "min": vals[0],
        "q25": quantile(0.25),
        "median": quantile(0.5),
        "q75": quantile(0.75),
        "max": vals[-1],
    }


def dimensions(ledger, feature, episode):
    n = ledger["progression_action_count"]
    den = feature["denominators"]
    passes, carries = den["passes"], den["carries"]
    forms = feature["numerators"]["pass_forms"]
    unknown_forms = feature["unknown_counts"]["pass_form"]
    if n == 0:
        composition = "EMPTY_OBSERVED_WINDOW"
    elif passes and carries:
        composition = "PASS_AND_CARRY"
    elif passes:
        composition = "PASS_ONLY"
    elif carries:
        composition = "CARRY_ONLY"
    else:
        composition = "UNKNOWN"
    # A present cross can be observed despite other unknown forms; absence can
    # be claimed only when all passes have known forms.
    cross = (
        "PRESENT_OBSERVED"
        if forms.get("cross", 0)
        else (
            "UNKNOWN"
            if unknown_forms
            else ("ABSENT_ALL_FORMS_KNOWN" if passes else "NO_PASS_STRUCTURAL_NA")
        )
    )
    form_coverage = (
        "NO_PASS_STRUCTURAL_NA"
        if not passes
        else ("PARTLY_UNKNOWN_PASS_FORMS" if unknown_forms else "ALL_PASS_FORMS_KNOWN")
    )
    unknown = ledger["unknown_feature_information"]
    state = episode.get("state_at_first_ft") or {}
    manpower = (
        "11v11"
        if state.get("team_players") == state.get("opponent_players") == 11
        else (
            "UNKNOWN"
            if state.get("team_players") is None or state.get("opponent_players") is None
            else "UNEQUAL_OR_NON11"
        )
    )
    time = episode.get("first_ft_strict_regulation_clock_s")
    time_band = (
        "UNKNOWN"
        if time is None
        else ("0-30" if time < 1800 else ("30-60" if time < 3600 else "60+"))
    )
    return {
        "overall": "ALL",
        "team": ledger.get("team_name") or "UNKNOWN",
        "state": ledger.get("score_state") or "UNKNOWN",
        "phase": ledger.get("first_ft_phase") or "UNKNOWN",
        "source": ledger.get("first_ft_source") or "UNKNOWN",
        "action_count_bin": length_bin(n),
        "observed_span_bin": span_bin(feature.get("observed_span_s")),
        "window_complete": "COMPLETE" if ledger["window_followup_complete"] else "INCOMPLETE",
        "feature_information": "UNKNOWN_PRESENT" if unknown else "NO_RECORDED_UNKNOWN",
        "primary_status_reason": ledger["primary_status_reason"],
        "action_composition": composition,
        "cross_presence": cross,
        "supply_form_coverage": form_coverage,
        "window_end_reason": ledger.get("window_end_reason") or "UNKNOWN",
        "manpower": manpower,
        "time_band": time_band,
        "home_away": "UNKNOWN"
        if state.get("is_home") is None
        else ("HOME" if state["is_home"] else "AWAY"),
        "match": str(ledger["match_id"]),
    }


def run(base):
    source = base / "outputs" / "preprocessing_v1"
    output = base / "outputs" / "kmeans_development_v1" / "coverage"
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "split": base / "configs" / "match_split_v1.json",
        "episodes": source / "episode_first_ft.jsonl.gz",
        "features": source / "feature_table.jsonl.gz",
        "matrix": source / "feature_matrix.jsonl.gz",
        "ledger": source / "cluster_assignment_ledger.jsonl.gz",
    }
    freeze = json.loads((source / "preprocessing_freeze_v1.json").read_text(encoding="utf-8"))
    frozen = {row["path"]: row["sha256"] for row in freeze["artifact_hashes"]}
    before = {}
    for name, path in paths.items():
        rel = str(path.relative_to(base))
        current = sha256(path)
        if frozen.get(rel) != current:
            raise ValueError(f"input not equal to preprocessing freeze: {rel}")
        before[name] = {"path": rel, "sha256": current, "bytes": path.stat().st_size}
    split = json.loads(paths["split"].read_text(encoding="utf-8"))
    dev_matches = set(split["development"]["match_ids"])
    if len(dev_matches) != 216:
        raise ValueError("development match count is not 216")
    episodes = load_selected(paths["episodes"])
    features = load_selected(paths["features"])
    ledger = load_selected(paths["ledger"])
    matrix = load_selected(paths["matrix"], main_only=False)
    if not (set(episodes) == set(features) == set(ledger)):
        raise ValueError("selected main episode/feature/assignment identity differs")
    eligible_ids = {key for key, row in ledger.items() if row["cluster_eligible"]}
    if set(matrix) != eligible_ids:
        raise ValueError("selected eligible IDs differ from development matrix IDs")
    if (
        len(ledger) != 16266
        or len(eligible_ids) != 14317
        or len(ledger) - len(eligible_ids) != 1949
    ):
        raise ValueError("expected development main/eligible/noneligible counts differ")
    if {row["match_id"] for row in ledger.values()} != dev_matches:
        raise ValueError("main observations do not cover the exact 216 development matches")
    if {row["match_id"] for key, row in ledger.items() if key in eligible_ids} != dev_matches:
        raise ValueError("eligible observations do not cover the exact 216 development matches")

    cohorts = {"ALL_MAIN": [], "ELIGIBLE": [], "NOT_ELIGIBLE": []}
    coverage = defaultdict(
        lambda: {
            "main": 0,
            "eligible": 0,
            "noneligible": 0,
            "matches": set(),
            "eligible_matches": set(),
            "noneligible_matches": set(),
        }
    )
    reasons = defaultdict(Counter)
    status_counts = Counter()
    detail_rows = []
    all_null_labels = True
    for key, row in ledger.items():
        ep, feat = episodes[key], features[key]
        cohort = "ELIGIBLE" if row["cluster_eligible"] else "NOT_ELIGIBLE"
        for field in (
            "match_id",
            "squad_id",
            "main_observation_eligible",
            "cluster_eligible",
            "window_followup_complete",
        ):
            if row[field] != feat[field]:
                raise ValueError(f"metadata mismatch {key}: {field}")
        if ep["progression_event_ids"] != feat["behavior_event_ids"]:
            raise ValueError(f"behavior event identity mismatch {key}")
        n = row["progression_action_count"]
        if n != feat["denominators"]["progression_actions"] or n != len(
            ep["progression_event_ids"]
        ):
            raise ValueError(f"action count mismatch {key}")
        all_null_labels &= row["cluster_label"] is None
        if row["whole_row_padding_applied"]:
            raise ValueError(f"whole-row padding in saved ledger {key}")
        if not all_null_labels:
            raise ValueError("preprocessing assignment ledger unexpectedly contains model labels")
        dims = dimensions(row, feat, ep)
        for name, value in dims.items():
            c = coverage[(name, value)]
            c["main"] += 1
            c["eligible"] += row["cluster_eligible"]
            c["noneligible"] += not row["cluster_eligible"]
            c["matches"].add(row["match_id"])
            c["eligible_matches" if row["cluster_eligible"] else "noneligible_matches"].add(
                row["match_id"]
            )
        cohorts["ALL_MAIN"].append(feat)
        cohorts[cohort].append(feat)
        status_counts[row["primary_status_reason"]] += 1
        for reason in row["eligibility_reasons"]:
            reasons[reason]["all_main"] += 1
            reasons[reason][cohort.lower()] += 1
        detail_rows.append(
            {
                "episode_id": key,
                "match_id": row["match_id"],
                "squad_id": row["squad_id"],
                "team": dims["team"],
                "state": dims["state"],
                "phase": dims["phase"],
                "source": dims["source"],
                "cluster_eligible": row["cluster_eligible"],
                "preprocessing_cluster_label": "NULL",
                "primary_status_reason": row["primary_status_reason"],
                "eligibility_reasons_json": json.dumps(
                    row["eligibility_reasons"], ensure_ascii=False
                ),
                "action_count": n,
                "action_count_bin": dims["action_count_bin"],
                "observed_span_s": feat.get("observed_span_s"),
                "observed_span_bin": dims["observed_span_bin"],
                "window_complete": dims["window_complete"],
                "feature_information": dims["feature_information"],
                "action_composition": dims["action_composition"],
                "cross_presence": dims["cross_presence"],
                "supply_form_coverage": dims["supply_form_coverage"],
                "passes": feat["denominators"]["passes"],
                "carries": feat["denominators"]["carries"],
                "recognized_pass_forms": feat["denominators"]["recognized_pass_form"],
                "unknown_pass_forms": feat["unknown_counts"]["pass_form"],
            }
        )
    coverage_rows = []
    for (dimension, value), counts in sorted(coverage.items()):
        coverage_rows.append(
            {
                "dimension": dimension,
                "value": value,
                "main_n": counts["main"],
                "eligible_n": counts["eligible"],
                "noneligible_n": counts["noneligible"],
                "eligible_fraction_within_group": ratio(counts["eligible"], counts["main"]),
                "noneligible_fraction_within_group": ratio(counts["noneligible"], counts["main"]),
                "group_fraction_of_all_main": counts["main"] / len(ledger),
                "group_fraction_of_eligible": counts["eligible"] / len(eligible_ids),
                "group_fraction_of_noneligible": counts["noneligible"]
                / (len(ledger) - len(eligible_ids)),
                "eligible_minus_all_group_share_pp": 100
                * (counts["eligible"] / len(eligible_ids) - counts["main"] / len(ledger)),
                "matches": len(counts["matches"]),
                "eligible_matches": len(counts["eligible_matches"]),
                "noneligible_matches": len(counts["noneligible_matches"]),
            }
        )
    feature_rows = []
    denom_rows = []
    numerical = {}
    for cohort, rows in cohorts.items():
        n = len(rows)
        numerical[cohort] = {
            "action_count": distribution([r["denominators"]["progression_actions"] for r in rows]),
            "observed_span_s": distribution([r.get("observed_span_s") for r in rows]),
        }
        for column in sorted(next(iter(features.values()))["features"]):
            counts = Counter(r["applicability"][column] for r in rows)
            values = [r["features"][column] for r in rows]
            known = [v for v in values if v is not None]
            feature_rows.append(
                {
                    "cohort": cohort,
                    "feature": column,
                    "cohort_n": n,
                    "observed_n": counts["OBSERVED"],
                    "known_subset_n": counts["OBSERVED_KNOWN_SUBSET"],
                    "structural_na_n": counts["STRUCTURAL_NA"],
                    "unknown_n": counts["UNKNOWN"],
                    "non_null_n": len(known),
                    "non_null_fraction": ratio(len(known), n),
                    "mean_observed_value_no_imputation": statistics.fmean(known) if known else None,
                    "mean_scope": "recorded feature values; known-subset ratios remain conditional on known actions",
                }
            )
        for den in sorted(next(iter(features.values()))["denominators"]):
            vals = [r["denominators"][den] for r in rows]
            denom_rows.append(
                {
                    "cohort": cohort,
                    "denominator": den,
                    "cohort_n": n,
                    "positive_episode_n": sum(v > 0 for v in vals),
                    "zero_episode_n": sum(v == 0 for v in vals),
                    "sum_observed_actions_or_pairs": sum(vals),
                    "mean_observed_count": statistics.fmean(vals),
                }
            )
    composition_rows = []
    for cohort, rows in cohorts.items():
        for metric in (
            "carry_share",
            "ground_pass_share",
            "aerial_pass_share",
            "cross_share",
            "header_pass_share",
        ):
            # Action type is always present in this saved behavior set.  Pass
            # form proportions can represent all passes only if no form is unknown.
            relevant = [
                r
                for r in rows
                if r["denominators"]["progression_actions" if metric == "carry_share" else "passes"]
                > 0
            ]
            reliable = [
                r
                for r in relevant
                if metric == "carry_share" or r["unknown_counts"]["pass_form"] == 0
            ]
            partial = [
                r
                for r in relevant
                if metric != "carry_share" and r["unknown_counts"]["pass_form"] > 0
            ]
            vals = [r["features"][metric] for r in reliable]
            if any(v is None for v in vals):
                raise ValueError(f"reliable composition unexpectedly unknown {cohort}/{metric}")
            if metric == "carry_share":
                numerator = sum(r["denominators"]["carries"] for r in reliable)
                denominator = sum(r["denominators"]["progression_actions"] for r in reliable)
            else:
                form = metric.removesuffix("_pass_share").removesuffix("_share")
                numerator = sum(r["numerators"]["pass_forms"].get(form, 0) for r in reliable)
                denominator = sum(r["denominators"]["passes"] for r in reliable)
            composition_rows.append(
                {
                    "cohort": cohort,
                    "metric": metric,
                    "cohort_n": len(rows),
                    "relevant_episode_n": len(relevant),
                    "reliable_episode_n": len(reliable),
                    "partial_or_unknown_episode_n": len(partial),
                    "structural_na_episode_n": len(rows) - len(relevant),
                    "reliable_fraction_of_cohort": ratio(len(reliable), len(rows)),
                    "reliable_fraction_of_relevant": ratio(len(reliable), len(relevant)),
                    "episode_mean_on_reliable_rows": statistics.fmean(vals) if vals else None,
                    "observed_numerator_reliable_rows": numerator,
                    "observed_denominator_reliable_rows": denominator,
                    "pooled_fraction_reliable_rows": ratio(numerator, denominator),
                    "scope": "recorded action composition only; incomplete windows remain incomplete; no reception-quality inference",
                }
            )

    reason_rows = [
        {
            "reason": reason,
            "all_main_n": c["all_main"],
            "eligible_n": c["eligible"],
            "noneligible_n": c["not_eligible"],
            "fraction_of_all_main": c["all_main"] / len(ledger),
            "fraction_of_noneligible": c["not_eligible"] / (len(ledger) - len(eligible_ids)),
            "overlap_policy": "overlapping causes; do not sum across reasons",
        }
        for reason, c in sorted(reasons.items())
    ]
    for name, path in paths.items():
        if sha256(path) != before[name]["sha256"]:
            raise ValueError(f"input changed while coverage was generated: {path}")
    summary = {
        "schema_version": "kmeans_development_coverage_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "primary development main observations only; no validation analyses or model labels",
        "primary_development_matches": len(dev_matches),
        "all_main_n": len(ledger),
        "eligible_n": len(eligible_ids),
        "noneligible_n": len(ledger) - len(eligible_ids),
        "eligible_fraction": len(eligible_ids) / len(ledger),
        "status_counts_mutually_exclusive": dict(sorted(status_counts.items())),
        "overlapping_reason_counts": {r["reason"]: r["noneligible_n"] for r in reason_rows},
        "numerical_distributions": numerical,
        "input_hashes_verified_against_freeze_and_unchanged": before,
        "checks": {
            "exact_216_match_identity": True,
            "episode_feature_ledger_identity": True,
            "exact_eligible_matrix_identity": True,
            "main_eligible_noneligible_expected_counts": True,
            "preprocessing_labels_remain_null": all_null_labels,
            "whole_row_padding_absent": True,
            "validation_records_not_retained_or_analyzed": True,
        },
        "interpretation": [
            "未入模由空行为、窗口完整性和信息可用性决定，属于选择性排除，不能假设随机缺失。",
            "符合资格与不符合资格的分布对照是选择性描述，不能据此推断缺失过程的因果机制。",
            "动作类型计数和已知供球形式仍能描述部分未入模窗口；不完整窗口仅代表已观察部分。",
            "结构性不适用、真正未知、部分已知分开保留；接收未知不等于失败，接收确认率不作为供球优劣指标。",
            "聚类只能概括14317条可入模观察；使用率仍应以全部16266次主到达作总体分母并披露覆盖。",
        ],
    }
    dump_csv(output / "coverage_by_dimension.csv", coverage_rows, list(coverage_rows[0]))
    dump_csv(output / "eligibility_reasons.csv", reason_rows, list(reason_rows[0]))
    dump_csv(output / "feature_observability_by_cohort.csv", feature_rows, list(feature_rows[0]))
    dump_csv(output / "behavior_denominators_by_cohort.csv", denom_rows, list(denom_rows[0]))
    dump_csv(
        output / "action_composition_reliable_coverage.csv",
        composition_rows,
        list(composition_rows[0]),
    )
    dump_csv(output / "main_observation_coverage_rows.csv.gz", detail_rows, list(detail_rows[0]))
    dump_json(output / "development_coverage_summary.json", summary)

    def pct(x):
        return "未知" if x is None else f"{x:.2%}"

    report = [
        "# K-means开发侧样本选择性与覆盖",
        "",
        "仅分析primary口径的216场开发比赛，不分析90场时间留出。此报告不拟合模型，不修改预处理账本的label=null。",
        "",
        f"全部主到达{len(ledger):,}条；可入模{len(eligible_ids):,}条（{pct(len(eligible_ids) / len(ledger))}）；不可入模{len(ledger) - len(eligible_ids):,}条。全部216场均有主观察和可入模观察。",
        "",
        "## 互斥归属与重叠原因",
        "",
        "| 互斥状态 | 条数 | 占全部主观察 |",
        "|---|---:|---:|",
    ]
    for status, n in sorted(status_counts.items()):
        report.append(f"| {status} | {n:,} | {pct(n / len(ledger))} |")
    report += [
        "",
        "互斥状态按既定优先顺序归属；同一条观察可能同时缺字段和窗口不完整。eligibility_reasons.csv另列全部重叠原因，不能直接相加。",
        "",
        "## 按情境、长度和动作组成对照",
        "",
        "下表为全部类别；未挑选两个类别代表总体。球队、state、phase、来源、动作数与时长、完整性、动作组成及窗口结束原因均保留在完整CSV中。百分比在各类别内部计算。",
        "",
        "| 维度 | 类别 | 全部主观察 | 可入模 | 不可入模 | 类别内可入模比例 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    display = {
        "team",
        "state",
        "phase",
        "source",
        "action_count_bin",
        "window_complete",
        "feature_information",
        "action_composition",
        "supply_form_coverage",
        "cross_presence",
    }
    for row in coverage_rows:
        if row["dimension"] in display:
            report.append(
                f"| {row['dimension']} | {row['value']} | {row['main_n']:,} | {row['eligible_n']:,} | {row['noneligible_n']:,} | {pct(row['eligible_fraction_within_group'])} |"
            )
    report += [
        "",
        "## 数值长度与时长",
        "",
        "observed_span_s是已观察窗口起点到最后已记录本队处理动作的跨度，不是不完整窗口的完整进攻时长。",
        "",
        "| 总体 | 动作数中位数 [Q1,Q3] | 动作数均值 | 已观察秒数中位数 [Q1,Q3] |",
        "|---|---:|---:|---:|",
    ]
    for cohort, dist in numerical.items():
        a, t = dist["action_count"], dist["observed_span_s"]
        report.append(
            f"| {cohort} | {a['median']:.2f} [{a['q25']:.2f},{a['q75']:.2f}] | {a['mean']:.2f} | {t['median']:.2f} [{t['q25']:.2f},{t['q75']:.2f}] |"
        )
    report += [
        "",
        "## 动作组成可用性",
        "",
        "carry_share使用已记录传带动作作分母；供球形式比例只有全部PASS形式已知才进入可靠完整动作组成均值。部分形式未知时保留未知，不补成地面球，也不使用已知部分比例冒充整个窗口组成。每条观察等权均值与按动作数合并比例分别报告。可靠仅指已记录动作的类型/形式可识别，不表示窗口一定完整。",
        "",
        "| 总体 | 指标 | 相关观察 | 组成可靠观察 | 部分未知 | 结构性不适用 | 可靠观察等权均值 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in composition_rows:
        report.append(
            f"| {row['cohort']} | {row['metric']} | {row['relevant_episode_n']:,} | {row['reliable_episode_n']:,} | {row['partial_or_unknown_episode_n']:,} | {row['structural_na_episode_n']:,} | {pct(row['episode_mean_on_reliable_rows'])} |"
        )
    report += ["", "## 解释边界", ""] + [f"- {text}" for text in summary["interpretation"]]
    lookup = {(r["dimension"], r["value"]): r for r in coverage_rows}
    cross, no_cross, carry, mix, passes = [
        lookup[key]
        for key in [
            ("cross_presence", "PRESENT_OBSERVED"),
            ("cross_presence", "ABSENT_ALL_FORMS_KNOWN"),
            ("action_composition", "CARRY_ONLY"),
            ("action_composition", "PASS_AND_CARRY"),
            ("action_composition", "PASS_ONLY"),
        ]
    ]
    report += [
        "",
        "## 本轮已确认的选择性",
        "",
        f"含已观察传中的窗口有{cross['main_n']:,}条，其中{pct(cross['eligible_fraction_within_group'])}可入模；供球形式全已知且未观察传中的窗口有{no_cross['main_n']:,}条，其中{pct(no_cross['eligible_fraction_within_group'])}可入模。由此主聚类中的传中相关行为构成可能相对总体有所偏移，解释供球路径时必须同时给总体分母与入模覆盖。此差异不能解释为传中更好或更容易成功。",
        "",
        f"纯持球窗口的可入模覆盖为{pct(carry['eligible_fraction_within_group'])}，传带混合为{pct(mix['eligible_fraction_within_group'])}，纯传球为{pct(passes['eligible_fraction_within_group'])}。这些是已记录动作组成及其选择性，不能把纯持球样本的较低覆盖改称较差踢法。",
        "",
        f"无传带动作的475条全部保留为不可入模；单动作观察仍保留4,336条可入模。不可入模观察包含已观察的长窗口（最大75次动作），不能概括成只删除空链或短链。互斥缺信息状态为1,259条，但有未知信息的重叠原因总体为1,324条；窗口不完整的重叠原因总体为229条，不可把互斥状态215条误当全部不完整窗口。",
        "",
    ]
    report += [
        "",
        "## 文件口径",
        "",
        "- development_coverage_summary.json：总量、互斥状态、重叠原因、数值分布、输入哈希与只读核验。",
        "- coverage_by_dimension.csv：每维每类别的全部/可入模/不可入模计数、类别内比例、各总体构成比、相对总体构成差与独立比赛数。",
        "- eligibility_reasons.csv：全部重叠排除原因，不作互斥相加。",
        "- feature_observability_by_cohort.csv：36列在三总体中的已知/部分已知/结构性不适用/未知；已知值均值不补缺。",
        "- behavior_denominators_by_cohort.csv：传球、持球、已知形式、相邻对等原始分母；零适用计数单列。",
        "- action_composition_reliable_coverage.csv：完整可识别动作组成的相关/可靠/未知/不适用分母与两种均值。",
        "- main_observation_coverage_rows.csv.gz：16,266条主观察的只读派生索引，原预处理label仍为NULL。",
        "",
    ]
    (output / "development_coverage_report.md").write_text("\n".join(report), encoding="utf-8")
    manifest = {
        "schema_version": "kmeans_development_coverage_artifacts_v1",
        "script": {
            "path": str(Path(__file__).resolve().relative_to(base)),
            "sha256": sha256(Path(__file__)),
        },
        "artifacts": [
            {"path": str(p.relative_to(base)), "bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in sorted(output.iterdir())
            if p.name != "coverage_artifact_manifest.json" and p.is_file()
        ],
    }
    dump_json(output / "coverage_artifact_manifest.json", manifest)
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "primary_development_matches",
                    "all_main_n",
                    "eligible_n",
                    "noneligible_n",
                    "eligible_fraction",
                    "status_counts_mutually_exclusive",
                    "checks",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    run(args.base.resolve())
