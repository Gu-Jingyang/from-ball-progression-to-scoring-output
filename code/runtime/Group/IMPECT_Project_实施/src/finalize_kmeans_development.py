#!/usr/bin/env python3
"""Freeze the reviewed K-means component and publish a complete development report."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def pct(x):
    return f"{100 * x:.2f}%"


def main():
    base = Path(__file__).resolve().parents[1]
    out = base / "outputs/kmeans_development_v1"
    summary, diagnostics, stability, comparisons = [
        load(out / n)
        for n in [
            "run_summary.json",
            "model_diagnostics.json",
            "stability_summary.json",
            "representation_comparisons.json",
        ]
    ]
    decision = load(base / "configs/kmeans_development_decision_v1.json")
    audit = load(out / "audit/independent_numerical_audit.json")
    cases = load(out / "cases/case_export_validation.json")
    assert audit["passed"] and audit["error_count"] == 0
    execution = load(out / "execution_contract.json")
    assert (
        execution["runner_sha256"]
        == summary["runner_sha256"]
        == sha(base / "src/run_kmeans_development.py")
    )
    assert audit["auditor_sha256"] == sha(base / "src/audit_kmeans_development.py")
    assert all(sha(base / path) == digest for path, digest in summary["input_hashes"].items())
    # The case exporter uses an explicit errors collection, not video truth.
    assert not cases.get("errors") and cases.get("error_count", 0) == 0
    k = decision["selected_k"]
    assert summary["suggested_k_by_numeric_rule"] == k == 2
    references = load(out / "reference_models.json")
    ref = references[f"full36:k{k}"]
    assert ref["seed"] == decision["selected_reference_seed"]
    ids = load(out / "sample_ids.json")
    with np.load(out / "candidate_labels.npz") as archive:
        primary_labels = archive[ref["label_key"]].tolist()
        secondary_labels = archive[references["full36:k7"]["label_key"]].tolist()
    labels = dict(zip(ids, primary_labels))
    other_labels = dict(zip(ids, secondary_labels))
    pre = base / "outputs/preprocessing_v1"
    with gzip.open(pre / "cluster_assignment_ledger.jsonl.gz", "rt", encoding="utf-8") as handle:
        ledger = [
            r
            for line in handle
            if (r := json.loads(line))["split"] == "development"
            and r["header_variant"] == "primary"
            and r["main_observation_eligible"]
        ]
    assert len(ledger) == 16266 and sum(r["cluster_eligible"] for r in ledger) == 14317
    assignment = out / "cluster_assignment_development.jsonl.gz"
    dimensions = defaultdict(Counter)
    with gzip.open(assignment, "wt", encoding="utf-8") as handle:
        for r in ledger:
            eid = r["episode_id"]
            label = labels.get(eid)
            assert (label is not None) == r["cluster_eligible"]
            row = {
                "episode_id": eid,
                "match_id": r["match_id"],
                "parent_id": r["parent_id"],
                "squad_id": r["squad_id"],
                "team_name": r["team_name"],
                "split": "development",
                "header_variant": "primary",
                "main_observation_eligible": True,
                "cluster_eligible": r["cluster_eligible"],
                "cluster_label": label,
                "cluster_name": decision["cluster_names"][str(label)]
                if label is not None
                else None,
                "assignment_status": "ASSIGNED_DEVELOPMENT"
                if label is not None
                else "NOT_ASSIGNABLE",
                "primary_eligibility_reason": r["primary_status_reason"],
                "eligibility_reasons": r["eligibility_reasons"],
                "secondary_k7_diagnostic_label": other_labels.get(eid),
                "no_zero_padding": True,
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            cat = f"C{label}" if label is not None else "UNASSIGNED"
            for dimension, value in [
                ("overall", "ALL"),
                ("team", r["team_name"]),
                ("state", r["score_state"] or "UNKNOWN"),
                ("phase", r["first_ft_phase"] or "UNKNOWN"),
                ("source", r["first_ft_source"] or "UNKNOWN"),
            ]:
                dimensions[(dimension, value)][cat] += 1
    with (out / "cluster_usage_development.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "dimension",
                "value",
                "label",
                "n",
                "all_main_in_stratum",
                "assigned_in_stratum",
                "share_all_main",
                "share_assigned",
            ],
        )
        writer.writeheader()
        for (dimension, value), counts in sorted(dimensions.items()):
            total, assigned = (
                sum(counts.values()),
                sum(n for c, n in counts.items() if c != "UNASSIGNED"),
            )
            for cat in ["C0", "C1", "UNASSIGNED"]:
                writer.writerow(
                    {
                        "dimension": dimension,
                        "value": value,
                        "label": cat,
                        "n": counts[cat],
                        "all_main_in_stratum": total,
                        "assigned_in_stratum": assigned,
                        "share_all_main": counts[cat] / total,
                        "share_assigned": counts[cat] / assigned
                        if cat != "UNASSIGNED" and assigned
                        else "",
                    }
                )
    provenance = out / "provenance"
    provenance.mkdir(exist_ok=True)
    shutil.copyfile(
        pre / "preprocessing_freeze_v1.json", provenance / "preprocessing_freeze_used.json"
    )
    shutil.copyfile(
        base / "configs/development_experiments_v1.json",
        provenance / "development_protocol_used.json",
    )
    freeze = {
        "version": "kmeans_component_freeze_v1",
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "status": "development_kmeans_component_frozen_not_temporally_validated",
        "decision": decision,
        "selected_model": ref,
        "secondary_diagnostic_model": references["full36:k7"],
        "transform_path": "../preprocessing_v1/feature_transform.json",
        "transform_sha256": sha(pre / "feature_transform.json"),
        "raw_feature_values_path": "../preprocessing_v1/feature_table.jsonl.gz",
        "clipping_audit_path": "../preprocessing_v1/feature_summary.json",
        "clipping_audit_sha256": sha(pre / "feature_summary.json"),
        "development_episode_ids_path": "sample_ids.json",
        "development_episode_ids_sha256": sha(out / "sample_ids.json"),
        "main_assignment_path": assignment.name,
        "main_assignment_sha256": sha(assignment),
        "input_hashes": summary["input_hashes"],
        "preprocessing_freeze_snapshot": "provenance/preprocessing_freeze_used.json",
        "decision_sha256": sha(base / "configs/kmeans_development_decision_v1.json"),
        "numerical_audit_sha256": sha(out / "audit/independent_numerical_audit.json"),
        "case_review_sha256": sha(out / "cases/interpretation_review.md"),
        "case_export_validation_sha256": sha(out / "cases/case_export_validation.json"),
        "validation_scope": "90 matches not fitted or assigned here; apply after complete three-method learned freeze. Source tables contain mixed splits and are filtered before analysis.",
        "interpretation": "Only coarse descriptive behavior/process-scale strata. No efficacy, supply ranking, complete team styles or training effect established.",
    }
    save(out / "kmeans_parameter_freeze.json", freeze)
    summary.update(
        {
            "status": "development_kmeans_component_complete_and_frozen",
            "main_representation_selected": "full36",
            "main_k_selected": k,
            "interpretation_level": decision["interpretation_level"],
            "distinct_tactical_styles_established": False,
            "learned_parameter_freeze": "kmeans_parameter_freeze.json",
        }
    )
    save(out / "run_summary.json", summary)

    lines = [
        "# K-means开发结果与解释审查 v1",
        "",
        "日期：2026-11-25。预处理已结束；本轮完成K-means开发、解释对照、真实路径复核和该方法的局部冻结。Apriori/PrefixSpan、机会与state结果分析、90场时间复核尚未执行。",
        "",
        "**结论：保留36维k=2作为粗行为基线，尚不能称为两种战术踢法。** k=7是按同一数值规则进入复核的完整诊断候选，展示全部七簇；不因图谱更细而替换预定选择。不降低原足球问题的要求：更具体的连续供给路径须由后续局部链共现/序列证据回答。",
        "",
        "## 样本、方法与预先约束",
        "",
        "仅primary开发216场：16,266次主到达，14,317条入模（88.02%），1,949条不可赋类（11.98%）。同一ID列表运行36/去规模34/仅规模2维，k2–8×5种子，共105次拟合；k2、k7的36/34维各50次整场重采样，共200次重拟合。未重新标准化、加权或改变z±4裁剪；未知接收原样保留，未赋类不补零。",
        "",
        "每个k五个种子全部满足收敛与最小簇门槛才合格，按全五种子中位silhouette排名；参考seed取最低inertia再按seed打破平局。各特征空间只在内部比较k，不按跨空间silhouette判表示优劣。当前105个候选均满足该数值筛查；全部候选与标签均已保存。模型和病例选择均不使用xG/进球。混合源表流式过滤开发行；未开展留出侧拟合、赋类或结果分析。",
        "",
        "## 全部候选与稳定性",
        "",
        "下表每列只用于其特征空间内部的k对照。",
        "",
        "| k | 36维中位silhouette | 去规模34维 | 仅规模2维 |",
        "|---|---:|---:|---:|",
    ]
    aggregates = load(out / "candidate_k_summary.json")
    for kval in range(2, 9):
        vals = [
            next(
                a["median_silhouette"]
                for a in aggregates
                if a["branch"] == branch and a["k"] == kval
            )
            for branch in ["full36", "without_scale34", "scale_only2"]
        ]
        lines.append(f"| {kval} | {vals[0]:.4f} | {vals[1]:.4f} | {vals[2]:.4f} |")
    lines += [
        "",
        "| 表示与k | bootstrap ARI中位数 | 2.5%–97.5%经验范围 | 最小值 | 低于0.6次数 |",
        "|---|---:|---|---:|---:|",
    ]
    boot = load(out / "bootstrap_results.json")
    for key, s in stability.items():
        a = s["ari"]
        lines.append(
            f"| {key} | {a['median']:.4f} | [{a['p025']:.4f}, {a['p975']:.4f}] | {a['minimum']:.4f} | {sum(r['ari'] < 0.6 for r in boot[key])}/50 |"
        )
    lines += [
        "",
        "中位门槛允许k2和k7通过，但不保证所有重采样稳健。full36 k2的rep21不是换标签：原簇0被拆为4,735/5,709，原簇1为17/3,856；该替代分割的簇间平方和66.1%来自规模。上述范围是抽比赛与有限n_init重新优化共同产生的经验离散度，不能当成足球效果置信区间，也不能把波动全部归因比赛差异。",
        "",
        "## 主方案：完整两簇与未赋类",
        "",
        "名称描述分布，不保证每条样本符合。供球特征是有PASS且形式已知窗口的等权均值，持球份额以窗口内PASS/DRIBBLE计；不表示接收成功率。",
        "",
        "| 簇 | 观察数 | 占全部主到达 | 占已赋类 | 动作数中位 | 持球份额均值 | 供球适用窗口 | 描述层级 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for p in diagnostics["full36:k2"]["profiles"]:
        c = p["cluster"]
        lines.append(
            f"| C{c} | {p['n']:,} | {pct(p['share_all_main_arrivals'])} | {pct(p['share_assigned'])} | {p['action_count']['median']:.0f} | {pct(p['features']['carry_share']['mean'])} | {p['features']['ground_pass_share']['n']:,} | {decision['cluster_names'][str(c)]} |"
        )
    lines += [
        "| 未赋类 | 1,949 | 11.98% | 不适用 | 2 | 可观察部分另表 | 单独披露 | 空行为/不完整/缺信息，不能命名风格 |",
        "",
        "两簇均覆盖18队及全部216场。C0不等于纯长链：1动作层有1,266条C0；C1不等于某一种传中战术。近中心C0的123035:P294、123024:P162为7/6动作的传持接续；C1的122986:P153、122844:P21为LOW_PASS→LOW_CROSS。反例C0的122908:P194仅DRIBBLE→CHIPPED_PASS两动作且接收未知；C1的122872:P224为单次中场挑传。不能把两个代表例推广成两种套路。",
        "",
        "## 长度代理与行为分解",
        "",
        "full36 k2簇间平方和中，carry占58.5%、scale占31.6%，纵深约2.6%；与仅规模标签ARI=0.0441，因此不能说只是长短重命名。可是去规模后标签ARI只有0.4482，所有7动作以上样本都在C0；这仍是持球组成与过程规模强烈耦合的粗分层。去规模k2的动作数中位仍为4与2，长度代理没有因删两列而消失。",
        "",
        "同1/2/3动作层均存在不同簇，病例也确认持球/传球构成有差异；但输入特征造成的分离不是独立战术证据。比例分母、结构性不适用、全部同长度层和行为组贡献完整保存在model_diagnostics.json，未靠删除单动作或新门槛改善图谱。",
        "",
        "## k=7完整候选图谱",
        "",
        "这是细分动作构成的诊断，不是七种已证实战术；下面的占比同样以16,266次主到达为分母。",
        "",
        "| 簇 | n | 总体占比 | 动作数中位 | 可接受的描述 |",
        "|---|---:|---:|---:|---|",
    ]
    for p in diagnostics["full36:k7"]["profiles"]:
        lines.append(
            f"| C{p['cluster']} | {p['n']:,} | {pct(p['share_all_main_arrivals'])} | {p['action_count']['median']:.0f} | {decision['secondary_diagnostic']['cluster_names'][str(p['cluster'])]} |"
        )
    lines += [
        "| 未赋类 | 1,949 | 11.98% | 2 | 选择性覆盖，非第八种风格 |",
        "",
        "k7与去规模标签ARI=0.7830，且full36 bootstrap中位ARI=0.9842；但去规模k7有19/50次ARI低于0.6。它对特定形式具有描述可读性，同时仍受动作类型和长度代理约束。C6共1,292条、供球特征仅2条适用，不能把这2条的条件均值解释为整个持球簇的传中比例。完整34维、仅规模画像也在JSON保留。",
        "",
        "## 未赋类选择性与接收覆盖约束",
        "",
        "互斥不可赋类原因为空行为475、不完整215、其余缺信息1,259；重叠不完整总数229、未知信息1,324，不可直接相加。纯持球窗口覆盖82.38%，混合90.78%，纯传球93.55%；观察到传中的窗口覆盖96.59%，形式已知但无传中89.33%。这是观察资格选择，不能当战术好坏。未赋类也包含75动作长窗口，并非只丢短链。全部18队/state/phase/来源、长度与动作组成详见coverage报告。",
        "",
        "没有用跨供球类型的已确认接收率作排序；本轮没有机会优劣结论。后续供球分析仍须并列各类型全部动作分母、队友/对手确认、未知及独立时序机会数量/质量，保留结果完整性。",
        "",
        "## 原路径、审计与冻结",
        "",
        "全4个参考模型的18个模型内簇均有代表、边界与反例：72个角色病例及49个同动作数对照，去重83片段、69场、1,647条原上下文事件。123020:P3的两次HEADER夹对手争得/解围；122926:P58的两次DRIBBLE夹SHOT→BLOCK→本队争得，分别属于不同local。聚类统计整个父窗口组成，绝不能据此把这些动作拼成连续路线。病例目的在核验名称和边界，不能用来估计总体发生率。",
        "",
        f"独立数值审计{audit['checks']:,}项、0错误，复算105个候选中心/标签/指标和全部200个bootstrap中心对原14,317行的预测、ARI及精确同簇/异簇pair比例；病例导出另3,087项一致性检查、0错误。它们是数值/原文件一致性，不是录像真值或足球因果验证。",
        "",
        "冻结文件kmeans_parameter_freeze.json保存36维k2/seed23质心、列索引、固定转换、样本ID、排除账目、决策和审计哈希；k7明确为次级诊断。新cluster_assignment_development保留全部16,266主观察及1,949个null标签；原预处理ledger仍为建模前null快照。预处理freeze保留为本轮输入时快照，后续模型与文档由单独交付manifest绑定。",
        "",
        "## 下一步",
        "",
        "在同一16,759条开发local-chain交易上运行Apriori与PrefixSpan，保留694空链及5,281单动作链；按既定支持度0.5%/1%/2%、长度2–4、gap≤1/span≤20秒执行及有限敏感性。先确认真实紧密接续相对无序共现的增量，再做199次打乱、原路径/首次完成后机会追踪与跨比赛证据；不能把高频且超打乱直接升级成有效战术。所有开发方法决定完成后再做完整冻结，90场才进入时间复核。",
        "",
        "本轮没有改特征、token、资格、截尾或足球问题；没有执行历史21/23维分支，也没有通过挑选k7来替代较粗的主结果。",
        "",
        "## 阅读入口",
        "",
        "- [选择性覆盖](coverage/development_coverage_report.md)",
        "- [真实病例解释](cases/interpretation_review.md)及[逐事件病例](cases/development_cases.md)",
        "- [独立数值审计](audit/independent_numerical_audit.json)",
        "- [已选参数冻结](kmeans_parameter_freeze.json)",
        "- [全部候选表](candidate_results.csv)、[模型诊断](model_diagnostics.json)",
        "- 图件位于figures/，包括PNG与可导出PDF。",
    ]
    (out / "开发聚类结果报告_v1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": summary["status"],
                "main": "full36:k2",
                "assignments": 16266,
                "assigned": 14317,
                "null": 1949,
                "interpretation": "descriptive strata; no distinct tactics established",
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
