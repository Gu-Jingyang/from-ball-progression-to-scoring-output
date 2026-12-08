#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Attach executed discovery evidence to the original local course review."""

import hashlib
import json
import shutil
from pathlib import Path

p = Path(__file__).resolve().parents[1]
prov = p / "provenance"
for suffix in ["md", "json"]:
    src = p / f"course_requirement_review.{suffix}"
    dest = prov / f"course_requirement_review.pre_execution.{suffix}"
    if not dest.exists():
        shutil.copyfile(src, dest)
d = json.loads((prov / "course_requirement_review.pre_execution.json").read_text())
c = json.loads((p / "comparison/comparison_summary.json").read_text())
r = json.loads((p / "raw_path_review.json").read_text())
snapshot = {
    "all_twelve_representation_method_support_cells_complete": all(
        x["complete"] for x in c["threshold_status"]
    ),
    "selected_fine_support": c["selected_fine_support"],
    "selected_four_cell_support": c["selected_four_cell_support"],
    "common_chain_denominator": 16759,
    "development_match_denominator": 216,
    "core_candidate_metrics": [
        {
            k: x[k]
            for k in [
                "representation",
                "method",
                "all_candidate_count",
                "qualifying_pattern_count",
                "display_count",
            ]
        }
        | {
            "qualifying_union_chain_count": x["full_qualifying_pattern_union"]["chain_count"],
            "equal_display_budget_union_chain_count": x["equal_budget_display_union"][
                "chain_count"
            ],
        }
        for x in c["cell_metrics"]
        if x["view"] == "paired_granularity"
    ],
    "pre_mining_semantic_cases": len(r["cases"]),
    "post_mining_semantic_cases": len(r["post_mining_review"]["cases"]),
    "post_mining_semantic_matches": r["post_mining_review"]["unique_matches"],
    "post_mining_semantic_checks": r["post_mining_review"]["checks"]["total"],
    "post_mining_semantic_errors": len(r["post_mining_review"]["checks"]["failures"]),
    "shuffle_status_scope": "This course review does not certify separate shuffle execution. Check the final development delivery and shuffle audit.",
    "heldout_read": False,
    "opportunity_effectiveness_analysis_done": False,
}
d["audit_version"] = "1.1.0"
d["scope"] = (
    "Local course evidence plus executed candidate/coverage results and independent raw semantic case review. Does not certify independent numerical/shuffle delivery."
)
d["overall_verdict"] = (
    "Development K-means implementation and all four Apriori/PrefixSpan candidate cells are completed. This does not establish entire course modeling/research completion; beyond-lecture qualification is unresolved, temporal/opportunity validation remains."
)
d["executed_evidence_snapshot"] = snapshot
d["formal_requirements"][0]["status"] = (
    "Two eligible core categories mapped and implemented: K-means coarse behavior clustering, Apriori association baseline. Claim meaningful contribution through documented evaluation/limits, not model count."
)
d["formal_requirements"][2]["status"] = (
    "Common-denominator unordered/ordered, bounded matching, granularity and full/equal-budget coverage outputs now exist; complete evaluation must be checked against the final audit/shuffle delivery. Temporal and opportunity analyses remain."
)
d["football_interpretation"] = {
    "supported": "Observed on-ball continuation composition, zone/depth progression and recycling, co-occurrence versus constrained ordered paths, selective coverage and repeat behavior.",
    "not_supported": [
        "Route effectiveness or decision quality from support alone",
        "Two K-means clusters are two comprehensive playing styles",
        "Carry followed by cross necessarily uses the same player or has no intervening pass",
        "All post-first-final-third patterns remain in final third: a reviewed four-step mode recycles in middle third",
        "Cross-supply quality ranking from confirmed reception rates",
        "Intentional routines inferred only from shuffle significance",
    ],
    "case_evidence": [
        "Fine head right-side carry then cross: 506 chains/194 matches, primary bounded basis",
        "Fine gap1 case has an intervening ground pass and different carry/cross players",
        "Coarse four-step long mode occurs in middle-third recycling after retreat from final third",
    ],
}
d["executed_sources"] = [
    {"path_from_sequence_output": rel, "sha256": hashlib.sha256((p / rel).read_bytes()).hexdigest()}
    for rel in [
        "comparison/comparison_summary.json",
        "comparison/selected_patterns.json",
        "raw_path_review.json",
        "raw_path_review.md",
        "audit/review_displayed_paths.py",
    ]
]
(p / "course_requirement_review.json").write_text(
    json.dumps(d, ensure_ascii=False, indent=2) + "\n"
)
md = (prov / "course_requirement_review.pre_execution.md").read_text()
md = md.replace(
    "范围：只读本地课程要求、现有逐页讲义记录及冻结协议；本复核没有运行挖掘、没有改动总纲或日志，也不以计划代替实际结果。",
    "范围：原课程证据已复核；本版补入实际四格挖掘、共同分母覆盖和原事件病例结果。没有改动总纲或日志，没有读取留出集或用机会结果选模式。课程原PDF的既有SHA256保留在JSON。",
)
md = md.replace(
    "**判定：完成“细／粗 × Apriori／PrefixSpan”有限候选挖掘，可以标记开发算法实现与候选发现这一阶段完成；不能仅凭这一步宣布课内外建模和模型评估全部结束。**",
    "**判定：K-means开发已完成；本轮细／粗 × Apriori／PrefixSpan在全部预定阈值上均完成候选挖掘，可标记开发算法实现与候选发现完成。仍不能宣布全部课内外建模／研究结束。**",
)
md = md.replace("本轮结束后能作出的判定", "实际产物能作出的判定")
insert = """
## 4. 本轮实际证据与足球解释价值

S_fine与S_four均为0.5%，最低链数84；12个预定“表示×方法×阈值”运行全部完成。共同分母始终为16,759条链／216场，没有因算法、表示、空链或短链重算分母。

|表示／方法|无约束候选|主约束合格模式|完整合格模式覆盖链|同为12项展示覆盖链|
|---|---:|---:|---:|---:|
|fine6／Apriori|1,218|1,218|7,788|4,203|
|fine6／PrefixSpan|738|234|7,342|3,535|
|coarse4／Apriori|2,859|2,859|9,935|6,992|
|coarse4／PrefixSpan|4,864|656|9,577|6,324|

这里Apriori的合格含义是无序集合support过线；PrefixSpan的合格含义额外要求gap≤1、跨度≤20秒。两行不是同等条件下的分类准确率比较，模式数和覆盖更高也不自动表示方法更好。意义在于：能把“链里有哪些动作”细化为“这些动作是否按特定次序、在紧凑时间内接续”；粗表示通过合并侧区提升重复与覆盖，也损失具体供球路线辨识力，必须同时报告。

真实路径证据分为原8条建模前语义病例与新9条冻结展示／最长合格模式病例。新增9场、434项核验、0错误，支持输出确实可回溯到原球路。它也揭示命名风险：细榜首的右侧带球→传中不一定是同一球员直接完成；gap=1病例中有一次中间传球。粗四步长模式发生在退回中场后的组织，不是每一步都继续逼近禁区。

K-means既有结论应保持为“粗行为基线”；传带与规模代理支配分离，不能把2簇改名为两种完整踢法。Apriori和PrefixSpan有实质的描述与比较任务，但其支持度不评价攻击有效性。顺序打乱与独立数值审计须以最终单独交付为准，本课程复核不代替其验收。

对用户“这一步后课内外建模是否结束”的答复应分两层：**算法开发和候选发现可以收口；完整模型评估与足球研究不能随候选发现一起收口。** 即便开发置换评估随后通过，也仍需已承诺的冻结后90场时间复核、首次合格完成后的机会追踪、Game State与风格解释。PrefixSpan课外资格另有完整教学范围证据缺口；这是证据未关闭，不能擅自认定不合格或已达标。

"""
md = md.replace("## 4. 可用的阶段表述", insert + "## 5. 可用的阶段表述").replace(
    "## 5. 本地依据", "## 6. 本地依据"
)
md = md.replace(
    "已完成K-means开发和四格关联／序列候选发现；当前评估回答表示粒度、共现与有序接续的关系。课外方法资格仍待完整教学范围核验，真实路径、顺序参照、时间复核及机会情境分析按冻结协议逐项验收。",
    "已完成K-means开发、全部预定四格关联／序列候选发现，以及分开标记的建模前／建模后原事件语义病例核验；当前结果回答表示粒度、共现与有序接续的关系。课外方法资格仍待完整教学范围核验；独立数值／顺序参照评估以最终交付验收，时间复核及机会情境分析尚需按冻结协议完成。",
)
md += "\n- 本轮实际输出：[comparison_summary.json](comparison/comparison_summary.json)、[冻结展示](comparison/selected_patterns.json)、[分阶段真实路径核验](raw_path_review.md)。\n- 本次更新前课程复核保留于[provenance](provenance/course_requirement_review.pre_execution.md)。\n"
(p / "course_requirement_review.md").write_text(md)
print(
    "Updated course review with executed candidate/semantic evidence; no final-shuffle certification or heldout claim."
)
