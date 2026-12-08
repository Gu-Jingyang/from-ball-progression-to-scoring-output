#!/usr/bin/env python3
"""Render every fixed unit and team; explanatory families chosen without outcomes."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OPP = BASE / "outputs/opportunity_state_v1"
TEMP = BASE / "outputs/temporal_recheck_v1"
OUT = BASE / "outputs/football_diagnostics_v1"


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def rows(p):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def num(v, scale=1, digits=2):
    return "—" if v is None else f"{v * scale:.{digits}f}"


def metric(r, key, scale=1):
    x = r.get(key)
    return (
        "—"
        if x is None
        else f"{num(x['estimate'], scale)} [{num(x['ci95'][0], scale)}, {num(x['ci95'][1], scale)}]"
    )


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    plan = {
        "schema_version": "football_reporting_plan_v1",
        "date": "2026-11-25",
        "prepared_before_validation_chance_results_read_by_reporter": True,
        "all48_and_all18": True,
        "team_order": "provider_squad_id_ascending_no_outcome_ranking",
        "pattern_order": "frozen_registry_order_with_readable_aliases",
        "expository_coarse_routes": [
            {
                "pattern_id": "coarse4:PS:a4c8edc6f6638700",
                "reason": "lateral ground supply then lateral carry in final third",
            },
            {
                "pattern_id": "coarse4:PS:f9dbc9d31a2efec1",
                "reason": "forward carry then cross with recorded BOX endpoint",
            },
            {
                "pattern_id": "coarse4:PS:155408f943704890",
                "reason": "recycle from final to middle third then lateral supply; gap sensitive",
            },
        ],
        "expository_selection": "Semantic contrasts only; no chance, xG or temporal winner selection.",
        "plots": [
            "all18_by_all24_ordered_standardized_usage_difference",
            "all18_whole_arrival_opportunity_with_raw_intervals",
        ],
        "standardization": "display_existing_descriptive_points_no_new_model_no_new_CI",
        "training": "monitorable_process_hypotheses; no causal benefit, decision quality or finishing claims",
    }
    path = OUT / "reporting_plan.json"
    if path.exists():
        assert read(path) == plan
    else:
        path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    plan = prepare()
    if args.prepare_only:
        print("PREPARED_NO_CHANCE_RESULTS_READ")
        return
    assert read(OPP / "audit.json")["status"] == "PASS"
    review = read(OPP / "independent_review/final_opportunity_independent_audit.json")
    assert review["status"] == "PASS"
    registry = read(
        BASE / "outputs/joint_pattern_freeze_v2/evidence/display_pattern_registry.json"
    )["patterns"]
    counters = Counter()
    aliases = {}
    for r in registry:
        group = ("PS" if r["method"] == "prefixspan" else "AP") + (
            "-F" if r["representation"] == "fine6" else "-C"
        )
        counters[group] += 1
        aliases[r["pattern_id"]] = group + f"{counters[group]:02d}"
    index = read(TEMP / "interpretation_notes/all48_football_interpretation_index.json")
    # Keep the separately prepared interpretation directory as the semantic reference.
    opps = [
        r
        for r in rows(OPP / "all48_pattern_opportunity_summary.jsonl.gz")
        if r["split"] == "validation"
    ]
    by_pattern = {r["pattern_id"]: r for r in opps}
    assert len(by_pattern) == 48
    teams = sorted(
        [
            r
            for r in rows(OPP / "all18_team_arrival_portraits.jsonl.gz")
            if r["split"] == "validation"
        ],
        key=lambda r: r["squad_id"],
    )
    assert len(teams) == 18
    usage = [
        r for r in rows(OPP / "all18_teams_all48_usage.jsonl.gz") if r["split"] == "validation"
    ]
    team_opps = [
        r
        for r in rows(OPP / "all18_teams_all48_opportunities.jsonl.gz")
        if r["split"] == "validation"
    ]
    u = {(r["squad_id"], r["pattern_id"]): r for r in usage}
    assert len(u) == 864 and len(team_opps) == 864
    league = next(
        r for r in read(OPP / "league_all_arrival_portraits.json") if r["split"] == "validation"
    )
    state = rows(OPP / "all48_completion_state_strata.jsonl.gz")
    arrival_state = rows(OPP / "all48_arrival_state_usage.jsonl.gz")
    supply = [
        r
        for r in rows(OPP / "supply_type_contact_observability.jsonl.gz")
        if r["split"] == "validation" and r["squad_id"] == "ALL"
    ]
    baseline = [
        r
        for r in rows(OPP / "ordered_unordered_completion_context.jsonl.gz")
        if r["split"] == "validation"
    ]
    audit = read(OPP / "audit.json")
    brief = {
        "validation_main_arrivals": league["main_arrivals"],
        "validation_complete_arrival_windows": league["complete_defined_windows"],
        "validation_whole_episode_absence_known": league["known_whole_episode_pattern_absence"],
        "all48_league_completion_threshold_met": sum(
            r["descriptive_interpretation_eligible"] for r in opps
        ),
        "all48_league_complete_outcome_threshold_met": sum(
            r["actual_metric_denominators"]["complete_followup"]["interpretation_eligible"]
            for r in opps
        ),
        "all48_league_BOX_known_outcome_threshold_met": sum(
            r["actual_metric_denominators"]["first_BOX_known_outcome"]["interpretation_eligible"]
            for r in opps
        ),
        "team_pattern_cells": 864,
        "team_pattern_completion_threshold_met": sum(
            r["descriptive_interpretation_eligible"] for r in team_opps
        ),
        "team_pattern_complete_outcome_threshold_met": sum(
            r["actual_metric_denominators"]["complete_followup"]["interpretation_eligible"]
            for r in team_opps
        ),
        "team_pattern_standardized_chance_threshold_met": sum(
            r["completion_state_standardization"]["descriptive_interpretation_eligible"]
            for r in team_opps
        ),
        "all18_team_aggregate_complete_threshold_met": sum(
            r["actual_complete_metric_denominator"]["interpretation_eligible"] for r in teams
        ),
        "all18_all48_standardized_usage_threshold_met": sum(
            r["direct_standardization_observed_use"]["descriptive_interpretation_eligible"]
            for r in usage
        ),
        "score_time_11v11_cells": sum(
            r["split"] == "validation" and r["dimension"] == "score_time_11v11" for r in state
        ),
        "score_time_11v11_cells_threshold_met": sum(
            r["split"] == "validation"
            and r["dimension"] == "score_time_11v11"
            and r["descriptive_interpretation_eligible"]
            for r in state
        ),
        "validation_post_completion_shot_overlap": next(
            r for r in audit["overlap"] if r["split"] == "validation"
        ),
        "usage_standardization_reference_coverage_range": [
            min(r["direct_standardization_observed_use"]["reference_coverage"] for r in usage),
            max(r["direct_standardization_observed_use"]["reference_coverage"] for r in usage),
        ],
        "goals_finishing": "NOT_AUDITED_NULL",
        "sources": {
            str(p.relative_to(BASE)): sha(p)
            for p in [
                OPP / "delivery_manifest.json",
                OPP / "independent_review/final_opportunity_independent_audit.json",
                TEMP / "audit/temporal_acceptance_gate.json",
                OUT / "reporting_plan.json",
            ]
        },
    }
    (OUT / "diagnostic_summary.json").write_text(
        json.dumps(brief, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (OUT / "all48_alias_registry.json").write_text(
        json.dumps(
            [{"alias": aliases[r["pattern_id"]], **r} for r in registry],
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    plot(teams, registry, u, aliases, league)
    txt = [
        "# 90场机会、比分情境与球队诊断 v1",
        "",
        "固定模型的时间应用已验收，随后才读取机会结果。本报告完整保留48项及18队；没有用xG挑模式、替换粒度或重新拟合。研究窗口是首次可确认到达前场之后：中场动作表示此后的回收或接续，不代表从后场起始的完整组织。",
        "",
        "## 先判断这轮分析能回答到哪里",
        "",
        f"90场有{league['main_arrivals']:,}次主到达，{league['complete_defined_windows']:,}次整个到达窗口完整，{league['known_whole_episode_pattern_absence']:,}次全窗口模式缺席可判定。唯一射门事实与多模式关系分开保存；各模式的射门/xG不能相加当球队总量。",
        "",
        f"联赛48项中，{brief['all48_league_complete_outcome_threshold_met']}项达到完整local机会分母的100观察/5场门槛。18队×48项的864格中，仅{brief['team_pattern_complete_outcome_threshold_met']}格达到同一门槛，标准化机会达到门槛的格数为{brief['team_pattern_standardized_chance_threshold_met']}。因此球队层面主要支持“供给使用结构＋整体到达机会画像”；稀疏的具体球队路径只报告计数/覆盖，不下提高或减少某路径的处方。门槛未放宽。",
        "",
        f"比分×分钟的11v11交叉分层有{brief['score_time_11v11_cells_threshold_met']}/{brief['score_time_11v11_cells']}格达到门槛；它们不能支撑每一条路径在每种比分下的广泛比较。主模式来自共同可判定链，所以其local机会随访完整是资格条件所致，不能解释为所有进攻都观测完整。排除/未知链的已见阳性继续只作下界。",
        "",
        f"90场固定模式严格后续关联550个唯一射门，却有3,711条模式—射门关系，其中524脚同时对应多个模式。因此48表不是48个独立处理组；模式支持、parent和xG都按各自集合解释，不能累加为全队产出。全部主到达共有1,528个已见唯一SHOT，机会样本覆盖不能冒充所有射门。",
        "",
        "供给结构、创造出的机会和终结效率分层：路径完成后的同local射门概率描述机会数量，非点球xG/完成同时受到射门频率与机会质量影响；条件每脚xG另报。球队总体表的每脚xG取全部已见SHOT（含点球及不完整窗口的阳性），射门率和非点球总xG列取完整窗口，三者不可直接作乘积分解；路径表另有非点球条件质量机器字段。进球映射尚未独立验收，进球与G−xG全部null。本阶段没有终结效率结论。",
        "",
        "## 18队完整画像",
        "",
        "以下按供应商球队ID顺序列全18队。完整到达窗口可以包含多个local，其机会指标不能归因于表中某个两动作模式。百分比“未知”指全窗口模式缺席不可判定，“未赋类”指原聚类资格下保留null，两者可重叠。区间为1,000次整场bootstrap的原始率95%区间。",
        "",
        "| 球队 | 主到达/完整 | 未知% | 未赋类% | 射门/100次完整到达 [95%区间] | NP xG/100次完整到达 [95%区间] | 条件每脚xG / 实际射门数 |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for t in teams:
        q = t["conditional_shot_xg"]
        txt.append(
            f"| {t['team_name']} | {t['main_arrivals']}/{t['complete_defined_windows']} | {100 * (1 - t['known_whole_episode_pattern_absence'] / t['main_arrivals']):.1f} | {100 * t['unassigned_cluster_arrivals'] / t['main_arrivals']:.1f} | {metric(t, 'complete_shots_per_arrival', 100)} | {metric(t, 'complete_nonpenalty_xg_per_arrival', 100)} | {num(q['mean'])} / {q['count']} |"
        )
    txt += [
        "",
        "球队的三个固定技术切口同时保留如下。数值为标准化已确认使用下界/100次主到达，括号是相对其他17队的百分点差；参考覆盖不是统计置信度。正负差描述使用习惯，不表示应当增加/减少。",
        "",
        "| 球队 | 横传→横向带球 PS-C02 | 前向带球→传中 PS-C06 | 回到中场→横传 PS-C11 | 共同格联赛参考覆盖% |",
        "|---|---:|---:|---:|---:|",
    ]
    cards = []
    for t in teams:
        descriptions = []
        parts = []
        for spec in plan["expository_coarse_routes"]:
            pid = spec["pattern_id"]
            d = u[(t["squad_id"], pid)]["direct_standardization_observed_use"]
            parts.append(
                num(d["team_standardized_use_per100"])
                + " ("
                + num(d["difference_percentage_points"])
                + ")"
            )
            descriptions.append(
                {
                    "alias": aliases[pid],
                    "pattern_id": pid,
                    "standardized_confirmed_use_per100_lower_bound": d[
                        "team_standardized_use_per100"
                    ],
                    "difference_vs_other17_percentage_points": d["difference_percentage_points"],
                    "reference_coverage": d["reference_coverage"],
                    "team_coverage": d["team_coverage"],
                    "descriptive_point_only": True,
                }
            )
        txt.append(
            "| "
            + t["team_name"]
            + " | "
            + " | ".join(parts)
            + f" | {num(descriptions[0]['reference_coverage'], 100)} |"
        )
        cards.append(
            {
                "squad_id": t["squad_id"],
                "team_name": t["team_name"],
                "split": "validation",
                "whole_arrival_portrait": t,
                "fixed_semantic_process_views": descriptions,
                "interpretation": "Conditional observed use structure plus separate whole-arrival chance portrait; do not attribute whole-arrival xG to these routes.",
                "training_hypotheses": [
                    "Monitor same-layer versus cross-depth continuation after lateral supply",
                    "Monitor cross endpoint, actual contact coverage and later same-local shots separately",
                    "Review continuation and timing after recycling; backward action is not failure",
                ],
                "goal_finishing_status": "NOT_AUDITED_NULL",
            }
        )
    (OUT / "all18_football_diagnostic_cards.json").write_text(
        json.dumps(cards, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lev = next(t for t in teams if "Leverkusen" in t["team_name"])
    hei = next(t for t in teams if "Heidenheim" in t["team_name"])
    p_lateral = plan["expository_coarse_routes"][0]["pattern_id"]
    p_cross = plan["expository_coarse_routes"][1]["pattern_id"]

    def delta(t, p):
        return u[(t["squad_id"], p)]["direct_standardization_observed_use"][
            "difference_percentage_points"
        ]

    txt += [
        "",
        f"读完整表可以提出具体的风格核验：勒沃库森的“前场横传→横向带球”相对其他17队为{delta(lev, p_lateral):+.2f}个百分点，“前向带球→传中”为{delta(lev, p_cross):+.2f}；海登海姆对应为{delta(hei, p_lateral):+.2f}、{delta(hei, p_cross):+.2f}。这描述了两队在这两类接续词汇上的结构差异，可分别追踪横向循环后的纵深接续、带球后供给的真实接触与起脚。它不等同完整球队风格，也不提供应多传或少传的效果结论；这是完整18队结果的解释性举例，没有据此重新选择模型或路径。",
        "",
    ]
    txt += [
        "",
        "![18队整体到达机会画像](all18_arrival_opportunity.png)",
        "",
        "这张图用于定位待复核环节：射门频次与条件单脚质量要分别看；相同总xG可由更多低质量起脚或更少高质量起脚组成。区间重叠、对手强弱、到达来源与比赛阶段构成都影响解释，不把点估计排序当球队实力或战术效果。",
        "",
        "## 全部有序路径的球队使用结构",
        "",
        "下图列出全部24项有序单位；左12细空间项、右12粗家族，重叠不能相加。单元格为球队相对其余17队的已确认使用下界差（每100次主到达），使用到达前比分×分钟×主客场、11v11共同格的既定联赛权重。它是描述点估计，没有标准化CI；灰色为未达到共同支持门槛，绝不填零。",
        "",
        f"18队参考分布覆盖范围为{100 * brief['usage_standardization_reference_coverage_range'][0]:.1f}%–{100 * brief['usage_standardization_reference_coverage_range'][1]:.1f}%；每队实际共同格、原权重和排除原因见完整表。完整观察子集另有同一联赛参考权重下的使用率，不能把下界当真实零缺席。",
        "",
        "![18队全部24有序项使用结构](all18_all24_ordered_usage.png)",
        "",
        "列别名与动作含义见下方完整48表及[解释卡](../temporal_recheck_v1/interpretation_notes/全部48项足球解释卡_v1.md)。PS-C08/PS-C09仍只称同类动作重复家族，PS-C11仍为间隔敏感接续；其余21项称重复有球接续。CARRY是记录带球，不等于过人成功；FORWARD是几何主方向，不等于跨纵深；粗横向不等于转边。两动作不保证由固定两名球员衔接。",
        "",
        "## 三个预先指定的足球切口：同时看三种比分状态",
        "",
        "以下展示方案在本报告读取验证机会前按语义选定：前场横传后横向带球、前向带球后传中、前场回收到中场再横传。它们用于解释不同环节，并非机会或复现赢家。全部其他路径仍保留在48表与机器结果。使用结构取到达前状态；后续机会取最早完成事件之前的状态，两个时间口径分开。",
        "",
        "| 固定过程（全比分） | 完成数 | 严格后续射门% [95%区间] | 条件非点球每脚xG / 脚数 | NP xG/100完成 [95%区间] | 剩余观察中位秒 |",
        "|---|---:|---|---|---|---:|",
    ]
    for spec in plan["expository_coarse_routes"]:
        r = by_pattern[spec["pattern_id"]]
        q = r["conditional_nonpenalty_shot_xg"]
        txt.append(
            f"| {aliases[r['pattern_id']]} | {r['completion_arrivals']} | {metric(r, 'complete_any_shot_rate', 100)} | {num(q['mean'], digits=3)} / {q['count']} | {metric(r, 'complete_nonpenalty_xg_per_completion', 100)} | {num(r['remaining_observed_seconds']['median'])} |"
        )
    lat = by_pattern[p_lateral]
    cross = by_pattern[p_cross]
    txt += [
        "",
        f"两个前场过程体现了“机会数量”和“起脚质量”不能混写：横传→横向带球的后续起脚率为{100 * lat['complete_any_shot_rate']['estimate']:.2f}%，条件非点球每脚xG为{lat['conditional_nonpenalty_shot_xg']['mean']:.3f}；带球→传中对应为{100 * cross['complete_any_shot_rate']['estimate']:.2f}%和{cross['conditional_nonpenalty_shot_xg']['mean']:.3f}。传中过程的较高条件起脚质量与较低起脚频次并存；完成时的位置含义、记录的禁区端点和剩余观察不同，不能翻译为传中更优。回收到中场的模式则仍有后续机会，方向本身不能当作进攻失败。",
        "",
        "以下为11v11下既有比分×分钟交叉格，避免把人数状态混入主比较。other/unknown人数另在完整机器分层表保留。",
        "",
        "| 固定路径 | 完成时比分 / 分钟 | 完成/完整local | 严格后续射门% [95%区间] | NP xG/100完成 [95%区间] | 完成时剩余观察中位秒 |",
        "|---|---|---:|---|---|---:|",
    ]
    for spec in plan["expository_coarse_routes"]:
        pid = spec["pattern_id"]
        for s in ["behind", "level", "ahead"]:
            for band in ["0_30", "30_60", "60_plus"]:
                r = next(
                    r
                    for r in state
                    if r["split"] == "validation"
                    and r["pattern_id"] == pid
                    and r["dimension"] == "score_time_11v11"
                    and r["value"] == [s, band]
                )
                txt.append(
                    f"| {aliases[pid]} | {s} / {band} | {r['completion_arrivals']}/{r['complete_followup_completions']} | {metric(r, 'complete_any_shot_rate', 100)} | {metric(r, 'complete_nonpenalty_xg_per_completion', 100)} | {num(r['remaining_observed_seconds']['median'])} |"
                )
    txt += [
        "",
        "空缺是实际分析分母不足，不是机会率为0。上述比分分层尚未同时平衡位置、余下观察时长、来源和对手，因此差别只定位复核问题，不能断言“落后时应该改用某一路径”。完成后随访停在原local边界；不能借随后parent链补成一条连续配合。",
        "",
        "## 全48项机会表：不筛选高xG单位",
        "",
        "AP仅为动作组合的首次集合完成基线；PS为有序完成，重复/间隔敏感称谓沿用原冻结。分母是每parent×模式最早完成一次；“完整”仅指这一完成锚所在local的后续窗口。不同位置/完成时间导致不同机会暴露，表内率不能用于判定哪种路径更优。BOX列使用首次实际确认接触的风险集，记录传中终点在BOX不当作已确认到达。",
        "",
        "| 别名 / 固定ID | 完成/完整 | 比赛 | 严格后续射门% [95%区间] | NP xG/100完成 [95%区间] | BOX已知风险 / 首次后续% | 条件每脚xG / 射门数 |",
        "|---|---:|---:|---|---|---|---|",
    ]
    for meta in registry:
        pid = meta["pattern_id"]
        r = by_pattern[pid]
        q = r["conditional_shot_xg"]
        box = r["first_BOX_known_rate"]
        txt.append(
            f"| {aliases[pid]} `{pid}` | {r['completion_arrivals']}/{r['complete_followup_completions']} | {r['unique_matches']} | {metric(r, 'complete_any_shot_rate', 100)} | {metric(r, 'complete_nonpenalty_xg_per_completion', 100)} | {r['first_BOX_known_outcome_count']} / {num(box['estimate'], 100) if box else '—'} | {num(q['mean']) if q else '—'} / {q['count'] if q else r['observed_shot_count_lower_bound']} |"
        )
    txt += [
        "",
        "完整token路径和称谓见[48项别名注册表](all48_alias_registry.json)。部分模式共享同一shot或同一parent，细/粗重复计量也存在；不能把本表当48个独立处理组，也不能将总量相加。",
        "",
        "## 有序与无序参照如何解读",
        "",
        "| 有序解释项 | 对应AP | 相同parent/有序parent | 相同完成事件 | 锚时差中位秒 |",
        "|---|---|---:|---:|---:|",
    ]
    for spec in plan["expository_coarse_routes"]:
        r = next(r for r in baseline if r["ordered_pattern_id"] == spec["pattern_id"])
        txt.append(
            f"| {aliases[r['ordered_pattern_id']]} | {aliases.get(r['unordered_baseline_pattern_id'], '无对应项')} | {r['paired_parent_count']}/{r['ordered_parent_count']} | {r['same_completion_event_count']} | {num(r['ordered_minus_set_completion_seconds']['median'])} |"
        )
    txt += [
        "",
        "同一parent中集合和有序完成的锚可能相同，也可能先后不同；之后的机会差不能称作顺序带来的收益。顺序证据沿用开发侧各表示内199次打乱、四时间块和真实反例，90场只检验全部固定项的保持。重复横传家族与间隔敏感项没有因复现而升级成有效套路。",
        "",
        "## 供球覆盖与训练目标的转译",
        "",
        "| 供球类型 | 动作数 | 严格队友接触% | 对手接触% | 未知接触% |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in supply:
        txt.append(
            f"| {r['supply_type']} | {r['all_supply_actions']} | {num(r['confirmed_teammate_contact_fraction'], 100)} | {num(r['confirmed_opponent_contact_fraction'], 100)} | {num(r['unresolved_contact_fraction'], 100)} |"
        )
    txt += [
        "",
        "不同类型的严格可联接概率系统性不同；本表是可观察覆盖，不是供球成功率或质量排行榜。未知接收没有当失败，也没有凭端点补接收者。",
        "",
        "| 证据对应的技术问题 | 训练中可观察的目标 | 如何检验，避免误读 |",
        "|---|---|---|",
        "| 横向循环之后的接续是否停在同层？ | 分别记录同层横向、向前位移、实际跨纵深及后续首次BOX接触 | 用同比分/分钟下的过程分布与真实录像复核；不能仅要求少横传 |",
        "| 侧区带球后的供给怎样连接禁区机会？ | 分开记录传中终点、实际队友/对手/未知接触、同local后续起脚及其位置/xG | 左右细分支与粗家族同时看；不按接收确认率或总xG单指标决定多传中 |",
        "| 回收到中场后能否重新衔接进攻？ | 记录回收后的下一步、动作间隔、重新进入纵深与观察终止原因 | 该固定项间隔敏感；回传本身不是失败，不能要求删除必要回收 |",
        "| 球队已到前场但机会产出与惯常供给不匹配？ | 将全队到达射门频次、条件每脚质量和已确认路径用量并列监测 | 稀疏球队路径没有效果结论；训练假设需另做录像/训练观察与前后评估 |",
        "",
        "这些是由已观察过程支持的监测与训练试验问题，并非本数据证明的最优战术。真实训练目标应在球队具体录像和教练约束下定量；本研究不能观察完整无球跑动、防线精确站位、身体朝向或可选线路，不评价球员最佳决策。",
        "",
        "## 复现、边界与下一步",
        "",
        "[时间复核报告](../temporal_recheck_v1/90场固定协议时间复核报告_v1.md)、[机会模块审计](../opportunity_state_v1/audit.json)与[独立机会后审](../opportunity_state_v1/independent_review/final_opportunity_independent_audit.json)组成证据链。原16,266/6,836主到达和16,759/6,911共同链未重算。两次机会实现中断均保留：attempt01在首场因派生浮点尾数中止，验证机会未读；attempt02在275场处发现合法50微秒接触事件，已写开发16,266/验证4,499主到达的partial（验证到达59场、13,847个模式完成锚58场），但未形成最终汇总。全939,200原时钟审计发现98条非100微秒网格事件，无PASS/DRIBBLE。通用接触/arrival保留原Decimal精度，完成推进锚仍用原冻结整数ticks，剩余时长用精确Decimal差；未改raw-index窗口、模式、分段、合同或分母。后次修复发生在部分验证读取后，明确作为算术实现修复记录，不冒称全程事前。见[运行修复日志](../opportunity_state_v1/runtime_repair_log.json)。",
        "",
        "历史全季探索已披露，因此是固定协议时间复现。标准化只控制已列比分、分钟、主客场和人数共同支持；未充分控制对手强弱、位置与余下观察时长。多模式xG多重比较没有用来筛选赢家。课内两类方法及序列比较、时间应用、机会/state和球队描述均已有实际产物；完整课外教学范围资格、正式课程报告/文献、展示/demo与个人贡献仍须落实。",
        "",
    ]
    (OUT / "90场机会与球队技术诊断报告_v1.md").write_text("\n".join(txt), encoding="utf-8")
    print(json.dumps(brief, ensure_ascii=False, indent=2))


def plot(teams, registry, usage, aliases, league):
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = [r for r in registry if r["method"] == "prefixspan"]
    arr = np.array(
        [
            [
                usage[(t["squad_id"], r["pattern_id"])]["direct_standardization_observed_use"][
                    "difference_percentage_points"
                ]
                if usage[(t["squad_id"], r["pattern_id"])]["direct_standardization_observed_use"][
                    "difference_percentage_points"
                ]
                is not None
                else np.nan
                for r in ordered
            ]
            for t in teams
        ]
    )
    limit = max(1, float(np.nanmax(np.abs(arr))))
    fig, ax = plt.subplots(figsize=(15, 9), layout="constrained")
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#dddddd")
    im = ax.imshow(np.ma.masked_invalid(arr), cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
    ax.set_yticks(range(18), [t["team_name"] for t in teams], fontsize=10)
    ax.set_xticks(
        range(24), [aliases[r["pattern_id"]] for r in ordered], rotation=70, ha="right", fontsize=9
    )
    ax.axvline(11.5, color="#222222", linewidth=1.5)
    ax.set(
        title="All teams / all 24 fixed ordered units | descriptive standardized use",
        xlabel="Fine spatial branches (left) / coarse families (right); overlapping units",
    )
    fig.colorbar(
        im,
        ax=ax,
        label="Team minus other 17: confirmed uses per 100 main arrivals (percentage points)",
        shrink=0.85,
    )
    fig.savefig(OUT / "all18_all24_ordered_usage.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 8), sharey=True, layout="constrained")
    y = np.arange(18)
    for ax, key, title in zip(
        axes,
        ["complete_shots_per_arrival", "complete_nonpenalty_xg_per_arrival"],
        [
            "Shots per 100 complete arrival windows",
            "Non-penalty xG per 100 complete arrival windows",
        ],
    ):
        point = np.array([t[key]["estimate"] * 100 for t in teams])
        lo = np.array([t[key]["ci95"][0] * 100 for t in teams])
        hi = np.array([t[key]["ci95"][1] * 100 for t in teams])
        ax.errorbar(
            point,
            y,
            xerr=[point - lo, hi - point],
            fmt="o",
            color="#2166ac",
            ecolor="#8aaac2",
            capsize=2,
        )
        ax.axvline(
            league[key]["estimate"] * 100, color="#777777", linestyle="--", label="League point"
        )
        ax.set(title=title, xlabel="Raw rate with 95% whole-match interval")
        ax.grid(axis="x", alpha=0.15)
        ax.legend(frameon=False)
    axes[0].set_yticks(y, [t["team_name"] for t in teams])
    axes[0].invert_yaxis()
    fig.suptitle("90 temporal matches | all 18 teams, no outcome ranking", fontsize=14)
    fig.savefig(OUT / "all18_arrival_opportunity.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
