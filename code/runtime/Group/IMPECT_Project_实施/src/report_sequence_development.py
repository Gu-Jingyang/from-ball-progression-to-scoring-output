#!/usr/bin/env python3
"""Build traceable development evaluation tables/figures from saved results."""

from __future__ import annotations

from collections import Counter
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs/sequence_development_v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def table(headers, values):
    return "\n".join(
        ["|" + "|".join(headers) + "|", "|" + "|".join(["---"] * len(headers)) + "|"]
        + ["|" + "|".join(str(v) for v in row) + "|" for row in values]
    )


def pct(value):
    return f"{100 * value:.2f}%"


def word(token):
    form = {
        "CARRY": "带球",
        "GROUND_PASS": "地传",
        "AERIAL_PASS": "空传",
        "CROSS": "传中",
        "HEADER_PASS": "头球传递",
    }
    direction = {"FORWARD": "向前", "BACKWARD": "回退", "LATERAL": "横向", "STATIONARY": "原地"}
    depth = {
        "OWN_BOX": "本方禁区",
        "FIRST_THIRD": "后场",
        "MIDDLE_THIRD": "中场",
        "FINAL_THIRD": "前场",
        "OPPONENT_BOX": "对方禁区",
    }
    side = {"LEFT": "左", "CENTRE": "中", "RIGHT": "右"}
    parts = token.split("|")
    if len(parts) == 6:
        f, d, a, x, b, y = parts
        location = f"{depth[x]}{side[a]}→{depth[y]}{side[b]}"
    else:
        f, d, x, y = parts
        location = f"{depth[x]}→{depth[y]}"
    return f"{direction[d]}{form[f]}（{location}）"


def main():
    comparison = read(OUT / "comparison/comparison_summary.json")
    order_summary = read(OUT / "order_evaluation/order_evaluation_summary.json")
    order = read(OUT / "order_evaluation/displayed_pattern_order_tests.json")["patterns"]
    selected = read(OUT / "comparison/selected_patterns.json")["patterns"]
    cells = [x for x in comparison["cell_metrics"] if x["view"] == "paired_granularity"]
    mining_audit = read(OUT / "audit/full_audit.json")
    comparison_audit_path = OUT / "audit/full_audit.json"
    order_audit_path = OUT / "order_evaluation_audit/independent_order_audit.json"
    comparison_audit = read(comparison_audit_path) if comparison_audit_path.exists() else None
    order_audit = read(order_audit_path) if order_audit_path.exists() else None
    rules = {
        rep: rows(OUT / "apriori" / rep / "s005/rules.jsonl.gz") for rep in ("fine6", "coarse4")
    }
    families = {
        method: rows(OUT / "comparison/s005" / f"{method}_fine_coarse_families.jsonl.gz")
        for method in ("apriori", "prefixspan")
    }
    pairs = {
        rep: {
            r["pattern_id"]: r
            for r in rows(OUT / "comparison/s005" / f"ordered_unordered_pairs_{rep}.jsonl.gz")
        }
        for rep in ("fine6", "coarse4")
    }
    grid = []
    for support, tag in ((0.005, "s005"), (0.01, "s010"), (0.02, "s020")):
        for rep in ("fine6", "coarse4"):
            ap = read(OUT / "apriori" / rep / tag / "summary.json")
            ps = read(OUT / "prefixspan" / rep / tag / "summary.json")
            ap_count = (
                next(
                    c["all_candidate_count"]
                    for c in cells
                    if c["representation"] == rep and c["method"] == "apriori"
                )
                if tag == "s005"
                else len(rows(OUT / "apriori" / rep / tag / "itemsets.jsonl.gz"))
            )
            grid.append(
                [
                    pct(support),
                    rep,
                    f"{ap_count:,}",
                    f"{ps['candidate_count']:,}",
                    ps["bounded_frequent_counts"].get("primary", 0),
                    "完整",
                ]
            )
    headline = []
    for c in cells:
        headline.append(
            [
                c["representation"],
                "Apriori" if c["method"] == "apriori" else "PrefixSpan",
                f"{c['qualifying_pattern_count']:,}",
                f"{c['full_qualifying_pattern_union']['chain_count']:,} / {pct(c['full_qualifying_pattern_union']['chain_fraction'])}",
                f"{c['equal_budget_display_union']['chain_count']:,} / {pct(c['equal_budget_display_union']['chain_fraction'])}",
                c["full_qualifying_pattern_union"]["match_count"],
            ]
        )
    length_rows = []
    for c in cells:
        counts = c["qualifying_length_counts"]
        length_rows.append(
            [c["representation"], c["method"]] + [counts.get(str(k), 0) for k in (2, 3, 4)]
        )
    figdir = OUT / "figures"
    figdir.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.5), layout="constrained")
    labels = [f"{c['representation']}\n{c['method']}" for c in cells]
    x = np.arange(4)
    full = [c["full_qualifying_pattern_union"]["chain_fraction"] * 100 for c in cells]
    display = [c["equal_budget_display_union"]["chain_fraction"] * 100 for c in cells]
    a = axes[0].bar(x - 0.18, full, 0.36, label="All qualifying patterns", color="#19788a")
    b = axes[0].bar(x + 0.18, display, 0.36, label="Fixed 12-pattern display", color="#e7a345")
    axes[0].bar_label(a, fmt="%.1f%%", padding=3, fontsize=9)
    axes[0].bar_label(b, fmt="%.1f%%", padding=3, fontsize=9)
    axes[0].axhline(
        10784 / 16759 * 100, color="#777777", ls="--", lw=1, label="Chains with at least 2 actions"
    )
    axes[0].set(
        xticks=x,
        xticklabels=labels,
        ylim=(0, 73),
        ylabel="Covered original chains (%)",
        title="Same denominator: all 16,759 chains",
    )
    axes[0].legend(fontsize=8, loc="upper left")
    ps = [c for c in cells if c["method"] == "prefixspan"]
    for k, (length, color) in enumerate(zip((2, 3, 4), ("#19788a", "#68af9b", "#e7a345"))):
        bottom = [
            sum(c["qualifying_length_counts"].get(str(j), 0) for j in range(2, length)) for c in ps
        ]
        bars = axes[1].bar(
            [0, 1],
            [c["qualifying_length_counts"].get(str(length), 0) for c in ps],
            bottom=bottom,
            color=color,
            label=f"Length {length}",
        )
        axes[1].bar_label(
            bars,
            labels=[
                str(c["qualifying_length_counts"].get(str(length), 0))
                if c["qualifying_length_counts"].get(str(length), 0)
                else ""
                for c in ps
            ],
            label_type="center",
            fontsize=10,
        )
    axes[1].set(
        xticks=[0, 1],
        xticklabels=["fine6", "coarse4"],
        ylabel="Qualifying ordered patterns",
        title="Bounded PrefixSpan: gap <= 1, span <= 20s",
    )
    axes[1].legend(fontsize=8)
    fig.savefig(figdir / "coverage_and_path_lengths.png", dpi=180)
    fig.savefig(figdir / "coverage_and_path_lengths.svg")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.6), layout="constrained")
    for ax, rep, prefix in zip(axes, ("fine6", "coarse4"), ("F", "C")):
        values = [p for p in order if p["representation"] == rep]
        y = np.arange(12)
        obs = np.array([p["constraints"]["primary"]["observed_chain_count"] for p in values])
        mean = np.array([p["constraints"]["primary"]["null_mean_count"] for p in values])
        lo = np.array([p["constraints"]["primary"]["null_q025_count"] for p in values])
        hi = np.array([p["constraints"]["primary"]["null_q975_count"] for p in values])
        ax.errorbar(
            mean,
            y,
            xerr=[mean - lo, hi - mean],
            fmt="o",
            ms=4,
            color="#9a9a9a",
            label="Shuffle mean and 95% reference interval",
        )
        ax.scatter(obs, y, s=34, color="#19788a", label="Observed bounded chain count", zorder=3)
        for i, (a, b) in enumerate(zip(mean, obs)):
            ax.plot([a, b], [i, i], color="#c5d9dd", lw=2, zorder=1)
        ax.set(
            yticks=y,
            yticklabels=[f"{prefix}{i:02d}" for i in range(1, 13)],
            xlabel="Original chains / 16,759",
            title=f"{rep}: frozen display order",
        )
        ax.invert_yaxis()
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("199 paired within-chain shuffles; exploratory after discovery", fontsize=13)
    fig.savefig(figdir / "order_shuffle_reference.png", dpi=180)
    fig.savefig(figdir / "order_shuffle_reference.svg")
    plt.close(fig)

    ap_tables, ps_tables = [], []
    for rep, prefix in (("fine6", "F"), ("coarse4", "C")):
        ap_rows = []
        for p in selected:
            if (
                p["view"] != "paired_granularity"
                or p["representation"] != rep
                or p["method"] != "apriori"
            ):
                continue
            annotations = [r for r in rules[rep] if r["itemset_pattern_id"] == p["pattern_id"]]
            rule_text = (
                "; ".join(
                    f"{'+'.join(r['antecedent'])}⇒{'+'.join(r['consequent'])}: conf {pct(r['confidence'])}, lift {r['lift']:.2f}"
                    for r in annotations
                )
                or "无≥0.5 confidence规则"
            )
            ap_rows.append(
                [
                    f"{prefix}A{p['display_rank']:02d}",
                    " + ".join(word(t) for t in p["token_strings"]),
                    f"{p['chain_count']} / {pct(p['chain_support'])}",
                    p["parent_count"],
                    p["match_count"],
                    rule_text,
                ]
            )
        ap_tables.append(
            f"### {rep}：全部12个Apriori展示单位\n\n"
            + table(
                [
                    "编号",
                    "同链动作组合（无序）",
                    "链数 / support",
                    "parent",
                    "比赛",
                    "规则注释（不表示先后）",
                ],
                ap_rows,
            )
        )
        ps_rows = []
        for i, p in enumerate([r for r in order if r["representation"] == rep], 1):
            a = p["constraints"]["primary"]
            ps_rows.append(
                [
                    f"{prefix}{i:02d}",
                    " ⇒ ".join(word(t) for t in p["token_strings"]),
                    f"{a['observed_chain_count']} / {pct(a['observed_support'])}",
                    "/".join(str(z) for z in a["observed_block_counts"]),
                    f"{a['null_mean_count']:.1f}",
                    f"{a['observed_over_null_mean']:.2f}",
                    f"{a['joint_family_bh_q']:.3f}",
                    f"{p['constraints']['gap0_span10']['observed_chain_count']} / {p['constraints']['gap2_span20']['observed_chain_count']}",
                ]
            )
        ps_tables.append(
            f"### {rep}：全部12个PrefixSpan展示单位\n\n"
            + table(
                [
                    "编号",
                    "记录动作接续",
                    "主链数 / support",
                    "B1/B2/B3/B4链数",
                    "打乱均值",
                    "观测/打乱",
                    "联合q",
                    "紧 / 宽链数",
                ],
                ps_rows,
            )
        )

    family_table = []
    for method in ("apriori", "prefixspan"):
        main = [
            p
            for p in selected
            if p["view"] == "paired_granularity"
            and p["representation"] == "coarse4"
            and p["method"] == method
        ]
        for p in main[:3]:
            f = next(
                r for r in families[method] if r["coarse_candidate_pattern_id"] == p["pattern_id"]
            )
            family_table.append(
                [
                    method,
                    " → ".join(f["coarse_items"])
                    if method == "prefixspan"
                    else " + ".join(f["coarse_items"]),
                    f["coarse_direct"]["chain_count"],
                    f["available_same_length_fine_branch_count"],
                    f["fine_branch_union"]["chain_count"],
                    f["fine_branch_overlap_at_least_two"]["chain_count"],
                    f["residual_not_covered_by_available_same_length_fine_branches"]["chain_count"],
                ]
            )
    sensitivity_table = []
    for rep in ("fine6", "coarse4"):
        for constraint in ("primary", "gap0_span10", "gap2_span20"):
            vals = [p["constraints"][constraint] for p in order if p["representation"] == rep]
            sensitivity_table.append(
                [
                    rep,
                    constraint,
                    f"{sum(v['joint_q_le_005_and_positive'] for v in vals)}/12",
                    f"{min(v['observed_over_null_mean'] for v in vals):.2f}–{max(v['observed_over_null_mean'] for v in vals):.2f}",
                ]
            )
    # A clean, same-token, three-support example; no repeated-token inflation.
    example = next(
        p for p in order if p["representation"] == "fine6" and p["items"] == ["T300", "T450"]
    )
    pair = pairs["fine6"][example["pattern_id"]]
    raw_review = read(OUT / "raw_path_review.json")
    report = f"""# 开发集关联与序列建模评估 v1

日期：2026-11-25。数据：IMPECT 2023–24德甲，**仅216场开发比赛**。本报告承接已完成的K-means开发，不重新预处理，也没有使用90场留出、xG、进球或接收成功率筛选模式。

**本次已完成四格有限挖掘与开发顺序评估，可以结束三方法的开发拟合／候选发现阶段。不能宣布整个课内外建模和足球研究结束：冻结后的时间复核、首次完成后的机会与Game State分析仍未执行；PrefixSpan是否超出整门课讲义的资格证据仍未关闭。** 这些不是需要再凑一种算法，而是现有模型的验证和结果解释。

## 1. 本轮实际完成与口径

- 细／粗×Apriori／PrefixSpan全部12个预定运行完成；0.5%、1%、2%均未超250,000模式预算。S_fine=S_four=0.5%，至少84条链。未根据结果扩展网格或修改边界。
- Apriori是逐层连接及子集剪枝的无序项集挖掘；PrefixSpan以投影前缀增长产生无约束候选，再独立枚举原位置重算gap与时间约束。重复token保留，不使用max-gap下不成立的任意子序列反单调性。
- 同16,759条共同链、70,656原动作、15,036个共同parent、216场。694空链、5,281单动作链仍在support分母；10,784条链含≥2动作。因此长度≥2的候选即使穷尽，最大可覆盖共同链的{
        pct(10784 / 16759)
    }。
- 全主local×窗口交集18,137条、既有未入共同1,378条，均留账。分段、样本政策、预处理版本不变；以上所有分母新旧差值为0。721条确认犯规与203条越位结尾链的选择性仍存在，粗化不能补回缺失端点。
- 主约束gap≤1、span≤20秒；紧约束gap=0/span≤10秒，宽约束gap≤2/span≤20秒。gap只数原推进动作，span用记录动作开始时刻；RECEPTION不是另一个推进token。

{
        table(
            [
                "support",
                "表示",
                "Apriori项集",
                "PrefixSpan无约束候选",
                "主约束频繁序列",
                "运行状态",
            ],
            grid,
        )
    }

完整结果位于[Apriori](apriori/apriori_run_summary.json)、[PrefixSpan](prefixspan/prefixspan_run_summary.json)和[比较汇总](comparison/comparison_summary.json)。无约束候选数量、受约束频繁数量、单个模式多次occurrence是不同统计量。

## 2. 共同分母与相同展示预算的比较

{
        table(
            [
                "表示",
                "方法",
                "合格模式",
                "全部合格模式并集：链数 / 覆盖",
                "12单位并集：链数 / 覆盖",
                "全部并集比赛",
            ],
            headline,
        )
    }

覆盖一律按原链ID取并集，不能把模式支持相加。parent覆盖另用共同子总体15,036作分母；对全部到达的使用率以后仍须用16,266主episode。四格覆盖的更多比赛不等于模式更有效。各格全部合格模式均达到≥10比赛、≥3开发时间块的展示资格，但主图谱仍严格只取每格12个单位。

![覆盖与路径长度](figures/coverage_and_path_lengths.png)

{table(["表示", "方法", "长度2", "长度3", "长度4"], length_rows)}

**粒度评价：细层保留侧区信息，适合定位左右供给；粗层合并侧区后恢复更多频繁组合与长序列，但丢失通道身份。** 细层主约束下没有达到84链的4步模式，只有33个3步模式；粗层有168个4步模式。这个差别可以来自细分后的统计稀疏和投影归并，不能据此认定分段切碎，也不能把粗层宣布为“更准确”。保持fine6主方案、coarse4作对照；本轮不重新选token或切分协议。

## 3. Apriori的独立贡献及与序列的关系

fine6在0.5%产生1,218项集、1,126条confidence≥0.5规则；coarse4产生2,859项集、6,213规则。规则是同链条件共现，不是时间转移概率；confidence门槛只控制输出，不是显著性检验。

例如右侧前场横向地传与同区横向带球共同出现在934链／207场。横向地传⇒横向带球的confidence=51.21%、lift=4.09。两个真实顺序都存在：传后带534链，带后传578链（均主约束）。二者可在同一原链同时发生，不能将计数相加。**Apriori识别“同区传持组合”，序列方法才区分这类组合的有序接续与紧密程度。** lift受链长、边际分布和表示粒度影响，不能解释成战术效果提升。

右侧向前带球后向中路禁区传中的清洁例子（两个token互异，粗投影仍互异）：同链集合{
        pair["set_chain_count"]
    }、无约束有序{pair["unconstrained_order_chain_count"]}、主约束有序{
        pair["primary_bounded_chain_count"]
    }。三层保留比例包含顺序和间隔约束，不能称纯顺序净收益。

本轮未将Apriori当作需要被PrefixSpan“击败”的分类器。它提供稳定的动作组合图与参照；细层完整项集覆盖46.47%，序列约束覆盖43.81%，后者覆盖更低符合更严格匹配的定义，不是性能失败。没有意义的“准确率”不用于这类发现任务。

{"\n\n".join(ap_tables)}

## 4. 199次顺序打乱：增量与反例

每个replicate、每条链使用SHA256派生seed20261125和NumPy2.5.5 PCG64生成原动作位置置换，细粗共享该置换；链长、完整多重集合、时槽与情境不动。没有在打乱数据重新挖掘模式。固定两个报告视图后按“表示＋精确模式＋约束”去重；fine-primary主家族12、联合主家族24。敏感性按约束分别校正，不挑最有利家族。

主约束下24/24条展示路径观测支持高于打乱；MC p与联合BH q均为0.005，已经达到199次参照的最小可辨分辨率，不能说p=0或继续按这些相同p给路线排名。细层观测／打乱均值1.28–2.26倍，粗层1.16–2.25倍。24条都覆盖4开发块；这仍是参与发现的样本内复现，尚非留出验证。

{table(["表示", "约束", "正差且联合q≤0.05", "观测 / 打乱均值范围"], sensitivity_table)}

**关键阴性对照：**粗层中场重复横传C129→C129主约束1,104链，紧约束降至287，低于紧约束打乱均值550.1；前场重复横传C120→C120从1,295降至420，低于702.7；前场回传到中场再横传C095→C129从855降至171，低于221.0。这三条的紧约束上尾p=q=1，不能称其“显著更好”或连续套路。主约束允许夹一个推进动作，真实接续可能包含带球、调整和循环；gap和span同时收紧，本轮不单独归因其中一个因素。

打乱参照破坏空间衔接，可能生成物理上不可行的动作排列；常见的传球—带球交替或稳定区域流向也会超过该参照。开发后选择与BH不消除选择偏差。**高频、超打乱是本项目候选筛查的必要非充分条件，绝不是战术意图、有效进攻、球员决策优劣或训练效果的证据。** 图中的95%范围为打乱零分布区间，不是足球效果置信区间。

![顺序参照](figures/order_shuffle_reference.png)

下表主链数及排序使用`bounded.primary`；完整JSON顶层`chain_count/match_count`指无约束支持，不能混用。F/C编号只对应冻结展示名次。箭头表示记录动作顺序；gap=1时可有夹杂动作，不能当作无间隔直接配合。紧／宽分别为0/10秒和2/20秒。

{"\n\n".join(ps_tables)}

## 5. 粗family与真实同组成异序参照

粗family从粗链直接匹配，细分支支持取原ID并集，并另报重叠与残差。下表细分支指本轮已完整输出的同阶频繁无约束细候选，其主约束支持可以低于84；不是所有可能细变体。残差是未被这些可用分支覆盖的精确链数，不能全叫“新战术”。完整约束频繁分支的并集另保存在机器表。

{
        table(
            ["方法", "粗family", "直接粗支持", "可用细分支", "细分支并集", "≥2分支重叠链", "残差"],
            family_table,
        )
    }

例如C062→C120粗层1,877链，可用9个细分支主支持并集1,608，残差269；仅看热门左右分支会漏掉这部分，直接相加又可能重计重叠。粗／细结果是互补读法。

按**整条链完整多重集合（含次数和总长）**分组，细层有180组真实异序，其中11组达到≥20链／≥5场；粗层299组中28组达门槛。门槛属于整组，不保证每个顺序变体有20链。目录保留全部异序组与门槛失败情况：[完整多重集合参照](order_evaluation/real_full_multiset_alternatives.jsonl.gz)。这些是真实存在的可比顺序，不构成随机分配，也不证明哪一种更好。

## 6. 原路径核验、模型价值与足球解释

[真实路径与反例报告](raw_path_review.md)保留建模前8链/31动作，并另核验冻结展示及最长候选的匹配语境。它提供源event ID、时钟、原序位、夹杂动作、空间纵深和边界，是事件记录一致性核验，不是录像真值，也不是全部模式人工逐例审核。

目前能够可靠描述的是：同区传持交替、边路带球后传中至中路禁区、退回中场后的循环、以及去侧区后可复现的较长有球接续。前场窗口允许回到中场，出现MIDDLE_THIRD token符合保留回做再组织的协议。细表示能区分左右起终通道；粗表示只能说纵深和动作形式。记录终点不等于已确认队友接收，也不证明意图目标或无球牵制。

新增核验9场／52推进动作／434项检查，0错误，加上原建模前8链／31动作／220项检查（两批用途不同，不拼成随机代表样本）。细榜首路径有一例中间夹着地传，带球与传中由不同球员完成，不能统一称为“持球者带球后直接起球”。粗层最长诊断C070→C129→C070→C129为423链／173场，例子位于回到中场后的组织；它不证明持续向禁区推进。最长诊断样本不占主12单位，也未用于改变展示排名。

这些结果把“供给路径有何不同”从全局风格口号推进到可核验动作结构，但**尚不能诊断哪个队需要增加哪条路线**。下一阶段需要回答：同队、相近到达来源／比分时间情境下，哪些路径更常出现；首次完成后产生多少严格后续禁区到达、射门及怎样的shot-xG分布；没有射门的结局与未匹配／未赋类覆盖如何。供给观察覆盖、机会数量／质量、终结效率必须分开，不能按跨传中／地传接收确认率排优劣。

训练层面暂只形成待检验问题：边路带球后是传中、回做还是转移；回到中场后是否出现有纵深的再次供给；横传循环中哪些夹杂动作连接下一步推进。只有完成条件化机会证据和时间复核后，才把某一薄弱环节转为训练观察指标或训练试验，而不是发布“多传中／少横传”的建议。

## 7. 与既有K-means合起来如何评价

K-means已执行36／34／2维、k=2–8、五种子105个候选，入围k2/k7并完成200次整场bootstrap。冻结36维k2/seed23为粗行为基线，C0=10,444、C1=3,873；1,949条未赋类保留在16,266次主观察分母，不以零向量硬塞。

full36 k2候选的silhouette中位约0.1803；bootstrap中位ARI0.9965，但3/50低于0.6、最小0.0166。carry和规模组解释簇间平方和58.5%和31.6%，与仅规模标签ARI0.0441、与去规模ARI0.4482。数值上有结构、并非纯长短重命名，但结构仍受carry与规模主导，**不支持两种完整战术风格**。k7完整诊断保留，无结果导向改选。

三方法分别承担：K-means提供粗过程背景；Apriori提供动作组合及共现强度；PrefixSpan提供可回溯有序接续和约束。它们来自同批事件，不能当三份相互独立的足球证据，也没有一个统一accuracy可以代替这些评估。

## 8. 验收与课程要求判断

生产挖掘与比较独立审计：[full_audit.json](audit/full_audit.json)，{mining_audit["checks"]:,}项、{
        len(mining_audit["errors"])
    }错误；包括六格Apriori全项集／规则、六格PrefixSpan全部候选、三约束支持与全部位置tuple、完整展示选择及family。顺序独立审计：[independent_order_audit.json](order_evaluation_audit/independent_order_audit.json)，454,614项、0错误；全部观测、统计与真实multiset目录核对，199次null中完整独立重构6次、432个支持单元及共享置换指纹。独立重构6次不冒充199次全部重复计算。

审计未发现需改分段／样本／token或模型结果的错误。PrefixSpan原运行清单只保存输入冻结hash，未保存当时miner源码hash；本次独立算法完整重建数值，捕获当前源码及消费文件hash，最终交付绑定当前源码库存，但不补造历史执行hash。完整证据由[交付清单](development_delivery_manifest.json)绑定，不能将prepare阶段通过冒充生产通过。

{
        table(
            ["层次", "本轮后的状态", "尚需证据"],
            [
                [
                    "课内两类方法",
                    "K-means聚类＋Apriori关联已实际实现与开发评估",
                    "正式报告呈现独立贡献；时间与足球解释按协议完成",
                ],
                [
                    "课外扩展实现",
                    "PrefixSpan、约束匹配、基线与顺序参照已实现",
                    "完整教学范围仍未找到，是否确属课外资格待证",
                ],
                [
                    "开发算法与发现",
                    "有限网格、候选、展示与探索性开发评估可关闭",
                    "保留负结果、覆盖及解释边界，不再随意调参",
                ],
                ["最终模型验证", "未完成", "冻结后90场时间复核；不重拟合／选模式"],
                [
                    "技术分析结论",
                    "行为结构证据已有，效果与训练结论未完成",
                    "首次完成后机会、Game State和球队共同支持",
                ],
                [
                    "课程提交",
                    "未完成",
                    "Related Work、正式报告、展示/demo、代码说明、成员贡献与日志",
                ],
            ],
        )
    }

课程原文没有指定199次置换或90场；这是本组为有意义比较及验证自行冻结的研究承诺。PrefixSpan是经典方法，不自动获得SOTA/bonus。无需为凑数量另加分类器。完整依据见[课程要求复核](course_requirement_review.md)。

## 9. 下一步固定顺序

1. 以本轮[参数与主模式冻结](sequence_parameter_freeze.json)及既有K-means质心／转换作唯一开发决定；冻结全部结果路径和哈希，不只冻结挑出的例子。
2. 对既定90场时间留出应用已冻结转换、字典、质心、全部主模式及相同gap/span；不调support、不补词典、不重选路线。报告全部模式的support保持、比赛／parent覆盖、未知／OOV及粗细一致性，不能只展示复现成功的。
3. 依据同local中首次合格完成event/order建机会与完成时state分析表；在锚点的射门与严格后续射门分开，先前射门不归到未来路线。比分包括落后／持平／领先，分钟、人数、来源与共同支持同步检查。
4. 将结果按“观察事实→有条件诊断→训练试验假设”写成少量球队故事，保留未射门、未知接收、未赋类与赢犯规／越位覆盖边界。再完善课程报告、展示与文献。

## 10. 重跑入口与文件关系

使用`IMPECT_Project_实施/.venv-models/bin/python`（Python3.12.14、NumPy2.5.5）。依次运行`src/run_apriori_development.py`、`src/run_prefixspan_development.py`、`src/summarize_sequence_development.py`、`src/evaluate_sequence_order.py`、`src/audit_sequence_development.py --phase full`（以脚本实际参数为准）和`src/report_sequence_development.py`；附加独立审计入口及确切参数见交付清单。真实病例审阅内容是保存的研究记录，不能由重复运行算法自动替代。

`comparison_summary.json`保留“比较生成时shuffle尚未执行”的历史快照；完成顺序评估的当前状态见`order_evaluation_summary.json`和交付清单。上一步输入冻结仍保持当时NOT_EXECUTED状态，不回写历史。原总纲／进度／日志／自评更新前快照在`provenance/previous_documents/`，历史冻结通过路径重定向验签，不覆盖旧清单。
"""
    # Python before 3.12 does not accept escaped joins in f-strings; pinned runtime is 3.12.
    (OUT / "开发关联与序列模型评估报告_v1.md").write_text(report, encoding="utf-8")
    summary = {
        "date": "2026-11-25",
        "stage": "development_discovery_and_exploratory_evaluation_complete_pending_final_acceptance",
        "support_fine": comparison["selected_fine_support"],
        "support_four": comparison["selected_four_cell_support"],
        "denominators": {
            "matches": 216,
            "episodes": 16266,
            "all_local_intersections": 18137,
            "common_chains": 16759,
            "excluded_chains": 1378,
            "common_parents": 15036,
            "empty": 694,
            "single": 5281,
            "at_least_two": 10784,
            "actions": 70656,
        },
        "all_denominator_changes": 0,
        "cell_metrics": cells,
        "order_summary": {
            k: order_summary[k]
            for k in (
                "primary_results",
                "multiset_summary",
                "replicates",
                "fine_primary_family_size",
                "joint_primary_family_size",
            )
        },
        "tight_constraint_failures": [
            {
                "representation": p["representation"],
                "items": p["items"],
                "observed": p["constraints"]["gap0_span10"]["observed_chain_count"],
                "null_mean": p["constraints"]["gap0_span10"]["null_mean_count"],
                "q": p["constraints"]["gap0_span10"]["joint_family_bh_q"],
            }
            for p in order
            if not p["constraints"]["gap0_span10"]["joint_q_le_005_and_positive"]
        ],
        "development_modeling_implemented": True,
        "full_course_modeling_complete": False,
        "beyond_lecture_eligibility_confirmed": False,
        "temporal_validation_performed": False,
        "opportunity_state_analysis_performed": False,
        "granularity_winner_selected": False,
        "fine_remains_primary": True,
        "football_effectiveness_or_training_effect_established": False,
    }
    (OUT / "model_evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"report": "开发关联与序列模型评估报告_v1.md", "figures": 4, "denominator_changes": 0},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
