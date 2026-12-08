#!/usr/bin/env python3
"""Render all fixed transfer results; never choose or rank replication winners."""

from collections import Counter
import csv
import gzip
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs/temporal_recheck_v1"


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def rows(p):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    for name in (
        "independent_input_oracle_audit.json",
        "independent_cluster_audit.json",
        "independent_pattern_transfer_audit.json",
    ):
        assert read(OUT / "audit" / name)["status"] == "PASS"
    pdir = OUT / "patterns"
    primary = [
        r
        for r in rows(pdir / "all48_support_comparisons.jsonl.gz")
        if r["header_variant"] == "primary"
    ]
    primary.sort(key=lambda r: (r["method"], r["representation"], r["pattern_id"]))
    assert len(primary) == 48
    fields = []
    for r in primary:
        k = r["main_constraint"]
        v = r["validation_metrics"][k]
        d = r["development_metrics"][k]
        c = r["support_comparison"][k]
        fields.append(
            {
                "pattern_id": r["pattern_id"],
                "method": r["method"],
                "representation": r["representation"],
                "interpretation": r["interpretation_class_frozen"],
                "token_path": " → ".join(r["token_strings"])
                if r["method"] == "prefixspan"
                else " + ".join(r["token_strings"]),
                "development_chain_count": d["chain_count"],
                "development_denominator": d["chain_denominator"],
                "validation_chain_count": v["chain_count"],
                "validation_denominator": v["chain_denominator"],
                "development_support": d["chain_support"],
                "validation_support": v["chain_support"],
                "validation_to_development_support_ratio": c[
                    "validation_vs_development_support_ratio"
                ],
                "support_ratio_ci95_low": c["validation_vs_development_ratio_95ci"][0],
                "support_ratio_ci95_high": c["validation_vs_development_ratio_95ci"][1],
                "development_support_ci95_low": c["development_support_95ci"][0],
                "development_support_ci95_high": c["development_support_95ci"][1],
                "validation_support_ci95_low": c["validation_support_95ci"][0],
                "validation_support_ci95_high": c["validation_support_95ci"][1],
                "validation_parents": v["parent_count"],
                "validation_matches": v["match_count"],
                "all_main_arrival_usage": v["all_main_arrival_usage"],
                "tight_chain_count": r["validation_metrics"]
                .get("gap0_span10", {})
                .get("chain_count"),
                "loose_chain_count": r["validation_metrics"]
                .get("gap2_span20", {})
                .get("chain_count"),
            }
        )
    with (OUT / "all48_readable_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fields[0]))
        w.writeheader()
        w.writerows(fields)
    anchors = [
        r
        for r in rows(pdir / "primary_parent_pattern_anchors.jsonl.gz")
        if r["header_variant"] == "primary"
    ]
    unions = {
        method: len({r["parent_id"] for r in anchors if r["method"] == method})
        for method in ("apriori", "prefixspan")
    }
    union = len({r["parent_id"] for r in anchors})
    families = [
        r
        for r in read(pdir / "coarse_fine_consistency.json")["families"]
        if r["header_variant"] == "primary"
    ]
    branch = rows(pdir / "exhaustive_coarse_fine_refinements.jsonl.gz")
    old_absent = sum(
        r["header_variant"] == "primary"
        and r["development_observed"]
        and not r["validation_coverage"]["chain_count"]
        for r in branch
    )
    oov = next(
        r
        for r in read(pdir / "OOV_summary.json")["rows"]
        if r["header_variant"] == "primary" and r["main_observation_eligible"]
    )
    cluster = read(OUT / "cluster/cluster_report.json")
    cd = cluster["cohorts_and_transfer"]["primary:validation"]
    profiles = read(OUT / "cluster/full_cluster_profiles.json")
    figure = None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
        colors = {"fine6": "#2166ac", "coarse4": "#b35806"}
        for ax, method, title in zip(
            axes[0],
            ("apriori", "prefixspan"),
            ("Unordered combinations: all 24", "Ordered continuations: all 24"),
        ):
            rr = [r for r in fields if r["method"] == method]
            limit = max(max(r["development_support"], r["validation_support"]) for r in rr) * 110
            for rep in ("fine6", "coarse4"):
                group = [r for r in rr if r["representation"] == rep]
                ax.scatter(
                    [100 * r["development_support"] for r in group],
                    [100 * r["validation_support"] for r in group],
                    label=rep,
                    color=colors[rep],
                    s=42,
                    alpha=0.8,
                )
            ax.plot([0, limit], [0, limit], color="#777777", linestyle="--", linewidth=1)
            ax.set(
                xlim=(0, limit),
                ylim=(0, limit),
                title=title,
                xlabel="Development chain support (%)",
                ylabel="90-match chain support (%)",
            )
            ax.legend(frameon=False)
            ax.grid(alpha=0.15)
        ax = axes[1, 0]
        k2 = profiles["primary:validation/full36:k2"]["profiles"]
        shares = [r["n"] / 6836 * 100 for r in k2] + [851 / 6836 * 100]
        for i, (s, label, color) in enumerate(
            zip(
                shares,
                ["C0: coarse behavior", "C1: coarse behavior", "Unassigned"],
                ["#3288bd", "#99d594", "#bdbdbd"],
            )
        ):
            ax.barh([i], [s], color=color, height=0.6)
            ax.text(s + 1, i, f"{s:.1f}%", ha="left", va="center", fontsize=10)
        ax.set_yticks(range(3), ["C0", "C1", "Unassigned"])
        ax.invert_yaxis()
        ax.set(
            xlim=(0, 100),
            title="Frozen k2 coverage: no zero-vector assignment",
            xlabel="Share of all main arrivals (%)",
        )
        ax = axes[1, 1]
        ordered = [r for r in fields if r["method"] == "prefixspan"]
        for rep, marker in [("fine6", "o"), ("coarse4", "s")]:
            rr = [(i, r) for i, r in enumerate(ordered) if r["representation"] == rep]
            ax.scatter(
                [i for i, r in rr],
                [r["tight_chain_count"] / r["validation_chain_count"] for i, r in rr],
                label=rep,
                marker=marker,
                color=colors[rep],
            )
        ax.set(
            ylim=(0, 1.05),
            title="All ordered units: tight / primary support",
            xlabel="Fixed unit index (full table in CSV)",
            ylabel="Retained support under gap0 / span10",
        )
        ax.grid(alpha=0.15)
        ax.legend(frameon=False)
        fig.suptitle(
            "Fixed-protocol temporal replication | 216 development / 90 temporal matches",
            fontsize=14,
        )
        figure = OUT / "temporal_transfer_overview.png"
        fig.savefig(figure, dpi=170)
        plt.close(fig)
    except ImportError:
        pass
    text = [
        "# 90场固定协议时间复核报告 v1",
        "",
        "全部固定模型与48项已应用，独立数值审计通过；未拟合、未补词、未按复现结果替换模式。原开发数据、规则、字典和分段版本未变。该赛季存在历史探索，以下称固定协议时间复现，不称完全未见的外部验证。",
        "",
        "## 样本与覆盖",
        "",
        "| 口径 | 主到达/parent | 原局部交集 | 共同链 | 空/单动作共同链 | 未入共同链 |",
        "|---|---:|---:|---:|---:|---:|",
        "| primary | 6,836 | 7,568 | 6,911 | 289 / 2,021 | 657 |",
        "| 头球备选 | 6,316 | 7,331 | 6,686 | 274 / 1,894 | 645 |",
        "",
        f"48项匹配parent并集为{union:,}（占全部主到达{100 * union / 6836:.2f}%）；无序组合与有序接续各自并集为{unions['apriori']:,}/{unions['prefixspan']:,}。这些集合重叠，不能相加。6,256次观察至少有一条共同链，6,125次全窗口模式缺席可判定，两个分母不可互换。",
        "",
        f"聚类5,985次赋类、851次未赋类（12.45%）；原资格保留，未补零。固定k2为4,479/1,506，均覆盖90场。k7全部七层见[聚类报告](cluster/冻结聚类90场应用报告_v1.md)。转换重算最大差为0；去规模与仅规模对照ARI分别0.4302/0.0460，仍只支持粗行为分层。",
        "",
        f"主观察{oov['all_action_slots']:,}个动作中有{oov['out_of_vocabulary_slots']}个OOV（{100 * oov['out_of_vocabulary_slots'] / oov['all_action_slots']:.3f}%、{oov['distinct_out_of_vocabulary_raw_tokens']}种原语义）；另有584个几何未知动作，总barrier为637。841词词典不扩充，粗层也不恢复fine OOV链。排除链的已知前缀阳性只作下界，未知缺席不记为阴性。",
        "",
        "## 支持、粒度与敏感性",
        "",
        "全部48项覆盖61–90场，24项有序主支持率保持比为0.816–1.306。保持比以各侧链支持率计算，不以不同规模下的绝对次数相除；不是有效性判据，也没有用其筛选赢家。全部72个原视图及四开发块证据保留。",
        "",
        f"12个主粗家族的直接链集合与全部实际fine细化并集相等；主口径有{sum(f['new_to_development_refinement_count'] for f in families)}个开发未见的fine tuple，仅描述、不升为主模式。原开发观察分支中{old_absent}个本阶段未出现，零覆盖分支仍保留。粗化同类动作重复继续拆分固有/投影诱发/混合来源，不压缩重复token。",
        "",
        "每个有序项同时保留紧gap0/span10、主gap1/span20和宽gap2/span20。间隔敏感和同类动作重复仍沿用原解释，不能因在90场再出现就升级为连续套路。区间为协议seed=20261126的1,000次整场重抽样；同一比较内模式、约束和两种表示使用配对比赛抽样。",
        "",
    ]
    if figure:
        text += ["![固定协议时间复核概览](temporal_transfer_overview.png)", ""]
    text += [
        "## 全48项主口径结果",
        "",
        "AP为无序组合、PS为有序接续；fine6保留左右通道，coarse4保留形式/方向/起终纵深。下表不按复现表现排序；完整token路径、区间、敏感性和头球备选见[可读CSV](all48_readable_summary.csv)及[模式报告](patterns/90场冻结模式复核简报_v1.md)。",
        "",
        "| 固定模式ID | 表示 | 开发链数/16,759 | 90场链数/6,911 | 支持率比 | parent | 比赛 | 紧/宽链数 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in fields:
        sensitivity = (
            "—"
            if r["method"] == "apriori"
            else f"{r['tight_chain_count']}/{r['loose_chain_count']}"
        )
        text.append(
            f"| `{r['pattern_id']}` | {r['representation']} | {r['development_chain_count']} | {r['validation_chain_count']} | {r['validation_to_development_support_ratio']:.3f} | {r['validation_parents']} | {r['validation_matches']} | {sensitivity} |"
        )
    text += [
        "",
        "## 独立验收与后续接口",
        "",
        "[输入及独立位置枚举](audit/independent_input_oracle_audit.json)、[独立转换/质心核验](audit/independent_cluster_audit.json)和[全部匹配/锚/家族核验](audit/independent_pattern_transfer_audit.json)分别通过1,618,795、524,208和865,164项检查，0错误。独立核验没有导入生产matcher或聚类runner；这是内部数值与规则一致性，不替代录像战术真值。",
        "",
        "机会阶段使用全部固定parent×pattern最早完成锚，完成事件之前的比分/分钟/人数，及同local×episode既有截止。先前射门不能归到未来模式，已到BOX不能再作为首次BOX风险样本；不完整随访的未知不能补零。SHOT→GOAL尚未独立验收，终结扩展继续null。",
        "",
        "本报告只报告固定应用。机会/state与球队诊断在[audit门控](audit/temporal_acceptance_gate.json)通过后单独运行，其状态与结果见后续独立交付。",
        "",
    ]
    (OUT / "90场固定协议时间复核报告_v1.md").write_text("\n".join(text), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "REPORT_CREATED",
                "all48_rows": len(fields),
                "pattern_parent_union": union,
                "method_unions": unions,
                "new_fine_tuples": sum(f["new_to_development_refinement_count"] for f in families),
                "old_fine_unreplicated": old_absent,
                "figure": str(figure) if figure else None,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
