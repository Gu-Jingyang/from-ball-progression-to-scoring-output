#!/usr/bin/env python3
"""Render the full team-support audit and the four previously chosen examples."""

from __future__ import annotations

import html
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs/team_usage_stability_v1"
GROUP = BASE.parent


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def fmt(value, decimals=2):
    return "—" if value is None else f"{value:.{decimals}f}"


def interval(value):
    return "—" if value is None else f"[{value[0]:.2f}, {value[1]:.2f}]"


def figures(summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    examples = summary["preselected_examples"]
    fig, ax = plt.subplots(figsize=(11, 4.7))
    for i, row in enumerate(examples):
        y = len(examples) - 1 - i
        lo, hi = row["positive_weight_sensitivity_range95_pp"]
        llo, lhi = row["leave_one_out_difference_min_max_pp"]
        ax.plot([llo, lhi], [y - 0.13, y - 0.13], color="#8495a7", lw=3, solid_capstyle="round")
        ax.plot([lo, hi], [y + 0.08, y + 0.08], color="#c5732e", lw=6, solid_capstyle="round")
        ax.scatter(
            [row["difference_percentage_points"]], [y + 0.08], s=48, color="#153e60", zorder=4
        )
        ax.text(
            14.0,
            y,
            f"ordinary valid {row['ordinary_valid_replicates']}/1000\nLOMO {row['leave_one_out_valid']}/90",
            fontsize=9,
            va="center",
            color="#3b4b5b",
        )
    labels = [
        ("Leverkusen" if "Leverkusen" in r["team_name"] else "Heidenheim") + "  " + r["alias"]
        for r in examples
    ]
    ax.set_yticks(list(range(len(examples) - 1, -1, -1)), labels)
    ax.set_xlim(-12, 20)
    ax.axvline(0, color="#aeb8c3", lw=1, linestyle="--")
    ax.set_xlabel("Difference vs other 17 teams (percentage points); original fixed support")
    ax.set_title(
        "Preselected examples: match sensitivity, not replacement confidence intervals",
        loc="left",
        pad=22,
        fontsize=12,
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color="#e8ecf0", lw=0.6)
    handles = [
        Line2D([0], [0], color="#c5732e", lw=6, label="Positive-weight middle 95% (sensitivity)"),
        Line2D([0], [0], color="#8495a7", lw=3, label="LOMO range among defined deletions"),
        Line2D(
            [0], [0], marker="o", color="none", markerfacecolor="#153e60", label="Original point"
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=1,
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.51, -0.01),
    )
    fig.subplots_adjust(left=0.18, right=0.98, top=0.82, bottom=0.29)
    fig.savefig(OUT / "preselected_sensitivity.png", dpi=190, bbox_inches="tight")
    fig.savefig(OUT / "preselected_sensitivity.svg", bbox_inches="tight")
    plt.close(fig)


def main():
    summary = read("analysis_summary.json")
    support = read("support_retention_by_team_cohort.json")
    figures(summary)
    audit_path = OUT / "independent_audit.json"
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else None
    evidence = (
        "独立数值复核待完成"
        if audit is None
        else "独立复核结果："
        + html.escape(str(audit.get("status", audit.get("audit_status", "见JSON"))))
    )
    examples = summary["preselected_examples"]
    example_rows = "".join(
        "<tr>"
        + "".join(
            f"<td>{html.escape(str(v))}</td>"
            for v in (
                r["team_name"],
                r["alias"],
                f"{r['difference_percentage_points']:+.2f}",
                f"{r['ordinary_valid_replicates']}/1000",
                interval(r["ordinary_conditional_valid_q025_q975_pp"]),
                interval(r["positive_weight_sensitivity_range95_pp"]),
                f"{r['leave_one_out_valid']}/90",
                interval(r["leave_one_out_difference_min_max_pp"]),
                fmt(r["leave_one_out_max_abs_change_pp"]),
            )
        )
        + "</tr>"
        for r in examples
    )
    support_tables = []
    for split, split_zh in (("development", "216场开发"), ("validation", "90场固定应用")):
        by_key = {(r["squad_id"], r["cohort"]): r for r in support if r["split"] == split}
        team_ids = sorted({r["squad_id"] for r in support})
        tr = []
        for team in team_ids:
            a, b = (
                by_key[team, cohort]
                for cohort in ("observed_use_lower_bound", "whole_episode_known")
            )
            vals = (
                a["team_name"],
                a["shared_cells"],
                f"{100 * a['reference_coverage']:.1f}%",
                f"{a['ordinary_valid_replicates']}/1000",
                f"{b['ordinary_valid_replicates']}/1000",
                ", ".join(map(str, a["leave_one_out_lost_support_match_ids"])) or "无",
                ", ".join(map(str, b["leave_one_out_lost_support_match_ids"])) or "无",
            )
            tr.append("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in vals) + "</tr>")
        support_tables.append(
            f"<h2>{split_zh}：全部18队支持保留</h2><div class='scroll'><table><thead><tr><th>球队</th><th>主分母共同格</th><th>主参考覆盖</th><th>主分母有效draw</th><th>完整可判子集有效draw</th><th>主分母删场失支持ID</th><th>子集删场失支持ID</th></tr></thead><tbody>{''.join(tr)}</tbody></table></div>"
        )
    prefix = "../IMPECT_Project_%E5%AE%9E%E6%96%BD/outputs/team_usage_stability_v1/"
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>12 球队使用差稳定性</title><style>
body{{font:16px/1.75 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;color:#203142;background:#f3f5f7;margin:0}}main{{max-width:1160px;margin:auto;padding:42px 28px 80px;background:white}}h1{{font-size:30px;color:#143d55}}h2{{font-size:22px;margin-top:38px}}p{{max-width:1020px}}a{{color:#186b89}}.note{{background:#edf5f6;border-left:5px solid #267786;padding:16px 20px}}.warn{{background:#fff3e7;border-left:5px solid #bd752d;padding:16px 20px}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{padding:10px;border-bottom:1px solid #dce3e8;text-align:left;vertical-align:top}}th{{background:#eaf0f4}}img{{max-width:100%}}code{{background:#edf1f4;padding:2px 5px}}small{{color:#5d6d7b}}
</style><main><p><a href="../00_项目入口.html">项目入口</a> · <a href="02_机会情境与球队诊断.html">原机会／球队结果</a></p>
<h1>球队使用差：方向、幅度与共同支持稳定性</h1>
<p>本补充在既有全部90场结果之后开展，属于事后描述性稳定性分析。原模型、48项、216／90场划分、16,266／6,836次主到达、原标准化点估计及观察下界全部保持。全量结果为18队×48项×2时期×2分母＝<b>3,456行</b>；没有按区间筛选“赢家”。</p>
<div class="warn"><b>关键结果：</b>所有球队／时期／分母都在普通整场重采样中丢失过原共同支持格。开发主分母完整支持有效率20.4%–84.6%，90场为5.7%–42.4%。因此本次<b>没有输出可直接称作通常95%置信区间的标准化差区间</b>。原细情境点差可以计算，不意味着抽掉比赛后同一支持仍可维持。</div>
<h2>固定了什么，扰动了什么</h2>
<p>固定原比分×分钟×主客场18格中的队伍共同格、原联赛参考权重与11v11口径。普通bootstrap复用原1,000套整场抽样，对同一场的两队、全部到达和模式同时赋权。任何原共同格的球队或其余17队分母归零，该重复即未定义；不补零、不删格重加权。下表“条件分位数”只描述有效重复，不能据此作无条件95%覆盖或显著性判断。</p>
<p>另作1,000次严格正的Exp(1)整场权重扰动，保留所有原比赛和共同格。它提供<b>固定观测支持下的扰动范围</b>，不能替代普通置信区间、补齐缺失情境或证实稳定球队风格。逐场删除遍历时期全部比赛，连同对方球队一起删除；失支持的删除也留账。</p>
<h2>四个此前已使用的解释例子</h2><p>以下球队与PS-C02／PS-C06在新结果计算前已写入补充协议。PS-C02为前场横传→横向带球；PS-C06为前向带球→传中。两队共同支持不同，不宜用表中点差横排球队。单位均为百分点。</p>
<img src="{prefix}preselected_sensitivity.png" alt="四个预定球队差值的正权重与逐场删除敏感性；并非常规置信区间"><p><small>橙色为正权重扰动中间95%范围，灰色为可定义逐场删除的最小—最大范围，蓝点为原点差；未定义删除未被画成零。</small></p>
<div class="scroll"><table><thead><tr><th>球队</th><th>固定项</th><th>原点差</th><th>普通有效draw</th><th>仅有效draw条件分位数</th><th>正权重扰动范围</th><th>可定义删场</th><th>删场点差范围</th><th>最大绝对变化</th></tr></thead><tbody>{example_rows}</tbody></table></div>
<p>勒沃库森PS-C02的原点差为+4.90；可定义的88次删场保持正方向，但差值范围3.97至11.72，说明<b>方向保持与幅度稳定不是同一件事</b>。另2次删场使原支持失效，不能假定它们也保持。海登海姆PS-C06原点差+2.37，正权重范围约−0.05至4.85，不能把点估计直接写成已确认的偏好差异。这些是既定例子的描述，不是筛选出的显著结果。</p>
<div class="note"><b>转成足球语言：</b>这些结果支持带条件地检索“横向组织后持球再接续”和“带球后起球”的使用倾向，供技术人员逐场复核。它们没有检验哪种路线更有效，也没有证实完整球队风格或训练收益。对手强弱、反复交手依赖与观测选择性仍然存在。</div>
{"".join(support_tables)}
<h2>完整结果、代码与验收</h2><p>{evidence}。原全部单元计数和标准化点估计已独立从到达／首次完成重新构造；原输入SHA保持。日期：2026-11-25。</p>
<ul><li><a href="{prefix}all18_all48_stability.csv">3,456行完整CSV</a>；<a href="{prefix}all18_all48_stability.jsonl.gz">含完整诊断的JSONL</a></li>
<li><a href="{prefix}support_retention_by_team_cohort.json">72个球队／时期／分母支持记录</a>；<a href="{prefix}all_leave_one_match_out_estimates.jsonl.gz">全部逐场删除估计</a></li>
<li><a href="{prefix}analysis_protocol.json">事后分析协议</a>；<a href="{prefix}analysis_summary.json">运行摘要</a>；<a href="{prefix}source_bindings.json">原输入SHA</a>；<a href="{prefix}independent_audit.json">独立审计</a></li>
<li><a href="../IMPECT_Project_%E5%AE%9E%E6%96%BD/src/analyze_team_usage_stability_v1.py">实际计算代码</a>；<a href="../IMPECT_Project_%E5%AE%9E%E6%96%BD/src/audit_team_usage_stability_v1.py">独立数值核验代码</a></li></ul>
<p><small>原标准化表为历史点估计结果；本页补充稳定性，不回写其冻结内容。不确定性区间为逐项描述，未作3,456项同时覆盖校正，不作球队排名或因果结论。</small></p></main></html>"""
    (GROUP / "成果报告/12_球队使用差稳定性.html").write_text(page, encoding="utf-8")
    print("Rendered 12_球队使用差稳定性.html")


if __name__ == "__main__":
    main()
