from pathlib import Path
from collections import Counter
import csv
import gzip
import html
import json
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
OUTCOMES = ROOT / "output/outcome_causal_audit_2026-11-26"


def load(path):
    return json.loads(path.read_text())


def jl(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


teams = load(OUTCOMES / "team_season_decomposition_nonpenalty_arrival.json")
styles = load(OUTCOMES / "style_preshot_v2_outcomes/all18_style_outcomes.json")
decomp = load(
    OUTCOMES / "style_preshot_v2_outcomes/leverkusen_heidenheim_first_shot_exact_decomposition.json"
)
decision = load(BASE / "decision_pilot/results.json")
fixed = load(BASE / "decision_pilot/fixed_horizon_results.json")
fixed_all = load(BASE / "decision_pilot/fixed_all_initial_anchors/fixed_horizon_results.json")
geometry = load(OUTCOMES / "first_shot_geometry_by_team_style.json")
uncertainty = load(BASE / "team_style_fixed_label_uncertainty.json")
model = load(BASE / "style_preshot_v2/model_selection_and_summary.json")
assignments = jl(BASE / "style_preshot_v2/episode_assignments.jsonl.gz")
assert len(assignments) == len({r["episode_id"] for r in assignments}) == 23102
assert all(r["cluster_label"] is None for r in assignments if r["shot_at_arrival"])
reference_fields = {
    "nonpenalty_anchor_arrivals_per_match": "非点球前场到达/场",
    "complete_nonpenalty_anchor_shots_per100": "完整非点球到达后非点球射门/100次",
    "complete_nonpenalty_anchor_mean_npxg_per_shot": "每脚非点球射门xG",
    "complete_nonpenalty_anchor_npxg_per100": "完整非点球到达后NPxG/100次",
}
reference = []
for key, name in reference_fields.items():
    a = np.array([r[key] for r in teams])
    reference.append(
        {
            "field": key,
            "football_measure": name,
            "club_median": float(np.median(a)),
            "club_p75": float(np.quantile(a, 0.75)),
            "scope": "18队同赛季描述性参照；未作赛程/状态调整，非普适标准",
        }
    )
(BASE / "league_descriptive_reference.json").write_text(
    json.dumps(reference, ensure_ascii=False, indent=2)
)
with (BASE / "league_descriptive_reference.csv").open("w") as f:
    w = csv.DictWriter(f, list(reference[0]))
    w.writeheader()
    w.writerows(reference)

summary = {
    "date": "2026-11-26",
    "status": "Implemented exploratory research upgrade; not a new untouched confirmation study",
    "question": "球队在前场怎样创造第一脚机会，机会数量与质量由哪些有球方式组合形成；相近决策情境中直接纵深供给对应何种净机会变化？",
    "implemented": [
        "独立SHOT—GOAL和306场比分核验",
        "首次射门前33维打法原型及3–7类对照",
        "18队类型×首脚数量/质量/进球与全季产出拆分",
        "统一首传起点、重叠加权、15/20秒净NPxG比较",
    ],
    "not_established": [
        "完整球队战术分类",
        "三类打法的可操控因果排名",
        "将全部赛季积分归因进攻类型",
        "新独立测试集验证",
        "球队×打法的充分情境调整和未测混杂稳健性",
    ],
    "denominators": {
        "all_arrivals": 23102,
        "penalty_anchor_arrivals_separate": 75,
        "nonpenalty_anchor_arrivals": 23027,
        "complete_all_arrivals": 22761,
        "complete_nonpenalty_anchor_arrivals": 22686,
        "first_shot_assessable_nonpenalty_Bayer": decomp["Leverkusen_known_nonpenalty_denominator"],
        "first_shot_assessable_nonpenalty_Heidenheim": decomp[
            "Heidenheim_known_nonpenalty_denominator"
        ],
    },
    "style_status_counts": dict(Counter(r["status"] for r in assignments)),
    "new_model_selected_k": model["selected_qualified_k"],
    "Bayer_Heidenheim_first_shot_accounting": decomp,
    "priority_remaining": "对具体球队×打法的产出差实施共同支持内的状态/对手比较，并检查起脚位置及供给执行机制；报告条件因果估计对未观测接应/防线的敏感性。",
}
(BASE / "research_upgrade_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2)
)


def table(headers, rows):
    return (
        "<table><thead><tr>"
        + "".join("<th>" + html.escape(str(x)) + "</th>" for x in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join("<td>" + html.escape(str(x)) + "</td>" for x in row) + "</tr>"
            for row in rows
        )
        + "</tbody></table>"
    )


selected = [next(r for r in teams if r["squad_id"] == sid) for sid in (41, 432, 46)]
team_table = table(
    [
        "球队",
        "非点球前场到达/场",
        "完整到达数",
        "非点球射门/100次",
        "每脚xG",
        "NPxG/100次",
        "赛季NPxG−NPxGA",
        "积分",
    ],
    [
        [
            r["team_name"],
            f"{r['nonpenalty_anchor_arrivals_per_match']:.2f}",
            r["complete_nonpenalty_anchor_arrivals"],
            f"{r['complete_nonpenalty_anchor_shots_per100']:.2f}",
            f"{r['complete_nonpenalty_anchor_mean_npxg_per_shot']:.3f}",
            f"{r['complete_nonpenalty_anchor_npxg_per100']:.3f}",
            f"{r['season_npxg_difference']:+.2f}",
            r["points"],
        ]
        for r in selected
    ],
)
style_rows = [
    r
    for r in styles
    if r["split"] == "all" and r["squad_id"] == "league" and r["style_group"] in ("C0", "C1", "C2")
]
if not style_rows:
    # The source deliberately calls the season aggregate 'season'; do not silently omit it.
    splits = sorted({r["split"] for r in styles})
    aggregate = next(s for s in splits if s not in ("development", "validation"))
    style_rows = [
        r
        for r in styles
        if r["split"] == aggregate
        and r["squad_id"] == "league"
        and r["style_group"] in ("C0", "C1", "C2")
    ]
style_table = table(
    ["射门前多动作方式", "可判定入口数", "形成首脚比例", "首脚xG", "首脚NPxG/100入口"],
    [
        [
            r["style_name"],
            r["first_shot_assessable_arrivals"],
            f"{100 * r['first_shot_np_probability_assessable']:.2f}%",
            f"{r['first_shot_mean_npxg']:.3f}",
            f"{r['first_shot_npxg_per100_assessable']:.3f}",
        ]
        for r in style_rows
    ],
)
pattern_rows = []
aggregate = style_rows[0]["split"]
for name, sid in [("勒沃库森", 41), ("海登海姆", 432)]:
    for r in styles:
        if (
            str(r["squad_id"]) == str(sid)
            and r["split"] == aggregate
            and r["style_group"] in ("C0", "C1", "C2")
        ):
            pattern_rows.append(
                [
                    name,
                    r["style_name"],
                    r["first_shot_assessable_arrivals"],
                    f"{100 * r['first_shot_np_probability_assessable']:.2f}%",
                    f"{r['first_shot_mean_npxg']:.3f}",
                    f"{r['first_shot_npxg_per100_assessable']:.3f}",
                ]
            )
team_style_table = table(
    ["球队", "方式", "可判定入口数", "形成首脚比例", "首脚xG", "首脚NPxG/100入口"], pattern_rows
)
assert len(pattern_rows) == 6
s = decision["overlap_primary"]
m = fixed["natural_episode_mechanisms"]
decision_table = table(
    ["调整后指标", "横向首传", "向前首传"],
    [
        [
            "原自然窗口形成射门比例",
            f"{100 * s['reference_LATERAL']['shot']:.2f}%",
            f"{100 * s['FORWARD']['shot']:.2f}%",
        ],
        [
            "原自然窗口NPxG/100次",
            f"{100 * s['reference_LATERAL']['nonpenalty_xg']:.3f}",
            f"{100 * s['FORWARD']['nonpenalty_xg']:.3f}",
        ],
        [
            "结果分解：每脚NP射门xG",
            f"{m['LATERAL']['weighted_xg_per_nonpenalty_shot']:.3f}",
            f"{m['FORWARD']['weighted_xg_per_nonpenalty_shot']:.3f}",
        ],
        [
            "结果分解：禁区内起脚占比",
            f"{100 * m['LATERAL']['weighted_share_shots_inside_box']:.1f}%",
            f"{100 * m['FORWARD']['weighted_share_shots_inside_box']:.1f}%",
        ],
    ],
)
fh_rows = []
for h in ("15", "20"):
    a = fixed_all["horizons"][h]
    d = a["overlap_weighted"]["difference_FORWARD_minus_LATERAL"]
    ci = a["match_bootstrap_200_intervals"]["net_nonpenalty_xg"]
    fh_rows.append(
        [
            h + "秒",
            sum(a["overlap_weighted"]["n_LATERAL_FORWARD"]),
            f"{100 * d['own_nonpenalty_xg']:+.3f}",
            f"{100 * d['opponent_nonpenalty_xg']:+.3f}",
            f"{100 * d['net_nonpenalty_xg']:+.3f}",
            f"[{100 * ci[0]:+.3f}, {100 * ci[1]:+.3f}]",
        ]
    )
fh_table = table(
    [
        "时钟窗",
        "完整观察入口",
        "本方NPxG差/100",
        "对方NPxG差/100",
        "净NPxG差/100",
        "200次整场重抽95%区间",
    ],
    fh_rows,
)
reference_table = table(
    ["量化参照", "球队中位数", "球队第75百分位"],
    [[r["football_measure"], f"{r['club_median']:.3f}", f"{r['club_p75']:.3f}"] for r in reference],
)
g = {r["squad_id"]: r for r in geometry if r["style_group"] == "C2"}
geometry_table = table(
    ["宽区内送后的首脚", "勒沃库森", "海登海姆"],
    [
        ["非点球首脚数", g[41]["n_first_nonpenalty_shots"], g[432]["n_first_nonpenalty_shots"]],
        [
            "中位射门距离",
            f"{g[41]['distance_m_median']:.1f}m",
            f"{g[432]['distance_m_median']:.1f}m",
        ],
        ["禁区内起脚比例", f"{100 * g[41]['box_share']:.1f}%", f"{100 * g[432]['box_share']:.1f}%"],
        ["用脚终结比例", f"{100 * g[41]['foot_share']:.1f}%", f"{100 * g[432]['foot_share']:.1f}%"],
        [
            "中央通道起脚比例",
            f"{100 * g[41]['central_share']:.1f}%",
            f"{100 * g[432]['central_share']:.1f}%",
        ],
        ["压力中位数", g[41]["pressure_median"], g[432]["pressure_median"]],
    ],
)

document = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>从过程识别到进攻评估：本轮实测升级</title>
<style>body{{font:16px/1.75 system-ui,-apple-system,"PingFang SC",sans-serif;color:#203045;background:#f3f5f8;margin:0}}main{{max-width:1180px;margin:auto;padding:42px 32px 80px}}h1{{font-size:32px;line-height:1.3}}h2{{margin-top:38px;color:#173a60}}p{{max-width:1020px}}table{{border-collapse:collapse;width:100%;background:white;font-size:14px;margin:18px 0;line-height:1.5}}th,td{{border:1px solid #d9e1ea;text-align:left;padding:11px}}th{{background:#e9eff5}}.callout{{background:#e4f2ef;border-left:5px solid #187f70;padding:16px 22px;margin:20px 0}}.scope{{background:#fff4dc;border-left:5px solid #bf8b23;padding:14px 22px}}a{{color:#136a9a}}small{{color:#586b80}}code{{font-size:13px}}li{{margin:8px 0}}</style><main>
<small>2026-11-26 · 新探索版本 · 原始数据未增加 · 原216/90划分已使用，新增结果不称全新独立验证</small>
<h1>从“识别过程”推进到“评估机会创造”</h1>
<div class="callout">旧版本尚未完成季末进攻评估。本轮已实际补做：进球映射、首次射门前打法聚类、18队类型与产出拆分、统一初始决策下的条件机会比较。最有用的新增结论是：<b>好成绩不能由高频路径解释；需要区分进入次数、射门形成、首脚质量、终结和防守。</b></div>
<h2>1. 先修正会影响结论的处理</h2>
<ul><li>独立扫描306场、939,200事件：960个SUCCESS SHOT与960个GOAL一一对应，另25个乌龙单列；306场比分核对通过。原先的终结效率空值是未审计，不能写成原始数据不支持。</li>
<li>472个窗口含首次射门后的传带。新版截在首次SHOT前，排除2,342个后续动作；341个到达即起脚单列。前后序列不能倒置解释。</li>
<li>75个点球锚虽然provider phase不是SET_PIECE，也不能解释成普通开放进攻。保留原23,102到达账本，新增非点球到达23,027；完整分母22,761→22,686。点球失败后的1次NP射门及0.57735NPxG也退出这一新口径。</li></ul>
<h2>2. 聚类现在承担什么足球任务</h2>
<p>用33维纵深、通道转移、供给形式、回收接续和事件起始间隔，识别“第一次起脚之前如何创造机会”。未用xG、进球或胜负选择k。按原开发侧拟合，k=3至7全部保留，预设规则选3类。开发9,833、应用4,279进入多动作分组；其他入口留在总体分母，单步供给和到达即起脚另列。</p>
{style_table}
<p><b>足球解读：</b>宽区内送的首脚质量较高，局部地面传持更容易形成第一脚，两者总首脚xG产出接近。回收型在当前初始窗口产出较低，可能对应受阻后的重组或保守控场；要判断是否低效，还需比较相同比分、来源和压力。</p>
<p>同为3或4动作，三个组的回收、供给距离与传中构成仍不同，已经超过纯长短分类。覆盖14,112/23,102到达（61.1%），其余全部留账。轮廓系数0.110、12次整场重采样ARI中位0.969；去掉节奏和回收轴后ARI约0.350，说明分组依赖这些足球定义。旧二簇在新空间的轮廓约0.215，不能说通用聚类指标全面变好。新价值在更具体的足球构造和同长度差异。它是前场有球方式的回顾性分组，不能扩张成全队阵型、压迫或无球战术分类。</p>
<h2>3. 球队季末评估：量、转射门和质量分开</h2>
<p>下表机会效率来自<b>完整非点球前场到达</b>，包含该窗口内首脚和二次射门；季末净机会和积分来自全部比赛。两个层次不会相互冒充。</p>
{team_table}
<p>勒沃库森相对海登海姆，进入前场更频繁；进入后更常产生射门，单脚机会也更好。海登海姆全季非点球进球超xG约6.13，实际非点球失球比对手xG低约12.28，因此42分同时包含终结和失球端的贡献。不能用42分反推其机会创造已经优秀。失球残差也不能全部归给门将。</p>
<h2>4. 同类方式内部，球队把事情做得一样好吗</h2>
<p>本表只看<b>初始第一脚</b>，分母是首脚结果可判定入口；与上表的完整整窗产出不同。</p>
{team_style_table}
<div class="callout">勒沃库森与海登海姆的首脚产出分别为2.817和1.945 NPxG/100个可判定非点球入口。精确分解差值+0.872：类型使用构成项−0.178，类型内部产出差项+1.051。<b>本样本中，优势主要在相同方式内部的射门形成与质量，而不是简单“更常用高产方式”。</b>这是描述性核算，尚未调整状态与对手。</div>
<p>具体训练复核对象随之清晰：勒沃库森地面传持组的优势主要是更容易形成首脚；宽区内送组还体现更高的单脚质量。海登海姆应首先排查这两段供给到射门的衔接，不能只根据供给次数要求“增加或减少传中”。后续应检查落点、接球后的处理、起脚位置与受压，而不是给三类打法做绝对优劣排行。</p>
<p>已独立读回两队274脚原始SHOT，进一步检查“质量差在哪里”。宽区内送组得到下列技术参照：</p>
{geometry_table}
<p><b>与现实相互支持的解释：</b>勒沃库森的此类进攻更像把宽区供给转为较近距离的脚下终结；海登海姆更依赖头球终结。<b>数据不支持的解释：</b>勒沃库森起脚更中央或压力更低。后两个指标没有体现该优势，不能为了迎合故事补写。身体部位是观察到的终结方式，不自动等于之前一定采用低平球传中。</p>
<p><b>可追踪的训练参照：</b>每100个宽区内送入口，勒沃库森形成16.67次禁区内脚射首脚，海登海姆8.21次（37/222与17/207）。局部地面传持对应16.24与9.20次（82/505与23/250）。用完整的供给入口作分母，比只比较“已有射门中的禁区比例”更接近机会生产目标。先以海登自己的8.21为基线、联赛同情境为参照，测试哪些供给/接续能提高此类起脚产量；不承诺直接复制勒沃的16.67。</p>
<p>固定类别下补做500次整场重抽：地面传持组首脚率差+9.32个百分点，区间[2.92,15.47]；宽区内送组单脚xG差+0.059，区间[0.010,0.114]。宽区组总首脚NPxG/100差的区间仍包含0，不能把所有点估计差都写成稳健优势。七组精确分解有498/500次可判定，两次稀有类别分母为0，保留不可判定、未补零。这些区间未包含重新选择表示和k的不确定性。</p>
<h2>5. 向因果问题推进：同一初始决策下的可比选择</h2>
<p>统一在首次前场地面传球的动作开始：实际起点FINAL_THIRD且不在禁区，11对11，横向1,923、向前1,564，共3,487例/304场。控制起点坐标、比分时间、压力、防守距离、来源、球队和对手等，保留未知接收，不按后续成功筛选。重叠加权后最大|SMD|0.117→0.0029，ESS约1,848/1,522。</p>
{decision_table}
<p><b>最可能机制：</b>向前首传更常尝试禁区纵深，表现为较少的起脚机会、较高的起脚位置质量。供给端点在禁区的比例为向前24.7%、横向4.6%，与后续禁区起脚比例及单脚xG相互支持。供给终点不能直接当作确认接收；这里是机制证据，尚未作正式因果中介分解。</p>
<p>再预先同时检查15秒、20秒固定时钟窗，计入丢球后的对方机会，不因死球或丢球筛人。审查发现初版固定窗仍继承原自然窗完整性条件，已将44个原自然窗不完整但初始动作可识别的入口恢复：3,487→3,531。仅按固定窗自身的半场尾/NO_VIDEO标记未知；15秒可观察3,430（旧3,407），20秒3,354（旧3,335）。下表采用修正版本。同一shot可属于多个决策窗口，不能将窗口xG相加当赛季总量。</p>
{fh_table}
<p>两个窗口对方NPxG差的区间均跨0，当前未确认反击代价的改变。加入首传方向的按比赛5折预测对照，AUC仅0.609→0.611、Brier几乎不变；单个方向不足以成为强射门预测模型。</p>
<div class="scope"><b>因果研究目标保留。</b>当前比较已具备统一起点、可比条件、观察覆盖和不确定性。若同时满足动作真实可选、关键共同原因已控制等假设，可作相应因果估计的候选；接应跑动、完整防线和教练指令仍未观测。因此不能把+0.813直接许诺为“教练改100次就多得0.813球”。当前可据此确定纵深接应的训练试验与技术复核对象。</div>
<h2>6. 如何对标“好的足球”</h2>
<p>不以冠军路径频率作为标准，先以同一口径的机会量、转射门、起脚质量和净机会作参照；再在相同来源、比分、压力和位置内比较。以下是18队同赛季的描述性参照，不能当作已调整的能力排名。</p>
{reference_table}
<p>报告最终应给出“该队何种方式使用多、同类过程的产出相对相近条件下的标准如何、差在起脚频次还是质量、有哪些代表与反例”，据此形成训练目标。最优先未完成的是：球队×具体方式的共同支持内比较与未测混杂敏感性。新聚类本身、描述性分解和首传原型都不能替代这一层。</p>
<h2>7. 90场固定应用的含义</h2>
<p>216场形成字典、转换、质心和模式，再用同一把尺子处理90场，检验表示覆盖、簇结构、路径支持是否在后段比赛仍成立。它类似测试集应用，但没有真实打法标签，不是分类准确率测试；原流程也没有检验“哪条路径更有价值”。90场已参与后续研究认识，当前新探索不能再称完全未见测试。</p>
<h2>代码与可审计结果</h2>
<ul><li><a href="style_preshot_v2/首次射门前打法原型报告.html">打法原型图文报告</a> · <a href="prototype_tactical_style_preshot_v2.py">实现代码</a> · <a href="style_preshot_v2/episode_assignments.csv">全部标签</a></li>
<li><a href="decision_pilot/统一起点结果关联原型.html">统一起点比较图文报告</a> · <a href="decision_pilot/run_decision_pilot.py">主比较代码</a> · <a href="decision_pilot/fixed_horizon_sensitivity.py">固定窗代码</a></li>
<li><a href="decision_pilot/fixed_all_initial_anchors/固定窗入口选择修正.html">固定窗口选择修正与新旧对照</a> · <a href="decision_pilot/fixed_all_initial_anchors/run_fixed_all_initial_anchors.py">3,531入口修正版代码</a></li>
<li><a href="../outcome_causal_audit_2026-11-26/team_season_decomposition_nonpenalty_arrival.csv">18队季末拆分</a> · <a href="../outcome_causal_audit_2026-11-26/style_preshot_v2_outcomes/all18_style_outcomes.csv">类型×球队×产出全表</a></li>
<li><a href="../outcome_causal_audit_2026-11-26/first_shot_geometry_by_team_style.csv">起脚条件与反证核验</a> · <a href="team_style_fixed_label_uncertainty.json">球队类型差异整场重抽</a></li>
<li><a href="box_foot_first_shot_training_reference.json">禁区内脚射首脚的训练参照与全部shotId</a></li>
<li><a href="independent_all_initial_decision_acceptance.json">修正版独立原始射门归属与加权核算验收</a> · <a href="research_upgrade_summary.json">结构化研究状态</a> · <a href="research_logbook.jsonl">本轮口径变更日志</a></li></ul>
<p><small>这些是2026-11-26的新探索结果，尚未并入旧Group压缩包或包装为最终报告/最终slides。</small></p>
</main></html>"""
(BASE / "研究升级实测总览.html").write_text(document)
print(
    json.dumps(
        {
            "html": str(BASE / "研究升级实测总览.html"),
            "style_rows": len(style_rows),
            "team_style_rows": len(pattern_rows),
            "all_arrivals": len(assignments),
            "reference_measures": len(reference),
        },
        ensure_ascii=False,
    )
)
