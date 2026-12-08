"""Compose the implemented football/DM chain from audited, versioned outputs."""

from pathlib import Path
import csv
import hashlib
import html
import json

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]


def load(path):
    return json.loads(path.read_text())


def table(headers, rows):
    def e(x):
        return html.escape(str(x))

    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join("<th>" + e(x) + "</th>" for x in headers)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join("<td>" + e(x) + "</td>" for x in r) + "</tr>" for r in rows)
        + "</tbody></table></div>"
    )


bench = load(BASE / "team_style_benchmark_v3/all18_style_context_benchmarks.json")
primary = [r for r in bench if r["branch"] == "primary"]
phase = load(BASE / "team_style_benchmark_v3/all18_style_phase_benchmarks.json")
decision = load(BASE / "team_context_v3/results.json")
subgroups = load(BASE / "team_context_v3/all_subgroup_effects.json")
model = load(BASE / "style_preshot_v2/model_selection_and_summary.json")
season = load(BASE / "season_result_bridge_v3.json")
mechanisms = load(BASE / "football_mechanisms_v3/summary.json")
cross = load(BASE / "football_mechanisms_v3/C2_cross_type_all_entry_profile.json")
cross_uncertainty = load(BASE / "cross_type_fixed_group_uncertainty.json")
casecards = load(BASE / "football_mechanisms_v3/C2_low_cross_mechanism_casecards.json")
lane_contrast = load(BASE / "team_context_v3/lane_effect_contrast.json")
acceptance = load(BASE / "independent_football_value_v3_acceptance.json")
assert acceptance["status"] == "PASS"
styles = {"C0": "回收再进入前场", "C1": "局部地面传持", "C2": "宽区向内供给"}
names = {r["squad_id"]: r["team_name"] for r in primary}


def tactical_board(case, serial):
    """Only recorded ball actions and receptions; no invented off-ball positions."""

    def xy(location):
        c = (location or {}).get("adjCoordinates")
        return (
            None if c is None else (40 + (c["y"] + 34) / 68 * 480, 410.588235 - c["x"] / 68 * 480)
        )

    own = [a for a in case["raw_context_events"] if a["squad_id"] == case["squad_id"]]
    paths = []
    for number, a in enumerate((x for x in own if x["action_type"] in ("PASS", "DRIBBLE")), 1):
        s, e = xy(a["start"]), xy(a["end"])
        if s is None or e is None:
            continue
        color = (
            "#f6bd60"
            if a["action"] == "LOW_CROSS"
            else ("#e3eef2" if a["action_type"] == "DRIBBLE" else "#65c6e3")
        )
        dash = ' stroke-dasharray="8 5"' if a["action_type"] == "DRIBBLE" else ""
        paths.append(
            f'<path d="M{s[0]:.1f},{s[1]:.1f} L{e[0]:.1f},{e[1]:.1f}" stroke="{color}" stroke-width="4" fill="none" marker-end="url(#arrow{serial})"{dash}><title>{a["event_id"]} · {a["action"]}</title></path><circle cx="{s[0]:.1f}" cy="{s[1]:.1f}" r="11" fill="#133b35" stroke="{color}"/><text x="{s[0]:.1f}" y="{s[1] + 4:.1f}" text-anchor="middle" fill="white" font-size="12">{number}</text>'
        )
    for a in own:
        if a["action_type"] not in ("RECEPTION", "SHOT"):
            continue
        s = xy(a["start"])
        if s is None:
            continue
        color = "#fd7567" if a["action_type"] == "SHOT" else "#69ddba"
        radius = 9 if a["action_type"] == "SHOT" else 5
        paths.append(
            f'<circle cx="{s[0]:.1f}" cy="{s[1]:.1f}" r="{radius}" fill="{color}" stroke="white"><title>{a["event_id"]} · {a["action_type"]}</title></circle>'
        )
    shot = case["first_shot"]
    outcome = f"首脚xG {shot['xg_pre_shot']:.3f}" if shot else "无首脚"
    captions = [
        "先找到禁区侧部供球点，再低送中央脚下接应并起脚。",
        "推进到深区，低传中仍可能在出球点附近被封堵；记录终点不等于原本瞄准点。",
        "海登同样能用深区回送连接中央终结，可作为本队训练参照。",
        "较早低传中后没有确认同队接收，最终由对方门将接球；与深区回送分开复核。",
    ]
    return f"""<article class="board"><h3>{html.escape(case["team_name"])} vs {html.escape(case["opponent"])}</h3><small>match {case["match_id"]} · {html.escape(outcome)} · 箭头为观测球路</small><svg viewBox="0 0 560 450" role="img" aria-label="原始事件有球路径"><defs><marker id="arrow{serial}" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto-start-reverse"><path d="M0,0 L6,3 L0,6 Z" fill="#faf7dc"/></marker></defs><rect x="40" y="40" width="480" height="370.588" rx="2" fill="#174b42" stroke="#bed7cc" stroke-width="2"/><path d="M137.76,40 V156.47 H422.24 V40 M215.35,40 V78.82 H344.65 V40 M254.16,40 V29 H305.84 V40" fill="none" stroke="#bed7cc" stroke-width="2"/><circle cx="280" cy="117.65" r="3" fill="#bed7cc"/><path d="M215.41,410.59 A64.59,64.59 0 0 1 344.59,410.59" fill="none" stroke="#bed7cc" stroke-width="2"/><text x="57" y="390" fill="#b8d4c9" font-size="14">进攻方向 ↑</text>{"".join(paths)}</svg><p>{captions[serial]}</p><small>蓝=地传；黄=低传中；虚线=带球；绿点=接收；红点=射门。悬停查看原始eventId。</small></article>"""


boards = (
    '<div class="boards">'
    + "".join(tactical_board(c, i) for i, c in enumerate(casecards))
    + "</div>"
)

chain = table(
    ["研究环节", "实现与可检验输出", "能回答的足球问题"],
    [
        [
            "区分机会创造方式",
            "首次SHOT前33维几何、供给形式、接续及观测节奏；K=3–7；固定K3",
            "回收再进、局部地面接续、宽区向内供给分别怎样完成首脚前过程",
        ],
        [
            "比较同类数量与质量",
            "18队×3类，其他17队同粗情境参照；3个固定分支；300次整场重抽",
            "该队差在形成射门，还是在已经形成的首脚质量",
        ],
        [
            "检验具体动作选择",
            "同一首传入口；20秒主窗、15秒敏感性；IPW与交叉拟合AIPW",
            "相近观测状态下，向前相对横向对应多少净机会差",
        ],
        [
            "拆解球队赛季表现",
            "完整SHOT—GOAL核验；前场到达量×射门形成×单脚质量；赛季净胜球恒等拆分",
            "过程优势是否对应赛季机会优势，成绩还有多少来自终结、失球端和点球",
        ],
        [
            "训练指标、机制与反证",
            "全部48项首脚前联接；原始序列与供球部位；真实反例；固定训练观察指标",
            "具体复核哪个动作衔接，怎样判断改进，以及何种结果会推翻解释",
        ],
    ],
)

two_team = table(
    [
        "球队／方式",
        "匹配入口／全部该类",
        "首脚率：本队／情境参照",
        "每脚NPxG：本队／参照",
        "首脚NPxG/100入口差（95%区间）",
    ],
    [
        [
            names[r["squad_id"]] + " · " + styles[r["style"]],
            f"{r['matched_arrivals']:.0f}/{r['all_style_arrivals']} ({100 * r['supported_fraction']:.1f}%)",
            f"{100 * r['observed_first_shot_rate']:.2f}% / {100 * r['benchmark_first_shot_rate']:.2f}%",
            f"{r['observed_mean_npxg_per_shot']:.3f} / {r['benchmark_mean_npxg_per_shot']:.3f}",
            f"{r['first_npxg_per100_delta']:+.3f} [{r['first_npxg_per100_delta_ci_low']:+.3f}, {r['first_npxg_per100_delta_ci_high']:+.3f}]",
        ]
        for r in primary
        if r["squad_id"] in (41, 432)
    ],
)

phases = {
    "IN_POSSESSION": "组织进攻",
    "ATTACKING_TRANSITION": "转换进攻",
    "SECOND_BALL": "二点续攻",
}
hd_phase = table(
    [
        "海登海姆C1情境",
        "匹配入口",
        "首脚率：本队／参照",
        "首脚率差pp（95%区间）",
        "每脚NPxG：本队／参照",
    ],
    [
        [
            phases[r["phase"]],
            int(r["matched_arrivals"]),
            f"{100 * r['observed_first_shot_rate']:.2f}% / {100 * r['benchmark_first_shot_rate']:.2f}%",
            f"{r['shot_rate_delta_pp']:+.2f} [{r['shot_rate_delta_pp_ci_low']:+.2f}, {r['shot_rate_delta_pp_ci_high']:+.2f}]",
            f"{r['observed_mean_npxg_per_shot']:.3f} / {r['benchmark_mean_npxg_per_shot']:.3f}",
        ]
        for r in phase
        if r["squad_id"] == 432 and r["style"] == "C1"
    ],
)

choice_rows = []
for seconds in ("20", "15"):
    h = decision["horizons"][seconds]
    for outcome, label in [("own_nonpenalty_xg", "本方"), ("net_nonpenalty_xg", "本方−对方")]:
        r = h["outcomes"][outcome]
        lo, hi = r["score_bootstrap_95_CI_per100"]
        choice_rows.append(
            [
                seconds + "秒 · " + label,
                f"{h['n_observable']}→{h['n_common_support']}",
                f"{r['IPW_Hajek_ATE_per100']:+.3f}",
                f"{r['AIPW_ATE_per100']:+.3f}",
                f"[{lo:+.3f}, {hi:+.3f}]",
            ]
        )
choice_table = table(
    [
        "固定窗与结果",
        "完整观察→共同支持",
        "IPW平均效应/100",
        "AIPW平均效应/100",
        "AIPW 95%整场得分重抽区间",
    ],
    choice_rows,
)

pred = decision["horizons"]["20"]["outcomes"]["net_nonpenalty_xg"]["prediction_metrics"]
predict_table = table(
    ["同一5折按比赛验证的模型", "MSE", "MAE", "R²"],
    [[name, f"{r['MSE']:.6f}", f"{r['MAE']:.6f}", f"{r['R2']:.5f}"] for name, r in pred.items()],
)

season_table = table(
    [
        "球队",
        "积分",
        "非点球机会净值",
        "本方终结残差",
        "失球端残差贡献",
        "点球净值",
        "乌龙净值",
        "实际净胜球",
    ],
    [
        [
            r["team_name"],
            r["points"],
            f"{r['nonpenalty_chance_balance']:+.2f}",
            f"{r['own_finishing_residual']:+.2f}",
            f"{r['opponent_finishing_residual_contribution']:+.2f}",
            f"{r['penalty_goal_balance']:+.0f}",
            f"{r['own_goal_balance']:+.0f}",
            r["actual_goal_difference"],
        ]
        for sid in (41, 33, 432)
        for r in season["teams"]
        if r["squad_id"] == sid
    ],
)

coaching = [
    {
        "team": "海登海姆",
        "focus": "转换与二点球权建立后的局部地面接续",
        "measured_baseline": "转换20/101=19.80%形成首脚；同粗情境参照27.11%。二点7/62=11.29%，参照19.80%。",
        "football_hypothesis": "先复核初始地面供给后能否继续接到可起脚区域：接续中断、回收后未再推进，或主动放弃差机会，均是需要区分的候选机制。",
        "training_metrics": [
            "每100个同情境入口形成首脚数",
            "首脚NPxG/100入口",
            "每脚NPxG",
            "禁区内脚射首脚/100入口",
            "未知接收比例与供球形式分层覆盖",
        ],
        "reference_use": "参照用于定位差距和设计训练检验，不作为必须达到的硬指标。",
        "counterevidence": "组织进攻首脚率20.27%与参照20.51%接近；形成首脚后质量更高，转换组0.139对0.105。不能用增加低质量射门填补数量。",
    },
    {
        "team": "勒沃库森",
        "focus": "宽区向内供给到更近的禁区脚射",
        "measured_baseline": "匹配C2入口188；首脚率20.74%对参照21.46%，每脚NPxG0.186对0.152；产出差+0.597/100但区间跨0。",
        "football_hypothesis": "宽区供给的价值更可能体现为落点和接续终结方式，而非仅增加起脚数量；结合原始低/高传中与终结部位核验。",
        "training_metrics": [
            "宽区供给入口后的禁区脚射首脚/100入口",
            "低/高传中入口覆盖与后续首脚",
            "起脚距离分布与每脚NPxG",
            "本方与对方固定20秒NPxG",
        ],
        "reference_use": "全C2入口的禁区脚射37/222=16.67/100为球队本赛季观察基线，和匹配188入口的表格分母明确分开。",
        "counterevidence": "该队组织进攻C2产出没有高于参照；二点仅16个匹配入口且方向相反。起脚压力与中央通道比例也不支持额外优势。",
    },
    {
        "team": "海登海姆",
        "focus": "已有低传中过程的后续门前接续",
        "measured_baseline": "C2中LOW_ONLY60入口→5首脚→4禁区脚射；6.67禁区脚射/100入口。勒沃对应67→20→20。",
        "football_hypothesis": "比较深区回送与较早供球、落点附近防守破坏、中央实际接收和接收后首个处理；用本队成功案例作训练参照。",
        "training_metrics": [
            "LOW_ONLY入口首脚率与首脚NPxG/100",
            "LOW_ONLY禁区脚射首脚/100入口",
            "实际供球起点和确认接球点",
            "被封堵/对手处理与未知接收分别计数",
        ],
        "reference_use": "回顾性四组用于定位机制；不把球队点估计差当成改变供球方式的收益。",
        "counterevidence": "本队HIGH_ONLY88入口→20首脚，2.977 NPxG/100，高于LOW_ONLY的0.769；应保留既有高球长处。",
    },
]
(BASE / "training_scorecards_v3.json").write_text(
    json.dumps(coaching, ensure_ascii=False, indent=2) + "\n"
)
cards = "".join(
    "<article><h3>"
    + html.escape(r["team"] + "：" + r["focus"])
    + "</h3><p><b>实测基线：</b>"
    + html.escape(r["measured_baseline"])
    + "</p><p><b>机制假说：</b>"
    + html.escape(r["football_hypothesis"])
    + "</p><p><b>训练复核量：</b>"
    + html.escape("；".join(r["training_metrics"]))
    + "</p><p><b>反证：</b>"
    + html.escape(r["counterevidence"])
    + "</p><small>"
    + html.escape(r["reference_use"])
    + "</small></article>"
    for r in coaching
)

cross_table = table(
    [
        "球队",
        "C2入口中首脚前传中构成",
        "全部该组入口",
        "非点球首脚数",
        "禁区脚射首脚/100入口",
        "首脚NPxG/100入口",
    ],
    [
        [
            r["team_name"],
            r["observed_preshot_cross_group"],
            r["entries"],
            r["first_np_shots"],
            "无该组入口"
            if r["box_foot_first_shots_per100_assessable"] is None
            else f"{r['box_foot_first_shots_per100_assessable']:.2f}",
            "无该组入口"
            if r["first_npxg_per100_assessable"] is None
            else f"{r['first_npxg_per100_assessable']:.3f}",
        ]
        for r in cross
        if r["split"] == "season"
    ],
)

requirements = table(
    ["课程要求", "本项目的实质贡献", "评价依据"],
    [
        [
            "预处理（必需）",
            "动作覆盖、接收关联、回合/局部链、首次SHOT截断、点球与进球映射、固定时钟窗",
            "原始ID可追溯；未知状态保留；口径变化有日志",
        ],
        [
            "聚类（课内）",
            "33维首次射门前有球方式；3–7类及旧K2对照；同长度、消融与整场稳定性",
            "轮廓0.110；ARI中位0.969；覆盖61.1%，不能扩张成完整战术真值",
        ],
        [
            "关联分析（课内）",
            "Apriori无序基线、PrefixSpan有序接续；粗细、199次打乱、比赛覆盖与全部48项",
            "补充首次SHOT前匹配；频率之后才联接结果与案例",
        ],
        [
            "高级方法",
            "按比赛交叉拟合的非线性梯度提升结果模型，结合IPW/AIPW条件动作比较",
            "同折均值/Ridge基线；MSE/MAE/R²；平衡、ESS、共同支持、两时窗与整场区间",
        ],
        [
            "结果解释",
            "同类方式数量/质量拆分、18队情境参照、赛季核算、训练指标与反例",
            "每个结论连接分母、球场情境、结果量与可能推翻它的证据",
        ],
        [
            "独立工作",
            "本数据上的自定义纵深表示、协议审计、冻结验证、球队基准、机制联接及实际代码",
            "保留实现与失败/不显著结果；不以高级模型必须胜出为叙事目标",
        ],
    ],
)

all54 = table(
    ["球队", "方式", "匹配覆盖", "首脚率pp差", "每脚NPxG差", "首脚NPxG/100入口差"],
    [
        [
            r["team_name"],
            r["style"],
            f"{int(r['matched_arrivals'])}/{r['all_style_arrivals']}",
            f"{r['shot_rate_delta_pp']:+.2f}",
            f"{r['quality_delta']:+.3f}",
            f"{r['first_npxg_per100_delta']:+.3f}",
        ]
        for r in primary
    ],
)

document = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>足球进攻评估：DM到训练的闭环实测</title>
<style>body{{font:16px/1.8 system-ui,-apple-system,"PingFang SC",sans-serif;background:#eef2f5;color:#203145;margin:0}}main{{max-width:1190px;margin:auto;padding:36px 30px 80px}}h1{{font-size:33px;line-height:1.35}}h2{{margin-top:42px}}h3{{margin-bottom:8px}}.lead{{background:#123c51;color:#fff;padding:24px;border-radius:12px}}article{{background:white;border-left:5px solid #25876d;padding:18px 22px;margin:20px 0}}.note{{background:#fff3d8;padding:16px 20px;border-left:4px solid #c3993b}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;background:white;margin:18px 0;font-size:14px;line-height:1.55}}th,td{{border:1px solid #d4dde6;padding:11px;text-align:left;vertical-align:top}}th{{background:#dde8ed}}a{{color:#0c6b91}}small{{color:#5e7180}}details{{background:#fff;padding:16px;margin:22px 0}}li{{margin:7px 0}}code{{font-size:13px}}.boards{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}.board{{border:0;margin:0;padding:16px}}.board svg{{width:100%;max-height:420px;display:block}}@media(max-width:650px){{main{{padding:24px 15px}}h1{{font-size:27px}}.boards{{grid-template-columns:1fr}}}}</style>
<main><small>2026-11-26 · v3新增探索 · 同一赛季数据 · 原模型与48项保留</small><h1>从机会创造方式，到球队评估与训练复核</h1>
<div class="lead"><b>实测判断：这轮改善使项目更完整。</b>现在可以区分有球创造方式，在同类与相近情境下拆开数量和质量，单独估计具体动作选择的机会差，再把它放回球队赛季表现与训练复核。聚类、关联分析和高级模型各自承担一个足球问题。</div>
<h2>1. 完整主线与各模型的作用</h2>{chain}
<p>具体解释焦点为“横向组织之后如何转向纵深，随后在哪里处理球与起脚”。这是本轮结果驱动的深化焦点，不追溯改写成最初唯一事前假说。回顾性方式用于分类画像；同一初始动作的比较用于动作选择问题，二者分别建表。</p>
<h2>2. 聚类的贡献变成可解释的踢法差异</h2>
<p>六个等权特征组同时表达纵深跨度、通道转换、供给形式、局部接续和动作起始间隔；没有用射门xG、进球或积分选类别。K3覆盖14,112/23,102入口，保留回收再进、局部地面传持和宽区向内供给三类。单步、到达即起脚、信息不足等8,990入口单列，不补零塞进聚类。</p>
<p>同为3或4动作仍有几何与供给差异；12次整场重抽ARI中位{model["k_evaluations"][0]["bootstrap_ARI_median"]:.3f}。轮廓仅{model["k_evaluations"][0]["silhouette"]:.3f}，旧K2在新空间的轮廓更高，说明这是有重叠的过程原型。它的新增价值要由后续同类比较和真实动作验证，而不能只凭聚类指标自证。</p>
<h2>3. 同类、同粗情境比较数量与质量</h2>
<p>参照为其他17队中同方式、同进攻来源阶段、比分状态、起始纵深/内外侧、压力档和在场人数的过程；以本队情境构成标准化参照。主参照12,650入口，占K3的89.64%、全部入口的54.76%。全部54个球队×方式组合和三个预定分支保留；未覆盖部分不外推。</p>
{two_team}
<p>海登C1的射门形成率比参照低5.41个百分点，区间[−10.75,−0.45]；但每脚NPxG高0.024，数量项−0.638被质量项+0.492补偿，总产出差仅−0.146且区间跨0。<b>因此实际诊断是较低首脚形成与较高单脚质量并存；需复核主动筛选、被迫筛除和情境构成等机制，不能直接判“地面进攻差”。</b></p>
{hd_phase}
<p>转换的首脚率差为−7.31pp，区间[−13.84,−0.76]；二点方向相似但区间跨0。组织进攻接近参照，这个反证把复核范围从“全部地面进攻”收窄到球权刚建立后的接续。以上探索性区间未经多重比较校正；粗格仍未校准对手强度与完整防线。</p>
<h2>4. 具体动作选择及结果差：独立的条件比较</h2>
<p>3,531个前场、非禁区、11对11的初始地面传球决策，比较向前与横向。只使用动作开始时上下文，不以接收成功、事后类别、末端位置或剩余时长选样或调整。主窗20秒；15秒敏感性；丢球后对方机会计入净NPxG。5折按整场交叉拟合，所有预测均来自未参与该行训练的比赛。</p>
{choice_table}
<p><b>足球解释：</b>观测可比总体中，向前供给的净机会差方向为正，两种固定时窗一致；原自然窗口内的机制分解表现为起脚更少、单脚质量更高。应把训练检验放在“何时有纵深接应可用，以及向前供给怎样连接禁区处理”，而不是单独提高向前传球比例。</p>
<p>20秒总体加权最大|SMD|约0.016，但球队局部仍有不平衡；18队动作差区间全部跨0，不能做“改动作后球队收益榜”。AIPW为共同支持总体的平均效应估计；旧重叠加权针对重叠人群，两种目标不能作为算法输赢比较。因果解释要求无重要未观测混杂、动作版本一致及实际可选线路可比等识别假设；交叉拟合和协变量平衡本身不验证这些假设。</p>
<p>进一步直接比较两种起始通道的动作效应：20秒中路/半空间为+1.338、边路−0.081 NPxG/100，二者差+1.419，95%区间[0.169,2.721]；15秒差+1.227，[0.110,2.383]。这是同一整场重抽中直接作差的新增探索，局部最大|SMD|约0.188/0.203，仍有残余不平衡。技术复核优先检查内侧纵深接应及机会质量，而非给所有边路持球同样的前传处方。</p>
<details><summary>高级方法没有胜过基线的结果同样保留</summary>{predict_table}<p>HGB的净xG预测R²低于Ridge。高级模型的作用是检验非线性结果建模和条件动作估计，并非已证实预测性能提升；低R²也说明单次决策结果很难靠现有上下文准确预测。1000次区间为固定折外得分的整场重抽，未重新训练全部模型。</p></details>
<h2>5. 高频路径接上首脚前机制与反例</h2>
<p>全部48项连接23,102入口，共{mechanisms["all48_episode_pattern_pairs"]:,}个入口—模式去重完成对；其中{mechanisms["episode_pattern_pairs_earliest_at_or_after_first_shot_excluded"]:,}对首次完成在首脚时刻或之后，退出解释先前首脚的集合；有效{mechanisms["valid_episode_pattern_pairs"]:,}对。各模式支持可以重叠，不能相加。Apriori组合保持无序解释，有序接续也需要实际路径核验。</p>
<p>完成{mechanisms["raw_verified_cases"]}个语义与动作长度规则选取的真实例/反例，以及{mechanisms["first_shot_supply_audit_count"]}脚原始首脚供球审计。它们把“常见组合”转成可以定位到原始事件的供给—接续—起脚过程，也检查看似合理的解释是否被对手触球、极短持球或后续回收推翻。</p>
<p><a href="football_mechanisms_v3/summary.json">机制结果总表</a> · <a href="football_mechanisms_v3/representative_and_counterexample_cases.json">全部真实例与反例</a> · <a href="football_mechanisms_v3/all48_pattern_by_style_first_shot.csv">48项×方式×首脚产出</a> · <a href="football_mechanisms_v3/first_shot_last_supply_summary.csv">首脚前末次供球形式</a></p>
<h3>进一步定位：低传中过程怎样接到首脚</h3>
<p>将全部3,689个C2入口按首脚前已记录传中分为四个互斥组。勒沃LOW_ONLY为67/222=30.18%，海登60/207=28.99%，使用占比接近；但前者20/67形成首脚且20次均为禁区脚射，后者5/60形成首脚、4次禁区脚射。首脚NPxG/100入口为8.560与0.769。</p>
{cross_table}
<p><b>训练机制更具体：</b>检查海登既有低传中过程如何把球接成禁区内起脚：供给落点、接应时机、接球后处理或防守破坏，都是可按事件定位的复核对象。<b>反证：</b>海登HIGH_ONLY为20/88形成首脚，每100入口NPxG2.977，高于自身LOW_ONLY；勒沃高传中产出也不低于0。因此不能把低传中当作对所有队都适用的优越处方。</p>
<p>这是新增的回顾性机制分解，首脚前全程构成参与定义分组，尚未在这些组内校准情境；尤其海登LOW_ONLY只有5脚。分母使用全部该组入口，保留接收未知，既不等同于严格确认接收率，也不能将球队差直接当作改供球类型的因果收益。<a href="football_mechanisms_v3/C2_cross_type_all_entry_profile.csv">全部构成、开发/应用分段与覆盖</a> · <a href="football_mechanisms_v3/C2_low_cross_mechanism_casecards.json">低传中实际案例与反例</a></p>
<p>固定四组后另做1000次整场重抽：LOW_ONLY两队首脚率差+21.52pp，区间[10.31,34.49]，首脚NPxG/100差+7.792，[4.376,11.700]；HIGH_ONLY产出差区间跨0。这是固定回顾性分组的描述性不确定性，未校准情境，不是低传中相对高传中的动作效应。<a href="cross_type_fixed_group_uncertainty.json">全组区间与无效重抽披露</a></p>
{boards}
<p>另一个语义反例：冻结“前向带球→传中”实例中的带球只有0.224米，且传中先经对手触球，不能写成“持球推进吸引后直接助攻”。已附全部三种机制的位移审计，原48项不因解释问题被悄悄改写。</p>
<h2>6. 放回赛季表现：机会与结果分账</h2>
<p>机会生产先拆为“到达次数 × 每次到达射门形成 × 每脚质量”；赛季净胜球再使用下列可复算恒等式。全18队恒等误差小于1e−9，进球映射与306场最终比分已核验。</p>
<article><code>净胜球 = (NPxG − NPxGA) + (非点球进球 − NPxG) − (非点球失球 − NPxGA) + 点球净值 + 乌龙净值</code></article>
{season_table}
<p>勒沃的进攻方式应放在其净机会+41.77和失球端一起理解。拜仁净机会+44.09却仅72分，已经反证“机会创造指标就能单独决定积分”。海登净机会−19.41但终结与失球端残差均带来正贡献，42分不能反向证明其机会创造已处于优秀水平。残差是核算项，不自动等于门将、前锋或运气的能力标签；积分还取决于逐场进球的分布。</p>
<h2>7. 可执行的训练复核卡</h2>{cards}
<p>训练后对相同入口重新计数，并同步看质量、失去球权后的对方机会及未知接收覆盖。若只是低质量起脚增加、净机会不改善，或影片显示根本没有可用纵深线路，就应否定或修改原机制解释。</p>
<h2>8. 对齐DM课程要求</h2>{requirements}
<p><b>90场的作用：</b>原216场开发、冻结转换/质心/模式后应用90场，是检验同一把尺子在后段比赛的覆盖、支持与结构稳定，既没有打法真值准确率，也不证明战术有效。本轮探索已经知道这些比赛，新的按比赛交叉拟合可以评价折外预测，不能被包装为全新未见的研究确认。</p>
<details><summary>完整18队×3类主结果（全部保留）</summary>{all54}</details>
<h2>实现、结果与复算入口</h2>
<ul><li><a href="prototype_tactical_style_preshot_v2.py">打法聚类实现</a> · <a href="style_preshot_v2/首次射门前打法原型报告.html">特征与模型评估</a></li>
<li><a href="team_style_benchmark_v3/球队同类情境参照_完整结果.html">同类情境完整报告</a> · <a href="team_style_benchmark_v3/run_team_style_benchmark.py">实现</a> · <a href="team_style_benchmark_v3/all18_style_context_benchmarks.csv">全部162行结果</a></li>
<li><a href="team_context_v3/brief.html">动作比较与全部子组</a> · <a href="team_context_v3/run_team_context.py">交叉拟合及高级模型实现</a> · <a href="team_context_v3/prediction_baseline_comparison.csv">预测基线对照</a></li>
<li><a href="football_mechanisms_v3/build_mechanisms.py">48项与原始机制联接实现</a> · <a href="training_scorecards_v3.json">训练指标与反证结构化卡片</a></li>
<li><a href="season_result_bridge_v3.json">18队赛季结果恒等拆分</a> · <a href="verify_football_value_v3.py">独立验收实现</a> · <a href="independent_football_value_v3_acceptance.json">独立复算PASS</a></li>
<li><a href="research_logbook.jsonl">全部版本变更日志</a> · <a href="football_value_v3_summary.json">v3结构化总览</a></li></ul>
<p>独立验收逐例复算6,784个折外窗口的结果与AIPW、162个球队情境参照、14,112个冻结标签联接，以及18队机会和净胜球恒等式。新增版本完整保存旧结论与未通过结果，没有按高xG筛选路径或复现赢家。</p>
</main></html>"""
(BASE / "足球进攻评估_闭环实测报告.html").write_text(document)

summary = {
    "date": "2026-11-26",
    "version": "football_value_v3",
    "status": "implemented_exploratory_extension",
    "football_chain": [
        "区分机会创造方式",
        "比较同类数量与质量",
        "可比情境下检验具体动作选择",
        "拆解赛季表现",
        "训练指标、机制与反证",
    ],
    "core_course_methods": ["K-means clustering", "Apriori association analysis"],
    "sequential_method": "PrefixSpan, retained frozen48 plus contrast evidence",
    "additional_advanced_method": "5-fold match-group cross-fitting with histogram gradient boosting outcome models and AIPW",
    "clustering_scope": "pre-first-shot on-ball opportunity-creation prototypes, not all-team tactical truth",
    "denominators": {
        "original_arrivals": 23102,
        "nonpenalty_anchor_arrivals": 23027,
        "K3_assigned": 14112,
        "primary_style_benchmark_matched": int(sum(r["matched_arrivals"] for r in primary)),
        "initial_action_cohort": 3531,
        "20s_observed": 3354,
        "20s_common_support": 3353,
        "15s_observed": 3430,
        "15s_common_support": 3430,
    },
    "main_net_effect_per100": {
        seconds: decision["horizons"][seconds]["outcomes"]["net_nonpenalty_xg"]["AIPW_ATE_per100"]
        for seconds in ("20", "15")
    },
    "prediction_advanced_superiority_established": False,
    "all18_team_action_intervals_include_zero": all(
        r["CI_low_per100"] <= 0 <= r["CI_high_per100"] for r in subgroups if r["family"] == "team"
    ),
    "independent_acceptance": "independent_football_value_v3_acceptance.json",
    "report": "足球进攻评估_闭环实测报告.html",
    "next_research_need": "检验训练/比赛中可用线路与相同入口的后续变化；现结果可提供优先复核机制，不把宽区类型的回顾性产出差直接兑现为干预收益",
    "confirmatory_status": "same dataset, original90 already used; no fresh untouched confirmation",
    "grade_guaranteed": False,
}
(BASE / "football_value_v3_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
)
print(json.dumps(summary, ensure_ascii=False, indent=2))
