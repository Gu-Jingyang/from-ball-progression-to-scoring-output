# -*- coding: utf-8 -*-
from pathlib import Path
import json
import html
import hashlib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

P = Path(__file__).resolve().parent
r = json.load(open(P / "results.json"))
f = json.load(open(P / "fixed_horizon_results.json"))
labels = [
    "Natural episode: own NPxG",
    "15 seconds: own NPxG",
    "15 seconds: net NPxG",
    "20 seconds: own NPxG",
    "20 seconds: net NPxG",
]
points = [r["overlap_primary"]["difference_FORWARD_minus_LATERAL"]["nonpenalty_xg"] * 100]
intervals = [np.array(r["bootstrap"]["intervals"]["nonpenalty_xg"]) * 100]
for H in ["15", "20"]:
    for k in ["own_nonpenalty_xg", "net_nonpenalty_xg"]:
        points.append(
            f["horizons"][H]["overlap_weighted"]["difference_FORWARD_minus_LATERAL"][k] * 100
        )
        intervals.append(np.array(f["horizons"][H]["match_bootstrap_200_intervals"][k]) * 100)
fig, ax = plt.subplots(figsize=(10, 4.2))
colors = ["#4275ae", "#167c72", "#167c72", "#a3661c", "#a3661c"]
for i, (x, ci) in enumerate(zip(points, intervals)):
    ax.errorbar(
        x,
        len(points) - 1 - i,
        xerr=[[x - ci[0]], [ci[1] - x]],
        fmt="o",
        color=colors[i],
        capsize=5,
        lw=2,
    )
    ax.annotate(
        f"{x:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]",
        (x, len(points) - 1 - i),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        fontsize=9,
        color=colors[i],
    )
ax.set_yticks(np.arange(len(points)))
ax.set_yticklabels(labels[::-1])
ax.set_ylim(-0.5, 5)
ax.axvline(0, color="#9ba6b2", ls="--")
ax.set_xlabel("Adjusted difference in NPxG per 100 initial actions (Forward minus Lateral)")
ax.spines[["top", "right", "left"]].set_visible(False)
ax.grid(axis="x", alpha=0.15)
fig.tight_layout()
fig.savefig(P / "adjusted_xg_differences.png", dpi=180)
fig.savefig(P / "adjusted_xg_differences.svg")
plt.close(fig)


def tab(headers, rows):
    return (
        "<table><thead><tr>"
        + "".join("<th>" + str(x) + "</th>" for x in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join("<td>" + str(x) + "</td>" for x in row) + "</tr>" for row in rows
        )
        + "</tbody></table>"
    )


main = r["overlap_primary"]
bootstrap = r["bootstrap"]["intervals"]
mk = f["natural_episode_mechanisms"]
cv = r["classification"]["pooled"]
rows = [
    [
        "横向首传",
        1923,
        f"{main['reference_LATERAL']['shot'] * 100:.2f}%",
        f"{main['reference_LATERAL']['nonpenalty_xg'] * 100:.3f}",
        f"{main['reference_LATERAL']['nonpenalty_shot_count'] * 100:.2f}",
        f"{mk['LATERAL']['weighted_xg_per_nonpenalty_shot']:.3f}",
        f"{mk['LATERAL']['weighted_share_shots_inside_box'] * 100:.1f}%",
    ],
    [
        "向前首传",
        1564,
        f"{main['FORWARD']['shot'] * 100:.2f}%",
        f"{main['FORWARD']['nonpenalty_xg'] * 100:.3f}",
        f"{main['FORWARD']['nonpenalty_shot_count'] * 100:.2f}",
        f"{mk['FORWARD']['weighted_xg_per_nonpenalty_shot']:.3f}",
        f"{mk['FORWARD']['weighted_share_shots_inside_box'] * 100:.1f}%",
    ],
]
fixedrows = []
for H in ["15", "20"]:
    h = f["horizons"][H]
    diff = h["overlap_weighted"]["difference_FORWARD_minus_LATERAL"]
    ci = h["match_bootstrap_200_intervals"]
    n = sum(h["overlap_weighted"]["n_LATERAL_FORWARD"])
    fixedrows.append(
        [
            H,
            n,
            f"{diff['own_nonpenalty_xg'] * 100:+.3f} [{ci['own_nonpenalty_xg'][0] * 100:+.3f}, {ci['own_nonpenalty_xg'][1] * 100:+.3f}]",
            f"{diff['opponent_nonpenalty_xg'] * 100:+.3f} [{ci['opponent_nonpenalty_xg'][0] * 100:+.3f}, {ci['opponent_nonpenalty_xg'][1] * 100:+.3f}]",
            f"{diff['net_nonpenalty_xg'] * 100:+.3f} [{ci['net_nonpenalty_xg'][0] * 100:+.3f}, {ci['net_nonpenalty_xg'][1] * 100:+.3f}]",
        ]
    )
body = (
    """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>统一起点的首传方向与机会价值原型</title><style>body{font-family:system-ui,-apple-system,sans-serif;background:#edf2f6;color:#203044;max-width:1140px;margin:32px auto;padding:0 24px;line-height:1.8}section{background:white;border-radius:14px;padding:24px 30px;margin:20px 0}h1{line-height:1.3}h2{font-size:22px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px;border-bottom:1px solid #dae3eb;text-align:left}th{background:#edf4f7}.lead{font-size:20px}.note{background:#fff4d8;padding:16px;border-radius:8px}img{width:100%;height:auto}code{background:#eef2f6;padding:2px 5px}a{color:#166e9a}.small{font-size:14px;color:#536273}</style><h1>从高频描述走向机会价值：<br>前场首传“向前还是横向”的统一起点原型</h1><p class="small">2026-11-26 · 事后探索 · Group 外独立原型 · 原冻结模型与48项模式未改</p>
<section><p class="lead">在可观测初始位置、压力、状态与球队条件调整后，向前地传呈现<strong>射门频次略低、起脚质量更高</strong>的取舍。15秒及20秒内的净非点球xG差保持正向；首传方向对“有没有射门”的预测增量极小。</p>
<p>这比“横向后有多种去向”更接近进攻评估：直接比较同一决策时点的机会数量、位置质量和对手反击代价，同时检查哪些机制与结果互相支持。</p>
</section>
<section><h2>1. 共同决策时点与样本</h2><p>从原23,102个primary main到达窗口中，选首次前场锚本身为PASS、实际起点在前场而非禁区、地传、方向为向前或横向、11对11、原窗口观察完整的<strong>3,487个父回合 / 304场</strong>。横向1,923个，向前1,564个。没有按接收成功、后续位置或射门筛选。</p>
<p>前置条件为起点x/y及非线性项、压力、最近防守距离、分钟、比分、主客场、球队与对手、来源、到达证据、阶段、半场、重启来源、执行者位置和起始通道。供球终点、接收、剩余时间及完整过程簇不进入调整。</p>
<p class="note">这是固定同一入口的“选择A后发生什么 vs 选择B后发生什么”。原完整episode窗有动作相关的自然终止；另加15/20秒时钟窗，丢球或死球继续计时，并同时观察本方和对方机会。</p>
</section>
<section><h2>2. 原自然窗口：数量—质量分解</h2>"""
    + tab(
        [
            "初始方向",
            "样本",
            "射门回合率",
            "每100次NPxG",
            "每100次NPS",
            "每脚NPS xG",
            "禁区内起脚占比",
        ],
        rows,
    )
    + f"""<p>重叠权重调整后，向前−横向的射门回合率差为<strong>−2.18个百分点</strong>，200次整场bootstrap区间[−4.68, +0.43]；每100次NPxG差为<strong>+0.535</strong>，区间[+0.065, +0.982]。数量方向尚不确定；机会质量差是当前更值得追踪的现象。</p>
<p>向前组供应商记录的传球终点有386/1,564（24.7%）在禁区，横向组89/1,923（4.6%）。这与后续禁区起脚占比81.2% vs57.2%、每脚xG0.149 vs0.107相互支持：<strong>更直接的纵深供给可能提高机会位置质量，同时承担更多传递中断风险</strong>。供球端点只表示传球记录的去向；不等同实际接收。接收未知的202个向前、111个横向样本均保留。</p>
<p>上述是机制一致性证据；尚未完成“首传→接收/推进→起脚”的正式因果中介分解，不能断言质量差全部来自纵深供给。</p>
</section>
<section><h2>3. 15秒与20秒：把反击代价放到同一计时窗</h2>"""
    + tab(["时钟窗/秒", "完整观察", "本方NPxG差/100", "对方NPxG差/100", "净NPxG差/100"], fixedrows)
    + """<img src="adjusted_xg_differences.png" alt="统一起点调整后的xG差及整场bootstrap范围"><p>对方机会很稀疏，两个对方NPxG差区间均跨0；目前无法证实向前供给增加或减少反击代价。净值正向主要由本方机会质量差驱动。短时窗不代表进攻的全部失球代价。</p>
<p>15秒完整3,407：横向1,891、向前1,516；14例半场尾不足，66例视频缺口。20秒完整3,335：横向1,855、向前1,480；22例半场尾不足，130例缺口。未知不补0。不同初始动作的缺口比例不完全相同，完整观察选择仍需披露。窗口可能相互重叠，同一射门可进入多个决策窗；不能将逐窗xG相加当全季球队总xG。</p>
</section>
<section><h2>4. 不是靠模型“把差异调整出来”</h2><p>原始两组起点条件已较接近：最大|SMD|0.117。预声明的倾向重叠权重后最大|SMD|0.0029，全部3,487例在[0.10,0.90]支持区间内，横向/向前ESS为1,848/1,522。15秒与20秒完整子样本最大|SMD|分别0.012、0.024。200次整场重抽均重新拟合倾向。所有6,974个原始锚压力/防守距离字段核对通过，3,487个自然窗xG与独立射门登记汇总一致。</p>
<p>仅改变倾向模型仍可能遗漏关键环境：接应跑动、真实可选线路、所有防守人、身体朝向、执行者能力和教练指令。模型只能平衡已记录条件。</p>
</section>
<section><h2>5. 预测增量检验：方向有多少额外信息？</h2>"""
    + tab(
        ["5折按比赛CV", "Brier↓", "Log loss↓", "AUC↑"],
        [
            [
                label,
                f"{cv[key]['Brier']:.6f}",
                f"{cv[key]['log_loss']:.6f}",
                f"{cv[key]['AUC']:.4f}",
            ]
            for label, key in [
                ("仅初始情境", "context_only"),
                ("初始情境＋首传方向", "context_plus_initial_direction"),
            ]
        ],
    )
    + """<p>单个首传方向几乎没有增加“是否射门”的跨比赛预测能力。这与质量分解一致：该动作更可能关联起脚质量取舍，不能单独充当进攻好坏的完整标签。分类输入全部来自初始决策时点，未把完整episode行为喂给同窗口结果预测。</p>
</section>
<section><h2>6. 足球诊断应怎样使用</h2><p><strong>可提出的判断：</strong>在本赛季这类可比的前场首次地传入口中，向前首传伴随较高的短窗机会质量和净NPxG；横向首传伴随较多起脚，但其中更大比例来自禁区外。一个只以射门次数评价进攻的报告，会低估两类方式的质量取舍。</p>
<p><strong>最可能的机制：</strong>向前选择更常尝试禁区纵深，成功推进后留下更近球门的起脚位置；横向选择保留更多外围续攻与起脚。真实可选线路、接应质量、传球难度和对手形态仍可能共同驱动选法与结果。</p>
<p><strong>下一层球队评估：</strong>球队在具备相似纵深机会的情境中是否过少利用？其向前供给后的禁区处理与起脚转化是否低于可比球队？只有分组内有足够共同支持和样本，才做球队差值；当前联赛关联不能直接推给某队，也不能推出“多向前即可提高胜率”。</p>
<p class="note">要把条件差解释为战术因果效应，必须假定两种动作当时都实际可用、重要共同原因已被记录并控制，且动作定义与窗口一致。现有数据尚不能检验其中关键假定。因此报告给出的是<strong>因果导向的观测评估原型</strong>，不是已经识别的战术因果效果；这条边界与主动给出最可能足球解释并不矛盾。</p>
</section>
<section><h2>结果与复现</h2><p><a href="protocol.json">主原型预声明</a> · <a href="results.json">完整主结果</a> · <a href="fixed_horizon_protocol.json">固定窗追加预声明</a> · <a href="fixed_horizon_results.json">固定窗结果与质量分解</a> · <a href="run_decision_pilot.py">主代码</a> · <a href="fixed_horizon_sensitivity.py">固定窗代码</a> · <a href="covariate_balance.csv">逐特征平衡</a></p>
<p class="small">结果全部为2026-11-26事后探索；未修改Group原冻结资产。xG使用供应商的pre-shot xG，不是本项目新训练模型。区间为200次整场重采样的描述性不确定性估计，尚未经独立程序端到端复核。</p>
</section>
</html>"""
)
(P / "统一起点结果关联原型.html").write_text(body)
manifest = {
    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
    for p in P.iterdir()
    if p.is_file() and p.name not in ["artifact_manifest.json", "screening_cache.json"]
}
(P / "artifact_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
print("report", P / "统一起点结果关联原型.html")
