"""Independently check saved OOF estimates and render a human-readable brief.

This script does not refit models or choose results.
"""

from pathlib import Path
from collections import Counter, defaultdict
import gzip
import json
import csv
import html
import numpy as np

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / "decision_pilot/fixed_all_initial_anchors"


def jl(p):
    with gzip.open(p, "rt") as f:
        return [json.loads(x) for x in f]


anchors = jl(SOURCE / "initial_anchor_ledger.jsonl.gz")
fixed = jl(SOURCE / "fixed_horizon_ledger.jsonl.gz")
ledger = jl(OUT / "crossfitted_episode_ledger.jsonl.gz")
rows = json.loads((OUT / "all_subgroup_effects.json").read_text())
results = json.loads((OUT / "results.json").read_text())
checks = []


def check(name, ok, detail):
    checks.append({"check": name, "pass": bool(ok), "detail": detail})
    assert ok, (name, detail)


check(
    "all_anchor_ids_unique",
    len(anchors) == 3531 == len({x["episode_id"] for x in anchors}),
    len(anchors),
)
check(
    "full_subgroup_grid",
    len(rows) == 116,
    dict(Counter((x["horizon_seconds"], x["outcome"]) for x in rows).items()).__str__(),
)
check(
    "all_subgroup_keys_unique",
    len(rows) == len({(x["horizon_seconds"], x["outcome"], x["family"], x["code"]) for x in rows}),
    116,
)
for horizon in (20, 15):
    hs = [x for x in ledger if x["horizon_seconds"] == horizon]
    fs = {
        x["episode_id"]: x
        for x in fixed
        if x["horizon_seconds"] == horizon and x["observation_complete"]
    }
    check(
        f"{horizon}s_observation_denominator",
        len(hs) == len(fs) == len({x["episode_id"] for x in hs}),
        len(hs),
    )
    check(f"{horizon}s_complete_id_set", set(fs) == {x["episode_id"] for x in hs}, len(fs))
    bymatch = defaultdict(set)
    for x in hs:
        bymatch[x["match_id"]].add(x["fold"])
    check(
        f"{horizon}s_no_match_crossfold", all(len(x) == 1 for x in bymatch.values()), len(bymatch)
    )
    for x in hs:
        source = fs[x["episode_id"]]
        e = x["propensity_oof"]
        z = x["treatment"]
        assert x["common_support"] == (0.1 <= e <= 0.9)
        for outcome in ("own_nonpenalty_xg", "net_nonpenalty_xg"):
            y = x[outcome]
            m0 = x[outcome + "_m0_oof"]
            m1 = x[outcome + "_m1_oof"]
            assert abs(y - source[outcome]) < 1e-12
            assert (
                abs(
                    x[outcome + "_AIPW_score"]
                    - (m1 - m0 + z / e * (y - m1) - (1 - z) / (1 - e) * (y - m0))
                )
                < 1e-12
            )
    check(f"{horizon}s_ledger_score_and_source_identity", True, len(hs))
    kept = [x for x in hs if x["common_support"]]
    matches = np.unique([x["match_id"] for x in hs])
    mi = np.searchsorted(matches, [x["match_id"] for x in kept])
    rng = np.random.default_rng(2026112613)
    mult = np.stack(
        [
            np.bincount(rng.integers(0, len(matches), len(matches)), minlength=len(matches))
            for _ in range(1000)
        ]
    )
    sw = mult[:, mi]
    for outcome in ("own_nonpenalty_xg", "net_nonpenalty_xg"):
        s = np.array([x[outcome + "_AIPW_score"] for x in kept])
        actual = results["horizons"][str(horizon)]["outcomes"][outcome]
        point = 100 * s.mean()
        draw = 100 * (sw @ s) / sw.sum(axis=1)
        ci = np.quantile(draw, [0.025, 0.975])
        check(
            f"{horizon}s_{outcome}_point_and_bootstrap",
            abs(point - actual["AIPW_ATE_per100"]) < 1e-10
            and np.allclose(ci, actual["score_bootstrap_95_CI_per100"], atol=1e-10),
            {"point_per100": point, "CI": ci.tolist()},
        )
    teamrows = [
        x
        for x in rows
        if x["horizon_seconds"] == horizon
        and x["outcome"] == "net_nonpenalty_xg"
        and x["family"] == "team"
    ]
    check(
        f"{horizon}s_all18teams",
        len(teamrows) == 18
        and sum(x["n_complete_before_support"] for x in teamrows) == len(hs)
        and sum(x["n_common_support"] for x in teamrows) == len(kept),
        {
            "before": sum(x["n_complete_before_support"] for x in teamrows),
            "after": sum(x["n_common_support"] for x in teamrows),
        },
    )

json.dumps(rows, allow_nan=False)
check("finite_json_serialization", True, "all subgroup rows serialize with allow_nan=False")
audit = {
    "status": "PASS",
    "checks": checks,
    "all_passed": all(x["pass"] for x in checks),
    "does_not_check": "independent audit of saved values and grouping, not proof of causal identification or full nuisance refitting",
}
(OUT / "independent_audit.json").write_text(
    json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
)

# Direct post hoc exploratory lane contrast; the same whole-match draws as above.
# No refitting, subgroup reselection or window selection occurs here.
lane_contrasts = []
for horizon in (20, 15):
    hs = [x for x in ledger if x["horizon_seconds"] == horizon]
    matches = np.unique([x["match_id"] for x in hs])
    kept = [x for x in hs if x["common_support"]]
    mi = np.searchsorted(matches, [x["match_id"] for x in kept])
    rng = np.random.default_rng(2026112613)
    mult = np.stack(
        [
            np.bincount(rng.integers(0, len(matches), len(matches)), minlength=len(matches))
            for _ in range(1000)
        ]
    )
    sw = mult[:, mi]
    scores = np.array([x["net_nonpenalty_xg_AIPW_score"] for x in kept])
    parts = {}
    for lane in ("INNER", "WING"):
        mask = np.array([x["lane_group"] == lane for x in kept])
        denom = sw[:, mask].sum(axis=1)
        draws = 100 * (sw[:, mask] @ scores[mask]) / denom
        local = next(
            x
            for x in rows
            if x["horizon_seconds"] == horizon
            and x["outcome"] == "net_nonpenalty_xg"
            and x["family"] == "lane"
            and x["code"] == lane
        )
        parts[lane] = {
            "n": int(mask.sum()),
            "point_per100": float(100 * scores[mask].mean()),
            "IPW_local_max_abs_SMD": local["IPW_local_max_abs_SMD"],
            "draws": draws,
        }
    draws = parts["INNER"]["draws"] - parts["WING"]["draws"]
    ci = np.quantile(draws, [0.025, 0.975])
    lane_contrasts.append(
        {
            "horizon_seconds": horizon,
            "outcome": "net_nonpenalty_xg",
            "contrast": "INNER AIPW effect minus WING AIPW effect",
            "point_difference_per100": parts["INNER"]["point_per100"]
            - parts["WING"]["point_per100"],
            "95_CI_per100": ci.tolist(),
            "valid_score_bootstrap": int(np.isfinite(draws).sum()),
            "components": {
                k: {q: v for q, v in p.items() if q != "draws"} for k, p in parts.items()
            },
        }
    )
contrast_record = {
    "status": "post hoc exploratory contrast added after marginal lane estimates were inspected",
    "method": "same 1000 whole-match multiplicity draws for both lane effects; INNER-minus-WING calculated within every draw",
    "seed": 2026112613,
    "nuisance_refit": False,
    "uncertainty_limit": "fixed-OOF-score bootstrap, no nuisance-refit or model-selection uncertainty",
    "interpretation": "direct difference in adjusted lane estimates; residual local measured imbalance prevents a validated causal heterogeneity claim",
    "results": lane_contrasts,
}
(OUT / "lane_effect_contrast.json").write_text(
    json.dumps(contrast_record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
)


def table(cols, data):
    return (
        "<table><thead><tr>"
        + "".join("<th>" + html.escape(c) + "</th>" for c in cols)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join("<td>" + html.escape(str(v)) + "</td>" for v in r) + "</tr>"
            for r in data
        )
        + "</tbody></table>"
    )


def f(v):
    return f"{v:.3f}"


def rowview(x):
    return [
        x["label"],
        x["n_common_support"],
        f(x["AIPW_ATE_per100"]),
        f"[{f(x['CI_low_per100'])}, {f(x['CI_high_per100'])}]",
        f(x["IPW_local_max_abs_SMD"]),
    ]


main = [x for x in rows if x["horizon_seconds"] == 20 and x["outcome"] == "net_nonpenalty_xg"]
overall = [x for x in rows if x["family"] == "overall"]
pred = list(csv.DictReader((OUT / "prediction_baseline_comparison.csv").open()))
body = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>初始动作与固定时窗：球队情境比较</title><style>
body{font:16px/1.65 system-ui,sans-serif;max-width:1150px;margin:32px auto;padding:0 24px;color:#162536;background:#f8fafc}h1{font-size:30px}h2{margin-top:36px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;background:white;font-size:14px}td,th{border:1px solid #dbe2e8;padding:8px;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#e6eef4}.note{border-left:4px solid #d99526;padding:12px 18px;background:#fff6df}.good{background:#eaf4ed;padding:12px 18px}code{font-size:13px}p{max-width:1000px}</style>
<h1>同一起点的动作选择，之后20秒发生什么？</h1>
<p>德甲2023/24，3531个可识别的11对11前场首个地面传球决策。比较首传向前与横向，未按接收成功、自然过程完整性或之后是否射门选样。结果是固定时窗内本方非点球xG，以及本方减对方的净非点球xG。主窗20秒，15秒始终并列报告。</p>
<div class="note"><strong>这次分析比模式频率更接近动作评价，但没有完成球队局部因果验证。</strong> 全局加权平衡很好，球队局部仍有明显已测不平衡；18队局部区间均跨0。不能把总体正向差异兑现成“某队改向前就能增加多少xG”。</div>
<h2>1. 总体：结果关联经调整后仍保留，时窗结论一致</h2>"""
body += table(
    [
        "时窗",
        "结果",
        "n共同支持",
        "AIPW差/100初始决策",
        "95%比赛得分bootstrap区间",
        "同目标IPW差/100",
    ],
    [
        [
            x["horizon_seconds"],
            x["outcome"],
            x["n_common_support"],
            f(x["AIPW_ATE_per100"]),
            f"[{f(x['CI_low_per100'])}, {f(x['CI_high_per100'])}]",
            f(x["IPW_Hajek_ATE_per100"]),
        ]
        for x in overall
    ],
)
body += """<p>20秒3354个可观察窗口，1例倾向值低于.10而剔除，保留3353例、304场；15秒3430例全部保留。未知结果没有补零。20秒净差点估计+0.726/100，区间下界仅+0.079/100；约0.079/100的未测系统偏差就足以使下界碰到0。此数字是简单加性偏差量级，不是正式隐藏混杂鲁棒性证明。</p>
<p>5折按整场划分，全部转换与模型只在训练折拟合；使用logistic倾向值、按动作分开的HGB结果模型和AIPW。IPW与AIPW在同一保留人群比较；原overlap基线目标为ATO，与这里ATE不同，不能把数值差当算法胜负。</p>
<h2>2. 足球情境：内侧起点是复核重点，边路是反证</h2>"""
body += table(
    ["预定义情境", "n", "净AIPW差/100", "95%区间", "局部IPW最大|SMD|"],
    [rowview(x) for x in main if x["family"] not in ("team", "overall")],
)
body += """<p>中心及半空间起点20秒差+1.338/100，15秒+1.186/100；边路起点20秒−0.081/100，15秒−0.042/100，区间均跨0。合理的技术复核问题是：内侧已有前向接应时，推进传球是否更容易接到能起脚的位置；边路同样向前是否只沿线推进、没有改善最终射门。这里没有把“一个子组显著、另一个不显著”当成已证明组间效应不同，也没有按正向结果重选情境。</p>
<p>上述情境是边际切片，不是把球队、位置、压力、比分全部联合匹配的格子。多数局部最大|SMD|仍高于.10，不能宣称局部已经公平可比。所有29个组均完整留存，未按xG挑赢家；子组区间未做多重比较调整，属于探索线索。</p>
<h2>3. 18队完整报告：不把点估计排成训练收益榜</h2>"""
contrast_html = (
    "<p><strong>新增直接差异检验（后续探索）：</strong>同一1000次整场重抽中，逐次计算内侧向前−横向效应减去边路向前−横向效应。"
    + "；".join(
        f"{x['horizon_seconds']}秒差{f(x['point_difference_per100'])}/100，95%区间[{f(x['95_CI_per100'][0])}, {f(x['95_CI_per100'][1])}]"
        for x in lane_contrasts
    )
    + "。两个时窗均完整保留，未重新训练；该直接contrast比比较两组各自显著性更合适，但局部最大|SMD|仍有残余，不能把它写成已验证的因果异质性。</p>"
)
body = body.replace(
    "<h2>3. 18队完整报告：不把点估计排成训练收益榜</h2>",
    contrast_html + "<h2>3. 18队完整报告：不把点估计排成训练收益榜</h2>",
)
body += table(
    ["球队", "n", "净AIPW差/100", "95%区间", "局部IPW最大|SMD|"],
    [rowview(x) for x in main if x["family"] == "team"],
)
body += """<p>勒沃库森267例：+2.394/100，区间[−0.610, 5.543]，局部最大|SMD|.391；海登海姆145例：+0.029/100，区间[−2.418, 2.202]，局部最大|SMD|.503。现有证据支持把两队作为有差别的技术复核对象，尚不支持说勒沃“向前就更好”或海登“向前无效”。</p>
<p>球队问题应与赛季分解连接：先看同类过程的入口量、转射门率、单脚质量和进球转化，再定位向前首传是否发生在更能被利用的内侧条件。训练指标可以记录内侧前向供给后的深区接球、禁区脚射、每100入口NPxG及20秒净NPxG；目前不应给出人为规定的向前传比例目标。</p>
<h2>4. 基线与高级模型：复杂度没有带来更高预测解释力</h2>"""
body += table(
    ["时窗", "结果", "模型", "MSE", "MAE", "R²"],
    [
        [
            x["horizon_seconds"],
            x["outcome"],
            x["model"],
            f(float(x["MSE"])),
            f(float(x["MAE"])),
            f(float(x["R2"])),
        ]
        for x in pred
    ],
)
body += """<p>20秒净xG：Ridge R² .00805，HGB .00278；HGB的MAE稍低，但MSE和R²均差于Ridge。复杂结果模型并未让单次机会变得可预测。AIPW是结合倾向与结果模型的估计程序，不能用上述预测误差证明因果有效性，也不能说高级模型显著超过基线。</p>
<h2>5. 训练用法、机制及反证</h2>
<p><strong>可检验训练问题：</strong>在中路/半空间前场持球、有可执行前向接应时，提高接球人下一步向禁区组织的衔接质量。评估用同类起点的深区确认接球、禁区脚射/100入口和固定20秒净NPxG，而非只统计向前传球次数。是否有可执行接应、接球人朝向和防线结构仍需视频核验。</p>
<p><strong>机制假说：</strong>内侧向前供给可能缩短到禁区的路径并提高单脚质量；<strong>反证：</strong>边路向前没有同样正向证据，海登海姆局部差异不稳定；若视频显示无可执行前向线路、同起点下被迫传球，或向前样本由特定球员能力驱动，就不能归因于方向选择本身。</p>
<p>1000次整场重抽样仅对固定OOF分数加比赛重数，未重拟合nuisance，也不覆盖模型选择不确定性。90场此前已使用；本扩展属于事后探索，不是新增未触碰验证集。正结果门槛用于结果稀疏/精度审计，不等同于治疗positivity。</p>
<div class="good">独立复算通过：窗口可观察分母、全18队守恒、比赛不跨折、存储结果一致、AIPW逐例公式、总体点估计和1000次区间均可重现。详见 independent_audit.json；代码 run_team_context.py，完整数值 all_subgroup_effects.csv。</div></html>"""
(OUT / "brief.html").write_text(body)
print(
    json.dumps(
        {"audit": "PASS", "n_checks": len(checks), "brief": str(OUT / "brief.html")},
        ensure_ascii=False,
    )
)
