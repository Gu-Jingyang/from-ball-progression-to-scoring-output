# -*- coding: utf-8 -*-
from pathlib import Path
import json
import hashlib
import re
import gzip
import collections

P = Path(__file__).resolve().parent
r = json.load(open(P / "fixed_horizon_results.json"))
c = json.load(open(P / "old_new_comparison.json"))
co = json.load(open(P / "initial_cohort_audit.json"))


def tab(head, rows):
    return (
        "<table><thead><tr>"
        + "".join("<th>" + str(x) + "</th>" for x in head)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join("<td>" + str(x) + "</td>" for x in row) + "</tr>" for row in rows
        )
        + "</tbody></table>"
    )


rows = []
cover = []
for H in ("15", "20"):
    for label, key in [
        ("初版：原自然窗完整入口", "old"),
        ("修正：全部可识别入口", "all_initial_anchors"),
    ]:
        h = c["horizons"][H][key]
        d = h["overlap_weighted"]["difference_FORWARD_minus_LATERAL"]
        ci = h["bootstrap"]
        ess = h["overlap_weighted"]["ESS_LATERAL_FORWARD"]
        n = h["overlap_weighted"]["n_LATERAL_FORWARD"]
        rows.append(
            [
                H,
                label,
                sum(n),
                f"{d['own_nonpenalty_xg'] * 100:+.3f}",
                f"{d['opponent_nonpenalty_xg'] * 100:+.3f}",
                f"{d['net_nonpenalty_xg'] * 100:+.3f} [{ci['net_nonpenalty_xg'][0] * 100:+.3f},{ci['net_nonpenalty_xg'][1] * 100:+.3f}]",
                f"{ess[0]:.0f}/{ess[1]:.0f}",
                f"{h['max_abs_SMD']:.4f}",
            ]
        )
    for d in ("LATERAL", "FORWARD"):
        ob = r["horizons"][H]["observability"][d]
        cover.append(
            [
                H,
                d,
                ob.get("COMPLETE", 0),
                ob.get("HALF_TAIL_INSUFFICIENT", 0),
                ob.get("VIDEO_GAP_INTERSECTS", 0),
            ]
        )
body = (
    """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>固定时钟窗入口选择修正</title><style>body{font-family:system-ui,-apple-system,sans-serif;background:#eef3f7;color:#203044;max-width:1180px;margin:36px auto;padding:0 24px;line-height:1.8}section{background:white;border-radius:14px;margin:20px 0;padding:24px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{text-align:left;padding:9px;border-bottom:1px solid #dce4eb}th{background:#edf4f7}.note{background:#fff2d6;padding:16px}a{color:#166c98}</style>
<h1>固定时钟窗入口选择修正</h1><p>2026-11-26 · 必要敏感性 · 初版与修正并列保留</p>
<section><h2>为什么要修正</h2><p>初版固定15/20秒分析从原自然episode完整的3,487例起步。这继承了动作之后的自然窗可观察性选择：某回合后面在更晚位置出现缺口，原自然窗不完整，但此前15秒仍可能完整。</p><p>本版只按<strong>初始动作本身可识别</strong>确定入口，纳入原横向25例、向前19例自然窗不完整样本，入口变为<strong>3,531例</strong>。随后只按15/20秒自身的半场尾和视频缺口判断结果是否可观察。未按接收、丢球、死球或后续机会筛选，也未给44例补造自然窗结果。</p></section>
<section><h2>新旧估计与覆盖</h2><p>所有差值均为向前首传减横向首传，每100个初始入口的非点球xG。方括号为200次整场重抽范围，倾向每次重新拟合。ESS顺序为横向／向前。</p>
"""
    + tab(
        ["秒", "入口版本", "可观察样本", "本方差", "对方差", "净差及范围", "ESS", "最大|SMD|"], rows
    )
    + """
<p class="note">15秒恢复23例可观察样本，20秒恢复19例。净NPxG差从+0.823/+0.761变为+0.813/+0.751，变化较小；该修正仍应保留，因为它移除了不必要的自然窗完整性选择。</p></section>
<section><h2>全部3,531个入口的固定窗自身可观察性</h2>
"""
    + tab(["秒", "初始方向", "完整", "半场尾不足", "视频缺口"], cover)
    + """
<p>未知不补0。原3,487例前置条件逐字段与新表相同。新模型沿用相同协变量、L2逻辑倾向、[0.10,0.90]重叠范围和200次整场重抽。只重新拟合新增入口后的倾向，没有增加其他模型、改变时间窗或按效应选结果。</p></section>
<section><h2>解释口径</h2><p>两窗口仍呈现向前首传较高本方和净NPxG的条件观测差；对方NPxG差的不确定范围跨0且样本稀疏。该结果与直接纵深供给提高机会质量的机制相容，不能单独证明因果。</p><p>完整固定窗仍有观测选择：视频缺口比例按动作不同，未观测缺口中的机会不可获知。压力和防守距离是供应商事件时点描述，尚未独立确认均在动作执行之前。真实动作选项、无球跑动与全部防守位置仍缺失。窗口可相互重叠，同一射门可进入多个决策窗，不能逐窗加总作为全季球队xG。</p></section>
<section><h2>文件与代码</h2><p><a href="fixed_horizon_protocol.json">追加协议</a> · <a href="initial_cohort_audit.json">入口审计</a> · <a href="fixed_horizon_results.json">修正完整结果</a> · <a href="old_new_comparison.json">新旧逐项对照</a> · <a href="run_fixed_all_initial_anchors.py">实现代码</a> · <a href="../统一起点结果关联原型.html">保留的初版原型</a></p><p>Group原字典、模型、模式和结果未改；本目录独立保存该敏感性。</p></section></html>"""
)
(P / "固定窗入口选择修正.html").write_text(body)
refs = re.findall(r'(?:href|src)="([^"]+)"', body)
checks = {
    "links": len(refs),
    "missing": [ref for ref in refs if not (P / ref).is_file()],
    "new_initial_anchors": 3531,
    "old_initial_anchors": 3487,
    "old_covariates_unchanged": co["old3487_covariates_unchanged"],
    "natural_completeness_is_filter": r["natural_episode_completeness_used_as_filter"],
}
(P / "report_check.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2))
manifest = {
    q.name: hashlib.sha256(q.read_bytes()).hexdigest()
    for q in P.iterdir()
    if q.is_file() and q.name != "artifact_manifest.json"
}
(P / "artifact_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
print(P / "固定窗入口选择修正.html")
print(checks)
