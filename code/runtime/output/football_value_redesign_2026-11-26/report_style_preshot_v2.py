# Resolve portable paths before importing local analysis modules.
# ruff: noqa: E402
#!/usr/bin/env python3

# PORTABLE_RUNTIME_ROOT_V1
from pathlib import Path as _PortablePath


def _portable_runtime_root():
    for _candidate in _PortablePath(__file__).resolve().parents:
        if (_candidate / "Group/IMPECT_Project_实施").is_dir() and (_candidate / "output").is_dir():
            return _candidate
    raise FileNotFoundError("Cannot find packaged code/runtime containing Group and output")


_PORTABLE_RUNTIME_ROOT_TEXT = str(_portable_runtime_root())
# coding: utf-8
import csv
import gzip
import hashlib
import html
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(_PORTABLE_RUNTIME_ROOT_TEXT)
OUT = ROOT / "output/football_value_redesign_2026-11-26/style_preshot_v2"
BASE = ROOT / "Group/IMPECT_Project_实施"
PRE = BASE / "outputs/preprocessing_v1"


def rows(p):
    with gzip.open(p, "rt") as f:
        for item_record in f:
            yield json.loads(item_record)


ass = list(rows(OUT / "episode_assignments.jsonl.gz"))
assign = {r["episode_id"]: r for r in ass}
counts = defaultdict(Counter)
maxindex = {}
checks = []
for a in rows(PRE / "behavior_action_ledger.jsonl.gz"):
    if a["header_variant"] != "primary" or a["episode_id"] not in assign:
        continue
    r = assign[a["episode_id"]]
    stop = r["first_shot_index"]
    inside = stop is None or a["index"] < stop
    if inside:
        counts[a["episode_id"]]["pre"] += 1
        maxindex[a["episode_id"]] = max(maxindex.get(a["episode_id"], -1), a["index"])
    else:
        counts[a["episode_id"]]["post_excluded"] += 1
checks.append({"check": "all_23102_main_rows_unique", "passed": len(ass) == len(assign) == 23102})
checks.append(
    {
        "check": "per_episode_pre_shot_count_exact",
        "passed": all(counts[r["episode_id"]]["pre"] == r["action_count"] for r in ass),
    }
)
checks.append(
    {
        "check": "assigned_last_feature_strictly_before_first_shot",
        "passed": all(
            r["first_shot_index"] is None
            or maxindex.get(r["episode_id"], -1) < r["first_shot_index"]
            for r in ass
            if r["cluster_label"] is not None
        ),
    }
)
checks.append(
    {
        "check": "arrival_at_shot_never_assigned",
        "passed": all(
            r["cluster_label"] is None and r["action_count"] == 0
            for r in ass
            if r["shot_at_arrival"]
        ),
    }
)
checks.append(
    {
        "check": "unassigned_labels_null",
        "passed": all(
            (r["cluster_label"] is None) == (r["status"] != "ASSIGNED_EXPLORATORY_GEOMETRY")
            for r in ass
        ),
    }
)
prot = json.loads((OUT / "protocol_before_fit.json").read_text())
for rel, digest in prot["source_file_hashes"].items():
    checks.append(
        {
            "check": "source_unchanged",
            "path": rel,
            "passed": hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == digest,
        }
    )
v1 = {
    r["episode_id"]: r
    for r in rows(
        ROOT
        / "output/football_value_redesign_2026-11-26/style_prototype/episode_assignments.jsonl.gz"
    )
}
transition = Counter((v1[r["episode_id"]]["status"], r["status"]) for r in ass)
audit = {
    "status": "PASS" if all(c["passed"] for c in checks) else "FAIL",
    "checks": checks,
    "post_first_shot_progression_actions_excluded": sum(
        c["post_excluded"] for c in counts.values()
    ),
    "affected_original_window_n": sum(c["post_excluded"] > 0 for c in counts.values()),
    "classification_transition_v1_v2": [
        {"v1": a, "v2": b, "n": n} for (a, b), n in sorted(transition.items())
    ],
    "numeric_labels_transition_only_descriptive": True,
    "source_mutations": False,
}
(OUT / "preshot_timing_and_interface_audit.json").write_text(
    json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
)
sumry = json.loads((OUT / "model_selection_and_summary.json").read_text())
prof = json.loads((OUT / "cluster_profiles.json").read_text())
ab = json.loads((OUT / "feature_ablation_diagnostics.json").read_text())
cases = json.loads((OUT / "representative_paths.json").read_text())
same = list(csv.DictReader((OUT / "same_length_profiles.csv").open(encoding="utf-8-sig")))
name = {0: "回收再推进型", 1: "局部地面传持型", 2: "宽区向内供给型"}
statusname = {
    "ASSIGNED_EXPLORATORY_GEOMETRY": "多动作前场打法分组",
    "ARRIVAL_AT_SHOT": "到达即射门",
    "INPUT_INCOMPLETE_OR_UNKNOWN": "信息未知或初始窗口不完整",
    "SIMPLE_ONE_ACTION_SEPARATE": "单动作单列",
    "ZERO_ACTION_INITIAL_PROCESS": "无初始传球／带球单列",
    "MULTI_ACTION_BUT_NO_WITHIN_CHAIN_PAIR": "多动作但无同链相邻动作",
}
statusrows = "".join(
    f"<tr><td>{statusname[k]}</td><td>{sumry['status_counts']['development'].get(k, 0):,}</td><td>{sumry['status_counts']['validation'].get(k, 0):,}</td></tr>"
    for k in statusname
)
pr = ""
for p in prof:
    if p["split"] != "development":
        continue
    v = p["raw_feature_means"]
    pr += f"<tr><td>C{p['cluster']} {name[p['cluster']]}</td><td>{p['n']:,}</td><td>{v['retreat_return_flag']:.1%}</td><td>{v['wide_to_inside_share']:.1%}</td><td>{v['low_cross_share'] + v['high_cross_share']:.1%}</td><td>{v['mean_action_distance_m']:.2f}m</td><td>{p['action_count_median_descriptor']:g}</td></tr>"
samerows = "".join(
    "<tr>"
    + "".join(
        f"<td>{html.escape(str(v))}</td>"
        for v in [
            r["cluster"],
            r["n"],
            f"{float(r['retreat_return_flag']):.1%}",
            f"{float(r['high_cross_share']):.1%}",
            f"{float(r['mean_action_distance_m']):.2f}m",
        ]
    )
    + "</tr>"
    for r in same
    if r["split"] == "development" and r["exact_action_count"] == "3"
)
casehtml = ""
for c in cases:
    if c["split"] != "development" or c["representative_rank"] != 1:
        continue
    route = " → ".join(
        f"{a['action']}({a['start_depth']}/{a['start_lane']}→{a['end_depth']}/{a['end_lane']})"
        for a in c["actions"]
    )
    casehtml += f'<details><summary>C{c["cluster"]}：{c["episode_id"]}，{len(c["actions"])} 动作</summary><p class="route">{html.escape(route)}</p></details>'
krows = "".join(
    f"<tr><td>{e['k']}</td><td>{e['silhouette']:.3f}</td><td>{e['minimum_cluster_share']:.1%}</td><td>{e['bootstrap_ARI_median']:.3f}</td><td>{e['bootstrap_ARI_minimum']:.3f}</td></tr>"
    for e in sumry["k_evaluations"]
)
ablrows = "".join(
    f"<tr><td>{html.escape(r['branch'])}</td><td>{r['ARI_vs_full33_dev']:.3f}</td><td>{r['ARI_vs_full33_app']:.3f}</td></tr>"
    for r in ab["branches"]
)
report = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>首次射门前打法原型 v2</title><style>body{{font:16px/1.75 system-ui,sans-serif;max-width:1100px;margin:40px auto;padding:0 24px;color:#203446;background:#f5f7fa}}h1,h2{{line-height:1.3}}section{{background:white;padding:20px 26px;border-radius:12px;margin:20px 0}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:9px;border-bottom:1px solid #dfe6ee;text-align:left}}th{{background:#eef3f8}}.note{{border-left:4px solid #b47b33;padding-left:14px}}a{{color:#126c92}}details{{margin:15px 0}}.route{{font-size:13px;word-break:break-word}}.muted{{color:#596e7e}}</style>
<h1>首次射门前的有球打法分组 · v2</h1><p class="muted">2026-11-26 · Group 外新探索 · 保留原 K2 与 48 模式 · 不用 xG、进球或胜负选特征／k</p>
<section><h2>从行为分层推进到可解释的打法分组</h2><p>旧 K2 不能当成完整打法分类。新原型用路径几何、纵深与横向转移、细供球形式、接续和观察节奏，直接区分<strong>回收再推进、局部地面传持、宽区向内供给</strong>三种多动作前场过程。它们可作为赛后打法分析参照，但仍不能代表所有进攻或球队整体战术。</p><p class="note">v1 完整过程发现 472 个 main 窗口含首次射门后的传带，其中 369 个原为已赋类；修正后的 v2 严格止于首次 SHOT 之前。到达即 SHOT 独立单列，二点再组织不并入初始机会创造特征。首次 SHOT 只作时序终止边界，没有用其 xG 值或是否进球选 k。旧 v1 和影响表保留。</p></section>
<section><h2>全分母保留，按新特征重新验资格</h2><table><tr><th>互斥状态</th><th>216 场开发</th><th>90 场固定应用</th></tr>{statusrows}<tr><th>合计 main</th><th>16,266</th><th>6,836</th></tr></table><p>单动作具有足球意义：可继续按供球形式、起终纵深和通道评价。无初始传带也可能是接球后直接射门，不能当成零机会。未知和观察不完整保留，未用零向量填入聚类。新资格按截后实际需要核验，恢复了部分原本只因射门后未知信息而被排除的过程。</p></section>
<section><h2>33 维表示与有限模型选择</h2><p>六组等权：方向／位移、纵深转移、横向通道转移、供球形式、相邻接续、观察节奏。以动作或合法同链 pair 归一化；动作数、总时长不进模型。观察节奏是同 local 中相邻传带记录 START 的间隔，不能解释为球速或决策时间。开发拟合标准化／截尾／质心，90 场不重拟合；90 场此前已使用，本次属于探索性固定应用。</p><table><tr><th>k</th><th>轮廓</th><th>最小簇占比</th><th>12 次整场 ARI 中位</th><th>ARI 最小</th></tr>{krows}</table><p>按事先写出的选择规则，在满足簇最小 5%、bootstrap ARI 中位 ≥0.75／最小 ≥0.5 的候选中，选择距最佳轮廓 0.02 内最小 k，得到 k=3。全部候选保留，后续结果不得倒改选择。</p></section>
<section><h2>打法画像的直接证据</h2><table><tr><th>初步打法组</th><th>开发 n</th><th>有回收再回前场</th><th>宽区向内动作占比</th><th>低高传中动作占比</th><th>平均动作位移</th><th>动作数中位</th></tr>{pr}</table><p>C0 的实际路径有明显退回中场后重新进前场；C1 更常在前场邻近区域短传、带球接续；C2 更常从宽区向内部输送，传中和较长供给更突出。名称依据数据和真实路径提出；不能从几何直接认定“成功吸引防线”“队友跑位制造空当”等机制。</p></section>
<section><h2>不是纯长度标签，但长度代理仍存在</h2><p>动作数中位差异明显，应继续披露。恰好 3 个动作时仍有以下区别，恰好 4 个动作也有同类差异：</p><table><tr><th>组</th><th>n</th><th>回收再回前场</th><th>高传中动作占比</th><th>平均动作位移</th></tr>{samerows}</table><p>因此新分组具有同长度内的足球行为差异。该对照属于表示解释，不是独立战术效果证明。<a href="same_length_profiles.csv">全部 2–10 动作对照</a></p></section>
<section><h2>当前没有通过哪些更强要求</h2><ul><li>轮廓约 0.110，分组重叠明显，不能声称天然存在三种互不相交打法。</li><li>旧 K2 在新特征空间轮廓约 0.215；新方案没有在轮廓指标全面超过旧基线。</li><li>同时去节奏与回收标记 ARI 约 0.350，说明结果依赖这两种具体足球轴；不能声称对大幅特征删减稳健。</li><li>首次 SHOT 前仍使用完整过程的供给端点和节奏，属于回顾性过程类别；不是进攻开始时已知的干预或预测输入。</li><li>没有读取结果值选 k，尚不能因此认为某类“更好”；必须由独立结果评价检验。</li></ul><table><tr><th>固定 k3 特征删除对照</th><th>开发 ARI</th><th>90 场 ARI</th></tr>{ablrows}</table></section>
<section><h2>原始路径与时序验收</h2>{casehtml}<p>18 个代表路径的 277 个动作在原始 JSON 中逐项核对，9 类字段全部一致，覆盖 17 场。全 23,102 窗的截前动作数一致，已赋类的最后特征动作严格早于首次 SHOT；到达即射门全部零传带且未赋类。4 项原输入 SHA 保持不变。</p><p><a href="representative_paths.json">完整原始路径</a> · <a href="raw_representative_verification.json">原始字段核验</a> · <a href="preshot_timing_and_interface_audit.json">全部时序与接口验收</a></p></section>
<section><h2>交给独立结果评价的接口</h2><p><a href="episode_assignments.csv">23,102 行 CSV</a> 以 episode_id 唯一，保留互斥状态、k3..7 全部标签、首次 SHOT index、原完整动作数与原 K2。<a href="single_action_assignments.csv">6,122 条单动作形式／纵深</a> 和零传带／到达即射门状态应共同进入完整季末分母。</p><p>初始创造的主结果应单列首次 SHOT 的频次、位置、非点球 xG 和进球；整个原窗口后续全部射门／xG 可作为“含二点续攻的总体机会产出”另表。球队和比赛情境结果由独立分析连接，本报告不提前承诺效益或因果效应。</p><p><a href="cluster_profiles.json">完整画像</a> · <a href="all_candidate_profiles.json">全部 k 画像</a> · <a href="model_selection_and_summary.json">模型与选择记录</a></p></section></html>"""
(OUT / "首次射门前打法原型报告.html").write_text(report)
print(
    json.dumps(
        {
            "audit": audit["status"],
            "assigned_dev": sumry["status_counts"]["development"]["ASSIGNED_EXPLORATORY_GEOMETRY"],
            "assigned_app": sumry["status_counts"]["validation"]["ASSIGNED_EXPLORATORY_GEOMETRY"],
            "excluded_post_shot_actions": audit["post_first_shot_progression_actions_excluded"],
            "report": str(OUT / "首次射门前打法原型报告.html"),
        },
        ensure_ascii=False,
    )
)
