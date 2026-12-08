#!/usr/bin/env python3
"""Close the boundary audit, preserving all frozen production inputs and history.

Run after the primary, independent count and semantic audits. No segmentation,
feature construction, mining or validation analysis is performed here.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
GROUP = BASE.parent
OUT = BASE / "outputs/boundary_cause_audit_v1"
DOCS = ["IMPECT_Project_研究总纲.md", "当前进度.md", "项目文档/研究日志.md"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def table(headers, rows):
    return "\n".join(
        ["|" + "|".join(headers) + "|", "|" + "|".join("---" for _ in headers) + "|"]
        + ["|" + "|".join(str(x) for x in row) + "|" for row in rows]
    )


def pc(n, d):
    return f"{100 * n / d:.2f}%" if d else "NA"


def previous_history_checks(receipt):
    previous = GROUP / receipt["previous_manifest_path_from_group"]
    assert sha(previous) == receipt["previous_manifest_sha256"]
    granularity = read(previous)
    n = 0
    for entry in granularity["artifacts"]:
        rel = entry["path_from_group"]
        resolved = GROUP / receipt["previous_document_relocations"].get(rel, rel)
        assert sha(resolved) == entry["sha256"], str(resolved)
        n += 1
    km_path = BASE / "outputs/kmeans_development_v1/development_delivery_manifest.json"
    assert sha(km_path) == granularity["previous_kmeans_manifest_sha256"]
    km = read(km_path)
    m = 0
    for entry in km["artifacts"]:
        rel = entry["path_from_group"]
        resolved = GROUP / granularity["previous_document_relocations"].get(rel, rel)
        assert sha(resolved) == entry["sha256"], str(resolved)
        m += 1
    return {
        "previous_granularity_artifacts_verified_with_document_relocations": n,
        "previous_kmeans_artifacts_verified_with_document_relocations": m,
        "previous_kmeans_manifest_sha256": sha(km_path),
    }


def main():
    summary = read(OUT / "boundary_cause_summary.json")
    independent = read(OUT / "independent/independent_boundary_denominators.json")
    semantic = read(OUT / "semantic_review/semantic_review.json")
    receipt = read(OUT / "provenance/previous_delivery_verification.json")
    granularity = read(
        BASE / "outputs/granularity_review_v1/descriptive_token_granularity_audit.json"
    )
    assert summary["error_count"] == independent["error_count"] == 0
    assert not semantic["errors"]
    assert independent["passed"]
    assert semantic["conclusion"] == "NO_CONFIRMED_SEGMENTATION_BUG_IN_THIS_REVIEW"
    assert summary["script_sha256"] == sha(BASE / "src/audit_boundary_causes.py")
    assert independent["script_sha256"] == sha(OUT / "independent/verify_boundary_denominators.py")
    source_checks = 0
    for mapping in [summary["source_sha256"], semantic["input_sha256"]]:
        for rel, digest in mapping.items():
            assert sha(BASE / rel) == digest, rel
            source_checks += 1
    for entry in independent["sources"].values():
        assert sha(BASE / entry["path_from_implementation"]) == entry["sha256"]
        source_checks += 1
    raw = GROUP / "IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"
    for mid, digest in summary["raw_match_file_sha256"].items():
        assert sha(raw / f"events_{mid}.json") == digest, mid
    history = previous_history_checks(receipt)
    with (OUT / "transaction_boundary_ledger.csv").open(encoding="utf-8-sig") as handle:
        ledger = list(csv.DictReader(handle))
    common_ids = sorted(r["transaction_id"] for r in ledger if r["common_eligible"] == "True")
    common_json_hash = hashlib.sha256(
        json.dumps(common_ids, separators=(",", ":")).encode()
    ).hexdigest()
    common_newline_hash = hashlib.sha256("\n".join(common_ids).encode()).hexdigest()
    assert (
        common_json_hash
        == granularity["common_ids_sha256"]
        == independent["common_ids_sha256_json_sorted"]
    )
    assert common_newline_hash == semantic["common_ids_sha256"]
    assert len(ledger) == 18137 and len(common_ids) == 16759
    for key, old in [
        ("transactions", 16759),
        ("empty", 694),
        ("one_action", 5281),
        ("two_or_more", 10784),
        ("action_occurrences", 70656),
    ]:
        assert granularity[key] == old
    with (OUT / "boundary_cause_by_dimension.csv").open(encoding="utf-8-sig") as handle:
        grouped = list(csv.DictReader(handle))
    coverage = []
    for dimension in [
        "overall",
        "team",
        "state",
        "phase",
        "source",
        "end_reason",
        "start_truncated_at_ft",
    ]:
        all_rows = {
            r["value"]: r
            for r in grouped
            if r["cohort"] == "ALL_MAIN_LOCAL" and r["dimension"] == dimension
        }
        com_rows = {
            r["value"]: r
            for r in grouped
            if r["cohort"] == "COMMON" and r["dimension"] == dimension
        }
        for value, row in all_rows.items():
            n = int(row["chains"])
            c = int(com_rows.get(value, {}).get("chains", 0))
            coverage.append(
                {
                    "dimension": dimension,
                    "value": value,
                    "all_main_local_chains": n,
                    "common_chains": c,
                    "not_common_chains": n - c,
                    "common_share": c / n,
                    "all_empty_or_single": int(row["empty"]) + int(row["one_action"]),
                    "common_empty_or_single": int(com_rows.get(value, {}).get("empty", 0))
                    + int(com_rows.get(value, {}).get("one_action", 0)),
                }
            )
    with (OUT / "common_selection_coverage.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(coverage[0]))
        writer.writeheader()
        writer.writerows(coverage)

    unchanged = [
        ("主观察episode", "episodes", 16266),
        ("主观察local×窗口交集", "transactions", 18137),
        ("共同链", "transactions", 16759),
        ("共同空链", "transactions", 694),
        ("共同单动作链", "transactions", 5281),
        ("共同≥2动作链", "transactions", 10784),
        ("共同链动作", "action_occurrences", 70656),
        ("K-means可用", "episodes", 14317),
        ("K-means未赋类", "episodes", 1949),
    ]
    revisions = [
        {"metric": label, "unit": unit, "old": n, "new": n, "delta": 0}
        for label, unit, n in unchanged
    ]
    decision = {
        "version": "boundary_revision_assessment_v1",
        "date": "2026-11-25",
        "status": "AUDIT_COMPLETE_NO_SEGMENTATION_REVISION_REQUIRED",
        "revision_triggered": False,
        "confirmed_segmentation_bugs": 0,
        "reason": "Raw-event/protocol checks, independent denominator verification and purposive semantic cases found no confirmed segmentation or membership error. Short/empty chains and terminal missing geometry do not justify joining hard boundaries.",
        "scope": {
            "analyzed": "primary main-observation development only",
            "matches": 216,
            "main_episodes": 16266,
            "all_local_window_intersections": 18137,
            "validation_analysis_performed": False,
            "pattern_mining_performed": False,
        },
        "rule_versions": {
            "segmentation": {"old": "0.1.0", "new": "0.1.0"},
            "sample_policy": {"old": "1.0.0", "new": "1.0.0"},
            "token_and_preprocessing": {"old": "1.1.0", "new": "1.1.0"},
        },
        "denominator_comparison": revisions,
        "denominator_source_note": "Old means the pre-existing frozen inputs; 18137 is a newly tabulated count of those same saved intersections, not a resegmented population. Common counts and IDs agree with the previous granularity audit.",
        "impact": {
            "production_files_modified": 0,
            "production_tables_rebuilt": 0,
            "production_ids_reassigned": 0,
            "models_invalidated": 0,
            "affected_production_ids": [],
            "newly_excluded_transactions": 0,
            "documentation_and_audit_artifacts_added_or_updated": True,
        },
        "common_ids": {
            "count": len(common_ids),
            "sha256_sorted_compact_json": common_json_hash,
            "sha256_sorted_newline_joined_no_trailing_newline": common_newline_hash,
        },
        "existing_exclusion_selection": {
            "not_common": 1378,
            "partitions": independent["excluded_partitions_mutually_exclusive"],
            "confirmed_foul_end": 721,
            "offside_end": 203,
            "confirmed_stop_reason": "Both groups have complete observed boundaries but one terminal PASS/DRIBBLE with missing endpoint geometry/lane/depth; neither group is in common.",
            "all_excluded_known_prefix": independent["excluded_known_prefix_and_runs"],
            "interpretation": "Common-sample pattern support is conditional on complete encodability. Unknown is not a confirmed absence/failure; known positive prefix matches may only be separately reported lower bounds under original IDs. Coarsening does not fix missing endpoints.",
        },
        "audit_evidence": {
            "primary": {"checks": summary["checks"], "errors": 0},
            "independent_count": {"checks": independent["checks"], "errors": 0},
            "semantic": {
                "checks": semantic["checks"],
                "errors": 0,
                "cases": semantic["case_count"],
                "raw_context_rows_with_repeats": semantic[
                    "case_raw_row_count_including_repeated_context"
                ],
            },
        },
        "limits": [
            "Not footage or tracking ground truth.",
            "Purposive cases do not estimate the segmentation error rate.",
            "No claim that uninterrupted control exists between sparse event records.",
            "A new contradictory real case can still reopen versioned rules.",
        ],
        "if_future_revision_is_triggered": [
            "Save contradictory raw event IDs, old/new rule and reason before rebuilding.",
            "Version configs/code and preserve old outputs; enumerate affected matches, episodes, chains and derived tables.",
            "Rebuild and independently audit all affected downstream tables, labels and modes.",
            "Publish old/new denominators and ID mapping in both report and logbook, including coverage/eligibility changes.",
            "Invalidate affected model results explicitly; never combine support counts from different versions.",
        ],
        "next_step": "Snapshot the fixed fine/coarse one-to-one representations, then run the paired fine/coarse x Apriori/PrefixSpan development comparison; do not change the common denominator.",
    }
    save(OUT / "boundary_revision_assessment.json", decision)

    denom_table = table(
        ["口径/单位", "审计前", "审计后", "变化"],
        [(f"{a}（{b}）", f"{c:,}", f"{c:,}", "0") for a, b, c in unchanged],
    )
    cohorts = [
        ("全部主观察local交集", summary["all_main_local"]),
        ("共同链", summary["common"]),
        ("未入共同链（原已排除）", summary["not_common"]),
    ]
    cohort_table = table(
        ["范围", "链", "0动作", "1动作", "≥2动作", "动作总数", "≥2动作链承载动作"],
        [
            (
                label,
                *[
                    f"{stat[k]:,}"
                    for k in [
                        "chains",
                        "empty",
                        "one_action",
                        "two_or_more",
                        "actions",
                        "actions_in_two_or_more",
                    ]
                ],
            )
            for label, stat in cohorts
        ],
    )
    reason_labels = {
        "OPPONENT_OBSERVED_HANDLING": "对手已观察处理",
        "SHOT": "射门",
        "DISPUTED_TOUCH_OR_DEFENSIVE_INTERVENTION": "争议触球/防守干预",
        "OUT": "出界",
        "FOUL_CONFIRMED_STOP": "确认犯规终止",
        "OFFSIDE": "越位",
        "FINAL_WHISTLE": "半场/比赛终场哨",
        "NO_VIDEO_RIGHT_CENSOR": "视频缺口",
        "FOUL_UNRESOLVED_END": "未解决犯规",
        "REFEREE_INTERRUPTION_UNRESOLVED": "裁判干预不确定",
    }
    reason_table = table(
        ["原local终点", "全部链", "共同链", "未入共同"],
        [
            (
                reason_labels[k],
                f"{n:,}",
                f"{summary['common']['end_reason_counts'].get(k, 0):,}",
                f"{summary['not_common']['end_reason_counts'].get(k, 0):,}",
            )
            for k, n in summary["all_main_local"]["end_reason_counts"].items()
        ],
    )
    selection_rows = [
        (
            r["dimension"],
            r["value"],
            f"{r['all_main_local_chains']:,}",
            f"{r['common_chains']:,}",
            pc(r["common_chains"], r["all_main_local_chains"]),
        )
        for r in coverage
        if r["dimension"] in ["source", "phase", "state"]
    ]
    selection_table = table(["分组", "值", "全部链", "共同链", "共同覆盖"], selection_rows)
    report = f"""# 断点成因与片段化审计报告 v1

日期：2026-11-25。范围：primary主观察、216场开发比赛；本轮只完成断点审计，不运行Apriori/PrefixSpan，不分析90场时间留出。

## 审计决定及版本影响

**本轮未发现需要修改分段规则、归属或分母的可确认错误，不触发版本化修正。** 分段0.1.0、样本政策1.0.0、token/预处理1.1.0维持原版本；生产表修改0、重建0、ID重分配0、模型作废0。审计版本v1只标识新增证据，不等于分段升级。

短链成因、原事件中的硬终止与已存归属相符；回做/退出前场并未被机械切断。保守local边界用于声明已观察连续动作，parent保留受阻、回收和再组织的较大上下文。不能为获得更长路径跨越射门、对手处理、防守干预或缺口。

这不证明不存在任何过切。核验限于原事件/协议一致性和有目的的真实案例，没有录像或tracking真值，不能给出误切率，也不能推断两条稀疏事件间一直控球。未来出现真实矛盾仍应升版。最终机器决定见[修订评估](boundary_revision_assessment.json)；主计数文件中的`PENDING_SEMANTIC_REVIEW`是计数脚本阶段状态，由本结案决定补足，不将其改写成事前已知结果。

## 新旧分母对照：全部变化为0

{denom_table}

“审计前”指本轮开始前的冻结输入。18,137是本轮首次完整制表的既有local×窗口交集数，不是新生成的分段；共同16,759及其ID与上轮粒度计数完全一致。K-means的episode单位不同于局部链，列于此仅说明不受影响。**本轮没有新增删除1,378条链**；它们原已在共同资格之外。

## 检查了什么

- 主审计：从216份raw独立核对原local→首次FT窗口交集→token身份、顺序、时间、计数、链内必须断开的事件和链尾第一个终止证据，共{summary["checks"]:,}项，0错误；不调用生产segmenter。
- 独立数值复核：原local、标准动作、token账本、known runs、共同manifest和episode覆盖逐项核对，共{independent["checks"]:,}项，0错误；与主摘要30个字段一致。
- 独立语义复核：开发216场的665,445原事件、75,134条原local；{semantic["checks"]:,}项，0错误。26个固定/成因病例、305行原上下文（含重复），其中12个既有边界病例171行逐条重核。
- 32,918次严格队友接触中未发现跨local的已确认队友联接；跨local联接见到的是对手INTERCEPTION/LBR。严格联接本身有选择性，不能推广为所有传球都未被切开。

检查项有重叠，不合并成独立统计证据数量。独立数值审计不是独立录像裁判。

## 局部链是否被切碎

{cohort_table}

共同链占全部交集{pc(16759, 18137)}；共同空链{pc(694, 16759)}、单动作{pc(5281, 16759)}、≥2动作{pc(10784, 16759)}。65,375/70,656（{pc(65375, 70656)}）个共同动作仍位于≥2动作链中；全部交集相应为71,770/77,553（{pc(71770, 77553)}）。这说明链数中短链较多不等于大多数动作都被切成孤点，但不作为边界正确率。

16,266次episode中，14,631次含1条local，1,435次含2条，171次含3条，22次含4条，7次含5条；1,635次（{pc(1635, 16266)}）含多local。1,230次episode没有共同链，仍留在观察总体，不能因无法路径挖掘而消失。

**窗口和编码障碍必须分开**：11,202条交集从首次FT锚点截取中途起点，6,935条未发生这种左端截取；这是研究从首次FT开始的条件化窗口。当前主观察范围exclusive stop影响0条、在原local尾部前截断0条；全部共同链均看到了原local真正末尾。episode窗口右删失229次不等于局部链不完整119条，两者单位与覆盖不同。UNK是动作字段屏障，未被拆成新local或新交易。

## 具体的断点成因

{reason_table}

共同空链694条中，693条以SHOT结束：窗口可能直接从射门、接收或二点后射门开始，而SHOT/RECEPTION本来不生成推进token。另1条`122941:primary:P247 / L282`只有RECEPTION `4611958010`，接本队CLEARANCE `4611958011`终止；不能把前面的对手INTERCEPTION/CLEARANCE和BLOCK拼回连续配合。

共同单动作5,281条按结尾分为：对手处理3,043、防守干预/争议1,004、SHOT894、OUT338、FINAL_WHISTLE2。空链和单动作链继续作为support分母；长度2–4的候选无法在部分短链匹配，是描述窗口与候选任务的关系，不能据此删短链或降低分母。

可核对反例还包括：`123020:primary:P3`的两个HEADER之间有对手LBR→CLEARANCE；`122926:primary:P58`的两个DRIBBLE间有SHOT→BLOCK→本队LBR；两者均守local分界。`122838:primary:P52` index490–512的回做、退回中场与再进入未因此切断。完整起终点、时间戳与归属见[26例逐行复核](semantic_review/semantic_review.md)及[原断点证据](raw_boundary_evidence.jsonl.gz)。

## 主要发现：编码覆盖按终止类型存在选择性

未入共同的1,378条可互斥分为：完整但有字段屏障1,259；不完整且无屏障54；不完整且有屏障65。故有屏障1,324＋不完整119−重叠65＝1,378。1,324个障碍动作分别缺几何、侧区、纵深；三个原因全部重叠，不能相加为3,972个障碍。独立复核确认这些UNK均在交易末端，不生成额外交易。

**确认犯规721条、越位203条全部边界/窗口完整，却全部不在共同样本。** 原因是终止前最后一条PASS/DRIBBLE没有空间终点，不是链观察不完整或分段错误。犯规末端527 DRIBBLE/194 PASS，越位末端203 PASS。不能用裁判确认了终止来补动作终点，也不能用下一次重启位置代填。

|终止类型|全部/完整链|共同链|有已知前缀|前缀≥2动作|保留已知token|
|---|---:|---:|---:|---:|---:|
|确认犯规|721|0|412|290|2,747|
|越位|203|0|138|107|1,033|

两类924条中550条有已知前缀，397条前缀至少2动作。全体排除1,378条中，643条有≥2动作前缀、238条只有1动作前缀、497条前缀为空，共保留5,573个已知动作。病例`122838:P121`末端DRIBBLE `4858180486`和`122848:P11`末端PASS `4885732024`均缺终点，但各保留此前5步；不能说整条链没有研究信息。

因此16,759条上的pattern support是**条件于观察完整且可编码的local交集的支持度**。它不能代表全部18,137条、不能用来估计全体进攻赢犯规/越位倾向，不能仅依共同样本比较所有进攻的优劣。已知前缀可为冻结模式提供另行声明的正匹配观察下限；未知不等于确定未出现，不把known runs拆成新支持单位，不并回主分母，不跨UNK桥接。粗投影仍需要纵深端点，这个选择性不会被去掉侧区自动修复。

## 按情境与球队的覆盖

{selection_table}

上表为local交集单位，state是episode首次FT时的比分状态，不是逐动作更新的模式完成时比分。18队共同覆盖在90.31%（Augsburg）—94.18%（Köln）；这些接近的总体比例不能掩盖犯规/越位终点覆盖为0。完整18队、来源、phase、state及终点覆盖见[选择性覆盖表](common_selection_coverage.csv)，0/1/≥2链数及动作覆盖见[多维断点表](boundary_cause_by_dimension.csv)。不能用这些覆盖比例评价球队踢法或接收成功率。

## 下一步的具体顺序（本轮未执行）

1. 保存细六字段/粗四字段的一对一投影及共同ID、原eventId、顺序、时间核对快照；共同分母仍16,759，含694空链和5,281单动作链。并列总体/共同/排除覆盖及known-prefix下限合同。
2. 在同一批链上运行细/粗×Apriori/PrefixSpan四格。沿用support 0.5%/1%/2%、长度2–4、250,000候选预算及共同比较止损，不新增边界搜索；四格只在均完整枚举的共同阈值比较。
3. 对序列重算gap≤1、span≤20秒及既定敏感性；配对无序基线、重复token效应和199次同链顺序打乱，保存真实匹配eventId、间隔、时间跨度和四开发时间块/独立比赛复现。
4. 高频且超过打乱仍只是候选筛查；真实路径语境、首次合格完成后的机会追踪和跨比赛稳定性齐备后才形成技术分析。不得按xG或90场结果选粒度/路径。

本轮不重开K-means、特征工程或预处理冻结。若以后确认分段错误，必须保存反例、升版、列受影响ID/派生表、重建/复核并明确模型失效范围；在报告和logbook同步新旧分母，不混用旧新support。

## 文件、复现与追溯

- [机器结案/新旧分母](boundary_revision_assessment.json)、[主摘要](boundary_cause_summary.json)、[逐交易账本](transaction_boundary_ledger.csv)、[逐episode账本](episode_fragmentation_ledger.csv)。
- [独立数值结果](independent/independent_boundary_denominators.json)、[独立语义结果](semantic_review/semantic_review.json)、[语义逐例报告](semantic_review/semantic_review.md)。
- [交付manifest](boundary_audit_delivery_manifest.json)：绑定全部本轮文件及演进文档；旧文档先按上轮哈希核验再快照。原预处理、K-means及粒度审计manifest不覆写。
- [研究日志](../../../../项目文档/研究日志.md)记录相同的决定、原因、范围和新旧分母；[当前进度](../../../../当前进度.md)与[总纲§4.4](../../../../IMPECT_Project_研究总纲.md)已同步。

在`Group/IMPECT_Project_实施/`依次执行（重新生成审计及交付，不重建生产表）：

```sh
.venv-models/bin/python src/audit_boundary_causes.py
.venv-models/bin/python src/review_boundary_semantics.py
.venv-models/bin/python outputs/boundary_cause_audit_v1/independent/verify_boundary_denominators.py
.venv-models/bin/python src/finalize_boundary_audit_delivery.py
```

共同ID哈希分别采用紧凑JSON和换行连接两种明确序列化方式，已逐一比对各审计，不把序列化差异误判为样本差异。原始216场哈希和所有冻结输入在结案时再次核验。
"""
    # OUT is three directory levels below Group, not four.
    report = (
        report.replace("../../../../项目文档", "../../../项目文档")
        .replace("../../../../当前进度", "../../../当前进度")
        .replace("../../../../IMPECT_Project_研究总纲", "../../../IMPECT_Project_研究总纲")
    )
    (OUT / "断点成因与片段化审计报告_v1.md").write_text(report, encoding="utf-8")
    log_entry = f"""
## 2026-11-25｜断点成因审计结案：未触发分段版本修正

执行者：Codex辅助实施；原事件语义审阅与数值复核独立进行，不代填小组成员贡献。

**任务与范围**：只推进粗细对照之前的第一步断点/片段化审计；216场primary开发主观察。未运行Apriori/PrefixSpan、未分析90场时间留出。

**结果**：主审计{summary["checks"]:,}项、独立数值{independent["checks"]:,}项、独立语义{semantic["checks"]:,}项，各0错误（检查有重叠，不合并为独立证据量）。语义复核26例305行原上下文，其中既有12类171行逐条复核；未发现需要修改分段、归属或分母的可确认错误。回做/退出前场没有因此切断；二点、射门后回收及对手处理守local。共同694空链中693条SHOT结尾，另1条仅RECEPTION后CLEARANCE，空token不是无进攻。1,635/16,266个episode多local，65,375/70,656动作在≥2动作共同链；短链率不能作为误切率。影像真值未核对，未来反例仍可触发升版。

**原因、影响范围及新旧分母**：本轮没有确认的语义错误，**不触发“版本化修正并重算分母”**。分段0.1.0→0.1.0，样本政策1.0.0→1.0.0，token/预处理1.1.0→1.1.0；生产文件修改0、表重建0、ID重分配0、模型作废0。新增的是审计v1和覆盖限定，不是新分段版本。

{denom_table}

18,137是本轮首次制表的既有冻结交集数；新旧相同，**1,378条未入共同是原有资格排除，不是本轮新增删除**。三分母分别为16,266 episode、18,137全部local交集和16,759共同链，不互换。

**必须进入后续解释的选择性**：1,378＝完整有障碍1,259＋不完整无障碍54＋不完整有障碍65；1,324字段障碍与119不完整重叠65。全部721确认犯规、203越位结尾均观察完整，却因末端PASS/DRIBBLE无空间终点而不入共同。三类缺几何/侧区/纵深原因重叠，不能加总。924条中550条有已知前缀，共3,780 token；全部排除链中643条有≥2动作前缀，共5,573已知动作仍留账。共同模式仅适用于完整且可编码子总体，不代表所有前场接续或赢犯规/越位风险；粗化不恢复未知终点。known-prefix正匹配可另报下限，不拆交易、不当确认未出现、不并入主support分母。

**追溯**：修改总纲、当前进度、日志前，先按上轮粒度交付核验9项并复制旧文档至本轮provenance；另核原K-means交付67项。预处理/模型/上轮manifest不覆写。主审计仅清理一行从不执行的死代码后重跑，数值不变；没有规则或生产构建器改动。本轮新文件和文档演进由独立交付manifest绑定。

**决定与下一步**：第一步完成即停止本轮。下一实际任务：保存固定细/粗投影和共同ID/event/time快照→同16,759链上运行细/粗×Apriori/PrefixSpan四格→既定gap/span、无序/打乱/真实路径/跨比赛核验。support、预算及其止损规则沿用，不因短链合并硬边界、不按xG或留出结果选粒度。三方法开发完整冻结前不做90场时间复核。

**产出**：[审计报告](../IMPECT_Project_实施/outputs/boundary_cause_audit_v1/断点成因与片段化审计报告_v1.md)、[不修正决定与新旧分母](../IMPECT_Project_实施/outputs/boundary_cause_audit_v1/boundary_revision_assessment.json)、[交付清单](../IMPECT_Project_实施/outputs/boundary_cause_audit_v1/boundary_audit_delivery_manifest.json)。
"""
    log_path = GROUP / "项目文档/研究日志.md"
    log_text = log_path.read_text(encoding="utf-8")
    marker = "## 2026-11-25｜断点成因审计结案：未触发分段版本修正"
    if marker not in log_text:
        log_path.write_text(log_text.rstrip() + "\n" + log_entry, encoding="utf-8")
    else:
        assert log_text.count(marker) == 1
        assert log_entry.strip() in log_text, (
            "Existing log entry differs; preserve and review rather than overwrite history."
        )
    paths = [
        p
        for p in OUT.rglob("*")
        if p.is_file()
        and p.name != "boundary_audit_delivery_manifest.json"
        and "__pycache__" not in p.parts
    ]
    paths += [
        BASE / "src/audit_boundary_causes.py",
        BASE / "src/review_boundary_semantics.py",
        Path(__file__).resolve(),
    ]
    paths += [GROUP / d for d in DOCS]
    artifacts = [
        {"path_from_group": str(p.relative_to(GROUP)), "bytes": p.stat().st_size, "sha256": sha(p)}
        for p in sorted(set(paths))
    ]
    manifest = {
        "version": "boundary_audit_delivery_v1",
        "date": "2026-11-25",
        "status": decision["status"],
        "revision_triggered": False,
        "source_hash_entries_verified": source_checks,
        "raw_match_files_verified": len(summary["raw_match_file_sha256"]),
        "previous_manifest_sha256": receipt["previous_manifest_sha256"],
        "previous_document_relocations": receipt["previous_document_relocations"],
        **history,
        "common_ids_sha256_sorted_compact_json": common_json_hash,
        "production_inputs_and_kmeans_outputs_changed": False,
        "pattern_mining_performed": False,
        "validation_analysis_performed": False,
        "audit_results": decision["audit_evidence"],
        "artifacts": artifacts,
    }
    save(OUT / "boundary_audit_delivery_manifest.json", manifest)
    for entry in manifest["artifacts"]:
        assert sha(GROUP / entry["path_from_group"]) == entry["sha256"]
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "artifacts_verified": len(artifacts),
                "common_denominator": len(common_ids),
                "revision_triggered": False,
                "source_hash_entries_verified": source_checks,
                "raw_matches_verified": 216,
                **history,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
