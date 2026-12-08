#!/usr/bin/env python3
"""Accept joint evidence, evolve current docs and issue the temporal-ready gate.

Historical manifests stay unchanged. Current master documents are routed to
their exact pre-change snapshots when checking prior-stage hashes.
"""

from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote

BASE = Path(__file__).resolve().parents[1]
GROUP = BASE.parent
PROJECT = GROUP.parent
OUT = BASE / "outputs/joint_pattern_freeze_v2"
OLD = BASE / "outputs/sequence_development_v1"
PRIOR = OUT / "provenance/previous_documents"
DOCS = [
    "当前进度.md",
    "IMPECT_Project_研究总纲.md",
    "项目文档/研究日志.md",
    "项目文档/项目要求对齐与自评.md",
    "README.md",
    "IMPECT_Project_实施/README.md",
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binding(path):
    return {"path_from_group": str(path.relative_to(GROUP)), "sha256": sha(path)}


def verify_manifest(path, relocations):
    d = read(path)
    for row in d["artifacts"]:
        assert (
            sha(GROUP / relocations.get(row["path_from_group"], row["path_from_group"]))
            == row["sha256"]
        ), row["path_from_group"]
    return {
        **binding(path),
        "artifacts_verified": len(d["artifacts"]),
        "document_relocations": relocations,
    }


def evolve_documents():
    relroot = "IMPECT_Project_实施/outputs/joint_pattern_freeze_v2/"
    body = (PRIOR / "当前进度.md").read_text()
    body = body.replace(
        "# 当前进度：三方法开发建模与顺序评估已完成",
        "# 当前进度：联合核验与解释冻结已完成，可开始时间复核",
        1,
    )
    section = f"""## 最新联合核验与解释冻结（2026-11-25）

本轮补齐全部24条展示序列的语境与反例，已通过交付验收，可以开始既有90场的固定规则时间复核。详见[联合核验报告]({relroot}联合核验与模式解释冻结报告_v2.md)、[解释与规则冻结]({relroot}joint_pattern_interpretation_freeze_v2.json)及[ready门控]({relroot}ready_for_temporal_recheck.json)。90场与后续机会分析尚未执行。

- 原48个唯一单位、72个原视图行全部保留：24无序动作组合；21条主/紧约束均超打乱的重复有球接续；1条间隔敏感接续；2个同类动作重复家族。没有将其解释为有效战术。
- 24条路径各有四开发块正例及两类反例，共144病例、103场、843条病例动作，410,382项核对0错；96个分块正例来自96场不同比赛。只对所选病例逐事件核验，不冒充所有实例人工审核。
- 全12个粗展示家族补全419条实际细化目录，各家族细分支匹配链并集等于粗直接支持。244个重复粗主模式另外拆分固有/投影诱发/混合；支持不能相加。旧有限细候选目录残差继续保留。
- 复用并绑定既有24条展示序列各表示内199次打乱、四块/比赛覆盖、无序—有序与反向参照；未对全部890个主序列置换。两个横传重复与回退中场接续的紧约束阴性继续披露。
- 冻结首次parent×pattern合格完成的末动作起点锚、既有同local随访截止、完成时before状态、BOX风险集、射门/非点球xG及完整/未知分母。进球/终结扩展待SHOT↔GOAL独立核验，暂null，不阻塞路径复核。
- 分段、词典、资格与原分母变化0；主线程另重建48单位的804,432次链归属核对和7,056个匹配穷举对照，重复来源1,485,809项核对0错。6份旧文档快照和v1交付继续可核验。

下一实际任务：对全部90场应用冻结字典/转换/质心/模式，报告全部48项的支持保持、parent/比赛覆盖、敏感性、粗细关系与OOV/选择性缺失；不重拟合、不补词、不因低覆盖删模式。之后再做机会/state和球队诊断。因过去已有全季探索，称固定协议时间复核，不能称从未接触的外部验证。

"""
    body = body.replace("## 本轮关联与序列评估结果", section + "## 本轮关联与序列评估结果", 1)
    (GROUP / "当前进度.md").write_text(body)

    body = (PRIOR / "IMPECT_Project_研究总纲.md").read_text()
    body = body.replace(
        "Apriori/PrefixSpan开发与探索性顺序评估已验收，机会/state与90场时间复核待执行。",
        "Apriori/PrefixSpan开发与探索性顺序评估、全部展示模式联合语义核验及解释冻结已验收，可开始90场固定协议时间复核；机会/state待执行。",
        1,
    )
    section = f"""## 2026-11-25联合核验后的执行冻结

[联合报告]({relroot}联合核验与模式解释冻结报告_v2.md)与[机器冻结]({relroot}joint_pattern_interpretation_freeze_v2.json)为后续解释依据；原开发v1和完整大纲继续保留。原48个展示单位不变：24 Apriori仅为无序组合，24 PrefixSpan分为21个主/紧规则下的重复有球接续、1个间隔敏感接续和2个粗同词重复家族。没有有效套路或供给优劣结论。命名是在开发证据后的冻结，不能称事前注册。

全24序列补齐144真实病例/103场及每条四块正例和两类反例；粗展示家族从原主occurrence恢复419个实际细tuple，链集合并集与粗直接匹配守恒。244个粗重复主模式单列来源，不能把粗化同词误作同左右路线。细12分支作为空间主解释、粗12家族作概览并披露异质性；不按xG改粒度，不改固定12单位预算。所有候选、未入展示、紧约束阴性与未测试状态保留。

后续执行[机会/时间协议]({relroot}protocol_review/proposed_postfreeze_protocol_v2.json)：每parent×pattern最早合格末动作raw index为锚，平局按完整tuple；锚是事件起点，并非物理传球完成。主后续窗口只用原local/episode交集；前/当点/严格后续分开，重建完成时before-state。比较需保留完成位置与剩余观察时长。BOX端点不等于确认到达，已进入BOX者不用于证明首次后续进入；完整无产出与未知不混。供球可观察性、射门/非点球xG及终结分列；SHOT→GOAL关联尚未独立验收，次要进球/终结为null。

可开始90场固定规则时间复核，必须保留全部48项、既有K-means粗基线与未知/OOV账目；不重拟合、扩词或筛留出赢家。1000次整场bootstrap、seed20261126，阴性全报。过去已有全季探索须披露，不能称干净外部验证。样本/分段/token版本及所有开发分母变化0；本轮不触发分母重算。

"""
    body = body.replace("## 1. 先固定一个足球问题", section + "## 1. 先固定一个足球问题", 1)
    (GROUP / "IMPECT_Project_研究总纲.md").write_text(body)

    body = (PRIOR / "项目文档/研究日志.md").read_text()
    body += f"""
## 2026-11-25｜补齐全模式联合核验并冻结解释/后续统计口径

**触发原因**：前阶段已完成开发统计核验，但建模后9病例仅覆盖6个独立展示模式，不能称全部24条展示路径逐条语义验收；粗重复token亦缺全量来源分解。本轮补齐证据，不重选模式、不用xG或90场选例。

**实际完成**：24模式×四开发块正例96条，另24个包含该模式所需动作及重数但不满足主匹配的反例、24个仍符合主匹配的gap1语义反例；共144病例、103场、843动作，410,382项检查0错；112个源哈希及确定性复跑通过。前者不要求整链组成/长度相同；另有整链同组成同长度真实异序目录，细11组/粗28组整组达到20链5场，两类参照分开。全24路径主匹配ID集合独立重算一致。继承24模式各表示内199次置换、四块与比赛覆盖，未声称所有候选均置换。

**粗细/重复**：12粗展示的全部实际fine tuple共419条，细分支链并集逐家族等于粗直接支持；旧候选目录残差保留，绝不加重叠support。656粗主模式中的244重复模式系统分解，原链并集3356；58,267 occurrences不是support。两展示横传重复均含固有与粗化诱发，紧q=1；76,815个pattern-chain tuple集合独立重算，1,485,809项检查0错。

**冻结决定**：原24 Apriori无序组合；24序列保留21重复有球接续、1间隔敏感接续、2同类动作重复家族。细12空间分支与粗12家族全部展示，所有48去重单位/72视图保留复核；没有战术效果断言。新冻结属于开发证据后解释冻结。冻结同local首次parent×pattern完成起点、旧窗口截止、完成时state、BOX风险集、shot/KPI82、未知/右删失与重叠分母。SHOT↔GOAL映射待核验，进球/终结扩展null，不阻塞路径复核。

|口径|本轮前|本轮后|变化|
|---|---:|---:|---:|
|开发比赛|216|216|0|
|主episode|16,266|16,266|0|
|全local交集|18,137|18,137|0|
|共同链|16,759|16,759|0|
|既有未入共同|1,378|1,378|0|
|共同parent|15,036|15,036|0|
|共同动作|70,656|70,656|0|

**版本与影响范围**：未发现可确认分段/匹配错误；segmentation0.1.0、sample-policy1.0.0、token/preprocess1.1.0不变，生产表/字典/模型不重建。新增病例、来源分解、完整细化、解释/机会协议、审计和当前文档；6份旧文档精确快照，v1冻结/manifest不覆写。13,268行候选状态涵盖12格导出候选，未入主展示不一概标作质量失败；未置换不写成阴性。

**验收/下一步**：见[联合核验报告](../{relroot}联合核验与模式解释冻结报告_v2.md)、[冻结](../{relroot}joint_pattern_interpretation_freeze_v2.json)、[ready](../{relroot}ready_for_temporal_recheck.json)。可以开始全部90场固定协议时间复核；本轮尚未执行。复核后做完成点后机会/state和球队诊断。课外资格/终结扩展分别保留证据缺口，不阻塞技术复核。
"""
    (GROUP / "项目文档/研究日志.md").write_text(body)

    body = (PRIOR / "项目文档/项目要求对齐与自评.md").read_text()
    body = body.replace(
        "全部预处理及三方法开发与探索性顺序评估已完成；",
        "全部预处理、三方法开发、全展示联合核验与解释冻结已完成；",
        1,
    )
    body += f"""
## 8. 联合核验与复核准备验收（2026-11-25）

全24条展示序列补齐144真实病例与反例；12粗家族补全419实际细化并完成链集合守恒，244重复模式另拆来源。原48单位全部保留，解释分为24无序组合、21重复接续、1间隔敏感接续、2重复动作家族；不据高频/超打乱称有效战术。完整候选、阴性、未展示与未测试状态均保留。[联合报告](../{relroot}联合核验与模式解释冻结报告_v2.md)及[ready](../{relroot}ready_for_temporal_recheck.json)确认可开始90场固定规则时间复核。

开发算法/候选发现和解释准备可以收口，90场保持、机会/state、足球诊断与课程报告/展示尚未完成；不能据此宣布全部课内外建模/课程任务完成。PrefixSpan完整教学范围仍待证；shot→goal关联未核验仅影响次要终结扩展。所有原分母变化0，无需为得到更好结果再加算法、调整support或改写已冻结模式。
"""
    (GROUP / "项目文档/项目要求对齐与自评.md").write_text(body)

    body = (PRIOR / "README.md").read_text()
    body = body.replace(
        "同链Apriori/PrefixSpan与199次顺序评估已完成，下一步为冻结后90场时间复核与机会/state诊断。",
        "同链Apriori/PrefixSpan、199次顺序评估及全展示联合核验/解释冻结已完成，可开始90场固定规则时间复核；机会/state诊断待执行。",
        1,
    )
    body += f"""
最新[联合核验与解释冻结报告]({relroot}联合核验与模式解释冻结报告_v2.md)补齐24路径的144病例、12粗家族的419实际细化、244重复模式来源与完整阴性归档。原48单位全部保留复核；称谓分级、匹配/展示和后续机会规则已[冻结]({relroot}joint_pattern_interpretation_freeze_v2.json)，[ready门控]({relroot}ready_for_temporal_recheck.json)已通过。没有执行90场、按xG选模或改变分母。
"""
    (GROUP / "README.md").write_text(body)

    body = (PRIOR / "IMPECT_Project_实施/README.md").read_text()
    body = body.replace(
        "Apriori/PrefixSpan与199次顺序开发评估已完成；机会/state及90场时间复核待执行。",
        "Apriori/PrefixSpan、199次顺序开发评估及24展示路径联合核验/解释冻结已完成；可开始90场固定规则时间复核，机会/state待执行。",
        1,
    )
    body += """
## 全展示联合核验与解释冻结 v2

入口为[联合报告](outputs/joint_pattern_freeze_v2/联合核验与模式解释冻结报告_v2.md)、[机器冻结](outputs/joint_pattern_freeze_v2/joint_pattern_interpretation_freeze_v2.json)和[ready验收](outputs/joint_pattern_freeze_v2/ready_for_temporal_recheck.json)。补齐24模式144病例，全部12粗家族419实际fine细化，244重复粗模式全来源分解；原48去重展示单位/72视图均不变。完整候选仍从不可变v1文件读取并由哈希索引绑定，未达主支持、未入展示及未置换状态不丢弃。

保留人工审阅的`protocol_review/proposed_postfreeze_protocol_v2.json`为冻结输入；病例重建不替代语义审阅。在项目根目录依次运行以下重建与封包入口；先等待独立审阅文件就绪，不回写旧v1 finalizer：

```sh
Group/IMPECT_Project_实施/.venv-models/bin/python Group/IMPECT_Project_实施/src/build_joint_raw_review_v2.py
Group/IMPECT_Project_实施/.venv-models/bin/python Group/IMPECT_Project_实施/src/analyze_projection_repetition_v2.py
Group/IMPECT_Project_实施/.venv-models/bin/python Group/IMPECT_Project_实施/src/freeze_joint_patterns_v2.py
Group/IMPECT_Project_实施/.venv-models/bin/python Group/IMPECT_Project_实施/src/finalize_joint_pattern_freeze_v2.py
```

SHA256绑定新代码、匹配集合、首次完成锚、细化目录、全候选与阴性账本和协议。当前6份文档的旧版本精确快照位于新输出`provenance/previous_documents/`；校验旧manifest时按该路径重定向，旧冻结与结果不覆写。独立审阅由当前证据的hash绑定；重建导致hash变化时必须重新审阅，不沿用旧PASS。

下一任务仅应用冻结字典/转换/质心和全部模式到90场，不再拟合或挖掘赢家；该阶段尚未执行。shot→goal关联缺口仅使次要进球/终结保持null，不能未经核验用SHOT SUCCESS代替goal。
"""
    (BASE / "README.md").write_text(body)


def verify_bindings(value, counters):
    if isinstance(value, list):
        for v in value:
            verify_bindings(v, counters)
    elif isinstance(value, dict):
        target = None
        if "sha256" in value and isinstance(value["sha256"], str):
            if "path_from_group" in value:
                target = GROUP / value["path_from_group"]
            elif "path_from_project" in value:
                target = PROJECT / value["path_from_project"]
            elif "path_from_implementation" in value:
                target = BASE / value["path_from_implementation"]
        if target is not None:
            assert sha(target) == value["sha256"], str(target)
            counters.append(str(target.relative_to(PROJECT)))
        for v in value.values():
            verify_bindings(v, counters)


def main():
    freeze_path = OUT / "joint_pattern_interpretation_freeze_v2.json"
    freeze = read(freeze_path)
    assert freeze["status"] == "INTERPRETATION_AND_RULES_FROZEN_TEMPORAL_NOT_RUN"
    assert freeze["denominators"]["changes"] == 0
    reg = read(OUT / "evidence/display_pattern_registry.json")
    assert reg["unique_units"] == 48 and reg["ordered_units"] == 24
    assert reg["interpretation_counts"] == {
        "UNORDERED_ACTION_COMBINATION": 24,
        "REPEATED_ONBALL_CONTINUATION": 21,
        "REPEATED_COARSE_ACTION_FAMILY": 2,
        "REPEATED_ONBALL_CONTINUATION_GAP_SENSITIVE": 1,
    }
    # Independent reviewers must finish before the ready gate can be issued.
    reviews = [
        OUT / "raw_review/root_registry_semantic_review.json",
        OUT / "repetition/root_family_independent_review.json",
        OUT / "protocol_review/root_freeze_independent_review.json",
    ]
    for path in reviews:
        d = read(path)
        assert d["status"] == "PASS", (str(path), d)
    protocol_review = read(reviews[2])
    for key, path in [
        ("main_freeze_sha256", freeze_path),
        ("root_script_sha256", BASE / "src/freeze_joint_patterns_v2.py"),
        ("report_sha256", OUT / "联合核验与模式解释冻结报告_v2.md"),
        ("protocol_sha256", OUT / "protocol_review/proposed_postfreeze_protocol_v2.json"),
    ]:
        assert protocol_review[key] == sha(path), (key, "stale independent review")
    for rel, expected in read(reviews[1])["source_sha256"].items():
        assert sha(BASE / rel) == expected, (rel, "stale independent family review")
    assert read(OUT / "raw_review/pattern_semantic_cards.json")["status"] == "PASS"
    assert read(OUT / "repetition/repetition_audit.json")["status"] == "PASS"
    source_records = []
    for path in [
        freeze_path,
        OUT / "provenance/joint_builder_sources.json",
        OUT / "raw_review/pattern_semantic_cards.json",
        OUT / "protocol_review/proposed_postfreeze_protocol_v2.json",
        *reviews,
    ]:
        verify_bindings(read(path), source_records)
    for rel, expected in read(OUT / "repetition/source_hashes.json")["sha256"].items():
        assert sha(BASE / rel) == expected, rel
        source_records.append(rel)
    relocations = {r: str((PRIOR / r).relative_to(GROUP)) for r in DOCS}
    previous = [verify_manifest(OLD / "development_delivery_manifest.json", relocations)]
    for rec in read(OLD / "development_delivery_manifest.json")["previous_manifests"]:
        path = GROUP / rec["path_from_group"]
        assert sha(path) == rec["sha256"]
        previous.append(verify_manifest(path, rec["document_relocations"]))
    raw_sha = read(BASE / "outputs/boundary_cause_audit_v1/boundary_cause_summary.json")[
        "raw_match_file_sha256"
    ]
    rawdir = GROUP / "IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"
    for mid, expected in raw_sha.items():
        assert sha(rawdir / f"events_{mid}.json") == expected
    save(
        OUT / "provenance/history_verification_at_delivery.json",
        {
            "date": "2026-11-25",
            "previous_manifests": previous,
            "previous_artifacts_verified": sum(r["artifacts_verified"] for r in previous),
            "previous_sequence_artifacts_verified": previous[0]["artifacts_verified"],
            "new_evidence_source_records_verified": len(source_records),
            "raw_development_files_verified": len(raw_sha),
            "current_document_previous_stage_locations": relocations,
            "errors": [],
        },
    )
    evolve_documents()
    ready_path = OUT / "ready_for_temporal_recheck.json"
    manifest_path = OUT / "joint_pattern_delivery_manifest_v2.json"
    checked, broken = 0, []
    for path in [GROUP / r for r in DOCS] + [
        p for p in OUT.rglob("*.md") if "provenance" not in p.relative_to(OUT).parts
    ]:
        text = re.sub(r"```.*?```", "", path.read_text(), flags=re.S)
        for link in re.findall(r"\[[^\]]*\]\(([^)]+)\)", text):
            target = link.strip().strip("<>").split("#", 1)[0]
            if not target or re.match(r"^[a-zA-Z]+:", target):
                continue
            resolved = (path.parent / unquote(target)).resolve()
            checked += 1
            if resolved not in (ready_path, manifest_path) and not resolved.exists():
                broken.append({"source": str(path.relative_to(GROUP)), "target": link})
    assert not broken, broken
    acceptance = {
        "status": "PASS",
        "date": "2026-11-25",
        "all48_units_retained": True,
        "all24_ordered_units_have_four_block_cases_and_counterexamples": True,
        "all12_coarse_display_families_have_exact_full_refinement_unions": True,
        "all244_repeated_primary_coarse_patterns_have_origin_decomposition": True,
        "all_predefined_grid_exported_candidates_and_negative_statuses_saved": True,
        "no_outcome_based_selection": True,
        "no_validation_observation_read_this_stage": True,
        "denominator_changes": 0,
        "matching_version_changes": 0,
        "historical_artifacts_verified": sum(r["artifacts_verified"] for r in previous),
        "raw_development_files_verified": len(raw_sha),
        "local_markdown_links_checked": checked,
        "broken_local_links": broken,
        "independent_reviews": [binding(p) for p in reviews],
        "freeze": binding(freeze_path),
        "errors": [],
    }
    save(OUT / "audit/delivery_acceptance_v2.json", acceptance)
    save(
        ready_path,
        {
            "version": "2.0.0",
            "date": "2026-11-25",
            "status": "READY_FOR_TEMPORAL_RECHECK",
            "ready": True,
            "joint_review_complete": True,
            "interpretation_and_rules_frozen": True,
            "freeze": binding(freeze_path),
            "acceptance": binding(OUT / "audit/delivery_acceptance_v2.json"),
            "temporal_validation_performed": False,
            "chance_state_analysis_performed": False,
            "all48_units_must_be_reported": True,
            "refit_or_reselection_allowed": False,
            "goals_finishing": {
                "status": "NOT_AUDITED",
                "values": None,
                "blocks_temporal_path_recheck": False,
            },
            "historical_exposure": freeze["historical_holdout_limit"],
            "technical_blockers": [],
            "course_submission_complete": False,
        },
    )
    files = {
        p
        for p in OUT.rglob("*")
        if p.is_file() and p != manifest_path and "__pycache__" not in p.parts
    }
    files.update(
        BASE / "src" / s
        for s in [
            "build_joint_raw_review_v2.py",
            "analyze_projection_repetition_v2.py",
            "freeze_joint_patterns_v2.py",
            "finalize_joint_pattern_freeze_v2.py",
        ]
    )
    files.update(GROUP / r for r in DOCS)
    artifacts = [{**binding(p), "bytes": p.stat().st_size} for p in sorted(files)]
    save(
        manifest_path,
        {
            "version": "2.0.0",
            "date": "2026-11-25",
            "status": "JOINT_REVIEW_AND_INTERPRETATION_FREEZE_ACCEPTED",
            "ready": binding(ready_path),
            "temporal_validation_performed": False,
            "chance_state_analysis_performed": False,
            "all_denominator_changes": 0,
            "previous_manifests": previous,
            "current_document_previous_stage_locations": relocations,
            "acceptance": acceptance,
            "artifacts": artifacts,
        },
    )
    for r in artifacts:
        assert sha(GROUP / r["path_from_group"]) == r["sha256"]
    print(
        json.dumps(
            {
                "status": "READY_FOR_TEMPORAL_RECHECK",
                "artifacts": len(artifacts),
                "previous_artifacts_verified": acceptance["historical_artifacts_verified"],
                "local_links_checked": checked,
                "denominator_changes": 0,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
