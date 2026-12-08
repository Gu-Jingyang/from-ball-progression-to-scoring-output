#!/usr/bin/env python3
"""Accept audited paired inputs and document their pre-mining comparison contract."""

from __future__ import annotations

import gzip
import hashlib
import json
import platform
import re
import sys
from importlib.metadata import version
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
GROUP = BASE.parent
OUT = BASE / "outputs/paired_mining_inputs_v1"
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
        + ["|" + "|".join(str(v) for v in row) + "|" for row in rows]
    )


def evolve(path, old, new):
    text = path.read_text(encoding="utf-8")
    if new in text:
        return
    assert text.count(old) == 1, str(path)
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def verify_prior(path, relocations):
    manifest = read(path)
    for entry in manifest["artifacts"]:
        rel = entry["path_from_group"]
        resolved = GROUP / relocations.get(rel, rel)
        assert sha(resolved) == entry["sha256"], str(resolved)
    return len(manifest["artifacts"])


def main():
    summary = read(OUT / "input_snapshot_summary.json")
    rules = read(BASE / "configs/paired_mining_comparison_v1.json")
    review = read(OUT / "protocol_review.json")
    audit_path = OUT / "independent/independent_paired_input_audit.json"
    audit = read(audit_path)
    assert audit["passed"] and audit["error_count"] == 0 and not audit["errors"]
    assert audit["script_sha256"] == sha(OUT / "independent/verify_paired_mining_inputs.py")
    for mapping in [audit["source_sha256"], audit["snapshot_sha256"]]:
        for rel, digest in mapping.items():
            assert sha(BASE / rel) == digest, rel
    assert not review["blocking_findings"] and all(r["status"] == "pass" for r in review["checks"])
    assert sha(BASE / review["source"]["path_from_implementation"]) == review["source"]["sha256"]
    assert summary["script_sha256"] == sha(BASE / "src/build_paired_mining_inputs.py")
    assert not any(rules["execution_status"].values())
    assert all(v is None or v == [] for v in rules["selected_parameters"].values())
    for rel, digest in summary["source_sha256"].items():
        assert sha(BASE / rel) == digest, rel
    receipt = read(OUT / "provenance/previous_delivery_verification.json")
    previous = GROUP / receipt["previous_manifest_path_from_group"]
    assert sha(previous) == receipt["previous_manifest_sha256"]
    previous_count = verify_prior(previous, receipt["previous_document_relocations"])
    boundary_receipt = read(
        BASE / "outputs/boundary_cause_audit_v1/provenance/previous_delivery_verification.json"
    )
    granularity_count = verify_prior(
        GROUP / boundary_receipt["previous_manifest_path_from_group"],
        boundary_receipt["previous_document_relocations"],
    )
    granularity_manifest = read(GROUP / boundary_receipt["previous_manifest_path_from_group"])
    kmeans_count = verify_prior(
        BASE / "outputs/kmeans_development_v1/development_delivery_manifest.json",
        granularity_manifest["previous_document_relocations"],
    )
    prior_boundary = read(BASE / "outputs/boundary_cause_audit_v1/boundary_cause_summary.json")
    raw = GROUP / "IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"
    for mid, digest in prior_boundary["raw_match_file_sha256"].items():
        assert sha(raw / f"events_{mid}.json") == digest, mid
        assert audit["raw_development_event_sha256"][str(mid)] == digest, mid
    units = read(OUT / "input_unit_manifest.json")
    block_data = read(OUT / "development_blocks.json")
    common_ids = units["ordered_transaction_ids"]
    assert len(common_ids) == 16759
    input_files = []
    for cell in rules["four_cells"]:
        p = OUT / cell["file"]
        with gzip.open(p, "rt", encoding="utf-8") as handle:
            data = [json.loads(line) for line in handle]
        assert [r["transaction_id"] for r in data] == common_ids
        input_files.append(
            {
                "representation": cell["representation"],
                "method": cell["method"],
                "path_from_output": cell["file"],
                "rows": len(data),
                "sha256": sha(p),
            }
        )
    runtime = {
        "python": sys.version,
        "python_version": platform.python_version(),
        "numpy": version("numpy"),
        "builder_and_audit_dependencies": "Python standard library only; numpy version recorded and pinned for the future declared PCG64 shuffle.",
        "shuffle_numpy_version_required": version("numpy"),
        "shuffle_performed": False,
    }
    save(OUT / "runtime_snapshot.json", runtime)
    metrics = [
        ("主观察episode", 16266),
        ("全部local×窗口交集", 18137),
        ("共同链", 16759),
        ("原已排除链", 1378),
        ("共同空链", 694),
        ("共同单动作链", 5281),
        ("共同≥2动作链", 10784),
        ("共同原动作数", 70656),
    ]
    denominator_table = table(
        ["口径", "冻结前", "冻结后", "变化"], [(name, f"{n:,}", f"{n:,}", 0) for name, n in metrics]
    )
    block_table = table(
        ["开发时间块", "比赛", "全部交集", "共同链", "共同动作", "空链", "单动作"],
        [
            (
                b["block"],
                b["matches"],
                b["all_local_intersections"],
                b["common_transactions"],
                b["common_actions"],
                b["common_empty"],
                b["common_one_action"],
            )
            for b in block_data["blocks"]
        ],
    )
    note = f"""# 粗细输入与比较冻结 v1

日期：2026-11-25。当前工作是建模前的输入与比较合同冻结；不是重开预处理，也不是模式挖掘结果。最终验收状态以[冻结文件](outputs/paired_mining_inputs_v1/paired_input_freeze_v1.json)为准；`input_snapshot_summary.json`保留生成阶段的待验收状态，已经由本次独立验收及冻结闭合。

## 冻结了哪两种表示

|表示|每个原动作的token|完整字典|共同样本实际出现|
|---|---|---:|---:|
|fine6，原主方案|形式／方向／起点侧区／起点纵深／终点侧区／终点纵深|841|826|
|coarse4，固定补充|形式／方向／起点纵深／终点纵深|165|164|

粗层只去掉两个侧区分量，不合并形式、方向、纵深，不合并相邻重复动作；每个原PASS/DRIBBLE始终一个动作位置。165是全部841个冻结细词的投影字典，164是当前共同链中实际出现的粗词，不能混用。无频率裁词、无重拟合、无未知恢复，原T编号保留，粗词按raw字符串字典序固定C编号。映射与完整字典见[fine→coarse映射](outputs/paired_mining_inputs_v1/fine_to_coarse_map.json)及[字典快照](outputs/paired_mining_inputs_v1/vocabulary_snapshot.json)。

## 四份可直接用于后续算法的输入

|表示|Apriori去重集合|PrefixSpan有序且保留重复|
|---|---|---|
|细|[fine集合输入](outputs/paired_mining_inputs_v1/fine6/apriori_transactions.jsonl.gz)|[fine序列输入](outputs/paired_mining_inputs_v1/fine6/prefixspan_sequences.jsonl.gz)|
|粗|[coarse集合输入](outputs/paired_mining_inputs_v1/coarse4/apriori_transactions.jsonl.gz)|[coarse序列输入](outputs/paired_mining_inputs_v1/coarse4/prefixspan_sequences.jsonl.gz)|

每份16,759行、相同交易ID及行序。集合行仅`transaction_id/items`，序列行仅`transaction_id/sequence`；不混入比分、队伍、接收成功、射门、xG或进球。时间、身份与覆盖信息独立保存，不作为token。Apriori先逐动作投影再set去重，PrefixSpan保留每一个动作；不能把集合丢失的次数差异当作顺序信息。

- [共同单位与ID](outputs/paired_mining_inputs_v1/input_unit_manifest.json)：含694空链、5,281单动作链；四份输入不因候选长度2–4删除它们。
- [逐链动作与精确时钟](outputs/paired_mining_inputs_v1/common_action_slots.jsonl.gz)：70,656个recordId/eventId、原raw index、原推进序位、显示时钟、发布秒值及100微秒整数tick逐一对齐。
- [独立情境表](outputs/paired_mining_inputs_v1/common_context.jsonl.gz)：比赛、parent/episode/local、首次FT时state/phase/source、时间块和原结尾，仅作覆盖及后续分层，不能按机会结果选模式。
- [全18,137条覆盖账本](outputs/paired_mining_inputs_v1/main_local_coverage_ledger.jsonl.gz)：共同与未入共同统一留账；排除行保留UNK位置及原known runs，明确不参与四份精确支持度输入。

{denominator_table}

共同链涉及15,036个parent、216场；parent覆盖比例的分母是共同子总体15,036，之后每100次主到达的使用率分母仍是全部16,266，不能偷换。分段0.1.0、样本政策1.0.0和原token/预处理1.1.0不变；本轮新增的是派生输入快照1.0.0，原生产文件和K-means结果不改。

## 精确时间与边界

开发主观察77,553个动作都核对了发布数值时钟和含补时括号的显示时钟；两种解析完全一致，均可无损转为0.0001秒整数刻度。第二半场发布数值减10,000秒；显示时钟减45分钟。旧`period_elapsed_s`存在最大1e-12秒浮点残差，旧产物保持原样，新匹配直接使用发布值生成的整数tick；这不是边界或分母修正。

gap为相邻匹配动作的原推进序位差减1，RECEPTION等上下文不额外计推进步。span为最后与最初匹配动作的记录起始时刻差，≤阈值包含等号；不等于传球完成时长或真实接收时刻。同时间按原事件顺序，不按token排序。保持原local/半场/未知屏障，不能跨SHOT、对手处理、干预、死球或缺口拼接。

## 固定比较规则，尚未选择最终支持度

机器合同：[paired_mining_comparison_v1.json](configs/paired_mining_comparison_v1.json)。它是[上位开发协议1.1.1](开发实验协议_v1.md)与[粒度补充](粒度敏感性补充协议_v1.md)的操作化补充；未重述的要求继续继承上位协议，不回写历史规则。

|项目|已固定的规则|
|---|---|
|四格|fine/coarse × Apriori/PrefixSpan；同16,759链及原动作/顺序/时间|
|support网格|0.5%／1%／2%，对应至少84／168／336条链；按精确ceil，每链最多计一次|
|长度和预算|输出长度2–4；每格最多250,000个唯一频繁项集或无约束序列候选；第250,001个触发不完整，不能截取好看模式|
|细主阈值 S_fine|两个fine方法都完整的最低预定support；粗层超预算不改原细主实验|
|四格阈值 S_four|四格都完整的最低预定support；粗细主对照只在该共同阈值比较；若全网格失败，报告失败而不新增搜索|
|序列约束|先枚举无约束频繁候选，再逐候选重算主gap≤1/span≤20秒；敏感性0/10秒、2/20秒；不误用max-gap下任意子序列反单调性|
|覆盖与复现|链support、唯一parent/比赛覆盖、4个时间块、实际gap/span、冗余/重叠、family剩余支持；全候选覆盖与等展示预算覆盖分开|
|展示|每表示每方法最多12个单位；Apriori以项集为单位，规则作注释；≥10场且≥3块；比赛覆盖↓、链支持↓、长度↓、raw token字典序↑|
|顺序参照|199次同链置换，seed20261125；细粗共用原动作位置置换，各自重算约束与零分布；本轮未执行|
|实际顺序参照|完整多重集合与长度相同的真实链达到20条、5场才展示替代顺序；不足时说明缺少可比真实替代，不能编造|

S_fine、S_four、主模式及“哪种粒度更好”均未选择，冻结文件保持null/空。完整枚举、超限、算法错误是不同状态，不得把失败当零模式。

展示与冗余规则中的“长度降序”“raw词而非任意ID排序”“Apriori项集为展示单位”是在尚无模式结果前作出的明确澄清。原细主结果与共同阈值结果分别标记报告视图，不能混用支持度后比较候选数量或优劣。

## 防止把粗化、重复和物理先后误读为战术

输入本身的结构统计：fine中2,665条链有重复token，coarse中3,856条；2,680条链的集合基数因投影缩小，其中1,191条原本无重复而在粗层出现重复。序列动作总数两层均70,656，未做连续去重。这些是输入描述，不是长度≥2的高频模式结果。

各表示内主有序—无序配对只用token互异序列；跨粒度清洁配对还要求粗投影仍互异。其他重复/基数压缩保留完整结果并单列多重性，不能硬配成同阶项集。集合支持、无约束有序支持、受约束有序支持三层分开；有序／集合保留比例同时包含顺序与紧密性，不能叫纯顺序净收益。

粗family必须直接从粗输入重算匹配，或对**全部精确细变体**的原链取并集；不能相加重叠细分支，也不能只并集“已频繁/已展示”分支就称完整家族。后续并列粗支持、已输出细分支并集、重叠和剩余支持；从真实粗匹配恢复的低频细变体只是描述分解，不冒充独立频繁发现。较长细项集压缩为较短粗集合也不能声称已穷举同阶细候选。

细粗打乱使用同一原位置置换，因此“先打乱细再投影”等于“先投影再用同一置换”；这减少随机参照之间的无谓差异。fine-only主结论保留明确标签的fine BH家族；若联合两层筛选战术候选，使用两表示及两个报告视图全部冻结primary展示序列的联合BH家族，不在多个家族间挑显著者。敏感性另报。numpy {runtime["numpy"]}与置换重建规范已记录；本轮没有生成任何随机置换。

开发模式发现后的shuffle/BH仍属探索性，不能消除自适应筛选偏差，也不能保证打乱动作物理可行。高频且超打乱只是本项目战术解释的必要非充分筛查；还须真实路径上下文、首次合格完成后的机会追踪、跨比赛和冻结后的时间复核。机会质量、供给观察覆盖与终结效率继续分开。

## 时间块与选择性

{block_table}

时间块直接复制既有216场的时间顺序，每54场一块；补赛导致match ID不单调，不能按ID重排。块内support仍包含空/单动作链。90场留出不在本次输入包内。

1,378条原已排除链继续分为1,259完整有障碍、54不完整无障碍、65两者兼有；721条确认犯规、203条越位结尾均因末端未知端点而不在共同样本。全排除链643条有≥2动作前缀、238条1动作、497条为空，共5,573已知动作仍留账。之后只能对冻结模式另报已见正匹配下限；未知不是失败或确定未出现，known runs不是新交易，粗化不能恢复其共同资格。16,759链上的模式不能代表全部进攻或裁决赢犯规/越位风险；不同供球方式也不能仅按已确认接收率评价优劣。

## 验收、追溯与下一步

独立输入审计{audit["checks"]:,}项、0错误；比较合同20项语义检查通过。审计不import输入构建器，并从原始216场、原交易和动作账本重新核对身份、顺序、精确时间、集合/序列、投影与排除覆盖。具体证据见[独立结果](outputs/paired_mining_inputs_v1/independent/independent_paired_input_audit.json)及[合同审阅](outputs/paired_mining_inputs_v1/protocol_review.md)。

本次更改前已按上一轮24项交付哈希保存三份旧文档；再核上轮粒度9项、K-means67项及原始216场。原冻结和历史manifest不覆写；本次代码、协议、输入、审计、文档演进均由[冻结清单](outputs/paired_mining_inputs_v1/paired_input_freeze_v1.json)绑定。任何后续输入或规则改变须另升派生快照版本并明确影响，不静默改已冻结文件。

在实施目录重建本次输入并验收：

```sh
.venv-models/bin/python src/build_paired_mining_inputs.py
.venv-models/bin/python outputs/paired_mining_inputs_v1/independent/verify_paired_mining_inputs.py
.venv-models/bin/python src/freeze_paired_mining_inputs.py
```

**下一实际任务是编写并执行四格有限挖掘，先得到每个support的完整/超限状态，再确定S_fine和S_four。** 然后按已冻结规则重算bounded匹配、基线和复现，不能按xG/进球或90场表现选择粒度、支持度或主模式。本轮没有候选枚举、参数选择、打乱、机会分析或模型重拟合。
"""
    note_path = BASE / "粗细输入与比较冻结_v1.md"
    note_path.write_text(note, encoding="utf-8")
    evolve(
        GROUP / "当前进度.md",
        "# 当前进度：预处理与K-means开发完成，断点审计已结案",
        "# 当前进度：粗细挖掘输入与比较规则已冻结",
    )
    old = "**第一步断点审计已结案；紧接任务是在同一批局部链上实施细/粗编码×Apriori/PrefixSpan四格对照。** 本轮未运行任何模式挖掘。按[有限实验协议](IMPECT_Project_实施/开发实验协议_v1.md)及上述补充执行："
    new = "**断点审计和粗细输入/比较合同冻结均已完成；紧接任务是执行四格有限挖掘。** 本轮没有生成模式或选定support。冻结输入及完整规则见[粗细输入与比较冻结](IMPECT_Project_实施/粗细输入与比较冻结_v1.md)与[机器冻结清单](IMPECT_Project_实施/outputs/paired_mining_inputs_v1/paired_input_freeze_v1.json)。四份输入同16,759链/70,656原动作，完整细/粗字典841/165词，共同样本观察826/164词；694空链和5,281单动作链保留。精确时钟以原发布值生成100微秒tick，原生产表及分母不变。按原[有限实验协议](IMPECT_Project_实施/开发实验协议_v1.md)与新合同执行："
    evolve(GROUP / "当前进度.md", old, new)
    old1 = "1. 先保存两表示的共同ID、原eventId、顺序、时间与一对一粗投影核对快照；维持16,759个primary开发共同交易ID，保留694空链和5,281单动作链。并列披露18,137条总体与1,378条未入共同样本的覆盖，不跨local、半场、未知/OOV障碍，不将已知segments当独立交易。"
    new1 = "1. 使用已冻结四份集合/序列输入及共同动作时间sidecar；核验冻结哈希后执行。维持16,759个primary开发共同ID，另报18,137条总体与1,378条排除覆盖；不跨local/半场/未知障碍、不拆known segments。粗层新增重复动作保留，不能去重成短序列。"
    evolve(GROUP / "当前进度.md", old1, new1)
    old2 = "2. 两方法同support=0.5%/1%/2%、模式长度2–4和250,000候选预算；按既定共同止损规则选择可完整枚举的支持度，保存全部结果，不仅挑好看路径。"
    new2 = "2. 逐格执行support=0.5%/1%/2%、长度2–4、250,000候选预算，保留全部结果及超限状态。S_fine为两个细格都完整的最低阈值；S_four为四格都完整的最低阈值；细主报告和同阈值粗细比较分别保留，当前两值均null。"
    evolve(GROUP / "当前进度.md", old2, new2)
    outline_old = "短链多不直接判为切错，不跨射门、对手处理、死球或未知边界合并来提高支持。较大过程在parent层描述，连续路线守local边界。补充为事后登记的开发敏感性，不回写原预先数值协议或K-means冻结；下一步才执行细/粗×Apriori/PrefixSpan四格对照及后续顺序/原路径/复现核验。"
    outline_new = "短链多不直接判为切错，不跨射门、对手处理、死球或未知边界合并来提高支持。较大过程在parent层描述，连续路线守local边界。补充为事后登记的开发敏感性，不回写原预先数值协议或K-means冻结。\n\n2026-11-25已完成[粗细输入与比较合同冻结](IMPECT_Project_实施/粗细输入与比较冻结_v1.md)：细/粗×集合/序列四份输入同16,759链、70,656原动作，完整字典841/165词，共同观察826/164；精确100微秒时钟及原event/order共享，投影诱发的重复动作不合并。S_fine和S_four分别按两细格/四格完整性选最低预定support，当前均未选择；原网格、每格250,000预算、gap/span和有限展示规则沿用。粗family直接计支持并披露低频细分支残余，不把重叠分支相加；有序/无序对照单列重复/压缩，细粗共享动作置换，联合解释采用共同BH家族。下一步才执行有限候选枚举、受约束支持及顺序/原路径/复现核验，本轮没有模式或机会结果。"
    evolve(GROUP / "IMPECT_Project_研究总纲.md", outline_old, outline_new)
    marker = "## 2026-11-25｜固定粗细输入与比较规则，尚未运行模式挖掘"
    log_entry = f"""
{marker}

执行者：Codex辅助实施；独立输入与合同语义审阅分别交叉核验，不代填成员贡献。

**范围和产出**：只推进断点审计后的输入快照与规则冻结。在216场primary开发上生成fine6/coarse4各自Apriori集合及PrefixSpan序列四份文件，每份16,759行，公共event/order/time sidecar保留70,656动作，另存context、全18,137条覆盖账本、字典投影和4×54场列表。没有长度≥2候选枚举、support选择、打乱、机会分析、验证分析或模型重拟合。

**字典与重复口径**：保留原841个T词；只去起终侧区的确定性投影为165个C词，共同样本实际826/164。fine有重复的链2,665、coarse3,856；2,680条发生集合基数缩减，其中1,191条原无重复链新增重复。所有原动作仍保留，不把Apriori集合去重当序列去重，更不将此结构统计写成已发现路线。

**精确时钟**：77,553个主观察动作以Decimal发布数值与含补时的显示clock双重核对，全部一致且可无损转100微秒tick。旧elapsed浮点最大残差1e-12秒；旧产物原样保留，新sidecar从发布值取整数，不从旧float截断。这是匹配精度规范，不是分段规则或分母修正。

**比较合同澄清**：保持support0.5/1/2%、84/168/336链、长度2–4、每格250,000预算及主gap1/span20、敏感0/10和2/20。S_fine按两细格、S_four按四格分别选择完整最低阈值，当前皆null；粗超限不改细主实验。粗family直接重算/完整细变体并集，另报低频残余与重复碰撞；集合/无约束有序/受约束有序三层分开。展示每表示每方法≤12，顺序明确为比赛覆盖↓、链支持↓、长度↓、raw字典序↑。199次打乱未来共用原动作位置置换、两层各算零分布，fine-only及粗细联合BH家族明确标记；没有执行任何置换。真实相同多重集合20链/5场等未重述条款继续继承上位开发协议。

**新旧分母与影响**：

{denominator_table}

分段0.1.0、样本政策1.0.0及token/预处理1.1.0不变；派生输入快照新增1.0.0，生产文件修改0、既有模型失效0。1,378条原已排除不是本轮删除；721犯规/203越位的末端未知选择性继续披露，643条≥2已知前缀只作另报正匹配下限，不恢复资格/不加新交易/不将未知判负。

**验收和追溯**：独立输入审计{audit["checks"]:,}项、0错误；合同20项语义审阅通过。上轮24项交付先核验并快照三份旧文档，原粒度9项/K-means67项及216场raw哈希继续通过；历史冻结和manifest不覆写。新代码、协议、输入、审计和文档演进由本轮冻结清单绑定，最终支持度和主模式仍为空。

**下一步**：使用冻结输入编写并运行四格有限候选挖掘，先保留各support的完整/超限状态，再确定S_fine/S_four；随后受约束支持、无序/打乱/真实路径与跨比赛核验。不得按xG、进球或90场表现选择。

**产出**：[人工冻结说明](../IMPECT_Project_实施/粗细输入与比较冻结_v1.md)、[机器比较合同](../IMPECT_Project_实施/configs/paired_mining_comparison_v1.json)、[输入与交付冻结](../IMPECT_Project_实施/outputs/paired_mining_inputs_v1/paired_input_freeze_v1.json)。
"""
    log_path = GROUP / "项目文档/研究日志.md"
    log = log_path.read_text(encoding="utf-8")
    if marker not in log:
        log_path.write_text(log.rstrip() + "\n" + log_entry, encoding="utf-8")
    else:
        assert log.count(marker) == 1 and log_entry.strip() in log
    freeze_path = OUT / "paired_input_freeze_v1.json"
    artifacts = {
        p
        for p in OUT.rglob("*")
        if p.is_file() and p != freeze_path and "__pycache__" not in p.parts
    }
    artifacts.update(
        [
            BASE / "src/build_paired_mining_inputs.py",
            Path(__file__).resolve(),
            BASE / "configs/paired_mining_comparison_v1.json",
            note_path,
        ]
    )
    artifacts.update(GROUP / name for name in DOCS)
    freeze = {
        "version": "1.0.0",
        "date": "2026-11-25",
        "status": "FROZEN_READY_FOR_MINING_NOT_EXECUTED",
        "scope": rules["scope"],
        "comparison_protocol_sha256": sha(BASE / "configs/paired_mining_comparison_v1.json"),
        "input_files": input_files,
        "common_ids_sha256_sorted_compact_json": units["common_ids_sha256_sorted_compact_json"],
        "source_sha256": summary["source_sha256"],
        "production_inputs_modified": 0,
        "segmentation_revision_triggered": False,
        "previous_models_invalidated": 0,
        "denominator_comparison": [
            {"metric": name, "old": n, "new": n, "delta": 0} for name, n in metrics
        ],
        "selected_parameters": rules["selected_parameters"],
        "execution_status": rules["execution_status"],
        "acceptance": {
            "independent_checks": audit["checks"],
            "independent_errors": 0,
            "protocol_checks": len(review["checks"]),
            "blocking_findings": 0,
        },
        "previous_manifest_sha256": receipt["previous_manifest_sha256"],
        "previous_document_relocations": receipt["previous_document_relocations"],
        "history_checks": {
            "boundary_artifacts": previous_count,
            "granularity_artifacts": granularity_count,
            "kmeans_artifacts": kmeans_count,
            "raw_matches": 216,
        },
        "next_step": "Run finite fine/coarse x Apriori/PrefixSpan candidate mining, retaining completion/budget states before choosing S_fine and S_four.",
        "artifacts": [
            {
                "path_from_group": str(p.relative_to(GROUP)),
                "bytes": p.stat().st_size,
                "sha256": sha(p),
            }
            for p in sorted(artifacts)
        ],
    }
    save(freeze_path, freeze)
    for entry in freeze["artifacts"]:
        assert sha(GROUP / entry["path_from_group"]) == entry["sha256"]
    link_count = 0
    for p in [note_path] + [GROUP / name for name in DOCS]:
        for target in re.findall(r"\]\(([^)]+)\)", p.read_text(encoding="utf-8")):
            target = target.strip("<>").split("#")[0]
            if not target or "://" in target:
                continue
            assert (p.parent / target).exists(), (str(p), target)
            link_count += 1
    print(
        json.dumps(
            {
                "status": freeze["status"],
                "artifacts_verified": len(freeze["artifacts"]),
                "links_verified": link_count,
                "independent_checks": audit["checks"],
                "errors": 0,
                "common": len(common_ids),
                "mining_performed": False,
                "history_checks": freeze["history_checks"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
