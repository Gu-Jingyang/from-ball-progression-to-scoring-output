#!/usr/bin/env python3
"""Accept development mining/evaluation, evolve current docs, preserve old freezes.

This does not read held-out events, outcomes, or change any learned parameter.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
from urllib.parse import unquote

BASE = Path(__file__).resolve().parents[1]
GROUP = BASE.parent
PROJECT = GROUP.parent
OUT = BASE / "outputs/sequence_development_v1"
PRIOR = OUT / "provenance/previous_documents"
DOCUMENTS = [
    "当前进度.md",
    "IMPECT_Project_研究总纲.md",
    "项目文档/研究日志.md",
    "项目文档/项目要求对齐与自评.md",
    "README.md",
    "IMPECT_Project_实施/README.md",
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def verify_manifest(path, relocations):
    data = read(path)
    for item in data["artifacts"]:
        rel = item["path_from_group"]
        assert sha(GROUP / relocations.get(rel, rel)) == item["sha256"], rel
    return {
        "path_from_group": str(path.relative_to(GROUP)),
        "sha256": sha(path),
        "artifacts_verified": len(data["artifacts"]),
        "document_relocations": relocations,
    }


def replace_once(value, old, new):
    if new in value:
        return value
    assert value.count(old) == 1, old[:160]
    return value.replace(old, new, 1)


def evolve_documents():
    # Build from the saved previous stage, so rerunning this finalizer is idempotent.
    path = GROUP / "当前进度.md"
    text = (PRIOR / "当前进度.md").read_text(encoding="utf-8")
    text = replace_once(
        text,
        "# 当前进度：粗细挖掘输入与比较规则已冻结",
        "# 当前进度：三方法开发建模与顺序评估已完成",
    )
    text = replace_once(
        text,
        "Apriori/PrefixSpan、机会/state结果分析及90场时间复核待执行。",
        "Apriori/PrefixSpan四格挖掘与199次顺序参照已完成；机会/state及90场时间复核待执行。",
    )
    intro = """## 本轮关联与序列评估结果（2026-11-25）

本轮完成的是开发算法、候选发现与探索性评估，尚不能宣布完整课内外建模／研究验证结束。完整[模型评估报告](IMPECT_Project_实施/outputs/sequence_development_v1/开发关联与序列模型评估报告_v1.md)、[参数与模式冻结](IMPECT_Project_实施/outputs/sequence_development_v1/sequence_parameter_freeze.json)及[交付验收](IMPECT_Project_实施/outputs/sequence_development_v1/development_delivery_manifest.json)是当前依据。

- 同16,759条开发共同链／70,656动作完成细粗×Apriori/PrefixSpan×三档support；12格均完整、无超限，S_fine=S_four=0.5%（84链）。分段、token及所有原分母变化0。
- 细Apriori 1,218项集，全部覆盖7,788链（46.47%），等12单位覆盖25.08%；细PrefixSpan主约束234模式，全部覆盖7,342链（43.81%），等12单位覆盖21.09%。粗Apriori 2,859项集／59.28%，粗PrefixSpan 656主模式／57.15%；等12单位为41.72%／37.73%。
- 主gap≤1/span≤20秒；199次共享原动作置换、fine-only 12与联合24家族BH：24/24主展示路径超过打乱，但仍为探索性候选筛查。紧gap0/span10秒下，粗层两类重复横传及回到中场后横传共3条未超过参照（q=1），不能统一称连续套路。
- 细层主模式长度2/3/4为201/33/0，粗层198/290/168。细保留左右通道、粗提高组合覆盖，维持细主粗辅；更多粗模式不证明更准确，不能因细层无频繁4步就改分段。
- 独立挖掘／比较1,734,673项、顺序454,614项，均0错误；保留原8条语义病例，新增9场／52动作／434项原事件核验0错误。榜首带球→传中可夹一次地传、由不同球员完成；粗四步可属退回中场组织，均不能夸大命名。
- 完整输出、全部主展示、同multiset真实异序与family残差都保留。没有读取90场事件或以xG/进球挑路径，课外完整资格证据仍未关闭。

"""
    text = text.replace("## 本轮开发建模结果\n", intro + "## 既有K-means开发结果\n", 1)
    text = text.replace(
        "K-means有限开发已执行并冻结粗行为主方案；support、主路径及三方法完整冻结待后续执行，既定顺序/匹配/展示约束沿用",
        "K-means与四格关联／序列开发已完成；support、全部主展示及三方法开发决定已绑定冻结；机会/state和时间复核待执行",
    )
    text = text.replace(
        "这不等于粗层更好，也不代表序列挖掘已完成。正式粗细模式覆盖/跨比赛/原路径对照仍待执行。",
        "当时的轻量计数不代表挖掘结果；其后的正式覆盖、跨比赛、原路径和置换对照已完成，见本轮模型评估报告。",
    )
    start = text.index("## 下一阶段从哪里开始")
    end = text.index("## 交付入口", start)
    text = (
        text[:start]
        + """## 下一阶段从哪里开始

**预处理、K-means和四格关联／序列开发已完成。下一步是应用冻结模型做90场时间复核，不继续随意调support、token或k。** 使用现有转换／词典／质心、主模式和gap/span，报告全部冻结主模式的支持保持、比赛与parent覆盖、未知/OOV、主粗细一致性；不能只留下成功复现的模式。

随后按同local首次合格完成点追踪严格后续机会，并重建完成时的比分／分钟／人数等state。先前射门不归到未来路径，锚点射门单列。主分析覆盖落后／持平／领先，不限落后一球；以共同支持与样本规模限制球队比较。模式、供给观察覆盖、机会数量／质量和终结效率分开。

从重复事实到训练目标仍需这一层证据：先做有条件的球队诊断，再写训练试验假设。课内两类方法已实际实现，PrefixSpan的完整课外资格待完整教学范围证据，正式报告／展示／贡献记录也尚未完成。

"""
        + text[end:]
    )
    path.write_text(text, encoding="utf-8")

    path = GROUP / "IMPECT_Project_研究总纲.md"
    text = (PRIOR / "IMPECT_Project_研究总纲.md").read_text(encoding="utf-8")
    text = text.replace(
        "Apriori/PrefixSpan及机会/state分析待执行。",
        "Apriori/PrefixSpan开发与探索性顺序评估已验收，机会/state与90场时间复核待执行。",
        1,
    )
    text = text.replace(
        "路径挖掘尚未执行。",
        "路径挖掘与199次共享置换开发评估已完成，当前只支持候选有球接续结构。",
        1,
    )
    text = text.replace("当前均未选择；原网格", "本轮前均未选择；原网格", 1)
    text = text.replace(
        "下一步才执行有限候选枚举、受约束支持及顺序/原路径/复现核验，本轮没有模式或机会结果。",
        "该输入冻结阶段没有模式或机会结果；后续开发已完成，见以下结案记录。",
        1,
    )
    marker = "## 5. 固定的方法组合：K-means＋Apriori＋PrefixSpan"
    section = """### 4.5 四格开发结案与解释边界（2026-11-25）

完整[模型评估](IMPECT_Project_实施/outputs/sequence_development_v1/开发关联与序列模型评估报告_v1.md)已完成预定12格；S_fine=S_four=0.5%，主共同分母16,759不变。细Apriori1,218、主约束PrefixSpan234，完整覆盖46.47%／43.81%；粗2,859／656，59.28%／57.15%。各格主展示上限12，全部候选、粗family残差及重复模式留存。细层主约束201个2步、33个3步、0个4步；粗层198/290/168，维持细主粗辅，不改分段或重新选择粒度。

199次细粗共享置换完成；24条主展示路径都高于参照、联合BH q=0.005，但它们是样本内探索性顺序筛查。紧gap0/span10秒下粗层3条不超过参照，说明不能把含夹杂动作的循环写成连续横传。原事件证明带球→传中可以不同球员且夹地传；前场到达后的四步链也可能退到中场。保留这些反例，不因模型名称改写足球事实。

三方法开发参数与完整主展示见[冻结文件](IMPECT_Project_实施/outputs/sequence_development_v1/sequence_parameter_freeze.json)。从此先做90场时间复核、完成时state与后续机会，再做球队诊断；不按xG换模式，不以当前顺序结果证明效果或训练收益。独立数值1,734,673项、顺序454,614项、原事件新增434项均0错误。全体16,266次主到达、18,137条全链、1,378条既有排除和1,949条K-means未赋类均留账，分母变化0。

"""
    text = text.replace(marker, section + marker, 1)
    text = text.replace(
        "| PrefixSpan | 拟采用课外序列扩展；", "| PrefixSpan | 已实现的候选课外序列扩展；", 1
    )
    text = text.replace(
        "全部预处理及K-means开发、解释对照、病例与独立审计已完成；Apriori/PrefixSpan、机会/state与时间复核待实施",
        "全部预处理、K-means与四格关联／序列开发、199次顺序参照和独立审计已完成；机会/state与时间复核待实施",
    )
    old = "下一阶段依次完成：**同链Apriori/PrefixSpan开发与顺序增量核验 → 三方法已选参数与主模式完整冻结 → 时间留出复核 → 机会/state与技术分析。**"
    new = "四格关联／序列开发及顺序增量核验已完成，三方法开发决定已完整冻结。下一阶段依次完成：**90场时间留出复核 → 首次完成后机会与完成时state → 球队诊断与训练试验假设。**"
    text = replace_once(text, old, new).replace(
        "support仍由开发侧决定。",
        "support已在开发侧按完整性规则固定为0.5%，不在留出侧重新选择。",
        1,
    )
    path.write_text(text, encoding="utf-8")

    path = GROUP / "项目文档/项目要求对齐与自评.md"
    text = (PRIOR / "项目文档/项目要求对齐与自评.md").read_text(encoding="utf-8")
    text = text.replace(
        "全部预处理及K-means开发已完成；36维k=2为粗行为基线，Apriori/PrefixSpan、机会/state与时间复核待实施。",
        "全部预处理及三方法开发与探索性顺序评估已完成；36维k=2为粗行为基线，机会/state与90场时间复核待实施。",
        1,
    )
    text = text.replace(
        "尚未完成三方法挖掘实验或最终提交。",
        "三方法开发挖掘与探索性比较已实际完成；尚未完成最终验证、足球解释或课程提交。",
        1,
    )
    text = text.replace(
        "K-means开发及粗行为解释已完成，Apriori和三方法实质比较待实施；未据此宣称两类要求已完成",
        "K-means聚类＋Apriori关联两类已实际实现与开发评估；正式解释与时间复核仍须完成",
    )
    text = text.replace(
        "设计已落实，待实验；不是同任务速度排名",
        "开发已完成同分母覆盖、约束、family、真实路径和199次置换；留出保持与足球结果待完成，不是同任务速度排名",
    )
    text = text.replace(
        "设计已落实，待实验 |", "开发指标已有真实结果，机会/state与留出结果待完成 |"
    )
    text = text.replace(
        "三方法挖掘待实施", "三方法开发、比较与置换已实施；最终时间／足球分析待完成"
    )
    text = text.replace("三方法及评估待实施", "三方法及开发评估已实施；最终验证待完成")
    text = text.replace(
        "下一步按开发协议运行三方法与对照，冻结已选参数后再复核留出；",
        "三方法与开发对照已完成、参数与主展示已冻结；下一步应用到90场时间留出并做机会/state解释；",
        1,
    )
    text += """
## 7. 本轮实际模型评估与关闭边界（2026-11-25）

[模型评估报告](../IMPECT_Project_实施/outputs/sequence_development_v1/开发关联与序列模型评估报告_v1.md)及[课程复核](../IMPECT_Project_实施/outputs/sequence_development_v1/course_requirement_review.md)提供真实证据。细／粗×Apriori／PrefixSpan×三档均完整；0.5%为共同阈值。细项集1,218／主序列234，粗2,859／656；四格相同16,759链分母及12展示预算。24条主序列均通过199次置换探索性筛查；紧约束粗层3条阴性结果保留。数值／比较1,734,673、置换454,614检查均0错误，原事件新增434检查0错误。

可关闭开发算法拟合和候选发现；课内两类方法已实际实现，PrefixSpan实现和实质比较也不再是空计划。**不能称完整课内外建模要求全部结束**：课外资格仍缺完整教学范围，冻结后90场复核、首次完成后机会、完成时state与球队技术解释尚未执行；正式报告、文献、展示/demo与个人贡献仍需交付。199次置换和90场是本组承诺，不能当课程原文强制项，也不能事后因结果不理想取消。

无需为了数量再加模型。当前阴性发现与边界是分析成果的一部分：K-means只能作粗行为基线；粗层高覆盖不证明更好；顺序超打乱不证明有效套路；不同供球类型的确认接收率不能排名供给质量。
"""
    path.write_text(text, encoding="utf-8")

    path = GROUP / "项目文档/研究日志.md"
    text = (PRIOR / "项目文档/研究日志.md").read_text(encoding="utf-8")
    text += """
## 2026-11-25｜四格开发挖掘、顺序评估与三方法开发冻结

- 执行者：Codex主线程；独立任务负责挖掘／比较数值审核、原路径／课程核验、置换独立重构。研究者姓名与实际小组贡献尚待成员填写，不虚构人类分工。
- 问题：固定同分母的细粗输入后，关联与序列分别发现什么；是否超过普通组成与随机先后；这一步能否宣布课内外建模完成。
- 实际执行：读取已有完整四格产物而未重复冒充新实验；核验全部三档support、受约束occurrence、候选与展示，然后新增199次共享位置置换与完整multiset实际异序目录。S_fine=S_four=0.5%，12格均完整、无超限；未按xG/进球挑模式，未读取留出事件。
- 结果：细Apriori1,218项集／1,126规则，主PrefixSpan234；粗2,859／6,213规则与656主序列。全部合格覆盖分别46.47%／43.81%／59.28%／57.15%；等12单位25.08%／21.09%／41.72%／37.73%。细主序列2/3/4步201/33/0，粗198/290/168。24条冻结主序列主约束探索性联合q=.005，紧约束粗层三条q=1，完整负结果保留。
- 原事件：保留8条建模前语义病例；新增9场52动作434项核验0错误。带球→传中可能夹地传且不同球员；粗层四步可为回到中场的组织。不得写成持球者直接起球或持续纵深推进。
- 独立审核：生产与完整比较1,734,673项0错误；置换454,614项0错误，6次完整replicate重构432个支持单元与共享指纹。全部24模式/三约束观测与p/q重算；不是199次null全量重复审计。PrefixSpan原运行缺当时miner源码hash，当前源码已捕获且输出全数独立重建，不补造历史hash。
- 变更原因与范围：本轮无可确认分段或数据错误；分段0.1.0、样本政策1.0.0、token/预处理1.1.0不变，无生产表重建、ID重排、词典补全或K-means重新拟合。新增开发发现／评估产物与当前文档，原冻结文件不回写。

|分母|本轮前|本轮后|差值|
|---|---:|---:|---:|
|开发比赛|216|216|0|
|主到达episode|16,266|16,266|0|
|全部主local交集|18,137|18,137|0|
|共同链|16,759|16,759|0|
|既有排除链|1,378|1,378|0|
|共同空／单动作链|694／5,281|694／5,281|0|
|共同原动作|70,656|70,656|0|
|聚类入模／未赋类|14,317／1,949|14,317／1,949|0|

- 决定：维持fine6为主、coarse4为粒度对照，冻结0.5%、全部主展示、约束与完整候选路径，不选粒度赢家。K-means粗行为基线保持原决定；三方法开发可收口，课内外全部建模／研究验证尚不能关项，PrefixSpan完整课外资格仍待证。
- 下一步：冻结后90场全主模式时间复核，再建首次合格完成后机会与完成时state表，完成条件化球队诊断和训练试验假设；不继续结果导向调参。
- 产物：[开发模型评估](../IMPECT_Project_实施/outputs/sequence_development_v1/开发关联与序列模型评估报告_v1.md)、[三方法开发决定](../IMPECT_Project_实施/outputs/sequence_development_v1/sequence_parameter_freeze.json)、[完整交付清单](../IMPECT_Project_实施/outputs/sequence_development_v1/development_delivery_manifest.json)。所有前阶段入口版本快照在本轮provenance，旧清单用重定向核验，避免新旧口径混用。
"""
    path.write_text(text, encoding="utf-8")

    path = GROUP / "README.md"
    text = (PRIOR / "README.md").read_text(encoding="utf-8")
    text = text.replace(
        "下一步为同链Apriori/PrefixSpan与顺序信息检验。",
        "同链Apriori/PrefixSpan与199次顺序评估已完成，下一步为冻结后90场时间复核与机会/state诊断。",
        1,
    )
    text = text.replace(
        "没有频繁模式、机会优劣、球队排名或训练效果结论；90场尚未做模型复核。",
        "开发频繁模式与探索性顺序结果已有，仍没有机会优劣、球队排名或训练效果结论；90场尚未做模型复核。",
        1,
    )
    text += """
最新[关联／序列模型评估](IMPECT_Project_实施/outputs/sequence_development_v1/开发关联与序列模型评估报告_v1.md)包括全部四格、相同预算、置换阴性结果、真实路径及课程完成判断。细主粗辅，support0.5%；所有原分母变化0。[开发参数与主模式](IMPECT_Project_实施/outputs/sequence_development_v1/sequence_parameter_freeze.json)已冻结，课外完整资格与最终研究验证仍有待完成。
"""
    path.write_text(text, encoding="utf-8")
    path = BASE / "README.md"
    text = (PRIOR / "IMPECT_Project_实施/README.md").read_text(encoding="utf-8")
    text = text.replace(
        "当前已完成全部预处理及K-means开发：", "当前已完成全部预处理及三方法开发：", 1
    )
    text = text.replace(
        "Apriori/PrefixSpan、机会/state及90场时间复核待执行。",
        "Apriori/PrefixSpan与199次顺序开发评估已完成；机会/state及90场时间复核待执行。",
        1,
    )
    text = text.replace(
        "下一步为同一16,759条开发local链上的Apriori/PrefixSpan、无序—有序及打乱参照；全部开发决定完成后再冻结support和主模式，进入90场时间复核。",
        "同一16,759条开发local链上的Apriori/PrefixSpan、无序—有序及打乱参照已完成；全部开发决定、support和主展示已冻结，下一步进入90场时间复核。",
        1,
    )
    text = text.replace(
        "不表示预处理未完成或三方法已全部完成。",
        "这一资格证据缺口不影响预处理和开发算法已完成的事实，也不等于完整研究验证结束。",
        1,
    )
    text += """
## 关联／序列开发复现与最新交付

完整结果见[开发模型评估](outputs/sequence_development_v1/开发关联与序列模型评估报告_v1.md)，冻结见[sequence_parameter_freeze.json](outputs/sequence_development_v1/sequence_parameter_freeze.json)。在项目根目录，用既有锁定环境依次运行：

```sh
Group/IMPECT_Project_实施/.venv-models/bin/python Group/IMPECT_Project_实施/src/run_apriori_development.py
Group/IMPECT_Project_实施/.venv-models/bin/python Group/IMPECT_Project_实施/src/run_prefixspan_development.py
Group/IMPECT_Project_实施/.venv-models/bin/python Group/IMPECT_Project_实施/src/summarize_sequence_development.py
Group/IMPECT_Project_实施/.venv-models/bin/python Group/IMPECT_Project_实施/src/evaluate_sequence_order.py
Group/IMPECT_Project_实施/.venv-models/bin/python Group/IMPECT_Project_实施/src/audit_sequence_development.py --phase full
Group/IMPECT_Project_实施/.venv-models/bin/python Group/IMPECT_Project_实施/outputs/sequence_development_v1/order_evaluation_audit/independent_order_audit.py
Group/IMPECT_Project_实施/.venv-models/bin/python Group/IMPECT_Project_实施/src/report_sequence_development.py
Group/IMPECT_Project_实施/.venv-models/bin/python Group/IMPECT_Project_实施/src/finalize_sequence_development.py
```

原路径审阅重建入口为`outputs/sequence_development_v1/audit/review_displayed_paths.py`，它重建保存病例，不替代人工语义审核。旧预处理、K-means及输入freeze保持历史状态，不为同步文档重跑旧finalizer。运行用时／图形内部元数据可能变化；频繁候选、匹配支持及置换规范是复现对象。新的完整交付清单绑定当前文件哈希。
"""
    path.write_text(text, encoding="utf-8")


def main():
    audit = read(OUT / "audit/full_audit.json")
    order_audit = read(OUT / "order_evaluation_audit/independent_order_audit.json")
    assert audit["status"] == "ALL_MINING_NUMERICS_AND_COMPARISONS_PASS" and not audit["errors"]
    assert audit["audit_script_sha256"] == sha(BASE / "src/audit_sequence_development.py")
    for rel, digest in audit["sections"]["consumed_file_inventory"]["sha256"].items():
        assert sha(BASE / rel) == digest, rel
    assert order_audit["status"] == "PASS" and not order_audit["errors"]
    order = read(OUT / "order_evaluation/order_evaluation_summary.json")
    for rel, digest in order["source_sha256"].items():
        assert sha(BASE / rel) == digest, rel
    comp = read(OUT / "comparison/comparison_summary.json")
    assert comp["selected_fine_support"] == comp["selected_four_cell_support"] == 0.005
    assert len(comp["threshold_status"]) == 12 and all(
        r["complete"] for r in comp["threshold_status"]
    )
    raw = read(OUT / "raw_path_review.json")
    assert not raw["checks"]["failures"] and not raw["post_mining_review"]["checks"]["failures"]
    for rel in DOCUMENTS:
        saved = PRIOR / rel
        if not saved.exists():
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(GROUP / rel, saved)
    # Follow each previous manifest's exact historical document locations.
    relocation_now = {rel: str((PRIOR / rel).relative_to(GROUP)) for rel in DOCUMENTS}
    previous = [
        verify_manifest(
            BASE / "outputs/paired_mining_inputs_v1/paired_input_freeze_v1.json", relocation_now
        )
    ]
    receipt = read(
        BASE / "outputs/paired_mining_inputs_v1/provenance/previous_delivery_verification.json"
    )
    previous.append(
        verify_manifest(
            GROUP / receipt["previous_manifest_path_from_group"],
            receipt["previous_document_relocations"],
        )
    )
    receipt = read(
        BASE / "outputs/boundary_cause_audit_v1/provenance/previous_delivery_verification.json"
    )
    previous.append(
        verify_manifest(
            GROUP / receipt["previous_manifest_path_from_group"],
            receipt["previous_document_relocations"],
        )
    )
    gran = read(GROUP / receipt["previous_manifest_path_from_group"])
    km_relocations = {**relocation_now, **gran["previous_document_relocations"]}
    previous.append(
        verify_manifest(
            BASE / "outputs/kmeans_development_v1/development_delivery_manifest.json",
            km_relocations,
        )
    )
    # Verify document and raw-source review hashes, routing changed master docs to snapshots.
    review_checks = []

    def review_sources(value):
        if isinstance(value, list):
            for child in value:
                review_sources(child)
        elif isinstance(value, dict):
            if "sha256" in value and "path_from_project" in value:
                rel = value["path_from_project"]
                target = PROJECT / rel
                if rel.startswith("Group/") and rel[6:] in relocation_now:
                    target = GROUP / relocation_now[rel[6:]]
                assert sha(target) == value["sha256"], rel
                review_checks.append(rel)
            elif "sha256" in value and "path_from_sequence_output" in value:
                assert sha(OUT / value["path_from_sequence_output"]) == value["sha256"]
                review_checks.append(value["path_from_sequence_output"])
            for child in value.values():
                review_sources(child)

    review_sources(raw)
    review_sources(read(OUT / "course_requirement_review.json"))
    # The source raw season remains untouched; no boundary/denominator revision.
    raw_sha = read(BASE / "outputs/boundary_cause_audit_v1/boundary_cause_summary.json")[
        "raw_match_file_sha256"
    ]
    rawdir = GROUP / "IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"
    for mid, digest in raw_sha.items():
        assert sha(rawdir / f"events_{mid}.json") == digest, mid
    save(
        OUT / "provenance/history_verification_at_delivery.json",
        {
            "date": "2026-11-25",
            "previous_manifests": previous,
            "previous_artifacts_verified": sum(x["artifacts_verified"] for x in previous),
            "review_source_records_verified": len(review_checks),
            "raw_development_files_verified": len(raw_sha),
            "current_document_previous_stage_locations": relocation_now,
            "errors": [],
        },
    )
    selections = read(OUT / "comparison/selected_patterns.json")["patterns"]
    candidates = []
    for folder in ("apriori", "prefixspan"):
        for file in sorted((OUT / folder).rglob("*")):
            if file.is_file():
                candidates.append(
                    {"path_from_sequence_output": str(file.relative_to(OUT)), "sha256": sha(file)}
                )
    km = BASE / "outputs/kmeans_development_v1/kmeans_parameter_freeze.json"
    freeze = {
        "version": "1.0.0",
        "date": "2026-11-25",
        "status": "ALL_THREE_METHOD_DEVELOPMENT_DECISIONS_FROZEN_NOT_TEMPORALLY_VALIDATED",
        "input_freeze": {
            "path_from_implementation": "outputs/paired_mining_inputs_v1/paired_input_freeze_v1.json",
            "sha256": sha(BASE / "outputs/paired_mining_inputs_v1/paired_input_freeze_v1.json"),
        },
        "kmeans_component": {
            "path_from_implementation": str(km.relative_to(BASE)),
            "sha256": sha(km),
            "decision": "Keep full36/k2/seed23 as coarse behavior baseline; k7 diagnostic only.",
        },
        "support_fine": 0.005,
        "support_four": 0.005,
        "minimum_chain_count": 84,
        "chain_denominator": 16759,
        "all_main_local_intersections": 18137,
        "existing_excluded": 1378,
        "main_episodes": 16266,
        "unassigned_kmeans": 1949,
        "all_denominator_changes": 0,
        "granularity": "fine6 primary, coarse4 fixed sensitivity; no winner selected",
        "primary_constraint": {
            "max_intervening_progression_actions": 1,
            "max_span_ticks": 200000,
            "tick_seconds": 0.0001,
        },
        "sensitivity_constraints": {"gap0_span10": [0, 100000], "gap2_span20": [2, 200000]},
        "all_frozen_report_entries": [
            {
                "view": r["view"],
                "representation": r["representation"],
                "method": r["method"],
                "display_rank": r["display_rank"],
                "pattern_id": r["pattern_id"],
                "items": r["items"],
                "token_strings": r["token_strings"],
                "constraint": r["constraint"],
            }
            for r in selections
        ],
        "report_entries_including_identical_views": len(selections),
        "unique_displayed_units": len(
            {(r["representation"], r["method"], tuple(r["items"])) for r in selections}
        ),
        "selected_full_record": {
            "path_from_sequence_output": "comparison/selected_patterns.json",
            "sha256": sha(OUT / "comparison/selected_patterns.json"),
        },
        "complete_candidate_artifacts": candidates,
        "interpretation_rules": [
            "No tactic, decision-quality, supply superiority, or training-effect claims from support/shuffle alone.",
            "gap1 allows an omitted original progression action; different players can complete a pattern.",
            "Full multisets, repetitions, raw context, family residual and selective missingness remain explicit.",
            "First qualifying completion in same local anchors future opportunity; prior/at-anchor shots are separate.",
            "Keep supply observation coverage, opportunity quantity/shot-xG, and finishing separate.",
        ],
        "temporal_next": "Apply all frozen transformations/centroids/dictionaries/patterns to the existing 90 matches; no refit, support reselection, vocabulary expansion or winner filtering.",
        "temporal_validation_performed": False,
        "chance_state_analysis_performed": False,
        "beyond_lecture_eligibility_confirmed": False,
        "source_limit": "Original PrefixSpan run omitted contemporaneous miner source hash; current source inventory and exhaustive independent output verification are bound by delivery.",
    }
    save(OUT / "sequence_parameter_freeze.json", freeze)
    evolve_documents()
    evaluation = read(OUT / "model_evaluation_summary.json")
    evaluation["stage"] = "DEVELOPMENT_DISCOVERY_AND_EXPLORATORY_EVALUATION_ACCEPTED_FROZEN"
    save(OUT / "model_evaluation_summary.json", evaluation)
    # Check links after new freeze exists; delivery path is reserved until saved below.
    checked, broken = 0, []
    delivery_path = OUT / "development_delivery_manifest.json"
    md_files = [GROUP / x for x in DOCUMENTS] + list(OUT.rglob("*.md"))
    # Exact historical snapshots keep links relative to their original locations;
    # current human-facing documents are the link-validation surface.
    md_files = [p for p in md_files if OUT / "provenance" not in p.parents]
    for file in md_files:
        body = file.read_text(encoding="utf-8")
        body = re.sub(r"```.*?```", "", body, flags=re.S)
        for link in re.findall(r"\[[^\]]*\]\(([^)]+)\)", body):
            target = link.strip().strip("<>").split("#", 1)[0]
            if not target or re.match(r"^[a-zA-Z]+:", target):
                continue
            destination = (file.parent / unquote(target)).resolve()
            checked += 1
            if destination != delivery_path and not destination.exists():
                broken.append({"file": str(file.relative_to(GROUP)), "target": link})
    assert not broken, broken
    acceptance = {
        "status": "PASS",
        "date": "2026-11-25",
        "denominator_changes": 0,
        "mining_comparison_independent_checks": audit["checks"],
        "mining_errors": 0,
        "order_independent_checks": order_audit["checks"],
        "order_errors": 0,
        "pre_model_raw_case_checks": raw["checks"]["total"],
        "post_model_raw_case_checks": raw["post_mining_review"]["checks"]["total"],
        "previous_artifacts_verified": sum(x["artifacts_verified"] for x in previous),
        "raw_development_files_verified": len(raw_sha),
        "local_markdown_links_checked": checked,
        "broken_local_links": broken,
        "full_course_modeling_complete": False,
        "current_files_only": "Final artifact list binds current code/results; no claim of absent historical execution hashes.",
    }
    save(OUT / "delivery_acceptance.json", acceptance)
    files = {
        p
        for p in OUT.rglob("*")
        if p.is_file() and p != delivery_path and "__pycache__" not in p.parts
    }
    files.update(
        BASE / "src" / name
        for name in [
            "run_apriori_development.py",
            "run_prefixspan_development.py",
            "summarize_sequence_development.py",
            "audit_sequence_development.py",
            "evaluate_sequence_order.py",
            "report_sequence_development.py",
            "finalize_sequence_development.py",
        ]
    )
    files.update(GROUP / x for x in DOCUMENTS)
    files.add(BASE / "requirements-models.lock.txt")
    artifacts = [
        {"path_from_group": str(p.relative_to(GROUP)), "sha256": sha(p), "bytes": p.stat().st_size}
        for p in sorted(files)
    ]
    save(
        delivery_path,
        {
            "version": "1.0.0",
            "date": "2026-11-25",
            "status": "DEVELOPMENT_MINING_AND_EXPLORATORY_EVALUATION_COMPLETE",
            "parameters_frozen": True,
            "temporal_validation_performed": False,
            "chance_state_analysis_performed": False,
            "full_course_modeling_complete": False,
            "acceptance": acceptance,
            "previous_manifests": previous,
            "current_document_previous_stage_locations": relocation_now,
            "reproduction": "See implementation README and report; retain original inputs/freeze and pinned runtime. Runtime/figure metadata may differ when rerun.",
            "artifacts": artifacts,
        },
    )
    for item in read(delivery_path)["artifacts"]:
        assert sha(GROUP / item["path_from_group"]) == item["sha256"]
    print(
        json.dumps(
            {
                "status": "PASS",
                "artifacts": len(artifacts),
                "links": checked,
                "old_artifacts_verified": acceptance["previous_artifacts_verified"],
                "denominator_changes": 0,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
