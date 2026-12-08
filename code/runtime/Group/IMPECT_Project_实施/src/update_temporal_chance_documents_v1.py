#!/usr/bin/env python3
"""Evolve current navigation after results; prior manifests use exact snapshots."""

import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
GROUP = BASE.parent
TEMP = BASE / "outputs/temporal_recheck_v1"
PRIOR = TEMP / "provenance/previous_documents"


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def prior(name):
    return (PRIOR / name).read_text(encoding="utf-8")


def main():
    s = read(BASE / "outputs/football_diagnostics_v1/diagnostic_summary.json")
    a = read(BASE / "outputs/opportunity_state_v1/audit.json")
    assert a["status"] == "PASS"
    assert (
        read(
            BASE
            / "outputs/opportunity_state_v1/independent_review/final_opportunity_independent_audit.json"
        )["status"]
        == "PASS"
    )
    rel = "IMPECT_Project_实施/outputs/"
    refs = f"""- [90场固定协议时间复核报告]({rel}temporal_recheck_v1/90场固定协议时间复核报告_v1.md)：全部48支持、parent/比赛、粗细集合、敏感性与OOV。
- [机会与球队技术诊断报告]({rel}football_diagnostics_v1/90场机会与球队技术诊断报告_v1.md)：完整18队/48项、情境、图表和训练监测目标。
- [时间验收门控]({rel}temporal_recheck_v1/audit/temporal_acceptance_gate.json)、[机会独立后审]({rel}opportunity_state_v1/independent_review/final_opportunity_independent_audit.json)。
- [本轮最终验收]({rel}temporal_chance_delivery_v1/ready_for_reporting.json)与[新交付清单]({rel}temporal_chance_delivery_v1/delivery_manifest.json)：旧55项及继承233项保持可核验。"""
    status = f"""本轮已按冻结字典、转换、质心和全部48项完成90场应用，独立验收后才执行机会/state及球队描述。没有重新拟合、补词、筛选复现赢家、修改分段或重算开发分母。历史全季探索已披露，因此称“固定协议时间复现”。

90场主到达6,836，可赋类5,985，未赋类851（12.45%）；共同链6,911（289空、2,021单动作仍在分母），657未入共同链另留账。48项均覆盖61–90场，24项有序支持率保持比0.816–1.306；全48匹配parent并集2,937，不能相加各模式支持。12粗家族的实际细分支链并集等于粗直接匹配，99个旧细分支0复现仍保留，31个开发未见tuple仅描述。

机会/state与18队×48项已实际计算。联赛48项中{s["all48_league_complete_outcome_threshold_met"]}项达到完整local后续机会分母门槛；90场864个球队×模式格中{s["team_pattern_complete_outcome_threshold_met"]}格达到100观察/5场，{s["team_pattern_standardized_chance_threshold_met"]}格达到标准化后同一门槛。低样本率null、不放宽门槛。球队结论侧重供给使用结构与整体到达机会画像；稀疏路径不下训练处方。"""
    progress = f"""# 当前进度：90场固定应用、机会/state与球队描述已完成

更新：2026-11-25。研究主线为**首次可确认到达前场之后的有球接续与机会生成**。本文件为当前入口；本轮之前的进度原文完整保存在[历史快照]({rel}temporal_recheck_v1/provenance/previous_documents/当前进度.md)。以下`outputs/`均相对实施目录。

{status}

## 本轮证据入口

{refs}

## 分母与规则没有混用

| 单位 | 216场开发 | 90场时间复现 | 本轮规则变化 |
|---|---:|---:|---|
| 主到达/parent | 16,266 | 6,836 | 0 |
| 聚类可赋类 | 14,317 | 5,985 | 0 |
| 聚类未赋类 | 1,949 | 851 | 原资格留null |
| local×episode交集 | 18,137 | 7,568 | 0 |
| 共同可判定链 | 16,759 | 6,911 | 0 |
| 未入共同链 | 1,378 | 657 | 原观察留账 |

链support使用各侧共同链分母；球队使用率以全部主到达为分母并另报全窗口可判定子集。90场有6,256次到达至少含一条共同链，6,125次全窗口模式缺席可判定，这两个数不能互换。头球备选为同一数据的敏感性表示，不能相加为独立样本。

## 模型评估与解释边界

- K-means：原36维转换逐条重算最大差0，加载原质心，六组既有模型对照均只作固定预测。k2为4,479/1,506，两簇均90场；k7全部7簇与未赋类覆盖保留。去规模ARI=0.4302，仅规模ARI=0.0460，仍只支持粗行为分层，不能命名两种完整战术踢法。
- Apriori/PrefixSpan：原48单位、72视图全部保留。24个无序只称组合；21重复有球接续、1间隔敏感接续、2同类重复家族沿旧冻结。开发199次打乱、四块/独立比赛及真实反例证据继续有效；时间再出现不证明有效套路。
- 粗细：按匹配链集合关联，不相加细支持。重复token按真实不同slot匹配，固有与粗化诱发分别报告。全部单位当前均为2动作，不能称48种完整战术。
- OOV：主观察35,223动作中的53 OOV（44种原语义）与584几何未知分开，637 barrier原位断开，不补词、不用粗化救回。排除链已知阳性仅作下界。
- 时间复核独立检查：输入/原slot枚举1,618,795，转换/质心524,208，全部匹配/最早锚865,164；均0错误。它们核内部规则数值，不替代录像真值。

## 机会、比分情境与球队分析已做什么

全部parent×模式按最早合格末动作起点锚，只追踪原local×episode交集严格后续；完成前/当点/后分开。使用结构取首次FT事件before-state，机会取模式完成事件before-state，behind/level/ahead及分钟、主客场、11v11/other/unknown均留账。BOX取实际确认接触，已到BOX者不再进入首次BOX风险集；端点不是到达。

唯一SHOT事实与多对多模式关系分开；完整已知无射门可为0，右删失未知保留null与阳性下界。供给覆盖按动作类型单报，不跨类型以确认接收率裁决优劣。原始机会/使用率给1,000次整场bootstrap区间；球队共同格标准化仅为描述点估计，无标准化CI，空格不补零。

18队全部画像、24有序路径使用差图、48项机会表、三种语义预选例的比分×分钟11v11格及AP对应参照均已生成。训练转译给可观察的接续、纵深、实际接触和起脚质量指标；不宣称最优战术、球员决策优劣或训练有效性。

## 实施中断与版本记录

首轮机会连接在第1场开发比赛遇到旧派生秒数的浮点尾数，精度断言终止，尚未读验证机会。attempt01脚本/预审/partial/异常精确保留。attempt02在275场因合法50微秒接触事件中止，开发16,266/验证4,499主到达partial已读取（验证到达59场、13,847个模式完成锚58场），未形成最终汇总；全939,200原时钟审计有98条非100微秒事件，无PASS/DRIBBLE。通用接触/arrival保留原Decimal精度、非100微秒ticks留null；推进完成锚仍用冻结整数ticks，remaining精确Decimal差。复审明确后次修复在部分验证读取后，合同、字典、分段、模式、窗口与新旧开发/验证分母变化0，详见[runtime修复日志]({rel}opportunity_state_v1/runtime_repair_log.json)。不是分段协议修正，也未用结果调整精度口径。

## 仍需完成的课程交付

现在可以关闭本轮固定模型时间应用和描述性足球分析执行；不能把整个课程项目称为已交付。下一步是用这些结果写正式研究报告与Related Work、做12分钟展示和demo、记录三人实际贡献，并核实PrefixSpan是否超出完整课堂教学范围。SHOT→GOAL尚未独立验收，进球、终结效率及G−xG保持null；该次要扩展不阻塞当前供给/机会研究。

最新旧交接zip是此前时间点的快照，不自动包含本轮新实验；本轮未重打压缩包。
"""
    (GROUP / "当前进度.md").write_text(progress, encoding="utf-8")
    outline = prior("IMPECT_Project_研究总纲.md")
    headline, rest = outline.split("\n", 1)
    latest = f"""\n\n## 2026-11-25执行结果更新：固定应用与足球描述已验收

{status}

{refs}

后续解释必须继续遵守原大纲：完整全簇及选择性未赋类、含规模/去规模/仅规模对照；有序超过打乱只是必要非充分；供给确认覆盖不能跨类型评优；粗细按集合；完成时before-state、原local严格后续及首次BOX风险集。机会操作细则v1在读验证机会前保存，是旧v2协议的操作化补充，不冒称旧v2事前注册。标准化仅描述点估计，原始率有整场区间。实施时钟尾数修复及失败attempt保留，分段和所有开发分母0变化。

本轮研究产物已形成，但课外资格、正式报告/文献、展示/demo与实际个人贡献尚未完成。以下保留研究设计及较早阶段里程碑；其中“尚未执行”描述当时状态，当前完成情况以本节和当前进度为准。
"""
    outline = headline + latest + rest
    (GROUP / "IMPECT_Project_研究总纲.md").write_text(outline, encoding="utf-8")
    log = (
        prior("项目文档/研究日志.md")
        + f"""
## 2026-11-25｜90场固定协议时间应用、机会/state与18队诊断

**授权与顺序**：用户要求全部冻结字典/转换/质心/48项应用于90场，报告支持、比赛/parent、粗细、敏感性与OOV，之后再开展机会/state和球队诊断。执行计划与六主文档旧字节快照先保存；1235个provider文件3,219,236,109字节均核对，旧55+233交付可核验。没有refit、补词、重新挖掘或筛选复现赢家。

**时间复核**：90场6,836主到达，5,985赋类/851 null；k2=4479/1506，k7七层全报，转换差0。6,911共同链含289空/2021单动作；657排除链保留。48覆盖61–90场，24有序支持率保持0.816–1.306。匹配parent并集2937；12粗家族与实际细化集合并集精确相等，99旧分支零复现留账，31新tuple仅描述。OOV53/35223动作与几何未知584分开。独立1,618,795+524,208+865,164核对0错误，gate PASS绑定63文件后才授权机会读取。

**机会操作化**：旧v2冻结和来源原SHA不改；新增v1合同/预执行clarification在验证机会读取前保存，preexecution独立语义审阅PASS。最早parent×pattern原local窗口、完成before-state、raw-index严格后续、全parent既往BOX历史风险集、唯一SHOT/KPI82及多对多关系，完整/未知分开。全部48×2split、18×48×2split保留；使用结构arrival-before、机会completion-before分别报告。原始率1000次整场bootstrap(seed20261126)，球队标准化为共同格描述点估计无CI；usage用全联赛11v11主到达原参考，含18格排除与权重披露。

**中断与实施修复**：attempt01在第1场开发match遇到派生period_elapsed_s二进制尾数，100微秒精度断言中止，验证机会未读。旧script/原预审/partial输出/异常均保存；attempt02改从原raw_clock.gameTimeInSec与state原raw钟Decimal规范整数ticks，两路均复审PASS。attempt02在275场被合法50微秒接触事件拦截，已写开发16,266/验证4,499主到达partial（验证到达59场、13,847个模式完成锚58场）；未形成汇总或依据机会值改规则。全939,200原时钟审计有98条非100微秒事件(RECEPTION91/INTERCEPTION3/LBR4)，无PASS/DRIBBLE；通用接触/arrival保留原Decimal精度、非网格ticks为null，推进完成锚冻结整数ticks不变、remaining精确Decimal差。旧attempt02代码/预审/partial与已读范围保存，新预审明确after-partial算术修复，不冒称全程事前。修复的是实现读取和通用精度表示，窗口、模式、分段、合同原hash不变。详见[修复账](../{rel}opportunity_state_v1/runtime_repair_log.json)。

| 口径 | 本轮前 | 本轮后 | 规则/分母变化 |
|---|---:|---:|---:|
| 开发主到达 | 16,266 | 16,266 | 0 |
| 验证主到达 | 6,836 | 6,836 | 0 |
| 开发共同链 | 16,759 | 16,759 | 0 |
| 验证共同链 | 6,911 | 6,911 | 0 |
| 固定唯一单位/原视图 | 48/72 | 48/72 | 0 |

**实际发现与边界**：联赛完整local后续机会{s["all48_league_complete_outcome_threshold_met"]}/48项达到门槛，验证球队×模式{s["team_pattern_complete_outcome_threshold_met"]}/864格可报完整local机会率，标准化后{s["team_pattern_standardized_chance_threshold_met"]}/864；稀疏不填0/不处方。18队整体到达画像全部保留；高xG、接收确认率和顺序复现不提供因果战术效果。训练转译是监测/试验假设。SHOT→GOAL未审，所有进球/终结null。

**验收与下一步**：[时间报告](../{rel}temporal_recheck_v1/90场固定协议时间复核报告_v1.md)、[技术诊断](../{rel}football_diagnostics_v1/90场机会与球队技术诊断报告_v1.md)、[独立机会后审](../{rel}opportunity_state_v1/independent_review/final_opportunity_independent_audit.json)。本轮新manifest绑定当前docs，旧joint55项按新精确快照校验、历史233沿原映射；旧冻结/manifest不覆写。之后做正式报告/Related Work、12分钟展示/demo、课外完整范围核验与三人贡献，不重打此前zip。
"""
    )
    (GROUP / "项目文档/研究日志.md").write_text(log, encoding="utf-8")
    assess = prior("项目文档/项目要求对齐与自评.md")
    title, rest = assess.split("\n", 1)
    latest_assess = f"""\n\n## 最新实际验收状态（2026-11-25）

{status}

时间复核、机会/state与18队描述性技术诊断已实际完成，研究执行项已有结果；完整课程提交仍未完成。课内K-means/Apriori与候选课外PrefixSpan均有开发、对照、固定应用及解释证据；PrefixSpan的完整教学范围资格仍未关闭，不能据算法经典或高级字样保证bonus。

详见[当前进度](../当前进度.md)、[技术诊断](../{rel}football_diagnostics_v1/90场机会与球队技术诊断报告_v1.md)与[最终验收](../{rel}temporal_chance_delivery_v1/ready_for_reporting.json)。正式报告/Related Work、展示/demo及三人实际贡献仍待落实；goals/finishing扩展null。以下自评保留此前阶段记录，尚未执行类文字属于当时状态，以本节为最新。
"""
    (GROUP / "项目文档/项目要求对齐与自评.md").write_text(
        title + latest_assess + rest, encoding="utf-8"
    )
    root_readme = f"""# Group：IMPECT 德甲 Data Mining 项目

更新：2026-11-25。当前主线为**首次可确认前场到达后的有球接续与机会生成**。预处理、三方法开发及解释冻结、90场固定协议时间复现、机会/state与18队描述性技术诊断均已执行并验收；没有重新拟合、补词或筛选复现赢家。k2仅粗行为基线，全部k7与未赋类保留。

建议依次阅读[当前进度](当前进度.md)、[完整研究大纲](IMPECT_Project_研究总纲.md)、[课程要求与自评](项目文档/项目要求对齐与自评.md)及[代码复现入口](IMPECT_Project_实施/README.md)。

{refs}

| 目录 | 内容 |
|---|---|
| `IMPECT/` | 固定版本原始数据与供应商资料 |
| `IMPECT_Project_实施/` | 有效代码、配置、派生数据、审计和分阶段不可变模型结果 |
| `项目文档/` | 数据合同、课程自评及有日期的研究日志 |
| `参考资料/` | 本年度课程要求、评分标准及文献 |

主到达开发16,266/验证6,836，共同链16,759/6,911，开发规则与分母本轮0变化。未知/OOV/未赋类不补0；全部48单位/72视图和阴性保留。供给、机会、终结分开，SHOT→GOAL未审所以进球/终结null。球队路径稀疏格不作效果或训练处方；实际训练目标为可检验的过程监测假设。

正式课程报告、Related Work、12分钟展示/demo、三人贡献和课外完整范围资格仍待完成。旧StatsBomb候选与预实验不决定当前路线；历史阶段原文见各输出provenance快照。旧交接zip只含当时版本，本轮未重打包。
"""
    (GROUP / "README.md").write_text(root_readme, encoding="utf-8")
    impl = prior("IMPECT_Project_实施/README.md")
    first, rest = impl.split("\n", 1)
    impl = (
        first
        + f"""\n\n最新状态：90场固定字典/转换/质心/48项应用及独立验收、后续机会/state与18队描述性诊断均已完成。当前入口为[时间报告](outputs/temporal_recheck_v1/90场固定协议时间复核报告_v1.md)、[技术诊断](outputs/football_diagnostics_v1/90场机会与球队技术诊断报告_v1.md)及[新最终验收](outputs/temporal_chance_delivery_v1/ready_for_reporting.json)。旧冻结和分母不变，goals/finishing仍null。下列开发/冻结章节保留当时状态，原命令会重建其阶段产物，不应为了验证交付而覆写已冻结旧manifest。
"""
        + rest
    )
    impl += """
## 本轮固定时间应用与机会复现

新的代码入口按依赖顺序如下；从实施目录运行，先有固定原始数据和旧派生表。正常只需核验manifest，不重跑旧fit/finalizer。

```sh
.venv-models/bin/python src/apply_temporal_clusters_v1.py
.venv-models/bin/python src/apply_temporal_patterns_v1.py
.venv-models/bin/python src/independent_temporal_oracle_v1.py
.venv-models/bin/python src/independent_temporal_cluster_audit_v1.py
.venv-models/bin/python src/audit_temporal_patterns_v1.py
.venv-models/bin/python src/report_temporal_recheck_v1.py
```

`accept_temporal_recheck_v1.py`只在独立审计通过后首次生成不可覆盖gate；现存gate必须按原SHA核验。机会runner另需原合同、clarifications和当前源码绑定的独立预审，执行`analyze_opportunity_state_v1.py`后由`outputs/opportunity_state_v1/independent_review/audit_opportunity_outputs_v1.py`数值后审。两次精度中断保存在`execution_attempts/attempt01/`和`attempt02/`；后次已读部分验证，已明确披露。通用事件原Decimal精度保留，完成推进锚仍冻结整数ticks、remaining精确Decimal差，窗口/模式/分母0改；不能把partial或历史PASS当当前结果。

最终报告入口`report_football_diagnostics_v1.py`要求机会独立后审PASS；`update_temporal_chance_documents_v1.py`从精确旧文档快照更新当前导航；`finalize_temporal_chance_delivery_v1.py`写全新验收，不覆写旧joint/sequence manifest。全48、18队、null及下界保留。标准化仅描述点估计，原始率1000次整场bootstrap；不完整当null，SHOT→GOAL未审终结扩展null。

原55项与继承233项按各自快照重定向校验，映射见本轮execution_plan和旧joint manifest。开发前的大纲和各阶段代码/结果仍保留其历史含义。
"""
    (BASE / "README.md").write_text(impl, encoding="utf-8")
    print("UPDATED_SIX_CURRENT_DOCUMENTS_FROM_EXACT_PRIOR_SNAPSHOTS")


if __name__ == "__main__":
    main()
