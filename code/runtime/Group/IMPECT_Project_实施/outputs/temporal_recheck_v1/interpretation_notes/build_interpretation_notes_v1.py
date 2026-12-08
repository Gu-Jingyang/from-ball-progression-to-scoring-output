#!/usr/bin/env python3
"""Read frozen semantic inputs only; write a complete, unranked football index."""

from collections import Counter
from pathlib import Path
import hashlib
import json

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[2]
GROUP = BASE.parent
FROZEN = BASE / "outputs/joint_pattern_freeze_v2"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def bind(path):
    return {
        "path_from_group": str(path.relative_to(GROUP)),
        "sha256": sha(path),
        "bytes": path.stat().st_size,
    }


def save(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


DEPTH = {
    "OWN_BOX": "本方禁区",
    "FIRST_THIRD": "后场",
    "MIDDLE_THIRD": "中场",
    "FINAL_THIRD": "前场",
    "OPPONENT_BOX": "对方禁区",
}
SIDE = {"LEFT": "左侧区", "RIGHT": "右侧区", "CENTRE": "中路区"}
DIRECTION = {"FORWARD": "前向", "BACKWARD": "回向", "LATERAL": "横向", "STATIONARY": "原位"}
FORM = {
    "CARRY": "带球移动",
    "GROUND_PASS": "地面/斜向传球",
    "CROSS": "传中",
    "AERIAL_PASS": "空中供球",
    "HEADER": "头球",
}


def atom(token):
    fields = token.split("|")
    if len(fields) == 6:
        form, direction, start_side, start_depth, end_side, end_depth = fields
    else:
        assert len(fields) == 4
        form, direction, start_depth, end_depth = fields
        start_side = end_side = None
    return {
        "form": form,
        "direction": direction,
        "start_depth": start_depth,
        "end_depth": end_depth,
        "start_side": start_side,
        "end_side": end_side,
    }


def render(a):
    start = DEPTH[a["start_depth"]] + (SIDE[a["start_side"]] if a["start_side"] else "")
    end = DEPTH[a["end_depth"]] + (SIDE[a["end_side"]] if a["end_side"] else "")
    if start == end:
        return f"{start}内{DIRECTION[a['direction']]}{FORM[a['form']]}"
    return f"{start}→{end}的{DIRECTION[a['direction']]}{FORM[a['form']]}"


def project(token):
    f = token.split("|")
    return "|".join(f[i] for i in (0, 1, 3, 5)) if len(f) == 6 else token


def process_notes(p, atoms):
    forms = [a["form"] for a in atoms]
    dirs = [a["direction"] for a in atoms]
    depths = [(a["start_depth"], a["end_depth"]) for a in atoms]
    ordered = p["method"] == "prefixspan"
    metrics = [
        "每100个主到达的已确认使用下界，并列完整观察子集用量及未知比例",
        "独立比赛覆盖、parent并集与局部链支持；不同模式重叠不相加",
    ]
    if "CROSS" in forms:
        mechanism = "侧区带球与向禁区记录终点供给的衔接，值得在完成时情境和真实接触核验后研究。"
        limit = "不能据记录在BOX的传中终点宣称球已被队友接到、已完成禁区进入或已创造高质量机会；也不能把传中都叫高球。"
        metrics += [
            "固定粗家族内左/右侧细分支与供球起止纵深构成",
            "传中动作分母、确认队友/对手触球与未知接收并列；不与地面传球按确认接收率直接评优劣",
            "后续真正BOX接触和射门质量须在完成后独立统计，并显式标记路径已编码BOX终点",
        ]
    elif any(start == "FINAL_THIRD" and end == "MIDDLE_THIRD" for start, end in depths):
        mechanism = "可作为已到达前场后的回传与中场重组过程标记，待判断它在哪些情境下保留进攻接续。"
        limit = (
            "不能单凭回传推断被迫后撤、浪费进攻、诱压成功或主动控制节奏；当前有序项仍属间隔敏感。"
        )
        metrics += [
            "回传跨前场→中场的次数与之后中场横传接续的间隔/原动作slot数",
            "后续重新向前或真实BOX接触另作时序追踪；不能把回做本身定为低质量",
        ]
    elif p["interpretation_class"] == "REPEATED_COARSE_ACTION_FAMILY":
        mechanism = "观察同一纵深层级内重复横向供球的出现，适合描述局部循环和持续组织的动作构成。"
        limit = "同一粗token可由不同侧区细动作映射而来；不能称完全相同的一脚球重复、连续转边、两次直接相邻传球或独特顺序套路。"
        metrics += [
            "紧/主约束重复量分别报告，保留被夹动作和原始slot",
            "固有fine重复、粗化诱发重复及链内来源组合分开",
            "实际细分支的侧区起止与后续纵深动作构成；不能把横向重复越多设为通用训练目标",
        ]
    elif all(start == end == "MIDDLE_THIRD" for start, end in depths):
        mechanism = "描述已首次进入前场之后，保留窗口内中场横向循环/带球与供球的接续；不代表整场起始build-up。"
        limit = "不能用这一条件样本认定球队从后场开始的推进方式、控球安全程度或中场调度能力。"
        metrics += [
            "在本已到达前场条件下的中场行为占比与横向/前向动作搭配",
            "后续回到前场的真实接触与原局部/第二点扩展范围分开记录",
        ]
    elif forms == ["GROUND_PASS", "CARRY"] and dirs == ["LATERAL", "FORWARD"]:
        mechanism = "横向供球动作之后出现前向带球，是从分配球到有球向前移动的可观察接续。"
        limit = "不能说接球者必然随后带球向前，或该横传为带球创造了空间；人物接收关联、夹动作和防守站位未由两token证明。"
        metrics += [
            "横向供球后前向带球的原slot/时间间隔和同侧细分支构成",
            "带球实际起止距离与纵深层级跨越分开；之后真实BOX接触独立统计",
        ]
    elif forms == ["CARRY", "GROUND_PASS"] and dirs == ["LATERAL", "FORWARD"]:
        mechanism = "横向带球移动后出现前向供球，适合检视移动球与纵向供给的衔接。"
        limit = "不能据此称横带吸引防守后穿透、拉开防线或送出威胁直塞；同一前场层级的前向球并不必然突破防线。"
        metrics += [
            "横带→前向供球的使用量、起止侧区和原slot/时间间隔",
            "供球终点纵深与真实接收状态并列；未跨层级前向位移不能写成完成禁区渗透",
        ]
    elif "BACKWARD" in dirs:
        mechanism = "横向处理与回向动作在前场同链出现，可用于刻画保留球权过程中的方向搭配。"
        limit = "无序组合不能说横向处理后必然回做；回向也不能直接解释为失败、消极或被压迫。"
        metrics += [
            "回向动作的起止纵深、同链横向处理共现及未知比例",
            "后续再向前的衔接另行追踪；不先把回传定为负面训练指标",
        ]
    elif dirs == ["FORWARD", "FORWARD"]:
        mechanism = "前向带球与前向供球的搭配，可描述有球向前连续处理的过程。"
        limit = "前向是坐标位移主导方向；起止仍在前场时不能称跨中场推进、穿透最后防线或已进入禁区。"
        metrics += [
            "前向带球/前向供球的配比与起止纵深跨度",
            "同层级前向位移和跨纵深层级分开，后续禁区真实接触另计",
        ]
    elif "FORWARD" in dirs and "LATERAL" in dirs:
        mechanism = "可刻画前向处理与横向分配/移动的搭配，适合研究推进与局部循环如何衔接。"
        limit = "无序共现不给先后；有序接续也不直接证明横传为下一次推进创造空间，或前向处理后横传意味着推进中止。"
        metrics += [
            "前向与横向动作构成、固定侧区分支和原slot/时间间隔",
            "记录终点纵深、后续实际接触与机会生成分开",
        ]
    else:
        mechanism = "描述前场横向带球与横向供球的局部循环，区分“先移动球”与“先供球后再移动”。"
        limit = "横向不等于横跨整场转移；同侧区不等于边线附近；仅两动作不能证明拉开宽度、摆脱压迫或调动防线。"
        metrics += [
            "固定左右细分支、带球/供球先后及局部动作间隔",
            "后续前向动作或真实纵深接触另计，不把横向循环次数本身当质量",
        ]
    if not ordered:
        if "CROSS" in forms:
            mechanism = "前场带球移动和记录终点位于禁区层级的传中在同local共现，可观察动作搭配；实际先后须看固定有序对应项及原始路径。"
        elif any(start == "FINAL_THIRD" and end == "MIDDLE_THIRD" for start, end in depths):
            mechanism = "同local含前场回传至中场及中场横传，可检视回收/重组动作构成，本项不规定两者谁先发生。"
        elif all(start == end == "MIDDLE_THIRD" for start, end in depths):
            mechanism = "已首次到达前场的条件窗口内，中场带球与供球共现，可检视后续中场组织的动作构成，不代表起始build-up。"
        elif "BACKWARD" in dirs:
            mechanism = (
                "回向动作与横向处理共现，可检视前场方向搭配；不由共现判定发生顺序、被迫性或效果。"
            )
        elif dirs == ["FORWARD", "FORWARD"]:
            mechanism = "前向带球与前向供球在同local共现，可描述有球向前动作的构成；本项不证明连续向前的动作链。"
        elif "FORWARD" in dirs and "LATERAL" in dirs:
            mechanism = "前向动作与横向动作在同local共现，可检视推进与分配/移动的构成，先后问题留给固定有序项。"
        else:
            mechanism = "横向带球与横向供球在同local共现，可描述局部循环的动作构成，先移动球或先供球并未由本项区分。"
        limit = "本项不规定动作先后、连续性、接收者或短时间直接衔接。" + limit
        metrics = metrics[:2] + [
            "两类动作各自的侧区/纵深构成；本项没有专属先后或gap/span结论",
            "若48项内存在固定有序对应项，另报其原冻结约束下的有序增量；不存在时不补选",
        ]
        if "CROSS" in forms:
            metrics += [
                "传中各自确认队友/对手接触及未知接收覆盖，BOX终点编码与真实接触分开；不与其他供球类型按确认接收率裁决优劣"
            ]
    return mechanism, limit, metrics


def main():
    sources = [
        FROZEN / "evidence/display_pattern_registry.json",
        FROZEN / "joint_pattern_interpretation_freeze_v2.json",
        FROZEN / "protocol_review/proposed_postfreeze_protocol_v2.json",
        BASE / "configs/token_dictionary_v1.json",
        BASE / "outputs/paired_mining_inputs_v1/fine_to_coarse_map.json",
        BASE / "outputs/temporal_recheck_v1/patterns/pattern_artifact_manifest.json",
        Path(__file__),
    ]
    before = [bind(path) for path in sources]
    patterns = read(sources[0])["patterns"]
    assert len(patterns) == len({p["pattern_id"] for p in patterns}) == 48
    assert all(len(p["items"]) == 2 for p in patterns)
    lookup = {}
    for p in patterns:
        tokens = tuple(p["token_strings"])
        key = (
            p["method"],
            p["representation"],
            tuple(sorted(tokens)) if p["method"] == "apriori" else tokens,
        )
        lookup[key] = p["pattern_id"]
    cards = []
    for i, p in enumerate(patterns, 1):
        atoms = [atom(s) for s in p["token_strings"]]
        ordered = p["method"] == "prefixspan"
        joiner = " → " if ordered else " ＋ "
        title = joiner.join(render(a) for a in atoms)
        mechanism, limit, metrics = process_notes(p, atoms)
        coarse_tuple = tuple(project(t) for t in p["token_strings"])
        family_key = (
            p["method"],
            "coarse4",
            tuple(sorted(coarse_tuple)) if not ordered else coarse_tuple,
        )
        family_id = lookup.get(family_key)
        complementary = [
            q["pattern_id"]
            for q in patterns
            if q["method"] != p["method"]
            and q["representation"] == p["representation"]
            and set(q["token_strings"]) == set(p["token_strings"])
            and len(set(p["token_strings"])) == 2
        ]
        same_depth = all(a["start_depth"] == a["end_depth"] for a in atoms)
        depth_note = (
            "两动作起止各在同一纵深层级；几何前向或横向不自动等于跨层推进。"
            if same_depth
            else "含记录终点跨纵深层级；它是动作终点层级事实，真实接触到达仍需独立核验。"
        )
        if any(a["start_depth"] == a["end_depth"] == "MIDDLE_THIRD" for a in atoms):
            depth_note += "中场动作仍取自已首次FT到达后的窗口。"
        fixed_bound = (
            "同一原局部链中的distinct items集合包含，不附加先后/gap/span含义。"
            if not ordered
            else "同一原局部链中两位置有序；主约束最多夹1个原推进动作、首尾动作onset≤20秒，紧/宽约束另报。"
        )
        card = {
            "registry_order": i,
            "pattern_id": p["pattern_id"],
            "method": p["method"],
            "representation": p["representation"],
            "items": p["items"],
            "token_strings": p["token_strings"],
            "football_fact_name": title,
            "interpretation_class_frozen": p["interpretation_class"],
            "interpretation_name_frozen": p["interpretation_name_zh"],
            "fixed_coarse_family_id": family_id,
            "fixed_other_method_counterparts": complementary,
            "atoms": atoms,
            "depth_note": depth_note,
            "observable_matching_fact": fixed_bound,
            "mechanism_hypothesis_for_context_review": mechanism,
            "not_supported_by_two_actions": limit,
            "candidate_observable_process_metrics_not_prescriptions": metrics,
            "not_selected_or_ranked_by_replication_opportunity_or_xg": True,
            "safe_training_use": "先作为训练录像编码和过程监测；目标增减须结合完成时情境及后续机会结果，不能从频率直接给处方。",
        }
        cards.append(card)
    save(
        OUT / "all48_football_interpretation_index.json",
        {
            "schema_version": "football_interpretation_index_v1",
            "scope": "all48_in_original_registry_order_no_outcome_reading_or_selection",
            "cards": cards,
            "interpretation_counts_unchanged": dict(
                Counter(c["interpretation_class_frozen"] for c in cards)
            ),
        },
    )
    lines = [
        "# 全48项足球解释卡：固定原顺序",
        "",
        "本索引只读冻结模式及词典语义，保留全部48项及原解释类别，不按复现支持或机会结果选例。当前48项均为两动作项，不能代表完整进攻套路。",
        "",
    ]
    for card in cards:
        lines += [
            f"## {card['registry_order']:02d} · {card['pattern_id']}",
            "",
            f"**{card['football_fact_name']}**",
            "",
            f"原类别：{card['interpretation_name_frozen']}；方法/表示：{card['method']} / {card['representation']}。固定粗家族：`{card['fixed_coarse_family_id'] or '无对应固定粗展示项'}`。",
            "",
            f"- 观察事实：{card['observable_matching_fact']}",
            f"- 纵深：{card['depth_note']}",
            f"- 可供情境核验的机制问题：{card['mechanism_hypothesis_for_context_review']}",
            f"- 两动作不支持：{card['not_supported_by_two_actions']}",
            "- 可观察过程指标："
            + "；".join(card["candidate_observable_process_metrics_not_prescriptions"])
            + "。",
            f"- 固定另一方法对应项：{'、'.join('`' + x + '`' for x in card['fixed_other_method_counterparts']) or '当前固定48项中无对应项；不补选'}。",
            "",
            "原token：" + "；".join("`" + s + "`" for s in card["token_strings"]) + "。",
            "",
        ]
    (OUT / "全部48项足球解释卡_v1.md").write_text("\n".join(lines), encoding="utf-8")
    overview = """# 足球解释研读笔记：从有球事实到可检验训练问题

研究对象是“已首次可确认到达前场之后的有球接续”。它可以画像该阶段怎么继续供球、移动球和回收重组，不能画像从后场起始的完整build-up。MIDDLE_THIRD项同样处在这个条件窗口：不能把它们另说成球队一般中场组织能力。

当前固定48项全部只有两个动作：24个无序组合、21个重复有球接续、1个间隔敏感接续、2个同类动作重复家族。它们是过程词汇，不是48种完整战术。完整逐项卡见[全部48项足球解释卡](全部48项足球解释卡_v1.md)，机器索引为`all48_football_interpretation_index.json`。

## 先把四种不同含义分清

|字段/方法|可观察含义|不能自动翻译成|
|---|---|---|
|FORWARD/BACKWARD/LATERAL|调整坐标首尾位移的主导方向；LATERAL含45度边界及横向占主导的斜向|推进成功、回传失败、横跨球场转边|
|MIDDLE_THIRD/FINAL_THIRD/OPPONENT_BOX|原记录的起止纵深层级，层级跨度不是等距米数|穿透了几条防线、进攻空间大小|
|LEFT/RIGHT/CENTRE|左/右各合并边路与半空间；粗表示删去侧区|左/右必在边线、粗横传必是两翼转移|
|CARRY|由原DRIBBLE映射的带球移动|一对一过人、摆脱成功|
|GROUND_PASS|当前词典合并LOW_PASS和DIAGONAL_PASS的供球类别|接收成功、短传、直塞、威胁传球|
|CROSS|原高/低传中合并的供球动作|全是高球、找到中锋、禁区已确认接收|
|无序组合|同一原局部链出现两类动作|先后、短时间直接衔接、战术意图|
|有序项|同local内动作onset有先后、满足原slot与20秒主约束|第二动作必由前一接收者完成、两人配合或因果创造空间|

FORWARD和纵深层级是两个独立维度：前场内前向带球可完全未跨层级；反过来，一脚几何横向占主导的传中也能把记录终点送至禁区层级。因此报告应并列“位移方向”和“纵深跨越”，不要用前向动作率替代禁区到达率。

## 将固定项读成六类待解释过程

1. **横向局部循环。** 横向带球→横传和横传→横向带球表示两种有球先后。可问：横向循环之后是否出现可观察的纵深接续？不能直接说拉开防线、摆脱压迫或提高安全性。左右细分支给侧区差异，粗家族容纳多种细路径，二者应同时呈现。
2. **横向分配后向前移动。** 横传→前向带球可以监测有球向前移动接在供球之后的频率和间隔。不能直接称“接球者转身向前”，除非独立接收/球员关联成立。训练可先编码完成时身体朝向以外的可观察动作过程；身体朝向和无球支援不在两token内。
3. **带球移动后的供给选择。** 前向带球→横传、横向带球→前向传球、前向带球→前向传球，在行为上区分继续向前和横向分配。不能提前把横传判为保守、把前传判为更好；需要相同比分/分钟/人数背景下的后续机会证据和观测覆盖。
4. **侧区带球后的禁区终点供给。** 带球→传中是供给过程，记录的禁区终点只说明球动作的终点层级。下一阶段要区分传中本身编码的BOX、之后真实BOX接触、后续射门与xG；不能把词中已带BOX当成之后进入禁区的改善。
5. **前场回收到中场再组织。** 回传跨FINAL_THIRD→MIDDLE_THIRD，然后中场横传，适合提问进攻如何重启接续。其原类别仍是间隔敏感；回做可能是必要的保留或调整，也可能在特定情境缺乏接续，方向本身不能决定好坏。
6. **同层横传重复。** 两个粗重复家族监测重复横向供球，但可由相同细动作或不同侧区细动作的粗化共同产生。保留原slot、紧/主约束和来源分解，不能简写成固定的一脚球传递套路，更不能要求“横传次数越多越好”。

以上六类是读表导航，未替换、合并或筛选原48单位；无序项的解释只停在共现层。有序项与其无序对应项可用于问“出现先后这一事实增加了什么描述”，不能自动把两个方法的结果当两份独立战术证据。

## 训练语言可以具体，但先给过程指标

最稳妥的技术分析句式是：“在某种完成时情境下，球队经常出现某种接续；下一步核验其后续真实接触/机会及未知覆盖，再提出训练中观察某个过程的假设。”例如用“侧区带球后供给的终点层级、接收可观察性与后续接续”作为监测维度，而不先下“多传中/少回传”的处方。

可观察训练指标包括：每100次主到达的已确认使用下界和完整观察子集用量、两动作间原slot与onset间隔、左右侧细分支、同层移动与跨层级分开、供球类型各自确认/未知接收覆盖、最早模式完成后真实BOX接触和射门机会。无球跑动、身体朝向、传球线路是否开放、教练意图和球员最优决策不能由当前两动作模式直接重建。

## 供给、机会和终结的三层分工

供给描述问动作怎样把球送到什么记录位置及后续是否可确认接续；机会分析问同local最早完成之后出现多少射门及其pre-shot xG分布；终结效率问在已获得机会后是否进球，必须有通过独立审计的逐脚SHOT↔GOAL关联。三层不能相互替代，也不能用各类型确认接收率的差异直接给供球方式排优劣。

本笔记未读取任何机会/state结果，不给球队或模式排名。后续报告应保留所有固定项、全部解释降级、未知与未赋类覆盖，最后才把机制假设转化为具有情境和评估指标的训练试验目标。
"""
    (OUT / "足球语言解释研读笔记_v1.md").write_text(overview, encoding="utf-8")
    after = [bind(path) for path in sources]
    assert before == after
    save(
        OUT / "interpretation_sources_unchanged.json",
        {
            "source_bindings": before,
            "all_sources_unchanged": True,
            "opportunity_or_state_outputs_read": False,
            "patterns_manifest_modified": False,
            "coverage": {
                "all48": len(cards),
                "original_registry_order_preserved": True,
                "two_action_units": 48,
            },
        },
    )
    save(
        OUT / "interpretation_artifact_manifest.json",
        {
            "schema_version": "interpretation_notes_v1",
            "artifacts": [
                bind(path)
                for path in sorted(OUT.iterdir())
                if path.is_file() and path.name != "interpretation_artifact_manifest.json"
            ],
        },
    )
    print(
        json.dumps(
            {
                "cards": len(cards),
                "patterns_manifest_unchanged": True,
                "notes_manifest_sha256": sha(OUT / "interpretation_artifact_manifest.json"),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
