#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build manually reviewed entry-evidence fixtures from real raw sequences.
Run from the project root. No xG, pressure, success or team preference selects
an expected anchor. Result appears only as a coverage/audit label.
"""

from pathlib import Path
import json
import build_representation as rep
from pass_link_audit import candidate_row

BASE = Path(__file__).resolve().parents[1]
RAW = BASE.parent / "IMPECT" / "IMPECT_DM_Candidate_2026-11-24" / "raw" / "data" / "events"
OUT = BASE / "cases"
C = []


def expected(zone, anchor, kind, support=None, interval=None, note="", first=None):
    return {
        "zone": zone,
        "strictAnchorIndex": anchor,
        "strictEvidenceKind": kind,
        "supportEventIndexes": support or ([] if anchor is None else [anchor]),
        "supplementaryCarryIntervalIndexes": interval,
        "isFirstOfParent": first,
        "interpretation": note,
    }


def add(cid, mid, lo, hi, title, decisions, notes):
    es = json.loads((RAW / f"events_{mid}.json").read_text(encoding="utf-8"))
    assigned, parents, chains = rep.segment(mid, es)
    confirmed = rep.backdated_starts(es, frozenset())
    rows = []
    for i, e in enumerate(es):
        if not lo <= e["index"] <= hi:
            continue
        row = {
            "raw": e,
            "periodElapsedSec": rep.clock(e),
            "parentId": assigned[i]["parent_id"],
            "localChainId": assigned[i]["chain_id"],
            "confirmedRegainSupportIndex": es[confirmed[i]]["index"] if i in confirmed else None,
            "passContactAudit": candidate_row(mid, e, es[i + 1] if i + 1 < len(es) else None)
            if e["actionType"] == "PASS"
            else None,
        }
        rows.append(row)
    for d in decisions:
        if d["strictAnchorIndex"] is not None:
            e = next(e for e in es if e["index"] == d["strictAnchorIndex"])
            d["strictAnchorEventId"] = e["id"]
            d["strictPeriodElapsedSec"] = rep.clock(e)
        else:
            d["strictAnchorEventId"] = None
            d["strictPeriodElapsedSec"] = None
        d["supportEventIds"] = [
            next(e["id"] for e in es if e["index"] == j) for j in d["supportEventIndexes"]
        ]
        if d["supplementaryCarryIntervalIndexes"]:
            a, b = d["supplementaryCarryIntervalIndexes"]
            x = next(e for e in es if e["index"] == a)
            y = next(e for e in es if e["index"] == b)
            d["supplementaryCarryIntervalEventIds"] = [x["id"], y["id"]]
            d["supplementaryCarryIntervalPeriodSec"] = [rep.clock(x), rep.clock(y)]
    C.append(
        {
            "caseId": cid,
            "matchId": mid,
            "windowIndex": [lo, hi],
            "title": title,
            "expectedEvidence": decisions,
            "reviewNotes": notes,
            "rows": rows,
        }
    )


add(
    "A01",
    122838,
    124,
    130,
    "PASS→严格队友RECEPTION进入进攻三区",
    [
        expected(
            "FT",
            127,
            "VERIFIED_TEAMMATE_RECEPTION",
            [126, 127],
            note="126 PASS起点中场，127实际接收点FT；严格锚点在127，供给动作仍只计126一次。",
        )
    ],
    "使用严格receiver/原坐标/十进制时差联接；不在126出球时刻预支到达。HEADER属于PASS原动作类型，非自动争抢。",
)
add(
    "A02",
    123053,
    2553,
    2558,
    "PASS→严格队友LBR进入禁区",
    [
        expected(
            "FT",
            2554,
            "CONFIRMED_GROUND_DUEL",
            [2554, 2555],
            note="区域内夺回起始，不冒称从后场进入。",
            first=True,
        ),
        expected(
            "BOX",
            2556,
            "VERIFIED_TEAMMATE_CONTACT_REGAIN_NOT_RECEPTION",
            [2555, 2556],
            note="真实队友接触为LBR，不改成RECEPTION，不再加一脚推进。",
            first=True,
        ),
    ],
    "全季仅1个跨BOX的严格PASS→队友LBR个案。2555/2556身份、时钟与原坐标完全吻合；后续2557 DRIBBLE支持。",
)
add(
    "A03",
    122838,
    65,
    71,
    "传向对手接触的FT端点不能算本队到达",
    [
        expected(
            "FT",
            None,
            "NO_OWN_CONTACT_AT_PASS_END",
            [67, 68],
            note="67端点FT但68为对手LBR，不为38生成接收或FT到达。",
        )
    ],
    "端点与对手起点原坐标相同但adj坐标相反，必须按动作所属队坐标判断；不得把对手FIRST_THIRD当本队球员已FT。",
)
add(
    "A04",
    122838,
    109,
    114,
    "禁区端点被对手接触",
    [
        expected(
            "BOX",
            None,
            "NO_OWN_CONTACT_AT_PASS_END",
            [111, 112],
            note="111 PASS端点BOX，112对手LBR：不为33生成BOX到达。",
        )
    ],
    "同一provider sequence不足以保留原队控球，结果FAIL仅作审计标签，不是拒绝锚点的原因。",
)
add(
    "A05",
    122838,
    27,
    32,
    "SUCCESS跨FT持球＋紧后同队PASS",
    [
        expected(
            "FT",
            30,
            "OWN_HANDLING_START",
            [29, 30],
            [29, 30],
            note="严格时点30；补充只知29到30期间进入，不能线性插值 crossing time。",
        )
    ],
    "27 THROW_IN起点虽FT、28接收回中场，重启位置单列，不混入开放有球到达证据；29 carry到30PASS精确衔接。",
)
add(
    "A06",
    122838,
    282,
    288,
    "FAIL跨FT持球，下一条对手争得",
    [
        expected(
            "FT",
            None,
            "CARRY_ENDPOINT_WITHOUT_OWN_SUPPORT",
            [284, 285],
            note="无同队区域内实际处理或确认regain，不接受严格或补充进入。",
        )
    ],
    "284 FAIL不是拒绝理由；285对手GROUND_DUEL以及随后对手处理才构成证据。carry端点可以只描述球到达，不等于本队可见接续。",
)
add(
    "A07",
    122838,
    2024,
    2030,
    "FAIL跨BOX持球，下一条对手争得",
    [
        expected(
            "BOX",
            None,
            "CARRY_ENDPOINT_WITHOUT_OWN_SUPPORT",
            [2026, 2027],
            note="不凭终点BOX算本队禁区到达。",
        )
    ],
    "这类样本保留cross-zone attempt与uncorroborated endpoint标签，不能从严格总体直接删除事件或补为到达。",
)
add(
    "A08",
    122875,
    1706,
    1711,
    "NEUTRAL跨BOX持球，紧后同队SHOT支持",
    [
        expected(
            "FT", 1707, "CONFIRMED_INTERCEPTION", [1707, 1708], note="前场夺回起始。", first=True
        ),
        expected(
            "BOX",
            1709,
            "OWN_HANDLING_START",
            [1708, 1709],
            [1708, 1709],
            note="1709 SHOT起点BOX，足以确证区域内有球；1708 NEUTRAL也保留进入区间。",
            first=True,
        ),
    ],
    "全季唯一NEUTRAL跨BOX持球。其后SHOT end为空不影响start存在；后续FOUL/PENALTY不回写是否到达。",
)
add(
    "A09",
    122927,
    1409,
    1416,
    "SUCCESS跨FT但下一条同队BLOCK",
    [
        expected(
            "FT",
            None,
            "DEFENSIVE_INTERVENTION_NOT_HANDLING_SUPPORT",
            [1412, 1413, 1414],
            note="SUCCESS不足以确证本队区域内处理；同队BLOCK不在严格own handling/confirmed regain集合内。",
        )
    ],
    "若把任何同队touch都作补充carry支持，会误接此例。1413 BLOCK后1414对手LBR，保持uncorroborated endpoint，不强行放宽口径。",
)
add(
    "A10",
    122838,
    1589,
    1596,
    "区域内INTERCEPTION后处理：前场夺回起始",
    [
        expected(
            "FT",
            1591,
            "CONFIRMED_INTERCEPTION",
            [1591, 1592],
            note="起点已在FT，source=front_regain，不称观察到跨线进入。",
            first=True,
        )
    ],
    "strict first location可在regain start，evidence_handler另记1592；取锚点时的state用事件index之前，不能延迟到出球结果。",
)
add(
    "A11",
    122838,
    490,
    509,
    "回做退出后再次到达FT",
    [
        expected(
            "FT",
            491,
            "VERIFIED_TEAMMATE_RECEPTION",
            [490, 491],
            note="当前窗口已有FT接收；是否全parent首次需看全parent上下文。",
        ),
        expected(
            "FT",
            508,
            "VERIFIED_TEAMMATE_RECEPTION",
            [507, 508],
            note="493回做退出，508再到达；同parent且is_reentry，不新增独立进攻。",
            first=False,
        ),
    ],
    "区域episode按实际证据点从inside→outside→inside更新，连续FT动作不得每条新建anchor；回做记录用以研究再组织。",
)
add(
    "A12",
    122838,
    137,
    143,
    "中场持球直接到禁区：FT与BOX严格时点相同",
    [
        expected(
            "FT",
            141,
            "OWN_HANDLING_START",
            [140, 141],
            [140, 141],
            note="严格首次FT在SHOT start；FT crossing interval与BOX interval均只在140–141内。",
            first=True,
        ),
        expected(
            "BOX",
            141,
            "OWN_HANDLING_START",
            [140, 141],
            [140, 141],
            note="严格首次BOX同141；不强造一个先于BOX的精确FT时点。",
            first=True,
        ),
    ],
    "缺少carry中间轨迹，不能推算两条线的 crossing time。几何上进入FT不会晚于BOX，但本数据分辨率可同时首次被观察。",
)
add(
    "A13",
    122839,
    1739,
    1745,
    "中场PASS直接队友禁区接收",
    [
        expected(
            "FT",
            1742,
            "VERIFIED_TEAMMATE_RECEPTION",
            [1741, 1742],
            note="严格FT与BOX同一接收时点，不将球飞越FT当先前本队触球。",
        ),
        expected(
            "BOX",
            1742,
            "VERIFIED_TEAMMATE_RECEPTION",
            [1741, 1742],
            note="PASS起点中场，实际队友接收在BOX；推进只计一脚。",
        ),
    ],
    "PASS不使用carry interval扩展；出球与接收分工分别是供给动作和区域证据。",
)
add(
    "A14",
    122838,
    1138,
    1144,
    "NO_VIDEO后恢复可见即在FT",
    [
        expected(
            "FT",
            1141,
            "LEFT_TRUNCATED_OWN_HANDLING_START",
            [1141],
            note="可确认此时在FT，无法确认进入路径与真正首次到达时间；不能填成可见跨线。",
            first=True,
        )
    ],
    "已知1139 OUT保留；1140 gap不能跨接PASS/区域状态。1141是片段内首次观察，source=post_gap_observation，真正进入时间左删失。",
)
add(
    "A15",
    122838,
    534,
    539,
    "中场PASS端点BOX但被GK_CATCH",
    [
        expected(
            "FT",
            None,
            "OPPONENT_GOALKEEPER_CONTACT",
            [536, 537],
            note="球飞到FT/BOX不构成本队区域内处理。",
        ),
        expected(
            "BOX",
            None,
            "OPPONENT_GOALKEEPER_CONTACT",
            [536, 537],
            note="537是对手GK_CATCH，不能作为33禁区到达。",
        ),
    ],
    "对方门将接球是对方新处理parent，自己PASS的端点仍可保留为尝试供给位置；分清供给意图/球终点/自己实际接续。",
)
add(
    "A16",
    122851,
    2406,
    2411,
    "远射球终点在禁区不是禁区到达",
    [
        expected(
            "BOX",
            None,
            "SHOT_END_NOT_ARRIVAL",
            [2408],
            note="SHOT由中场起脚，射门end指球终点，不是本队球员接续，FT/BOX均不能由它生成。",
        )
    ],
    "所有event.end一概判区域进入会把远射变成禁区进入。本例只观察SHOT start区域。",
)

rules = [
    "严格证据：同parent、同队实际HANDLING起点（PASS/RECEPTION/DRIBBLE/SHOT/GK_CATCH）；以及可回溯到随后同队处理的确认争得点（INTERCEPTION/LBR/GROUND_DUEL）。只用动作start，不从PASS/SHOT端点造触球。",
    "PASS实际接触：严格联接由现有receiver/原坐标/精度时间合同给出；RECEPTION或特殊队友LBR提供到达时点，PASS只作为一次推进/供给动作，不重复计数。对手接触不算本队到达。",
    "区域内起始、重启位置、NO_VIDEO恢复可见分来源，均不冒称观察到从区域外跨线。重启的球位置可另存，但不自动算开放有球HANDLING到达。",
    "补充carry区间：DRIBBLE起点区域外、端点区域内，紧邻同队HANDLING/confirmed regain在相同parent/period内，以原坐标endpoint=start、发布时间精度时间衔接为审计条件；若夹防守动作、死球或NO_VIDEO则不跨接。carry result不参与选择。",
    "补充区间仅为[t_carry_start,t_supported_contact]，不是推算的crossing time；严格锚点仍在实际证据点。区间可以同时支持FT与BOX，不伪造中间轨迹。",
    "只在inside→outside→inside重新见到区域内证据时记录reentry；连续区域内动作不重复锚点。首次按完整parent确定，窗口截断者保持未知。",
    "孤立失败carry端点保留attempt/uncorroborated标签；同队BLOCK即使紧邻且SUCCESS也不是严格HANDLING支持。不得把样本剔除或结果记零来追求漂亮到达率。",
]
obj = {
    "created": "2026-11-24",
    "purpose": "真实进入证据设计夹具；不读取xG，不为结果选案例",
    "strictVersusInterval": "严格是实际有球处理位置被观察到的时间；补充只是同队连续carry进入的区间。两者不混算精确时间。",
    "rules": rules,
    "cases": C,
}
(OUT / "arrival_review_cases.json").write_text(
    json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8"
)


def loc(e, k, adjust=False):
    z = e.get(k) or {}
    co = z.get("adjCoordinates" if adjust else "coordinates") or {}
    return "∅" if not co else f"({co.get('x')},{co.get('y')})/{z.get('pitchPosition')}"


def val(v):
    return "∅" if v is None else str(v)


lines = [
    "# 区域到达证据真实案例审阅（2026-11-24）",
    "",
    "严格锚点回答“何时实际观察到本队在该区域有球处理/确认争得”；补充区间回答“哪一段连续carry期间跨入区域”，不声称精确跨线时间。完整原事件、联接审核和预期锚点见同名JSON。以下为设计回归案例，不是视频真值。预期表是窗口内证据/排除结论，不自动等同每个parent的首次锚点；isFirstOfParent为空者须用全parent确定。",
    "",
    "## 冻结建议",
    "",
]
lines += [str(i + 1) + ". " + s for i, s in enumerate(rules)]
lines += [
    "",
    "检索覆盖：跨FT carry共有8,639（7,936 SUCCESS、703 FAIL）；跨BOX carry共有3,074（2,667 SUCCESS、406 FAIL、1 NEUTRAL）。本包未发现DRIBBLE紧后NO_VIDEO的记录，因此不用虚构“跨区carry直接接gap”个案；仍用A14验证gap后来源未知。26个严格队友LBR接触中只有1个跨BOX、没有跨FT例。另外10,885个起止pitchPosition变化至FT/BOX且紧后同队HANDLING/confirmed regain的carry候选，原坐标与十进制时间衔接均精确一致，无需另加任意容差。duration仍只是到下一事件时差，不提供真实跨线时刻。计数只说明本包结构，不是最终parent到达分母。",
    "",
]
for c in C:
    lines += [
        f"## {c['caseId']}｜{c['title']}",
        "",
        f"matchId={c['matchId']}；窗口index={c['windowIndex'][0]}–{c['windowIndex'][1]}。",
        "",
        c["reviewNotes"],
        "",
        "| 区域 | 严格锚点 index/eventId | 期内秒 | 证据/区间 | 解释 |",
        "|---|---|---|---|---|",
    ]
    for d in c["expectedEvidence"]:
        interval = d.get("supplementaryCarryIntervalPeriodSec")
        z = f"{d['strictEvidenceKind']}; carry={interval if interval else '无'}"
        lines.append(
            f"| {d['zone']} | {val(d['strictAnchorIndex'])}/{val(d['strictAnchorEventId'])} | {val(d['strictPeriodElapsedSec'])} | {z} | {d['interpretation']} |"
        )
    lines += [
        "",
        "| index/eventId | period/原显示钟 | 期内秒 | squad/att/seq | action/result | raw起→终 | adj起→终 | parent/local |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in c["rows"]:
        e = r["raw"]
        lines.append(
            f"| {e['index']}/{e['id']} | {e['periodId']}/{e['gameTime']['gameTime']} | {r['periodElapsedSec']} | {val(e['squadId'])}/{val(e.get('currentAttackingSquadId'))}/{e['sequenceIndex']} | {e['actionType']}:{e['action']}/{val(e['result'])} | {loc(e, 'start')}→{loc(e, 'end')} | {loc(e, 'start', True)}→{loc(e, 'end', True)} | {val(r['parentId'])}/{val(r['localChainId'])} |"
        )
    lines.append("")
(OUT / "arrival_review_cases.md").write_text("\n".join(lines), encoding="utf-8")
print("arrival cases", len(C), "rows", sum(len(c["rows"]) for c in C))
