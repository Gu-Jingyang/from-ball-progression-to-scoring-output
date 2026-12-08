# -*- coding: utf-8 -*-
import json
import pathlib
import collections

base = pathlib.Path("Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events")
out = pathlib.Path("Group/IMPECT_Project_实施/cases")
S = []


def case(cid, mid, lo, hi, title, decision, blocks, alt=None):
    raw = json.load(open(base / f"events_{mid}.json"))
    es = [e for e in raw if lo <= e["index"] <= hi]
    rows = []
    for e in es:
        i = e["index"]
        b = next((b for b in blocks if b[0] <= i <= b[1]), None)
        if not b:
            raise ValueError((cid, i))
        ap = b[2]
        if alt:
            ab = next((b for b in alt if b[0] <= i <= b[1]), None)
            if ab:
                ap = ab[2]
        t = e["gameTime"]["gameTimeInSec"]
        nt = t - (10000 if e["periodId"] == 2 else 0)
        rows.append(
            {
                "raw": e,
                "periodTimeSec": round(nt, 4),
                "primaryParentContext": b[2],
                "alternativeParentContext": ap,
                "localChain": b[3],
                "reviewDecision": b[4],
                "role": "context_or_boundary" if b[3] is None else "own_action_or_acquisition",
            }
        )
    S.append(
        {
            "caseId": cid,
            "matchId": mid,
            "windowIndex": [lo, hi],
            "title": title,
            "reviewConclusion": decision,
            "rows": rows,
        }
    )


case(
    "B01",
    122932,
    220,
    247,
    "长二点：同sequence混合双方动作与多次HEADER",
    "主口径：对手显式PASS含HEADER及实际RECEPTION可触发新的已观察处理片段；孤立HEADER片段保留并标歧义。宽容口径仅将只有一个PASS/HEADER handling且无同队RECEPTION或其他handling支持的孤立HEADER保留为争抢上下文。两口径均不把228–242拼成连续配合；当前进攻方/sequence不作裁决。",
    [
        (220, 227, "38-A", "38-A-L1", "38队原有球链"),
        (
            228,
            229,
            "38-A",
            None,
            "35拦截后只有CLEARANCE；断local，未有新的显式PASS/DRIBBLE，不单凭此换parent",
        ),
        (230, 231, "38-A", "38-A-L2", "38争得后二点HEADER处理；接续parent但新local"),
        (
            232,
            233,
            "35-B",
            "35-B-L1",
            "35 LBR→HEADER(NEUTRAL,实际对手)；主口径新parent，boundary_ambiguous",
        ),
        (
            234,
            235,
            "38-C",
            "38-C-L1",
            "38 LBR→HEADER(NEUTRAL,无receiver)；主口径新parent，boundary_ambiguous",
        ),
        (
            236,
            237,
            "35-D",
            None,
            "35 GROUND_DUEL/CLEARANCE；后续239 DRIBBLE证据使parent起点回溯236",
        ),
        (238, 240, "35-D", "35-D-L1", "35 LBR→DRIBBLE→PASS；同队连续处理"),
        (241, 241, "35-D", None, "38 BLOCK：断local但不单独换parent"),
        (242, 247, "35-D", "35-D-L2", "35重新争得后低传与带球；新local"),
    ],
    [(220, 235, "38-A"), (236, 247, "35-B")],
)
case(
    "B02",
    122839,
    15,
    29,
    "失败低平球也构成对手已观察处理",
    "41的LOW_PASS即使失败也必须记录为已观察处理；否则会吞掉短暂转换，并将37的前场夺回误称同次连续进攻。成功/失败不能成为确认有球处理的通行证。",
    [
        (15, 19, "37-A", "37-A-L1", "37原进攻"),
        (20, 21, "41-B", "41-B-L1", "41 LBR后LOW_PASS FAIL；新parent从20开始"),
        (22, 29, "37-C", "37-C-L1", "37 INTERCEPTION→LOW_PASS SUCCESS；前场夺回新parent"),
    ],
)
case(
    "B03",
    122838,
    877,
    896,
    "单独BLOCK后原队二点接续；随后对手失败传球应切",
    "BLOCK本身不换parent，原队LOOSE_BALL_REGAIN开新local；后续对手INTERCEPTION→PASS即使失败，仍构成新处理片段。",
    [
        (877, 879, "33-A", "33-A-L1", "33传中前有球动作"),
        (880, 880, "33-A", None, "38 BLOCK只作为边界上下文"),
        (881, 883, "33-A", "33-A-L2", "33夺回，parent接续但local重开"),
        (884, 885, "38-B", "38-B-L1", "38 INTERCEPTION→CHIPPED_PASS FAIL，开始新parent"),
        (886, 887, "33-C", "33-C-L1", "33 LBR→HEADER FAIL，主口径新parent；孤立HEADER敏感标记"),
        (
            888,
            889,
            "38-D",
            None,
            "38 LBR/CLEARANCE；890 RECEPTION提供后续处理证据，回溯888起parent但local=null",
        ),
        (890, 891, "38-D", "38-D-L1", "38 RECEPTION→HEADER，明确接续处理"),
        (892, 896, "33-E", "33-E-L1", "33 LBR→DRIBBLE→LOW_PASS，新parent"),
    ],
    [(877, 883, "33-A"), (884, 891, "38-B"), (892, 896, "33-E")],
)
case(
    "B04",
    122839,
    1443,
    1453,
    "BLOCK直接接DRIBBLE，不能要求先出现LBR",
    "41在BLOCK后直接DRIBBLE FAIL；已观察到有球处理，应从BLOCK回溯为新parent，不能因没有LBR或失败就吞掉。",
    [
        (1443, 1445, "37-A", "37-A-L1", "37原处理"),
        (1446, 1446, "41-B", None, "41 BLOCK为后续DRIBBLE的回溯起点，BLOCK本身不入local"),
        (1447, 1447, "41-B", "41-B-L1", "41 DRIBBLE FAIL：明确处理，local从此开始"),
        (
            1448,
            1449,
            "41-B",
            None,
            "37 LBR→CLEARANCE但无后续handling；仅争抢上下文、local断开，不虚构37新处理parent",
        ),
        (1450, 1450, "41-B", None, "OUT明确终点；末次37争抢处理另保留候选标记"),
        (1451, 1453, "41-D", "41-D-L1", "THROW_IN新parent；SET_PIECE标签"),
    ],
)
case(
    "B05",
    122838,
    490,
    512,
    "回做退出进攻三区后再进入",
    "15:29.628回做至中场，15:38.627再推进到FINAL_THIRD；无对手明确处理/死球/缺口，不切parent或连续local。首次到达与重复到达另存锚点，不能把每次越线当独立进攻。",
    [(490, 512, "33-A", "33-A-L1", "同队连续回做与横转、再进入；保持parent/local")],
)
case(
    "B06",
    122838,
    2653,
    2665,
    "射门被扑后同队回收再组织",
    "84:04.151 SHOT是局部链终点，GK_SAVE只断local；84:07.334原队LBR后继续同parent新local。射门唯一ID保留，不能因为local重开重复计算前一脚。",
    [
        (2653, 2657, "33-A", "33-A-L1", "33原处理，2657 SHOT终止该local"),
        (2658, 2658, "33-A", None, "38 GK_SAVE非GK_CATCH，不单独换parent"),
        (2659, 2665, "33-A", "33-A-L2", "33二点回收与回做，保持parent、新local"),
    ],
)
case(
    "B07",
    122841,
    144,
    158,
    "射门后二点中，对手接球与失败出球再被前场夺回",
    "同一provider sequence=12里出现三脚31射门。第一脚后34 RECEPTION→LOW_PASS FAIL应切为34新parent；31随后INTERCEPTION→DRIBBLE再射门是前场夺回的新parent。第三脚由第二脚BLOCK后的二点接续，仍同31-B但新local。不能把三脚全归一次不间断配合。",
    [
        (144, 147, "31-A", "31-A-L1", "31原链，147 SHOT终local"),
        (148, 148, "34-B", None, "34 BLOCK为后续处理的回溯起点；不入local"),
        (149, 150, "34-B", "34-B-L1", "34 RECEPTION→LOW_PASS FAIL；明确新处理local"),
        (151, 153, "31-C", "31-C-L1", "31 INTERCEPTION→DRIBBLE→SHOT，前场夺回新parent"),
        (154, 154, "31-C", None, "34 BLOCK仅断local"),
        (155, 156, "31-C", "31-C-L2", "31 LBR→SHOT；独立新local但同parent"),
        (157, 157, "31-C", None, "34 GK_SAVE仅断local"),
        (158, 158, "31-C", None, "OFFSIDE明确终点"),
    ],
)
case(
    "B08",
    122840,
    222,
    231,
    "GK_SAVE可由传中产生，并非射门证据",
    "LOW_CROSS→GK_SAVE→本队LBR→SHOT→GOAL。GK_SAVE不自动创造SHOT，也不等于门将已持球。只按SHOT事件计8069脚总体；这里仅228是一脚SHOT。",
    [
        (222, 225, "30-A", "30-A-L1", "30传中链"),
        (226, 226, "30-A", None, "432 GK_SAVE：防守上下文，切local"),
        (227, 228, "30-A", "30-A-L2", "30 LBR→SHOT；二点链"),
        (229, 229, "30-A", None, "GOAL明确终点"),
        (230, 230, None, None, "NO_VIDEO发生在已知GOAL后，不抹去已知进球"),
        (231, 231, "30-B", "30-B-L1", "gap后30 GK_CATCH新片段左截断；不推断中间过程"),
    ],
)
case(
    "B09",
    122839,
    100,
    108,
    "NO_VIDEO夹在同队动作之间",
    "PASS结果和终点为空，NO_VIDEO之后仍37接球也不能证明中间没有换权/死球。原parent右删失、后段左截断，不跨gap联PASS/RECEPTION或动作链。NO_VIDEO时刻本身不是实际不可见过程唯一开始时刻。",
    [
        (100, 102, "37-A", "37-A-L1", "37已观察动作；102 PASS后续未知，parent右删失"),
        (103, 103, None, None, "NO_VIDEO观察中断；不当成0产出终点"),
        (104, 105, "37-B", "37-B-L1", "37恢复可见，新的左截断parent"),
        (106, 108, "41-C", "41-C-L1", "41前场LBR→PASS；新parent"),
    ],
)
case(
    "B10",
    122839,
    937,
    945,
    "GOAL后的NO_VIDEO不撤销终点",
    "939 SHOT、940 GOAL事实已知；941缺口不影响该父级进球结局。942恢复可见后的parent起源不完整，不能推定其KICK_OFF过程。",
    [
        (937, 939, "41-A", "41-A-L1", "41传中→接球→SHOT"),
        (940, 940, "41-A", None, "GOAL已知终点"),
        (941, 941, None, None, "已知终点之后的gap"),
        (942, 945, "37-B", "37-B-L1", "gap后恢复，左截断新parent"),
    ],
)
case(
    "B11",
    122838,
    769,
    778,
    "犯规后直接任意球射门，不需要FREE_KICK事件",
    "772 FOUL后773为SHOT/DIRECT_FREE_KICK/SET_PIECE，间隔59.59秒，是明确重启证据。若只识别actionType=FREE_KICK，会误把直接任意球并入原parent。全季FOUL后301次直接接SHOT，需按action、phase识别。",
    [
        (769, 769, "38-A", None, "38 CLEARANCE只作为处理边界上下文；从窗口前来源未知"),
        (770, 771, "38-A", "38-A-L1", "38 LBR→DRIBBLE，已观察处理"),
        (772, 772, "38-A", None, "FOUL；后续直接任意球确认死球终点"),
        (773, 773, "38-B", "38-B-L1", "DIRECT_FREE_KICK新parent与local；不是原进攻接续"),
        (774, 778, "33-C", "33-C-L1", "GK_CATCH明确门将持球新parent"),
    ],
)
case(
    "B12",
    122838,
    1580,
    1587,
    "半场边界与10000秒偏移",
    "period1末2881.399秒与period2 rawSec=10000之间不能计算为超长停球或跨半场连续。period2期内秒=rawSec−10000；用于比赛状态显示可另外加45分钟，不能与上半场补时直接拼成单调实际墙钟。",
    [
        (1580, 1581, "33-A", "33-A-L1", "上半场末有球动作"),
        (1582, 1582, "33-A", None, "FINAL_WHISTLE半场终点"),
        (1583, 1586, "38-B", "38-B-L1", "下半场KICK_OFF新parent；period独立"),
        (1587, 1587, "38-B", None, "OUT下半场该片段明确终点"),
    ],
)
obj = {
    "created": "2026-11-24",
    "reviewNature": "基于真实原始事件逐条复核的设计案例，非视频真值；parent/local为本案例相对标签而非生产ID",
    "primaryRule": "显式对手PASS(含失败与HEADER)/RECEPTION/DRIBBLE/SHOT/GK_CATCH构成已观察有球处理；可回溯最近连续同队争得/防守节点。BLOCK/CLEARANCE/GK_SAVE单独不换parent但断local。",
    "alternativeRule": "仅对start_reason=OBSERVED_TEAM_CHANGE的新对手处理父级；下次对方handling/硬断点前只有一个PASS/HEADER handling且无同队RECEPTION或其他handling支持的微片段维持原进攻上下文，完全不使用result或receiver筛选，不适用于重启或缺口后起源；所有原事件保留并标歧义。",
    "cases": S,
}
(out / "boundary_review_real_sequences.json").write_text(
    json.dumps(obj, ensure_ascii=False, indent=2)
)


def co(o, key):
    z = (o or {}).get(key) or {}
    return "∅" if not z else f"({z.get('x')},{z.get('y')})"


def loc(e, key):
    z = e.get(key) or {}
    return co(z, "coordinates")


def adj(e, key):
    return co(e.get(key), "adjCoordinates")


def val(x):
    return "∅" if x is None else str(x)


lines = [
    "# 真实事件序列边界审阅（2026-11-24）",
    "",
    "本文件逐条读取原始JSON；下列parent/local为案例内拟分段标签，不是未经验证的生产ID，也不是视频确认的真实控制真值。完整原事件和两口径归属见同目录`boundary_review_real_sequences.json`。防守上下文可挂在尚未结束的parent上，但不计为该队的有球动作。窗口左右端不一定是整次进攻端点；真正可确认的切点逐行说明。",
    "",
    "## 最小规则与不能省略的修正",
    "",
    "1. 不能把`sequenceIndex`或`currentAttackingSquadId`当控球真值。同一供应商容器可含双方有球处理；单独变化也不够证明换权。",
    "2. 任一对手显式PASS（含失败、NEUTRAL与HEADER）、RECEPTION、DRIBBLE、SHOT、GK_CATCH，可成为新的“已观察有球处理”片段；回溯最近**连续同队、无缺口或重启介入**的争得节点作为起点。没有争得节点时从处理动作本身起，不虚构抢断。",
    "3. 单独BLOCK、CLEARANCE、GK_SAVE不强行换parent；它们一定断局部连续链。随后原队重新争得则新开local；若随后对手展开处理则换parent。成功CLEARANCE到队友也需保留并检查接续，不能把它丢弃。",
    "4. 不能用PASS成功作为确认开关。失败低平球和失败DRIBBLE反例证明：对方可能已经处理后再被抢回。DRIBBLE不要求先有LBR。",
    "5. 孤立HEADER微片段保留且标`boundary_ambiguous`：仅限起源为OBSERVED_TEAM_CHANGE的对手新父级，在下一次对方handling/硬断点前仅含一个PASS/HEADER handling，且没有同队RECEPTION或其他handling支持；不看result、receiver或xG。备选口径只改变这类片段的父级切分，保留全部动作与局部断点，比较数量、前场来源和机会归属的变化。不对EXPLICIT_RESTART或AFTER_NO_VIDEO起源父级应用该规则。它是预先声明的规则敏感性，实际影响须用全季计数衡量。",
    "6. local必须含已观察有球处理或重启供给，争得点后立即CLEARANCE不得空开local；THROW_IN/CORNER等单独重启可以有ball_action但没有HANDLING，应保留。回做、暂离进攻三区不切parent；重复进入另记anchor。SHOT结束local，扑挡后可同parent新local，若对手已处理后再夺回则新parent。",
    "7. period、明确重启/死球、NO_VIDEO是高优先级断点。直接任意球/点球SHOT本身就是重启证据。缺口前无结果者右删失，恢复可见后左截断；已知GOAL/OUT不被后续缺口撤销。",
    "",
    "## 全量检索的风险信号",
    "",
    "此处计数为规则检索命中，不能称作人工确认的最终连续进攻数量。306场、939,200事件中：70,681个`(periodId, sequenceIndex)`有14,408个同时出现双方的PASS/DRIBBLE/SHOT/RECEPTION/GK_CATCH；24,935条这些动作的`squadId`与`currentAttackingSquadId`不同。1,476条GK_SAVE中438条并非紧接SHOT。6,784条FOUL后事件分别为FREE_KICK 6,243、SHOT 301、NO_VIDEO 157、RED_CARD 52、FINAL_WHISTLE 31；已查直接接SHOT样本为定位球射门，不能误报为优势活球。",
    "",
    "完整检索样本另见`boundary_sequence_cases_2026-11-24.json`。下面12个案例含两类击穿初始规则的失败处理反例与长二点压力案例。",
    "",
]
for c in S:
    lines += [
        f"## {c['caseId']}｜{c['title']}",
        "",
        f"原始文件：`events_{c['matchId']}.json`；窗口index {c['windowIndex'][0]}–{c['windowIndex'][1]}。",
        "",
        c["reviewConclusion"],
        "",
        "| index / eventId | period / 原显示钟 | 原秒 → 期内秒 | squad / att / seq | actionType / action / result | raw 起→终 | adj 起→终 | parent主 / 备选 | local | 逐行决定 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in c["rows"]:
        e = r["raw"]
        lines.append(
            f"| {e['index']} / {e['id']} | {e['periodId']} / {e['gameTime']['gameTime']} | {e['gameTime']['gameTimeInSec']} → {r['periodTimeSec']} | {val(e['squadId'])} / {val(e.get('currentAttackingSquadId'))} / {e['sequenceIndex']} | {e['actionType']} / {e['action']} / {val(e['result'])} | {loc(e, 'start')}→{loc(e, 'end')} | {adj(e, 'start')}→{adj(e, 'end')} | {val(r['primaryParentContext'])} / {val(r['alternativeParentContext'])} | {val(r['localChain'])} | {r['reviewDecision']} |"
        )
    lines.append("")
lines += [
    "## 冻结前后验收",
    "",
    "这些案例可作为回归夹具：不要求全部争议消失，但生产规则必须重现相同的事件顺序、明确切点、unknown与争议标记。首次跑全季分段后必须报告主/备选口径的parent总数、前场来源、shotId归属变化、无归属/重复归属数量及受影响比赛比例。若差异大到改变主要球队风格或机会解释，保留双口径结果并收紧对应结论；不以哪一口径xG更好看来挑规则。",
    "",
    "同一SHOT只允许归入一个主口径parent和一个local；对备选口径另存映射，不能叠加计算。边界上下文与本队动作分开，防守方BLOCK不会变成本队动作。窗口有截断标志时不填造开始来源或零结果。",
    "",
]
(out / "boundary_review_real_sequences.md").write_text("\n".join(lines))
print("wrote", len(S), "cases", sum(len(c["rows"]) for c in S), "rows")
