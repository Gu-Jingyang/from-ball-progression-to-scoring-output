#!/usr/bin/env python3
"""Independent full displayed-pattern raw semantic review, development only.

No imports from v1 matchers; no outcome/xG/heldout field is used for selection.
Four positive contexts (one per frozen development block), and a real
counterexample for each of the 24 distinct frozen displayed patterns.
"""

import gzip
import hashlib
import itertools
import json
from collections import Counter, OrderedDict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
INP = ROOT / "outputs/paired_mining_inputs_v1"
V1 = ROOT / "outputs/sequence_development_v1"
OUT = ROOT / "outputs/joint_pattern_freeze_v2/raw_review"
RAW = PROJECT / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def ordered_positions(sequence, pattern):
    # Independent exhaustive combinations, all displayed patterns are length 2.
    for positions in itertools.combinations(range(len(sequence)), len(pattern)):
        if all(sequence[p] == token for p, token in zip(positions, pattern)):
            yield positions


def bounds(positions, slots):
    gaps = [
        slots["original_chain_action_ordinals"][b] - slots["original_chain_action_ordinals"][a] - 1
        for a, b in zip(positions, positions[1:])
    ]
    ticks = (
        slots["period_elapsed_ticks"][positions[-1]] - slots["period_elapsed_ticks"][positions[0]]
    )
    return gaps, ticks


def primary(positions, slots):
    gaps, ticks = bounds(positions, slots)
    return max(gaps, default=0) <= 1 and 0 <= ticks <= 200000


def reconstruct(event):
    a, b = event["start"], event["end"]
    dx = Decimal(str(b["adjCoordinates"]["x"])) - Decimal(str(a["adjCoordinates"]["x"]))
    dy = Decimal(str(b["adjCoordinates"]["y"])) - Decimal(str(a["adjCoordinates"]["y"]))
    if dx == 0 and dy == 0:
        direction = "STATIONARY"
    elif dx > abs(dy):
        direction = "FORWARD"
    elif -dx > abs(dy):
        direction = "BACKWARD"
    else:
        direction = "LATERAL"
    side = {
        "LEFT_WING": "LEFT",
        "LEFT_HALF_SPACE": "LEFT",
        "CENTER": "CENTRE",
        "RIGHT_HALF_SPACE": "RIGHT",
        "RIGHT_WING": "RIGHT",
    }
    form = {
        "LOW_PASS": "GROUND_PASS",
        "DIAGONAL_PASS": "GROUND_PASS",
        "CHIPPED_PASS": "AERIAL_PASS",
        "SHORT_AERIAL_PASS": "AERIAL_PASS",
        "LOW_CROSS": "CROSS",
        "HIGH_CROSS": "CROSS",
        "HEADER": "HEADER",
    }
    action = "CARRY" if event["action_type"] == "DRIBBLE" else form[event["action"]]
    return "|".join(
        [
            action,
            direction,
            side[a["lane"]],
            a["pitchPosition"],
            side[b["lane"]],
            b["pitchPosition"],
        ]
    )


def whitelist(event, index):
    # Only this field allowlist is accessed from raw events. Parsing JSON does
    # not make xG/result/pxT or any outcome available to case selection.
    return {
        "raw_index": index,
        "event_id": event["id"],
        "raw_clock": event["gameTime"]["gameTime"],
        "published_time_decimal": str(event["gameTime"]["gameTimeInSec"]),
        "period_id": event["periodId"],
        "squad_id": event["squadId"],
        "player_id": (event.get("player") or {}).get("id"),
        "action_type": event["actionType"],
        "action": event["action"],
        "start": event.get("start"),
        "end": event.get("end"),
    }


def label(raw_tokens, rep):
    def atom(token):
        x = token.split("|")
        form = {
            "CARRY": "带球",
            "GROUND_PASS": "地传",
            "CROSS": "传中",
            "AERIAL_PASS": "高球",
            "HEADER": "头球",
        }[x[0]]
        direct = {"FORWARD": "向前", "BACKWARD": "回撤", "LATERAL": "横向", "STATIONARY": "原地"}[
            x[1]
        ]
        depth = {
            "DEFENSIVE_THIRD": "后场",
            "MIDDLE_THIRD": "中场",
            "FINAL_THIRD": "前场",
            "OPPONENT_BOX": "对方禁区",
            "OWN_BOX": "本方禁区",
        }
        if rep == "fine6":
            side = {"LEFT": "左侧", "RIGHT": "右侧", "CENTRE": "中路"}
            start, end = side[x[2]] + depth.get(x[3], x[3]), side[x[4]] + depth.get(x[5], x[5])
        else:
            start, end = depth.get(x[2], x[2]), depth.get(x[3], x[3])
        return f"{start}{direct}{form}至{end}"

    return " → ".join(atom(t) for t in raw_tokens)


def semantic_note(rep, rank):
    # Reviewed individually against the complete case cards, not generated
    # tactical names inferred from statistical significance alone.
    fine = {
        1: "右路同侧前场向前带球后，传中进入禁区中路，具有明确的供给起终点。四块所选直接实例均是同一球员，但J006是中夹地传、由另一球员起球的真阳性；总体命名不能限定为持球者直接带球传中。",
        2: "右侧前场横向地传后出现同侧横向带球，属于传后侧向调整接续。四块正例中的传球与带球球员不同；未在此处检验严格PASS/RECEPTION联接，因此不把这一步叫成已确认接收或成功接应。J011包含模式所需的两动作，却按相反顺序出现。",
        3: "右侧横传后接向前带球，描述局部接续由横向转为向前。前进动作的起终点均在前场内，并不自动意味着突破一条防线；J018夹有另一推进动作，不能统一叫作直接接球前插。",
        4: "右侧前场横向带球后横传，多数选例是持球者调整后出球；J024为夹一动作、不同球员的真阳性。可描述侧向整理接续，不能用来证明防守被吸引或转移已奏效。",
        5: "左侧前场横传后横向带球，是左侧整理接续。J027自身已含gap1，不能把整个模式默认当作相邻动作；J029的相反顺序说明无序共现不足以确定接续方向。",
        6: "左侧前场横向带球后横传。J031/J036虽满足主规则，但中间另有推进动作且由不同球员执行传球，限制了个人带传组合的命名。与右侧细分支应平行展示，不能相加重叠支持。",
        7: "右侧前场向前带球后横传，可以描述局部向前尝试后的横向出球。无防线位置，不能说是吸引夹击、突破后回做或成功摆脱；J042由不同球员完成两个匹配动作。",
        8: "左侧前场向前带球后横传。J043/J048存在夹传及换球员，说明这是球队局部接续而非固定个人连续动作；左右镜像关系需要以细分支标签呈现。",
        9: "右侧前场向前带球后同侧向前地传，起终点仍在前场内。它区分了出球方向，但不能凭FORWARD判定穿透防线；J054中夹一动作、传球执行者已变化。",
        10: "左路同侧前场带球后传中到禁区中路，与右路细1构成可比较的侧别分支。J060中间保留传递且由另一球员传中；不能把全部支持都写成左路球员一对一后直接起球。",
        11: "右侧前场横向带球后向前地传，可描述由侧向整理转到向前出球。J066由不同球员执行并夹一动作；没有证据直接认定斜插、第三人或穿透传球。",
        12: "左侧横传后向前带球，属于左侧局部组织到向前推进的接续；四块正例均由不同球员完成地传与带球。应保留动作级表述，不能未经接收联接就称成功接球后推进。",
    }
    coarse = {
        1: "前场横向带球后横传家族，J073–J076对应右侧、中路、跨区和左侧的不同细分支；同一个粗标签不足以确定球场侧别。适合总览组织方式，并列细分支才能提出具体位置训练目标。",
        2: "前场横传后横向带球家族，包含右侧、中路和左侧；传球与带球球员不同是正常接续，不能叫做同一人传带。粗家族反映构成，侧区差异仍需细分支与原链并集。",
        3: "前场横传后向前带球家族。可观察由横向传递转向前带球，但粗化消除了启动侧区；其成员不都等于同一具体进攻战术。",
        4: "两步动作均在中场；这里样本是首次到达前场后的局部链，因此这是退回后的中场整理，不能命名为持续前场压迫或持续向禁区推进。J091–J094包含不同中场侧区，宜用中场再组织家族。",
        5: "中场横传后横向带球，是到达前场后发生的中场再组织接续。中场侧区与球员轮换被粗化，既不表示进攻失败，也不证明耐心控球带来更好机会。",
        6: "前场向前带球后传中进禁区的家族。细化后传中可从左/右开始，也可落向不同禁区侧区；J105存在夹动作换人，不能统称带球者直接传中，更不能默认全部落点为禁区中路。",
        7: "前场向前带球后横传家族，同时容纳同侧与跨侧区出球。它是推进后整理的描述性家族，不能直接命名回做、转换攻击方向或防线牵动。",
        8: "中场横向地传重复。病例既有原细token不同、粗化后合并为重复，也有原细token已重复；这是重复接续摘要。主gap规则下存在的支持真实，但不能因C129重复就称紧密连续横传，更不能把紧约束阴性解释成原匹配不存在。",
        9: "前场横向地传重复。J121/J122/J124是不同细token合并，J123是同一细token已经重复，且四块所选正例均夹另一推进动作；只能谨慎描述允许夹动作的重复横传摘要。",
        10: "前场横向带球后向前地传家族，包含左路、中路与右路。方向改变是已观察事实，但穿透防线或第三人跑动均未观测，不能附加这些战术结论。",
        11: "前场回传中场后横向地传，明确属于回撤再组织。J133–J135中夹一个推进动作，故不能说回传后必定直接横传；样本不能据此贴上消极或低质量进攻标签。",
        12: "前场向前带球后向前地传家族，可概括同一纵深层级内的向前接续，侧别由细分支保留。向前不等于穿透、进入禁区或形成高质量机会。",
    }
    return (fine if rep == "fine6" else coarse)[rank]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = [
        INP / f
        for f in [
            "common_context.jsonl.gz",
            "common_action_slots.jsonl.gz",
            "fine_to_coarse_map.json",
            "fine6/prefixspan_sequences.jsonl.gz",
            "coarse4/prefixspan_sequences.jsonl.gz",
        ]
    ]
    inputs += [
        V1 / "comparison/selected_patterns.json",
        ROOT / "outputs/preprocessing_v1/token_ledger.jsonl.gz",
        ROOT / "outputs/representation_v0_1/local_chain.jsonl.gz",
        Path(__file__).resolve(),
    ]
    selected, seen = [], set()
    for p in read(V1 / "comparison/selected_patterns.json")["patterns"]:
        if p["method"] == "prefixspan" and p["pattern_id"] not in seen:
            selected.append(p)
            seen.add(p["pattern_id"])
    assert len(selected) == 24
    contexts = {r["transaction_id"]: r for r in rows(INP / "common_context.jsonl.gz")}
    slots = {r["transaction_id"]: r for r in rows(INP / "common_action_slots.jsonl.gz")}
    seqs = {
        rep: {
            r["transaction_id"]: r["sequence"]
            for r in rows(INP / rep / "prefixspan_sequences.jsonl.gz")
        }
        for rep in ["fine6", "coarse4"]
    }
    tokens = {
        r["token_record_id"]: r
        for r in rows(ROOT / "outputs/preprocessing_v1/token_ledger.jsonl.gz")
    }
    locals_ = {
        r["chain_id"]: r for r in rows(ROOT / "outputs/representation_v0_1/local_chain.jsonl.gz")
    }
    mapping = {r["fine_token_id"]: r for r in read(INP / "fine_to_coarse_map.json")["rows"]}
    allowed_matches = {ctx["match_id"] for ctx in contexts.values()}
    assert len(allowed_matches) == 216
    checks, failures, cache, raw_hashes, cases, cards = Counter(), [], OrderedDict(), {}, [], []
    used_positive_matches = set()

    def check(kind, value, info):
        checks[kind] += 1
        if not value:
            failures.append({"type": kind, "detail": info})

    def raw_match(mid):
        check("development_only_match", mid in allowed_matches, mid)
        if mid in cache:
            value = cache.pop(mid)
            cache[mid] = value
            return value
        path = RAW / f"events_{mid}.json"
        raw_hashes[str(path.relative_to(PROJECT))] = digest(path)
        value = [whitelist(e, i) for i, e in enumerate(read(path))]
        cache[mid] = value
        while len(cache) > 6:
            cache.popitem(last=False)
        return value

    def make_case(pattern, tid, role, positions=None, refutes=None, reasons=None):
        rep, sl, ctx = pattern["representation"], slots[tid], contexts[tid]
        raw = raw_match(ctx["match_id"])
        local = locals_[ctx["chain_id"]]
        local_ids = set(local["event_ids"])
        local_indices = [i for i, e in enumerate(raw) if e["event_id"] in local_ids]
        positions = tuple(positions or ())
        chosen, actions = set(positions), []
        for i, record in enumerate(sl["token_record_ids"]):
            event, token = raw[sl["raw_indices"][i]], tokens[record]
            fine, coarse = seqs["fine6"][tid][i], seqs["coarse4"][tid][i]
            check(
                "identity", event["event_id"] == sl["event_ids"][i] == token["event_id"], [tid, i]
            )
            check(
                "action_identity",
                event["action_type"] == token["action_type"]
                and event["action"] == token["raw_action"],
                [tid, i],
            )
            check(
                "geometry_identity",
                event["start"] == token["start_raw_and_adjusted"]
                and event["end"] == token["end_raw_and_adjusted"],
                [tid, i],
            )
            check(
                "independent_token_reconstruction",
                reconstruct(event) == token["raw_token"] == mapping[fine]["fine_token"],
                [tid, i],
            )
            check("fine_coarse_projection", mapping[fine]["coarse_token_id"] == coarse, [tid, i])
            time = (
                Decimal(event["published_time_decimal"]) - Decimal(10000) * (event["period_id"] - 1)
            ) * Decimal(10000)
            check(
                "exact_clock_and_ticks",
                time == sl["period_elapsed_ticks"][i]
                and event["raw_clock"] == sl["raw_clock_texts"][i],
                [tid, i],
            )
            check(
                "local_membership",
                event["event_id"] in local_ids and token["chain_id"] == ctx["chain_id"],
                [tid, i],
            )
            check(
                "intersection_membership",
                event["raw_index"] >= ctx["intersection_first_raw_index"],
                [tid, i],
            )
            check(
                "team_period",
                event["squad_id"] == ctx["squad_id"] and event["period_id"] == ctx["period_id"],
                [tid, i],
            )
            actions.append(
                {
                    **event,
                    "sequence_position_1based": i + 1,
                    "matched_or_witness_position": i in chosen,
                    "fine_token_id": fine,
                    "coarse_token_id": coarse,
                    "fine_token": mapping[fine]["fine_token"],
                    "coarse_token": mapping[fine]["coarse_token"],
                    "original_action_ordinal": sl["original_chain_action_ordinals"][i],
                    "period_elapsed_ticks": sl["period_elapsed_ticks"][i],
                }
            )
        primary_occ = [
            pos for pos in ordered_positions(seqs[rep][tid], pattern["items"]) if primary(pos, sl)
        ]
        positive = role.startswith("positive")
        check(
            "case_expected_primary_status",
            bool(primary_occ) == positive
            if role != "semantic_counterexample"
            else bool(primary_occ),
            [pattern["pattern_id"], tid, role],
        )
        if positive or role == "semantic_counterexample":
            check(
                "chosen_primary_occurrence",
                positions in primary_occ,
                [pattern["pattern_id"], tid, positions],
            )
        else:
            # Legacy check key retained for consumers; its exact meaning is
            # required-pattern Counter subset, not whole-chain equality.
            check(
                "negative_retains_full_multiset",
                not (Counter(pattern["items"]) - Counter(seqs[rep][tid])),
                tid,
            )
        gs, span = bounds(positions, sl) if positions else ([], None)
        token_indices = set(sl["raw_indices"])
        case = {
            "case_id": f"J{len(cases) + 1:03}",
            "pattern_id": pattern["pattern_id"],
            "representation": rep,
            "role": role,
            "what_it_refutes": refutes,
            "counterexample_reasons": reasons or [],
            "counterexample_matching_definition": "required-pattern multiset containment: Counter(pattern) <= Counter(chain), but no primary match; does not require whole-chain multiset equality or equal length"
            if role == "unordered_multiset_counterexample"
            else None,
            "transaction_id": tid,
            "match_id": ctx["match_id"],
            "time_block": ctx["time_block"],
            "parent_id": ctx["parent_id"],
            "episode_id": ctx["episode_id"],
            "chain_id": ctx["chain_id"],
            "period_id": ctx["period_id"],
            "squad_id": ctx["squad_id"],
            "intersection_first_raw_index": ctx["intersection_first_raw_index"],
            "raw_chain_end_reason": ctx["raw_chain_end_reason"],
            "pattern_items": pattern["items"],
            "matched_or_witness_positions_1based": [p + 1 for p in positions],
            "is_primary_match": bool(primary_occ),
            "chosen_gaps": gs,
            "chosen_span_ticks": span,
            "chosen_span_seconds": str(Decimal(span) / 10000) if span is not None else None,
            "full_fine_sequence": seqs["fine6"][tid],
            "full_coarse_sequence": seqs["coarse4"][tid],
            "full_token_actions": actions,
            "raw_full_local_context": [raw[i] for i in local_indices],
            "raw_non_token_context_in_intersection": [
                raw[i]
                for i in local_indices
                if i >= ctx["intersection_first_raw_index"] and i not in token_indices
            ],
            "raw_event_before_local": raw[min(local_indices) - 1] if min(local_indices) else None,
            "raw_event_after_local": raw[max(local_indices) + 1]
            if max(local_indices) + 1 < len(raw)
            else None,
            "selection_uses_outcome": False,
        }
        cases.append(case)
        return case

    for pattern in selected:
        rep, items = pattern["representation"], pattern["items"]
        positive_map, negatives = {}, []
        for tid, seq in seqs[rep].items():
            check("all_chain_match_attempt", tid in slots and tid in contexts, tid)
            if Counter(items) - Counter(seq):
                continue
            every = list(ordered_positions(seq, items))
            passing = [p for p in every if primary(p, slots[tid])]
            if passing:
                positive_map[tid] = passing
            else:
                reason = (
                    ["order_absent"]
                    if not every
                    else sorted(
                        {
                            name
                            for p in every
                            for name, failed in [
                                ("gap_exceeds_one", max(bounds(p, slots[tid])[0], default=0) > 1),
                                ("span_exceeds_twenty_seconds", bounds(p, slots[tid])[1] > 200000),
                            ]
                            if failed
                        }
                    )
                )
                negatives.append((tid, every, reason))
        expected = set(pattern["bounded"]["primary"]["matched_transaction_ids"])
        check(
            "complete_primary_matched_id_set",
            set(positive_map) == expected,
            {
                "pattern": pattern["pattern_id"],
                "actual": len(positive_map),
                "expected": len(expected),
            },
        )
        pcase, used_here = [], set()
        for block in range(1, 5):
            ids = [tid for tid in positive_map if contexts[tid]["time_block"] == block]
            check("positive_block_available", bool(ids), [pattern["pattern_id"], block])
            # Readability is preference, never exclusion. All positive chains
            # remain eligible, and an arbitrarily long chain is the fallback.
            ids.sort(
                key=lambda tid: (
                    contexts[tid]["match_id"] in used_here,
                    contexts[tid]["match_id"] in used_positive_matches,
                    not (2 <= len(seqs[rep][tid]) <= 8),
                    list(contexts).index(tid),
                )
            )
            tid = ids[0]
            used_here.add(contexts[tid]["match_id"])
            used_positive_matches.add(contexts[tid]["match_id"])
            case = make_case(pattern, tid, "positive_block_" + str(block), positive_map[tid][0])
            pcase.append(case["case_id"])
        counter_ids = []
        if negatives:
            negatives.sort(
                key=lambda n: (
                    not (2 <= len(seqs[rep][n[0]]) <= 8),
                    len(seqs[rep][n[0]]),
                    list(contexts).index(n[0]),
                )
            )
            tid, ordered, reasons = negatives[0]
            if ordered:
                witness = ordered[0]
            else:
                # Position witness for the required-pattern multiset, in raw
                # order. Whole-chain equality/equal length is not required;
                # this does not pretend to be a valid ordered occurrence.
                remain, witness = Counter(items), []
                for i, tok in enumerate(seqs[rep][tid]):
                    if remain[tok]:
                        remain[tok] -= 1
                        witness.append(i)
            case = make_case(
                pattern,
                tid,
                "unordered_multiset_counterexample",
                witness,
                "整链包含该模式所需的动作及重数，但不满足主顺序、间隔或20秒限制；此例反驳所需动作存在即路径，不反驳真阳性路径存在。它不要求整链动作多重集合相同或整链等长。",
                reasons,
            )
            counter_ids.append(case["case_id"])
        semantic = None
        for tid, passing in positive_map.items():
            sl = slots[tid]
            for pos in passing:
                if 1 in bounds(pos, sl)[0]:
                    semantic = (tid, pos, "gap1_intervening_progression_action")
                    break
            if semantic:
                break
        if semantic:
            tid, pos, why = semantic
            case = make_case(
                pattern,
                tid,
                "semantic_counterexample",
                pos,
                "主约束允许夹一个原推进动作，模式命中不等于两动作直接相接，也不保证由同一球员完成；此例仍然是真阳性。",
                [why],
            )
            counter_ids.append(case["case_id"])
        check("at_least_one_real_counterexample", bool(counter_ids), pattern["pattern_id"])
        case_objects = [c for c in cases if c["pattern_id"] == pattern["pattern_id"]]
        distinct, varying_players, nonadjacent, side_changes = set(), 0, 0, 0
        repeat_origins = Counter()
        for c in case_objects:
            if not c["is_primary_match"]:
                continue
            aa = [a for a in c["full_token_actions"] if a["matched_or_witness_position"]]
            distinct.add(tuple(a["fine_token_id"] for a in aa))
            varying_players += len({a["player_id"] for a in aa}) > 1
            nonadjacent += 1 in c["chosen_gaps"]
            side_changes += any(
                a["start"]["lane"] != b["start"]["lane"] for a, b in zip(aa, aa[1:])
            )
            if len(set(items)) < len(items):
                repeat_origins[
                    "same_fine_token_already_repeated"
                    if len({a["fine_token_id"] for a in aa}) == 1
                    else "different_fine_tokens_collapsed_by_projection"
                ] += 1
        repeated = len(set(items)) < len(items)
        cards.append(
            {
                "pattern_id": pattern["pattern_id"],
                "representation": rep,
                "frozen_display_rank": pattern["display_rank"],
                "items": items,
                "token_strings": pattern["token_strings"],
                "cautious_football_name": label(pattern["token_strings"], rep),
                "individual_semantic_review": semantic_note(rep, pattern["display_rank"]),
                "semantic_class_recommendation": "重复有球接续摘要（粗重复token；不命名紧密连续传递套路）"
                if repeated
                else "重复可观察接续路径家族（保留粗粒度含义）"
                if rep == "coarse4"
                else "重复可观察接续路径（指定通道细分支）",
                "not_tactical_effectiveness_claim": True,
                "has_repeated_token": repeated,
                "primary_support_chain_count_independently_checked": len(positive_map),
                "primary_support_match_count": len(
                    {contexts[tid]["match_id"] for tid in positive_map}
                ),
                "positive_case_ids_by_blocks_1_to_4": pcase,
                "counterexample_case_ids": counter_ids,
                "real_multiset_negative_count": len(negatives),
                "all_source_chains_remain_eligible_for_readable_selection": True,
                "real_multiset_negative_count_definition": "Legacy name: number of original chains containing required-pattern multiset with no primary match, not full-chain same-composition same-length groups.",
                "case_specific_findings": {
                    "distinct_fine_refinements_in_positive_cases": len(distinct),
                    "positive_cases_with_different_matched_players": varying_players,
                    "positive_cases_with_intervening_progression_action": nonadjacent,
                    "positive_cases_with_different_start_lane": side_changes,
                    "repeated_token_origin_in_selected_positive_cases_not_population_rates": dict(
                        repeat_origins
                    ),
                },
                "allowed_interpretations": [
                    "同一原局部链内按冻结主规则出现的有球接续",
                    "描述观察到的动作形式、方向与纵深",
                    "粗层描述合并家族，左右细分支应另列且按匹配链并集报告"
                    if rep == "coarse4"
                    else "描述指定左右通道分支；不代表整个粗家族",
                ],
                "forbidden_interpretations": [
                    "有效或优质的进攻套路",
                    "教练预设战术或球员决策更优",
                    "无球套边、第三人或防线被调动",
                    "所有匹配均同一持球者、直接无夹杂完成",
                    "所有模式始终位于前场或持续向禁区纵深推进",
                    "反例或敏感性失败说明主规则中的匹配不存在",
                ],
                "semantic_review_completion": "every pattern reviewed against four real block contexts plus actual counterexamples; illustrative, not all-instance manual review",
            }
        )
    check("twenty_four_pattern_cards", len(cards) == 24, len(cards))
    check(
        "ninety_six_block_cases",
        sum(c["role"].startswith("positive") for c in cases) == 96,
        len(cases),
    )
    check(
        "four_distinct_positive_matches_per_pattern",
        all(
            len(
                {
                    c["match_id"]
                    for c in cases
                    if c["pattern_id"] == card["pattern_id"] and c["role"].startswith("positive")
                }
            )
            == 4
            for card in cards
        ),
        None,
    )
    report = {
        "version": "2.0.0",
        "status": "PASS" if not failures else "FAIL",
        "pattern_count": len(cards),
        "case_count": len(cases),
        "positive_case_count": 96,
        "counterexample_case_count": sum(not c["role"].startswith("positive") for c in cases),
        "unique_raw_match_count": len(raw_hashes),
        "development_only": True,
        "heldout_read": False,
        "outcome_fields_used_for_selection_or_review": False,
        "selection_rule": "All24 deduplicated pre-frozen displayed PrefixSpan patterns. One positive in each frozen development block, prefer globally unused match then 2–8 actions; fallback any length, original frozen chain order. First actual bounded occurrence by lexicographic original position tuple (case illustration; not the later first-completion outcome anchor). For each pattern first shortest/readable required-pattern-multiset-containing no-primary chain; this is Counter(pattern) <= Counter(chain), not whole-chain equality or equal length. Additionally first actual primary gap1 occurrence when available. Selection never uses shot quality/result/xG.",
        "legacy_multiset_key_definition": "unordered_multiset_counterexample / negative_retains_full_multiset / real_multiset_negative_count refer only to required-pattern multiset containment. Whole-chain same-composition same-length alternatives are independently stored in v1 order_evaluation/real_full_multiset_alternatives.jsonl.gz.",
        "checks": {"total": sum(checks.values()), "by_type": dict(checks), "failures": failures},
        "limits": [
            "Four positive examples and counterexamples per pattern demonstrate semantics, not prevalence of every semantic subtype or tactical effectiveness.",
            "All chain primary membership was independently recomputed; raw event identity/geometry/time was checked for selected cases only.",
            "Coarse repetition is real under its representation; tighter-null failure does not erase primary support.",
            "No outcome or heldout was used; reported chain-end reason is retained only as case context.",
        ],
        "cards": cards,
        "source_sha256": [
            {"path_from_project": str(p.relative_to(PROJECT)), "sha256": digest(p)} for p in inputs
        ]
        + [{"path_from_project": p, "sha256": h} for p, h in sorted(raw_hashes.items())],
    }
    dump(OUT / "pattern_semantic_cards.json", report)
    with gzip.GzipFile(
        filename="", mode="wb", fileobj=(OUT / "raw_cases.jsonl.gz").open("wb"), mtime=0
    ) as f:
        for case in cases:
            f.write((json.dumps(case, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    md = [
        "# 全部24条冻结展示模式的真实事件与反例核验",
        "",
        "本次补齐全部24条去重PrefixSpan展示模式；每条各取四个开发时间块真实正例，另取真实反例。主规则匹配身份对16,759条链独立重算；不使用xG或结果选例，不读取90场留出集。病例只是语义核验，不能冒充全部实例已经人工核验。",
        "",
        f"状态：{report['status']}；{len(cases)}个病例，其中96个分块正例、{report['counterexample_case_count']}个反例；来自{len(raw_hashes)}场开发比赛；{sum(checks.values())}项检查，{len(failures)}错误。",
        "",
        "选例规则固定：优先此前未用比赛，再优先2–8动作可读链，最终按冻结原链序；没有短链时允许任意长链。规则负例要求整链包含该模式所需动作及重数（required-pattern multiset，Counter(pattern)≤Counter(chain)），但不符合主顺序/间隔/时限；不要求完整整链组成相同或整链等长。语义反例仍满足主匹配，具体反驳“直接相接”等过度解释。",
        "",
        "整链同组成、同长度的异序参照是另一项对照，保存于v1的`order_evaluation/real_full_multiset_alternatives.jsonl.gz`。本目录保留旧JSON role/check键兼容读取，其严格含义由新增definition说明，不能混作该整链参照。",
        "",
        "完整原局部链上下文、窗口内非token事件、全部token动作及夹杂动作见`raw_cases.jsonl.gz`；卡片与来源SHA256见`pattern_semantic_cards.json`。",
        "",
    ]
    for card in cards:
        md += [
            f"## {card['representation']} #{card['frozen_display_rank']}：{card['cautious_football_name']}",
            "",
            f"`{card['pattern_id']}`：{' → '.join(card['items'])}。建议命名：**{card['semantic_class_recommendation']}**。",
            "",
            f"主规则支持{card['primary_support_chain_count_independently_checked']}条链、{card['primary_support_match_count']}场；四块正例：{', '.join(card['positive_case_ids_by_blocks_1_to_4'])}；反例：{', '.join(card['counterexample_case_ids'])}。",
            "",
            card["individual_semantic_review"],
            "",
            "|病例|角色/块|比赛/半场|匹配或见证位置|夹杂/秒|反驳内容|",
            "|---|---|---|---|---|---|",
        ]
        for c in cases:
            if c["pattern_id"] != card["pattern_id"]:
                continue
            md.append(
                f"|{c['case_id']}|{c['role']}/B{c['time_block']}|{c['match_id']}/{c['period_id']}|{c['matched_or_witness_positions_1based']}|{c['chosen_gaps']}/{c['chosen_span_seconds']}|{c['what_it_refutes'] or '实际主规则阳性'}|"
            )
        findings = card["case_specific_findings"]
        md += [
            "",
            f"所选真阳性病例包含{findings['distinct_fine_refinements_in_positive_cases']}种细路线；{findings['positive_cases_with_different_matched_players']}例的两次匹配由不同球员执行；{findings['positive_cases_with_intervening_progression_action']}例夹一个推进动作。该病例比例不用于估计总体频率。",
            "",
            "允许：" + "；".join(card["allowed_interpretations"]) + "。",
            "",
            "禁止：" + "；".join(card["forbidden_interpretations"]) + "。",
            "",
        ]
    md += [
        "## 对命名与冻结的建议",
        "",
        "细层12条可以按明确通道称为重复可观察接续路径；粗层非重复token模式称为接续路径家族，不能把它说成一个固定左右路线。粗层重复横传模式仍保留其真实主约束支持，但只能谨慎称重复有球接续摘要，不宜叫紧密连续横传套路。前场首次到达后的样本允许退回中场，故中场模式应明确命名为再组织。",
        "",
        "上述建议建立在真实动作与已冻结统计证据共同解释上；任何一个示例都不能证明机会更好、球员选择更合理或应训练增加该路径。后续机会统计必须在首次合格完成点之后开始，保留完成点同步事件的单独口径。",
        "",
    ]
    (OUT / "全部展示模式真实路径与反例核验_v2.md").write_text("\n".join(md), encoding="utf-8")
    print(
        json.dumps(
            {
                k: report[k]
                for k in [
                    "status",
                    "pattern_count",
                    "case_count",
                    "positive_case_count",
                    "counterexample_case_count",
                    "unique_raw_match_count",
                    "checks",
                ]
            },
            ensure_ascii=False,
        )
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
