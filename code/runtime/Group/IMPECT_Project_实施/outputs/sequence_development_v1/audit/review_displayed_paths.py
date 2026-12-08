#!/usr/bin/env python3
"""Replay case-level semantic review; no holdout or outcome field is accessed.

Preserves eight original pre-mining cases. Adds deterministic examples of the
frozen displayed PrefixSpan heads, longest qualifying diagnostics, and a
non-adjacent head-pattern occurrence. Does not change any model selection.
"""

import gzip
import hashlib
import itertools
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROJECT = ROOT.parents[1]
OUT = ROOT / "outputs/sequence_development_v1"
INPUT = ROOT / "outputs/paired_mining_inputs_v1"
RAW = PROJECT / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def rows(p):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def dump(p, d):
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


SIDE = {
    "LEFT_WING": "LEFT",
    "LEFT_HALF_SPACE": "LEFT",
    "CENTER": "CENTRE",
    "RIGHT_HALF_SPACE": "RIGHT",
    "RIGHT_WING": "RIGHT",
}
FORM = {
    "LOW_PASS": "GROUND_PASS",
    "DIAGONAL_PASS": "GROUND_PASS",
    "CHIPPED_PASS": "AERIAL_PASS",
    "SHORT_AERIAL_PASS": "AERIAL_PASS",
    "LOW_CROSS": "CROSS",
    "HIGH_CROSS": "CROSS",
    "HEADER": "HEADER",
}


def reconstruct(e):
    a, b = e["start"], e["end"]
    dx = Decimal(str(b["adjCoordinates"]["x"])) - Decimal(str(a["adjCoordinates"]["x"]))
    dy = Decimal(str(b["adjCoordinates"]["y"])) - Decimal(str(a["adjCoordinates"]["y"]))
    direction = (
        "STATIONARY"
        if dx == dy == 0
        else "FORWARD"
        if dx > abs(dy)
        else "BACKWARD"
        if -dx > abs(dy)
        else "LATERAL"
    )
    form = "CARRY" if e["actionType"] == "DRIBBLE" else FORM[e["action"]]
    return "|".join(
        [form, direction, SIDE[a["lane"]], a["pitchPosition"], SIDE[b["lane"]], b["pitchPosition"]]
    )


def occurrences(sequence, pattern, slots):
    """Brute-force oracle for small readable cases; exact ordinal/tick bounds."""
    for positions in itertools.combinations(range(len(sequence)), len(pattern)):
        if [sequence[i] for i in positions] != pattern:
            continue
        gaps = [
            slots["original_chain_action_ordinals"][b]
            - slots["original_chain_action_ordinals"][a]
            - 1
            for a, b in zip(positions, positions[1:])
        ]
        span = (
            slots["period_elapsed_ticks"][positions[-1]]
            - slots["period_elapsed_ticks"][positions[0]]
        )
        if max(gaps, default=0) <= 1 and 0 <= span <= 200000:
            yield positions


def raw_view(e, raw_index):
    # This whitelist intentionally excludes shot/xG/result/pxT and outcomes.
    return {
        "raw_index": raw_index,
        "event_id": e["id"],
        "raw_clock": e["gameTime"]["gameTime"],
        "period_id": e["periodId"],
        "squad_id": e["squadId"],
        "player_id": (e.get("player") or {}).get("id"),
        "action_type": e["actionType"],
        "action": e["action"],
        "start": e.get("start"),
        "end": e.get("end"),
    }


def main():
    source_paths = [
        INPUT / f
        for f in [
            "common_action_slots.jsonl.gz",
            "common_context.jsonl.gz",
            "fine_to_coarse_map.json",
            "fine6/prefixspan_sequences.jsonl.gz",
            "coarse4/prefixspan_sequences.jsonl.gz",
        ]
    ]
    source_paths += [
        OUT / "comparison/selected_patterns.json",
        OUT / "comparison/comparison_summary.json",
        ROOT / "outputs/preprocessing_v1/token_ledger.jsonl.gz",
        ROOT / "outputs/representation_v0_1/local_chain.jsonl.gz",
    ]
    selected = read(OUT / "comparison/selected_patterns.json")["patterns"]
    contexts = {r["transaction_id"]: r for r in rows(INPUT / "common_context.jsonl.gz")}
    slots = {r["transaction_id"]: r for r in rows(INPUT / "common_action_slots.jsonl.gz")}
    sequences = {
        rep: {
            r["transaction_id"]: r["sequence"]
            for r in rows(INPUT / rep / "prefixspan_sequences.jsonl.gz")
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
    mapping = {r["fine_token_id"]: r for r in read(INPUT / "fine_to_coarse_map.json")["rows"]}
    sample_specs = []
    for rep in ["fine6", "coarse4"]:
        head = sorted(
            [
                r
                for r in selected
                if r["view"] == "paired_granularity"
                and r["method"] == "prefixspan"
                and r["representation"] == rep
            ],
            key=lambda r: r["display_rank"],
        )
        sample_specs += [(r, "frozen_display_head", None) for r in head[:3]]
        fp = OUT / "prefixspan" / rep / "s005/patterns.jsonl.gz"
        source_paths.append(fp)
        qualifying = [
            r
            for r in rows(fp)
            if r["bounded"]["primary"]["frequent"]
            and r["bounded"]["primary"]["display_gate_eligible"]
        ]
        longest = sorted(
            qualifying,
            key=lambda r: (
                -len(r["items"]),
                -r["bounded"]["primary"]["match_count"],
                -r["bounded"]["primary"]["chain_count"],
                tuple(r["token_strings"]),
            ),
        )[0]
        sample_specs.append((longest, "longest_qualifying_diagnostic_not_added_to_display", None))
        if rep == "fine6":
            sample_specs.append((head[0], "gap1_counterexample_for_display_head", 1))
    checks, failures, cases, raw_cache = Counter(), [], [], {}

    def check(kind, assertion, detail):
        checks[kind] += 1
        if not assertion:
            failures.append({"type": kind, "detail": detail})

    used = set()
    for pattern, role, required_gap in sample_specs:
        rep = pattern["representation"]
        ids = pattern["bounded"]["primary"]["matched_transaction_ids"]
        chosen = None
        # Post-mining case audit: readability and deterministic original order,
        # preferring different matches. No opportunity or result field is used.
        for unique_match in [True, False]:
            for tid in ids:
                sq, sl = sequences[rep][tid], slots[tid]
                if not (len(pattern["items"]) <= len(sq) <= 8):
                    continue
                if unique_match and contexts[tid]["match_id"] in used:
                    continue
                for pos in occurrences(sq, pattern["items"], sl):
                    gs = [
                        sl["original_chain_action_ordinals"][b]
                        - sl["original_chain_action_ordinals"][a]
                        - 1
                        for a, b in zip(pos, pos[1:])
                    ]
                    if required_gap is None or required_gap in gs:
                        chosen = (tid, pos)
                        break
                if chosen:
                    break
            if chosen:
                break
        if not chosen:
            raise AssertionError((rep, role, pattern["items"], "no readable occurrence"))
        tid, pos = chosen
        ctx, sl = contexts[tid], slots[tid]
        used.add(ctx["match_id"])
        mid = ctx["match_id"]
        if mid not in raw_cache:
            fp = RAW / f"events_{mid}.json"
            source_paths.append(fp)
            raw_cache[mid] = read(fp)
        raw, local = raw_cache[mid], locals_[ctx["chain_id"]]
        actions = []
        for i, rid in enumerate(sl["token_record_ids"]):
            token, idx = tokens[rid], sl["raw_indices"][i]
            e = raw[idx]
            fine, coarse = sequences["fine6"][tid][i], sequences["coarse4"][tid][i]
            check("identity", e["id"] == sl["event_ids"][i] == token["event_id"], (tid, i))
            check(
                "raw_action",
                e["actionType"] == token["action_type"] and e["action"] == token["raw_action"],
                (tid, i),
            )
            check(
                "raw_geometry",
                e["start"] == token["start_raw_and_adjusted"]
                and e["end"] == token["end_raw_and_adjusted"],
                (tid, i),
            )
            check(
                "token_reconstruction",
                reconstruct(e) == token["raw_token"] == mapping[fine]["fine_token"],
                (tid, i),
            )
            check("projection", mapping[fine]["coarse_token_id"] == coarse, (tid, i))
            ticks = (
                Decimal(str(e["gameTime"]["gameTimeInSec"])) - 10000 * (e["periodId"] - 1)
            ) * 10000
            check(
                "exact_time",
                ticks == sl["period_elapsed_ticks"][i]
                and e["gameTime"]["gameTime"] == sl["raw_clock_texts"][i],
                (tid, i),
            )
            check(
                "local_membership",
                e["id"] in local["event_ids"]
                and token["chain_id"] == ctx["chain_id"]
                and idx >= ctx["intersection_first_raw_index"],
                (tid, i),
            )
            check(
                "team_period",
                e["squadId"] == ctx["squad_id"] and e["periodId"] == ctx["period_id"],
                (tid, i),
            )
            actions.append(
                {
                    **raw_view(e, idx),
                    "position_1based": i + 1,
                    "matched": i in pos,
                    "fine_token_id": fine,
                    "coarse_token_id": coarse,
                    "fine_token": mapping[fine]["fine_token"],
                    "coarse_token": mapping[fine]["coarse_token"],
                    "original_chain_action_ordinal": sl["original_chain_action_ordinals"][i],
                    "period_elapsed_ticks": sl["period_elapsed_ticks"][i],
                }
            )
        check(
            "bounded_pattern_match", [sequences[rep][tid][i] for i in pos] == pattern["items"], tid
        )
        gaps = [
            sl["original_chain_action_ordinals"][b] - sl["original_chain_action_ordinals"][a] - 1
            for a, b in zip(pos, pos[1:])
        ]
        span = sl["period_elapsed_ticks"][pos[-1]] - sl["period_elapsed_ticks"][pos[0]]
        check("primary_bounds", max(gaps, default=0) <= 1 and 0 <= span <= 200000, tid)
        raw_ids = {r["id"]: i for i, r in enumerate(raw)}
        local_indices = [
            raw_ids[eid]
            for eid in local["event_ids"]
            if raw_ids[eid] >= ctx["intersection_first_raw_index"]
        ]
        token_indices = set(sl["raw_indices"])
        case = {
            "case_id": f"D{len(cases) + 1:02}",
            "selection_role": role,
            "representation": rep,
            "pattern_id": pattern["pattern_id"],
            "pattern_items": pattern["items"],
            "pattern_token_strings": pattern["token_strings"],
            "frozen_display_rank": pattern.get("display_rank"),
            "primary_chain_count": pattern["bounded"]["primary"]["chain_count"],
            "primary_match_count": pattern["bounded"]["primary"]["match_count"],
            "transaction_id": tid,
            "match_id": mid,
            "chain_id": ctx["chain_id"],
            "episode_id": ctx["episode_id"],
            "parent_id": ctx["parent_id"],
            "period_id": ctx["period_id"],
            "squad_id": ctx["squad_id"],
            "time_block": ctx["time_block"],
            "raw_chain_end_reason": ctx["raw_chain_end_reason"],
            "matched_positions_1based": [i + 1 for i in pos],
            "intervening_action_counts": gaps,
            "onset_span_ticks": span,
            "onset_span_seconds": str(Decimal(span) / 10000),
            "full_fine_sequence": sequences["fine6"][tid],
            "full_coarse_sequence": sequences["coarse4"][tid],
            "actions": actions,
            "raw_non_token_context_in_intersection": [
                raw_view(raw[i], i) for i in local_indices if i not in token_indices
            ],
            "raw_event_immediately_after_local": raw_view(
                raw[max(local_indices) + 1], max(local_indices) + 1
            )
            if max(local_indices) + 1 < len(raw)
            else None,
        }
        cases.append(case)
    if failures:
        raise AssertionError(failures)
    original = read(OUT / "raw_path_review.json")
    original.setdefault(
        "pre_mining_review_preserved",
        {
            "original_review_sha256": sha(OUT / "raw_path_review.json"),
            "original_case_count": len(original["cases"]),
            "original_checks": original["checks"],
            "status": "Historical eight semantic cases remain unchanged; they are not model-selected validation.",
        },
    )
    review = {
        "version": "1.0.0",
        "scope": "Nine deterministic post-mining cases; case-level semantic audit only, not all displayed instances or effectiveness.",
        "selection": "First readable (2–8 actions) primary-bounded occurrence in original frozen matched-ID order, preferring previously unused matches; top3 per representation; one longest qualifying per representation by length/match/chain/raw-token lexical order; one fine top1 gap1 example. Long diagnostics are not added to frozen display.",
        "outcome_fields_used": False,
        "heldout_read": False,
        "checks": {"total": sum(checks.values()), "by_type": dict(checks), "failures": failures},
        "cases": cases,
        "unique_matches": len(raw_cache),
        "source_sha256": [
            {"path_from_project": str(p.relative_to(PROJECT)), "sha256": sha(p)}
            for p in dict.fromkeys(source_paths)
        ],
    }
    original["version"] = "1.1.0"
    original["status"] = "eight_pre_mining_cases_plus_nine_post_mining_semantic_cases_verified"
    original["scope"] = (
        "Original pre-mining review plus separate post-mining displayed/diagnostic case review; no tactical effectiveness or full-instance validation claim."
    )
    original["post_mining_review"] = review
    dump(OUT / "raw_path_review.json", original)
    mdpath = OUT / "raw_path_review.md"
    text = mdpath.read_text(encoding="utf-8").split("\n<!-- POST_MINING_REVIEW -->")[0]
    md = [
        "",
        "<!-- POST_MINING_REVIEW -->",
        "## 5. 四格挖掘后的冻结展示与长模式核验",
        "",
        "原R01–R08仍是建模前语义病例。本节D01–D09是在候选／展示冻结后追加的**9个原事件病例**，来自9场比赛；只核验模式对应什么动作与上下文，不能冒充全部展示实例已经人工核验。没有使用xG、射门结果或留出集选择病例。",
        "",
        "选例：各表示主展示前3项；各表示最长合格模式1项（长度、比赛覆盖、链数、原词串顺序决定）；细表示榜首另取gap=1的实例。对每项在原匹配ID顺序中选首个2–8动作可读病例，优先此前未用比赛。最长模式是额外诊断，**没有改变12项主展示名单**。",
        "",
        f"新增{sum(checks.values())}项身份、原动作、空间、独立token重构、粗投影、精确时间、片段归属、球队／半场和受约束匹配检查，0错误。完整动作、夹杂动作和非token上下文保存在JSON。",
        "",
        "**字段口径：**PrefixSpan行顶层count／matched IDs描述无约束候选；本节和主结果一律用`bounded.primary`的count／matched IDs。两者不能混用。动作时刻是onset；跨度不是接收完成用时。",
        "",
        "|病例|表示／角色|模式|主约束链／比赛|实际匹配位置|onset跨度／夹杂数|",
        "|---|---|---|---|---|---|",
    ]
    for c in cases:
        md.append(
            f"|{c['case_id']}|{c['representation']}／{c['selection_role']}|{'→'.join(c['pattern_items'])}|{c['primary_chain_count']}/{c['primary_match_count']}|{c['matched_positions_1based']}|{c['onset_span_seconds']}秒／{c['intervening_action_counts']}|"
        )
    md += [
        "",
        "### 从足球语言判断这些输出",
        "",
        "细表示榜首是右侧前场向前带球后，从右侧前场向禁区中路传中；它确实保留供给起点、推进形式和终点纵深。它首先是一种可观察的供球接续，是否摆脱防守、何时应该传中、接收是否成功，以及机会质量，不能由这个二步计数推出。其顺序也部分受球路连续性约束，超过打乱参照仍不能自动视为教练预设套路。",
        "",
        "其余头部包括同侧前场地面横传后带球；粗头部多为前场横向carry与地面横传的交替。它们能标出组织接续构成，但二步carry／pass可能反映自然传带交替或事件编码粒度。粗化还把跨侧区和同侧动作合在一起；同一粗模式的真实细路线可能不同，不能叫成同一种具体战术。",
        "",
        "长模式展示多次传带接续，必须把完整链与所有跳过动作一同看。gap≤1表示允许相邻两次匹配之间夹一个原推进动作；它不等于两个动作直接衔接，更不能用来命名二过一、第三人或无球套边。未观测无球与防线站位时，这些命名没有充分依据。",
        "",
        "两个具体反例尤其影响命名。D05虽匹配“带球→传中”，两次匹配由不同球员完成，中间保留一次传球；不能命名为持球者带球后直接起球。D09的四步长模式全部发生在中场纵深，前面有从前场回撤的传球；本数据跟踪首次到达前场后的接续，允许退回中场再组织，不能把所有挖出的模式都叙述成持续向禁区推进。",
        "",
        "这些病例足以支持“输出具有可回溯的空间／动作含义”，不能支持“路线更有效”或“球员决策更优”。后续应按首次合格完成点冻结时间锚，区分之后是否形成射门、起脚位置与xG分布；再按比分、人数与球队风格分层，才能提出有条件的训练目标。不能用已确认接收率跨供给类型直接裁决质量。",
        "",
    ]
    for c in cases:
        md += [
            f"### {c['case_id']}：{' → '.join(c['pattern_items'])}",
            "",
            f"比赛{c['match_id']}，半场{c['period_id']}，链`{c['transaction_id']}`；原结尾`{c['raw_chain_end_reason']}`。匹配位置{c['matched_positions_1based']}，没有把前面或夹杂动作删除后伪装成完整回合。",
            "",
            "|原位置|匹配|event ID／index|原时钟|动作／球员ID|细／粗token|起点→终点|",
            "|---:|---|---|---|---|---|---|",
        ]
        for a in c["actions"]:
            sp, ep = a["start"], a["end"]
            md.append(
                f"|{a['position_1based']}|{'是' if a['matched'] else '上下文'}|{a['event_id']}／{a['raw_index']}|{a['raw_clock']}|{a['action_type']}/{a['action']}／{a['player_id']}|{a['fine_token_id']}/{a['coarse_token_id']}|{sp['lane']}/{sp['pitchPosition']}→{ep['lane']}/{ep['pitchPosition']}|"
            )
        md += [
            "",
            "保留的非token上下文："
            + "；".join(
                f"{a['raw_clock']} {a['action_type']}/{a['action']} ({a['event_id']})"
                for a in c["raw_non_token_context_in_intersection"]
            )
            + "。",
            "",
        ]
    md += [
        "完整逐事件证据及来源SHA256见[raw_path_review.json](raw_path_review.json)；可复跑脚本见[audit/review_displayed_paths.py](audit/review_displayed_paths.py)。",
        "",
    ]
    mdpath.write_text(text + "\n" + "\n".join(md), encoding="utf-8")
    print(
        json.dumps(
            {
                "cases": len(cases),
                "matches": len(raw_cache),
                "checks": sum(checks.values()),
                "failures": failures,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
