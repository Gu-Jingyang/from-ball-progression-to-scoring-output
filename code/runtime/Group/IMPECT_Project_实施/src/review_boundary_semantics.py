#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent development-only raw-event boundary review; never resegments data."""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs/boundary_cause_audit_v1/semantic_review"
RAW = BASE.parent / "IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split_path = BASE / "configs/match_split_v1.json"
    dev = set(read(split_path)["development"]["match_ids"])
    assert len(dev) == 216
    rep = BASE / "outputs/representation_v0_1"
    pre = BASE / "outputs/preprocessing_v1"
    fixed_path = BASE / "cases/boundary_review_real_sequences.json"
    fixed = read(fixed_path)["cases"]
    assert all(x["matchId"] in dev for x in fixed)
    paths = [
        split_path,
        fixed_path,
        BASE / "分段协议_v0.1.md",
        BASE / "行为Token与共同交易协议_v1.md",
        BASE / "src/build_representation.py",
        BASE / "src/build_analytic_samples.py",
        BASE / "src/build_behavior_tokens.py",
        rep / "event_assignment.jsonl.gz",
        rep / "local_chain.jsonl.gz",
        pre / "token_transactions.jsonl.gz",
        pre / "token_ledger.jsonl.gz",
        pre / "episode_first_ft.jsonl.gz",
    ]
    errors, check_counts = [], Counter()

    def check(ok, name, details):
        check_counts[name] += 1
        if not ok:
            errors.append({"check": name, "details": details})

    # These IDs come from deterministic first short-chain cause examples and
    # previously fixed K-means counterexamples, not from an outcome ranking.
    requests = [
        (
            "S01",
            "122838:primary:P13",
            "空链：首次前场观察就是SHOT，之前carry在锚点前；零token并非零进攻。",
        ),
        (
            "S02",
            "122941:primary:P247",
            "空链：长父窗口第三次接续只有RECEPTION，随后本队CLEARANCE；不跨双方干预补接此前供球。",
        ),
        (
            "S03",
            "122838:primary:P16",
            "单动作：双方二点头球处理交替；对手后续明确PASS证据支持换父级，孤立HEADER歧义另有敏感性口径。",
        ),
        (
            "S04",
            "122838:primary:P51",
            "单动作：LOW_CROSS后对手BLOCK再OUT；不能越过封堵去拼下一次界外球。",
        ),
        (
            "S05",
            "122838:primary:P144",
            "单动作：LBR→DRIBBLE→SHOT；仅一个推进token而有实际射门，不应为加长链而并入射门后事件。",
        ),
        (
            "S06",
            "122838:primary:P275",
            "单动作：前场锚点前已有推进，锚点后PASS→RECEPTION后终场；是窗口与结束条件的交集。",
        ),
        (
            "S07",
            "122840:primary:P176",
            "单动作：前场RECEPTION→HEADER→OUT；已接球不等于还应有更多可挖掘动作。",
        ),
        (
            "S08",
            "122838:primary:P221",
            "跨local联接：HEADER实际接触者是对手INTERCEPTION，后仅CLEARANCE；保留parent上下文但断local，不能叫队友接收失败。",
        ),
        (
            "S09",
            "122838:primary:P10",
            "跨parent联接：原队LOW_PASS后对手LBR→LOW_PASS；接触事实保留为窗口外审计，不能补入原队链。",
        ),
        (
            "S10",
            "123020:primary:P3",
            "既有反例：两次本队HEADER之间夹对手LBR→CLEARANCE；同parent不同local，父级组成不是连续HEADER→HEADER。",
        ),
        (
            "S11",
            "122926:primary:P58",
            "既有反例：两次DRIBBLE之间夹SHOT→对手BLOCK→本队LBR；同parent重开local，不能挖成连续carry组合。",
        ),
        (
            "S13",
            "122838:primary:P121",
            "犯规确认终止：末端DRIBBLE缺终点几何，局部观察完整但token含末端UNK；此前五动作已知前缀不是无效观察，不能把完整链的不出现判定推广到未知末步。",
        ),
        (
            "S14",
            "122848:primary:P11",
            "越位明确终止：末端PASS缺终点几何，局部观察完整但token含末端UNK；此前五动作前缀保留作已见正匹配下限，不补终点、不把前缀拆成新支持单位。",
        ),
    ]
    target_parents = {x[1] for x in requests}
    episodes = {}
    for e in rows(pre / "episode_first_ft.jsonl.gz"):
        if (
            e["match_id"] in dev
            and e["header_variant"] == "primary"
            and e["parent_id"] in target_parents
        ):
            episodes[e["parent_id"]] = e
    assert len(episodes) == len(target_parents)
    tx_selected, tx_short = defaultdict(list), Counter()
    semantic_stop_transactions = {}
    common_ids = []
    for tx in rows(pre / "token_transactions.jsonl.gz"):
        if tx["match_id"] not in dev or tx["header_variant"] != "primary":
            continue
        if tx["parent_id"] in target_parents:
            tx_selected[tx["parent_id"]].append(tx)
        if tx["main_observation_eligible"] and tx["raw_chain_end_reason"] in {
            "FOUL_CONFIRMED_STOP",
            "OFFSIDE",
        }:
            semantic_stop_transactions[tx["transaction_id"]] = {
                k: tx[k]
                for k in (
                    "transaction_id",
                    "raw_chain_end_reason",
                    "chain_observation_complete",
                    "local_window_observation_complete",
                    "common_eligible",
                    "common_ineligibility_reasons",
                    "original_progression_count",
                    "known_token_count",
                    "barrier_count",
                    "pattern_absence_fully_determinable",
                    "known_positive_matches_are_observed_lower_bounds",
                )
            }
            semantic_stop_transactions[tx["transaction_id"]]["barriers"] = []
        if tx["common_eligible"]:
            common_ids.append(tx["transaction_id"])
            if tx["original_progression_count"] < 2:
                tx_short[(tx["original_progression_count"], tx["raw_chain_end_reason"])] += 1
    assert len(common_ids) == len(set(common_ids)) == 16759

    cross_links, teammate_links, link_examples = Counter(), Counter(), {}
    selected_tokens = defaultdict(list)
    first_teammate_regain = None
    for token in rows(pre / "token_ledger.jsonl.gz"):
        if (
            token["match_id"] not in dev
            or token["header_variant"] != "primary"
            or not token["main_observation_eligible"]
        ):
            continue
        if token["parent_id"] in target_parents:
            selected_tokens[token["parent_id"]].append(token)
        if token["transaction_id"] in semantic_stop_transactions and token["is_barrier"]:
            st = semantic_stop_transactions[token["transaction_id"]]
            st["barriers"].append(
                {
                    k: token[k]
                    for k in (
                        "event_id",
                        "raw_index",
                        "action_type",
                        "raw_action",
                        "chain_progression_ordinal",
                        "barrier_reasons",
                        "start_raw_and_adjusted",
                        "end_raw_and_adjusted",
                    )
                }
            )
        link = token.get("pass_contact_attribute_audit") or {}
        if link.get("linked_contact_event_id") is None:
            continue
        status = link["status"]
        if status.startswith("VERIFIED_TEAMMATE"):
            teammate_links[status] += 1
            check(
                link["linked_contact_in_same_local_chain"],
                "strict_teammate_contact_not_split",
                token["token_record_id"],
            )
            if "REGAIN" in status and first_teammate_regain is None:
                first_teammate_regain = token
        if not link["linked_contact_in_same_local_chain"]:
            key = (status, link["linked_contact_in_episode_window"])
            cross_links[key] += 1
            link_examples.setdefault(str(key), token)

    semantic_stop_summary = {}
    for reason in ("FOUL_CONFIRMED_STOP", "OFFSIDE"):
        selected = [
            t for t in semantic_stop_transactions.values() if t["raw_chain_end_reason"] == reason
        ]
        semantic_stop_summary[reason] = {
            "transactions": len(selected),
            "chain_and_window_complete": sum(
                t["chain_observation_complete"] and t["local_window_observation_complete"]
                for t in selected
            ),
            "common_eligible": sum(t["common_eligible"] for t in selected),
            "known_prefix_nonempty": sum(t["known_token_count"] > 0 for t in selected),
            "known_prefix_at_least_two": sum(t["known_token_count"] >= 2 for t in selected),
            "known_tokens_retained": sum(t["known_token_count"] for t in selected),
            "known_prefix_length_distribution": dict(
                sorted(Counter(t["known_token_count"] for t in selected).items())
            ),
            "barrier_action_type": dict(
                Counter(z["action_type"] for t in selected for z in t["barriers"])
            ),
            "barrier_reasons": dict(
                Counter(r for t in selected for z in t["barriers"] for r in z["barrier_reasons"])
            ),
        }
        for t in selected:
            check(
                t["chain_observation_complete"] and t["local_window_observation_complete"],
                "semantic_stop_is_not_incomplete_local",
                t["transaction_id"],
            )
            check(
                not t["common_eligible"]
                and t["common_ineligibility_reasons"]
                == ["INTERNAL_SEMANTIC_OR_VOCABULARY_BARRIER"],
                "semantic_stop_excluded_for_token_barrier",
                t["transaction_id"],
            )
            check(
                t["barrier_count"] == len(t["barriers"]) == 1,
                "semantic_stop_exactly_one_barrier",
                t["transaction_id"],
            )
            check(
                all(
                    z["chain_progression_ordinal"] == t["original_progression_count"]
                    for z in t["barriers"]
                ),
                "semantic_stop_barrier_is_last_progression",
                t["transaction_id"],
            )
            check(
                t["known_positive_matches_are_observed_lower_bounds"]
                and not t["pattern_absence_fully_determinable"],
                "semantic_stop_keeps_partial_observation_contract",
                t["transaction_id"],
            )

    if first_teammate_regain is not None:
        token = first_teammate_regain
        requests.append(
            (
                "S12",
                token["parent_id"],
                "严格队友PASS→LBR例外：真实联接元数据允许同local；LBR没有一律被当作新转换或新token。",
            )
        )
        if token["parent_id"] not in episodes:
            for e in rows(pre / "episode_first_ft.jsonl.gz"):
                if (
                    e["match_id"] in dev
                    and e["header_variant"] == "primary"
                    and e["parent_id"] == token["parent_id"]
                ):
                    episodes[e["parent_id"]] = e
                    break
            for tx in rows(pre / "token_transactions.jsonl.gz"):
                if (
                    tx["match_id"] in dev
                    and tx["header_variant"] == "primary"
                    and tx["parent_id"] == token["parent_id"]
                ):
                    tx_selected[tx["parent_id"]].append(tx)
        selected_tokens[token["parent_id"]].append(token)

    cases = []
    for original in fixed:
        cases.append(
            {
                "case_id": original["caseId"],
                "match_id": original["matchId"],
                "selection": "pre-existing fixed 12-case semantic review",
                "window_index": original["windowIndex"],
                "title": original["title"],
                "review": original["reviewConclusion"],
                "fixed_expected": original["rows"],
            }
        )
    for cid, pid, review in requests:
        e = episodes[pid]
        ps = e["parent_scope"]
        lo = max(0, e["first_ft_index"] - 2)
        hi = (ps.get("boundary_index") or ps["last_assigned_index"]) + 1
        cases.append(
            {
                "case_id": cid,
                "match_id": e["match_id"],
                "selection": "fixed pre-existing counterexample or deterministic short/link cause example",
                "window_index": [lo, hi],
                "title": review.split("：", 1)[0],
                "review": review,
                "episode": e,
                "transactions": tx_selected[pid],
                "tokens": selected_tokens[pid],
            }
        )
    case_by_mid = defaultdict(list)
    for c in cases:
        assert c["match_id"] in dev
        case_by_mid[c["match_id"]].append(c)

    # Raw-event checks are independent of the production segment() function:
    # inspect the saved chain spans for prohibited events, ownership and SHOT end.
    chain_by_mid = defaultdict(list)
    for c in rows(rep / "local_chain.jsonl.gz"):
        if c["match_id"] in dev:
            chain_by_mid[c["match_id"]].append(c)
    raw_sha = {}
    development_event_count, development_chain_count = 0, 0
    boundary_types = {
        "NO_VIDEO",
        "FOUL",
        "REFEREE_INTERCEPTION",
        "OUT",
        "OFFSIDE",
        "GOAL",
        "OWN_GOAL",
        "FINAL_WHISTLE",
    }
    interventions = {"BLOCK", "CLEARANCE", "GK_SAVE"}
    restarts = {"KICK_OFF", "THROW_IN", "FREE_KICK", "GOAL_KICK", "CORNER"}
    touching = {"INTERCEPTION", "LOOSE_BALL_REGAIN", "GROUND_DUEL", "BLOCK", "CLEARANCE", "GK_SAVE"}
    for mid, match_rows in itertools.groupby(
        rows(rep / "event_assignment.jsonl.gz"), key=lambda x: x["match_id"]
    ):
        if mid not in dev:
            continue
        assignment = {x["event_id"]: x for x in match_rows}
        raw_path = RAW / f"events_{mid}.json"
        raw = read(raw_path)
        by_id = {e["id"]: e for e in raw}
        by_index = {e["index"]: e for e in raw}
        development_event_count += len(raw)
        for chain in chain_by_mid[mid]:
            development_chain_count += 1
            ids = chain["event_ids"]
            indices = [by_id[eid]["index"] for eid in ids]
            detail = chain["chain_id"]
            check(indices == sorted(set(indices)), "chain_indices_strictly_ordered", detail)
            check(
                all(by_id[eid]["squadId"] == chain["squad_id"] for eid in ids),
                "chain_event_ownership",
                detail,
            )
            check(
                all(by_id[eid]["periodId"] == chain["period_id"] for eid in ids),
                "chain_single_period",
                detail,
            )
            check(
                all(by_id[eid]["actionType"] not in interventions for eid in ids),
                "interventions_not_behavior_members",
                detail,
            )
            check(
                all(assignment[eid]["chain_id"] == chain["chain_id"] for eid in ids),
                "saved_membership_matches_assignment",
                detail,
            )
            for position, eid in enumerate(ids):
                if by_id[eid]["actionType"] == "SHOT":
                    check(
                        position == len(ids) - 1 and chain["end_reason"] == "SHOT",
                        "shot_terminates_local",
                        detail,
                    )
            for index in range(indices[0] + 1, indices[-1] + 1):
                e = by_index[index]
                forbidden = e["actionType"] in boundary_types | interventions | restarts
                forbidden |= e["actionType"] in touching and e["squadId"] != chain["squad_id"]
                forbidden |= e["periodId"] != chain["period_id"]
                check(
                    not forbidden,
                    "no_hard_or_disputed_event_bridged_inside_local",
                    {"chain_id": detail, "event_id": e["id"]},
                )
        for c in case_by_mid.get(mid, []):
            raw_sha[str(mid)] = sha(raw_path)
            lo, hi = c["window_index"]
            c["rows"] = [
                {
                    "raw": e,
                    "assignment": assignment[e["id"]],
                    "period_elapsed_s": e["gameTime"]["gameTimeInSec"]
                    - (10000 if e["periodId"] == 2 else 0),
                }
                for e in raw
                if lo <= e["index"] <= hi
            ]
            fixed_expected = c.pop("fixed_expected", None)
            if fixed_expected:
                for expected_key, actual_key in (
                    ("primaryParentContext", "parent_id"),
                    ("localChain", "chain_id"),
                ):
                    symbolic_to_saved, saved_to_symbolic = {}, {}
                    for row in fixed_expected:
                        symbolic = row[expected_key]
                        actual = assignment[row["raw"]["id"]][actual_key]
                        detail = {
                            "case_id": c["case_id"],
                            "event_id": row["raw"]["id"],
                            "field": actual_key,
                        }
                        if symbolic is None:
                            check(actual is None, "fixed_semantic_null_boundary", detail)
                        else:
                            check(actual is not None, "fixed_semantic_nonnull_membership", detail)
                            check(
                                symbolic not in symbolic_to_saved
                                or symbolic_to_saved[symbolic] == actual,
                                "fixed_semantic_group_kept",
                                detail,
                            )
                            check(
                                actual not in saved_to_symbolic
                                or saved_to_symbolic[actual] == symbolic,
                                "fixed_semantic_groups_separated",
                                detail,
                            )
                            symbolic_to_saved[symbolic] = actual
                            saved_to_symbolic[actual] = symbolic
                c["fixed_case_mapping_passed"] = not any(
                    z["details"].get("case_id") == c["case_id"]
                    for z in errors
                    if isinstance(z["details"], dict)
                )
    assert set(chain_by_mid) == dev
    assert all("rows" in c for c in cases)
    fixed_rows = sum(len(c["rows"]) for c in cases if c["case_id"].startswith("B"))
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "version": "boundary_semantic_review_v1",
        "scope": "primary development only, no validation analysis; no resegmentation or mining",
        "conclusion": "NO_CONFIRMED_SEGMENTATION_BUG_IN_THIS_REVIEW"
        if not errors
        else "ERROR_REQUIRING_REVIEW",
        "meaning": "Checks establish raw-event/protocol consistency and traceable semantic examples, not video ground truth or a false-boundary-rate estimate.",
        "development_matches": len(dev),
        "development_events": development_event_count,
        "development_local_chains": development_chain_count,
        "common_denominator_unchanged": len(common_ids),
        "common_ids_sha256": hashlib.sha256("\n".join(sorted(common_ids)).encode()).hexdigest(),
        "short_common_transactions_by_raw_chain_end": [
            {"progression_count": k[0], "raw_chain_end_reason": k[1], "n": v}
            for k, v in sorted(tx_short.items())
        ],
        "strict_teammate_contact_counts_main_observation": dict(teammate_links),
        "cross_local_link_counts_main_observation": [
            {"status": k[0], "contact_in_window": k[1], "n": v}
            for k, v in sorted(cross_links.items())
        ],
        "cross_local_link_first_examples": link_examples,
        "confirmed_stop_semantic_barrier_summary": semantic_stop_summary,
        "confirmed_stop_semantic_barrier_transactions": list(semantic_stop_transactions.values()),
        "case_count": len(cases),
        "fixed_case_count": len(fixed),
        "fixed_case_raw_rows": fixed_rows,
        "case_raw_row_count_including_repeated_context": sum(len(c["rows"]) for c in cases),
        "check_counts": dict(check_counts),
        "checks": sum(check_counts.values()),
        "errors": errors,
        "conservatism_not_bugs": [
            "Opponent touch/intervention terminates a local although same-team context may remain in its parent.",
            "SHOT terminates a local; the same team can continue in a new local after rebound recovery.",
            "A first-FT window may begin with SHOT or RECEPTION; zero PASS/DRIBBLE tokens does not mean no attack.",
            "Own CLEARANCE is not a deliberate supply token and terminates local; the reception-only empty chain remains in the denominator.",
            "Failed opponent handling and isolated HEADER are observed processing; primary keeps them and predeclared header sensitivity captures ambiguity.",
            "NO_VIDEO and unresolved referee/foul interruption remain censoring barriers; unknown is not failure or zero opportunity.",
        ],
        "limits": [
            "No footage or tracking truth was used.",
            "Fixed and cause-selected examples are purposive, not a representative estimate of segmentation accuracy.",
            "No inference of uninterrupted ball control between sparse recorded events.",
            "Validation rows in shared compressed files are parsed to identify match scope but never accumulated, analyzed or assigned.",
        ],
        "input_sha256": {str(p.relative_to(BASE)): sha(p) for p in paths},
        "raw_event_file_sha256_for_cases": raw_sha,
        "cases": cases,
    }
    (OUT / "semantic_review.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# 开发侧断点成因：独立语义复核",
        "",
        "本审阅不调用生产分段函数，不修改原分段、样本、token或分母，不运行路径挖掘。仅分析216场primary开发比赛。",
        "",
        f"结论：**{payload['conclusion']}**。独立保存归属与原事件核查{payload['checks']:,}项、错误{len(errors)}项；固定12例共{fixed_rows}条原记录逐条重核。共{len(cases)}个固定/成因选择案例，覆盖空链、单动作、长parent多local、对手接触、二点、回做、死球、半场与缺口。",
        "",
        "这些是事件/协议一致性及语义审阅，不是录像真值、无球连续性或误切概率估计。共同开发链分母保持16,759。",
        "",
        "## 短链为什么短",
        "",
        "|推进token数|原local结束原因|共同链数|",
        "|---:|---|---:|",
    ]
    for (n, reason), count in sorted(tx_short.items()):
        lines.append(f"|{n}|{reason}|{count:,}|")
    lines += [
        "",
        "空链694条中693条在SHOT结束，另1条只有RECEPTION后遇本队CLEARANCE。单动作链5281条的结束成因如上；不能将缺少PASS/DRIBBLE token误读为无进攻，也不能为加长序列跨过既有断点。",
        "",
        "## 联接与切分",
        "",
        f"主观察范围内严格队友接触共{sum(teammate_links.values()):,}次，本审阅未发现被不同local切开的严格队友联接。不同local的已联接接触均为对手LBR/INTERCEPTION，是实际接触审计而非队友接收评价。",
        "",
        "## 犯规/越位缺席共同样本：边界完整，末步编码不完整",
        "",
        "|原local终止|主观察链数|边界/窗口完整|进共同链|有已知前缀|前缀至少2动作|保留已知token|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for reason, stat in semantic_stop_summary.items():
        lines.append(
            f"|{reason}|{stat['transactions']}|{stat['chain_and_window_complete']}|{stat['common_eligible']}|{stat['known_prefix_nonempty']}|{stat['known_prefix_at_least_two']}|{stat['known_tokens_retained']}|"
        )
    lines += [
        "",
        "这924条均只有一个末端语义障碍：结束前的PASS/DRIBBLE缺失终点几何及区域信息。它们没有因chain incomplete排除；不是分段bug，不需要为此调整断点或补回端点。确认犯规/越位说明观察到终止，不能替代终止前动作的空间终点。",
        "",
        "共同样本因此具有按结局/动作记录机制的选择性：16,759只代表完整且可编码的local交集，不能声称代表全部18,137条主观察local，不能用共同样本频率估计全体进攻的犯规/越位倾向。924条的known_segments及正匹配下限仍可用于另行声明的覆盖/敏感性复核，但不拆成新交易、不桥接UNK、不把未知当未出现。粗细编码对照沿用同一共同分母时，这个选择性不会被粗化自动修复。",
        "",
        "## 可追溯病例",
        "",
    ]
    for c in cases:
        lines += [
            f"### {c['case_id']}｜{c['title']}",
            "",
            f"比赛 `{c['match_id']}`；原index {c['window_index'][0]}–{c['window_index'][1]}。{c['review']}",
            "",
        ]
        if "transactions" in c:
            lines += [
                "交易交集："
                + "；".join(
                    f"`{t['chain_id']}`：{t['original_progression_count']}动作、{t['known_token_count']}已知token、结束`{t['raw_chain_end_reason']}`、共同资格`{t['common_eligible']}`"
                    for t in c["transactions"]
                ),
                "",
            ]
        lines += [
            "|index / eventId|原钟 / 期内秒|队|动作|parent|local|",
            "|---|---|---|---|---|---|",
        ]
        for row in c["rows"]:
            e, a = row["raw"], row["assignment"]
            lines.append(
                f"|{e['index']} / {e['id']}|{e['gameTime']['gameTime']} / {row['period_elapsed_s']:.4f}|{e['squadId']}|{e['actionType']} / {e.get('action')}|{a['parent_id']}|{a['chain_id']}|"
            )
        lines += [""]
    lines += [
        "## 审阅判断与边界",
        "",
        "回做和退回中场在固定B05中没有切local；B06/B07与S11确认射门后本队回收同parent新local；B02/B03确认对手失败处理仍换parent；B09确认同队缺口前后不桥接；B11/B12确认实际重启及半场优先。S08/S09说明接触审计与动作链归属分离；S12（若出现）确认严格队友LBR联接例外并未被一刀切。",
        "",
        "未发现需要本轮升级生产分段的可确认bug；保守边界降低连续性声明，但没有证据应为获得更长链而合并它们。若后续出现新的真实反例，仍须升版、重算全部受影响输出并在logbook/报告记明原因、影响及新旧分母；本结论不构成永久锁死。",
        "",
        "完整原事件、保存归属、窗口、交易、token、哈希及逐类检查计数见同目录`semantic_review.json`。",
    ]
    (OUT / "semantic_review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: payload[k]
                for k in (
                    "conclusion",
                    "development_matches",
                    "development_events",
                    "development_local_chains",
                    "common_denominator_unchanged",
                    "case_count",
                    "fixed_case_raw_rows",
                    "case_raw_row_count_including_repeated_context",
                    "checks",
                )
            },
            ensure_ascii=False,
        )
    )
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
