#!/usr/bin/env python3
"""Export deterministic raw-event checks for the finite development K-means run.

This script does not fit, rank or select models.  Sample selection uses only
the saved reference assignments/centroids, action counts and match diversity.
Raw outcomes, xG, teams and game state are loaded only after IDs are selected.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np


BRANCHES = ("full36", "without_scale34")
DEPTH_ZH = {
    "OWN_BOX": "己方禁区",
    "FIRST_THIRD": "后场",
    "MIDDLE_THIRD": "中场",
    "FINAL_THIRD": "进攻三区",
    "OPPONENT_BOX": "对方禁区",
}
LANE_ZH = {
    "LEFT_WING": "左边路",
    "LEFT_HALF_SPACE": "左肋",
    "CENTER": "中路",
    "RIGHT_HALF_SPACE": "右肋",
    "RIGHT_WING": "右边路",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def choose(ranked, selected, used_matches, match_ids):
    """Prefer a new match without changing the declared distance ordering."""
    candidates = [int(i) for i in ranked if int(i) not in selected]
    if not candidates:
        raise ValueError("Insufficient distinct episodes for case roles")
    chosen = next((i for i in candidates if match_ids[i] not in used_matches), candidates[0])
    selection = {
        "sample_index": chosen,
        "new_match_available_and_used": match_ids[chosen] not in used_matches,
        "rank_within_metric_order": candidates.index(chosen) + 1,
        "match_diversity_preference": "first not-yet-used match in deterministic metric ranking; fall back if none",
    }
    selected.add(chosen)
    used_matches.add(match_ids[chosen])
    return selection


def select_model_cases(model, labels, x, ids, match_ids, action_counts):
    indices = list(map(int, model["indices"]))
    xb = x[:, indices]
    centers = np.asarray(model["centers"], dtype=float)
    k = int(model["k"])
    assert centers.shape == (k, len(indices)), (centers.shape, k, len(indices))
    assert labels.shape == (len(ids),)
    assert set(map(int, labels)) == set(range(k))
    # Euclidean distance in the frozen, already weighted space. No new scaling.
    distance = np.sqrt(np.maximum(((xb[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2), 0))
    own_distance = distance[np.arange(len(ids)), labels]
    nearest = distance.min(axis=1)
    assert np.allclose(own_distance, nearest, rtol=1e-7, atol=1e-8), (
        "Saved labels disagree with saved centroids"
    )
    other = distance.copy()
    other[np.arange(len(ids)), labels] = np.inf
    next_cluster = other.argmin(axis=1)
    margin = other.min(axis=1) - own_distance
    out = []
    for cluster in range(k):
        members = np.flatnonzero(labels == cluster)
        selected, used_matches = set(), set()
        # Stable ties use the saved input order; no outcome or team tiebreaker.
        near = members[np.argsort(own_distance[members], kind="stable")]
        edge = members[np.argsort(margin[members], kind="stable")]
        far = members[np.argsort(-own_distance[members], kind="stable")]
        for role, order in (
            ("nearest_centroid_1", near),
            ("nearest_centroid_2", near),
            ("boundary_min_distance_margin", edge),
            ("counterexample_check_farthest", far),
        ):
            item = choose(order, selected, used_matches, match_ids)
            i = item["sample_index"]
            item.update(
                role=role,
                cluster_id=cluster,
                episode_id=ids[i],
                distance_to_own_centroid=float(own_distance[i]),
                second_nearest_cluster_id=int(next_cluster[i]),
                distance_margin_to_second_cluster=float(margin[i]),
                cluster_members=int(len(members)),
                action_count=int(action_counts[i]),
                interpretation="解释核验候选；离中心远不等于已经否定本簇或战术解释"
                if role.startswith("counterexample")
                else "距离选择的真实病例；仍需原路径和上下文核验",
            )
            out.append(item)
    # Exact-count controls, not merely broad bins. Keep all coverage cells;
    # illustrate the three most-covered lengths with >=100 rows and >=20 rows
    # in at least two clusters. Display all qualifying clusters at each length.
    length_coverage, eligible = [], []
    for length in sorted(set(map(int, action_counts))):
        mask = action_counts == length
        counts = Counter(map(int, labels[mask]))
        qualifying = sorted(c for c, n in counts.items() if n >= 20)
        row = {
            "action_count": length,
            "total": int(mask.sum()),
            "cluster_counts": {str(c): int(counts[c]) for c in range(k)},
            "qualifying_cluster_ids": qualifying,
            "eligible_for_same_count_display": int(mask.sum()) >= 100 and len(qualifying) >= 2,
        }
        length_coverage.append(row)
        if row["eligible_for_same_count_display"]:
            eligible.append(row)
    display = sorted(eligible, key=lambda r: (-r["total"], r["action_count"]))[:3]
    controls = []
    for entry in display:
        used, used_matches = set(), set()
        group_id = f"{model['branch']}:k{k}:count{entry['action_count']}"
        for cluster in entry["qualifying_cluster_ids"]:
            members = np.flatnonzero((labels == cluster) & (action_counts == entry["action_count"]))
            ranked = members[np.argsort(own_distance[members], kind="stable")]
            item = choose(ranked, used, used_matches, match_ids)
            i = item["sample_index"]
            item.update(
                role="same_action_count_between_clusters",
                cluster_id=cluster,
                episode_id=ids[i],
                comparison_group_id=group_id,
                action_count=int(action_counts[i]),
                distance_to_own_centroid=float(own_distance[i]),
                second_nearest_cluster_id=int(next_cluster[i]),
                distance_margin_to_second_cluster=float(margin[i]),
                stratum_cluster_members=int(len(members)),
                stratum_total=entry["total"],
                interpretation="同动作数下的有球构成对照；不能单凭输入差异命名战术或证明效果",
            )
            controls.append(item)
    return out, controls, length_coverage


def view_event(raw, standard, episode):
    eid = raw["id"]
    s = standard.get(eid)
    if s is None:
        raise ValueError(f"Missing saved primary standard event {episode['match_id']}:{eid}")
    return {
        "event_id": eid,
        "index": raw["index"],
        "period_id": raw.get("periodId"),
        "raw_timestamp": raw.get("gameTime"),
        "period_elapsed_s": s.get("period_elapsed_s"),
        "regulation_clock_s": s.get("regulation_clock_s"),
        "parent_id": s.get("parent_id"),
        "local_chain_id": s.get("chain_id"),
        "assignment_role": s.get("assignment_role"),
        "standard_action_available": s.get("standard_action_available", True),
        "clock_source": s.get("clock_source", "saved_standard_action"),
        "is_parent_start": eid == episode["parent_scope"]["start_event_id"],
        "is_first_ft_anchor": eid == episode["first_ft_event_id"],
        "in_behavior_window": eid in episode["behavior_event_ids"],
        "is_progression_action": eid in episode["progression_event_ids"],
        "is_parent_boundary": eid == episode["parent_scope"].get("boundary_event_id"),
        "is_exclusive_window_stop": eid == episode.get("exclusive_stop_event_id"),
        "pass_contact_link": s.get("pass_contact_link"),
        "raw": raw,
    }


def loc(raw, field):
    value = raw.get(field) or {}
    coords = value.get("adjCoordinates")
    z, lane = value.get("pitchPosition"), value.get("lane")
    if not value:
        return "未知/不适用"
    return f"{DEPTH_ZH.get(z, z or '未知纵深')}·{LANE_ZH.get(lane, lane or '未知通道')} {coords if coords else ''}"


def contact(row):
    raw, link = row["raw"], row.get("pass_contact_link")
    if raw.get("actionType") != "PASS":
        return "—"
    if link is None:
        return "原联接缺失（未知，未补全）"
    return f"{link.get('status', 'UNKNOWN')}；接触={link.get('linked_contact_event_id')}；原receiver={link.get('receiver_id')}"


def table_event(row):
    raw = row["raw"]
    flags = [
        label
        for key, label in (
            ("is_parent_start", "parent起点"),
            ("is_first_ft_anchor", "首次FT"),
            ("in_behavior_window", "窗口内"),
            ("is_progression_action", "推进"),
            ("is_parent_boundary", "parent边界"),
            ("is_exclusive_window_stop", "窗口排他终点"),
        )
        if row[key]
    ]
    return (
        f"| {raw['index']}/{raw['id']} | {raw.get('periodId')}/{(raw.get('gameTime') or {}).get('gameTime')} / {row['period_elapsed_s']} | "
        f"{raw.get('squadId')} | {raw.get('actionType')}:{raw.get('action')}/{raw.get('result')} | "
        f"{loc(raw, 'start')} → {loc(raw, 'end')} | {row['parent_id']}/{row['local_chain_id']} | "
        f"{contact(row)} | {','.join(flags) or '外部上下文'} |"
    )


def write_markdown(path, doc):
    lines = [
        "# K-means 开发侧真实路径核验病例",
        "",
        "病例按已保存的距离、动作数及比赛覆盖确定；选择过程不读取 xG、进球、球队或比赛状态。所有最终候选 k 的 full36 与 without_scale34 均展示全部簇。簇编号只在本模型内有效。",
        "",
        "反例是离本簇中心最远的解释核验候选，并非预先认定它否定该簇。边界病例按本簇距离与最近其他簇距离之差选择；为减少单场依赖，按原距离次序优先取新比赛，因此表内同时给出选择排名。",
        "",
        "下方每例展示完整 parent 事件与边界附近原事件；JSON 另保存每条完整原始记录。PASS 未确认联接保持原 status，不能当失败，跨供球方式也不能用此率判优劣。起终区域反映记录位置，PASS 终点进入禁区不等于队友已确认接续。",
        "",
        f"模型数={len(doc['models'])}；角色病例={doc['summary']['role_cases']}；同动作数对照病例={doc['summary']['same_count_cases']}；去重真实片段={doc['summary']['unique_episodes']}。",
        "",
    ]
    for model in doc["models"]:
        lines += [
            f"## {model['model_key']}（seed={model['seed']}）",
            "",
            "| 动作数 | 总数 | 簇内计数 | 同长度展示资格 |",
            "|---|---:|---|---|",
        ]
        for cov in model["same_count_coverage"]:
            lines.append(
                f"| {cov['action_count']} | {cov['total']} | {cov['cluster_counts']} | {cov['eligible_for_same_count_display']} |"
            )
        lines += [
            "",
            "同长度规则：精确动作数总体至少100条，至少两个簇各20条；按覆盖最多的三个动作数展示，每个入选动作数展示全部满足门槛的簇。完整层内计数保留于上表，未达门槛不强造对照。",
            "",
        ]
        for selection in model["role_cases"] + model["same_count_cases"]:
            case = doc["episodes"][selection["episode_id"]]
            ep = case["episode"]
            lines += [
                f"### C{selection['cluster_id']} / {selection['role']} / {selection['episode_id']}",
                "",
                f"match={ep['match_id']}；parent={ep['parent_id']}；progression IDs={ep['progression_event_ids']}。",
                "",
                f"动作数={selection['action_count']}；中心距离={selection['distance_to_own_centroid']:.6f}；次近簇={selection['second_nearest_cluster_id']}；距离差={selection['distance_margin_to_second_cluster']:.6f}；按多比赛优先后的距离排名={selection['rank_within_metric_order']}。",
                "",
                selection["interpretation"],
                "",
                f"起点：{ep['parent_scope']['start_reason']}；终点：{ep['parent_scope']['end_reason']}；窗口规则：{ep['stop_rule']}；删失=left:{ep['left_censored']},right:{ep['window_right_censored']}。",
                "",
                f"纵深/通道构成：{case['feature_row']['numerators']}。",
                "",
                "| index/eventId | period/原钟/期内秒 | squad | 原动作/result | 起→终（调整坐标） | parent/local | 接收状态 | 片段归属 |",
                "|---|---|---|---|---|---|---|---|",
            ]
            lines.extend(table_event(r) for r in case["context_events"])
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def run(base, run_dir):
    prep = base / "outputs" / "preprocessing_v1"
    sources = {
        "sample_ids": run_dir / "sample_ids.json",
        "labels": run_dir / "candidate_labels.npz",
        "references": run_dir / "reference_models.json",
        "run_summary": run_dir / "run_summary.json",
        "feature_matrix": prep / "feature_matrix.jsonl.gz",
        "feature_table": prep / "feature_table.jsonl.gz",
        "episodes": prep / "episode_first_ft.jsonl.gz",
        "transform": prep / "feature_transform.json",
        "standard_action": base / "outputs" / "representation_v0_1" / "standard_action.jsonl.gz",
        "event_assignment": base / "outputs" / "representation_v0_1" / "event_assignment.jsonl.gz",
    }
    for path in sources.values():
        if not path.exists():
            raise FileNotFoundError(f"Saved modelling input/output not ready: {path}")
    ids, references, summary = (
        load(sources["sample_ids"]),
        load(sources["references"]),
        load(sources["run_summary"]),
    )
    assert isinstance(ids, list) and len(ids) == 14317 and len(set(ids)) == len(ids)
    lookup = {eid: i for i, eid in enumerate(ids)}
    x = np.empty((len(ids), 36), dtype=float)
    match_ids, counts = np.empty(len(ids), dtype=np.int64), np.empty(len(ids), dtype=np.int64)
    seen = set()
    for row in rows(sources["feature_matrix"]):
        i = lookup.get(row["episode_id"])
        if i is not None:
            assert row["header_variant"] == "primary" and row["split"] == "development"
            assert i not in seen
            x[i] = row["model_input"]
            match_ids[i] = row["match_id"]
            seen.add(i)
    assert len(seen) == len(ids) and np.isfinite(x).all()
    seen.clear()
    # Only count metadata is loaded before case selection; do not use outcomes.
    for row in rows(sources["feature_table"]):
        i = lookup.get(row["episode_id"])
        if i is not None:
            counts[i] = row["denominators"]["progression_actions"]
            seen.add(i)
    assert len(seen) == len(ids)
    labels = np.load(sources["labels"], allow_pickle=False)
    models, selected_ids = [], set()
    finalists = list(map(int, summary["finalist_ks"]))
    assert len(finalists) <= 2
    for k in finalists:
        for branch in BRANCHES:
            key = f"{branch}:k{k}"
            ref = references[key]
            assert ref["branch"] == branch and int(ref["k"]) == k
            roles, controls, coverage = select_model_cases(
                ref, np.asarray(labels[ref["label_key"]], dtype=int), x, ids, match_ids, counts
            )
            models.append(
                {
                    "model_key": key,
                    "branch": branch,
                    "k": k,
                    "seed": ref["seed"],
                    "label_key": ref["label_key"],
                    "role_cases": roles,
                    "same_count_cases": controls,
                    "same_count_coverage": coverage,
                }
            )
            selected_ids.update(r["episode_id"] for r in roles + controls)
    # Selection is now immutable. Only now retrieve contexts, outcomes and teams.
    episodes = {
        r["episode_id"]: r for r in rows(sources["episodes"]) if r["episode_id"] in selected_ids
    }
    features = {
        r["episode_id"]: r
        for r in rows(sources["feature_table"])
        if r["episode_id"] in selected_ids
    }
    assert set(episodes) == set(features) == selected_ids
    raw_dir = base.parent / "IMPECT" / "IMPECT_DM_Candidate_2026-11-24" / "raw" / "data" / "events"
    by_match = defaultdict(list)
    for ep in episodes.values():
        by_match[ep["match_id"]].append(ep)
    raw_by_match, needed = {}, defaultdict(set)
    raw_source_hashes = {}
    for mid, eps in by_match.items():
        raw_path = raw_dir / f"events_{mid}.json"
        events = load(raw_path)
        raw_by_match[mid] = events
        raw_source_hashes[str(mid)] = sha(raw_path)
        positions = {e["id"]: i for i, e in enumerate(events)}
        for ep in eps:
            parent_ids = ep["parent_scope"]["event_ids"]
            start = positions[ep["parent_scope"]["start_event_id"]]
            boundary = ep["parent_scope"].get("boundary_event_id")
            stop = positions[boundary] if boundary is not None else positions[parent_ids[-1]]
            scope = events[max(0, start - 2) : min(len(events), stop + 3)]
            needed[mid].update(e["id"] for e in scope)
            needed[mid].update(parent_ids)
    standard = {}
    # The saved standard-action table deliberately omits dead-ball/gap rows.
    # Preserve those boundary rows using their complete event-assignment ledger;
    # their original clock remains visible and is normalized by the same rule.
    for r in rows(sources["event_assignment"]):
        if r["event_id"] in needed.get(r["match_id"], set()):
            standard[(r["match_id"], r["event_id"])] = {
                **r,
                "standard_action_available": False,
                "clock_source": "raw_clock_same_period_normalization",
            }
    for r in rows(sources["standard_action"]):
        if r["event_id"] in needed.get(r["match_id"], set()):
            standard[(r["match_id"], r["event_id"])] = r
    out_episodes = {}
    total_raw_events = 0
    for eid, ep in sorted(episodes.items()):
        mid = ep["match_id"]
        events = raw_by_match[mid]
        positions = {e["id"]: i for i, e in enumerate(events)}
        start = positions[ep["parent_scope"]["start_event_id"]]
        boundary = ep["parent_scope"].get("boundary_event_id")
        end = (
            positions[boundary]
            if boundary is not None
            else positions[ep["parent_scope"]["event_ids"][-1]]
        )
        scope = events[max(0, start - 2) : min(len(events), end + 3)]
        local_standard = {e["id"]: standard[(mid, e["id"])] for e in scope}
        for e in scope:
            s = local_standard[e["id"]]
            if not s.get("standard_action_available", True):
                assert e.get("actionType") != "PASS", (
                    "Every PASS must retain its strict saved contact status"
                )
                seconds = (e.get("gameTime") or {}).get("gameTimeInSec")
                elapsed = (
                    float(
                        Decimal(str(seconds))
                        - (Decimal(10000) if e.get("periodId") == 2 else Decimal(0))
                    )
                    if seconds is not None
                    else None
                )
                s["period_elapsed_s"] = elapsed
                s["regulation_clock_s"] = (
                    elapsed + (2700 if e.get("periodId") == 2 else 0)
                    if elapsed is not None
                    else None
                )
        context = [view_event(e, local_standard, ep) for e in scope]
        assert set(ep["parent_scope"]["event_ids"]) <= {e["event_id"] for e in context}
        assert set(ep["progression_event_ids"]) <= {e["event_id"] for e in context}
        assert (
            sum(e["is_progression_action"] for e in context)
            == features[eid]["denominators"]["progression_actions"]
        )
        out_episodes[eid] = {
            "episode": ep,
            "feature_row": features[eid],
            "context_events": context,
            "raw_context_scope": "entire saved parent, two preceding events and parent boundary plus two following events; file edges retained",
            "progression_actions": [r for r in context if r["is_progression_action"]],
            "boundary_events": [
                r for r in context if r["is_parent_boundary"] or r["is_exclusive_window_stop"]
            ],
        }
        total_raw_events += len(context)
    doc = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "version": "kmeans_development_cases_v1",
        "purpose": "Raw-event interpretation checks, never automatic tactical labels or outcome-based model selection",
        "selection_order": "Reference labels/centroids + raw action counts -> fixed episode IDs -> raw context/outcomes",
        "case_selection_does_not_use": ["xG", "goals", "team", "game state", "validation samples"],
        "distance_space": "Already standardized, z±4 clipped and group-weighted frozen matrix; no re-scaling",
        "same_count_display_rule": {
            "minimum_total_at_exact_count": 100,
            "minimum_per_cluster": 20,
            "minimum_clusters": 2,
            "maximum_displayed_exact_counts": 3,
            "ranking": "total coverage descending; action count ascending on ties",
        },
        "models": models,
        "episodes": out_episodes,
        "summary": {
            "models": len(models),
            "role_cases": sum(len(m["role_cases"]) for m in models),
            "same_count_cases": sum(len(m["same_count_cases"]) for m in models),
            "unique_episodes": len(out_episodes),
            "context_event_occurrences": total_raw_events,
            "distinct_raw_matches": len(by_match),
            "finalist_ks": finalists,
        },
        "input_sha256": {k: sha(p) for k, p in sources.items()},
        "raw_event_file_sha256": raw_source_hashes,
    }
    target = run_dir / "cases"
    target.mkdir(parents=True, exist_ok=True)
    dump(target / "development_cases.json", doc)
    write_markdown(target / "development_cases.md", doc)
    dump(
        target / "case_selection_summary.json",
        {
            "summary": doc["summary"],
            "models": models,
            "selection_order": doc["selection_order"],
            "same_count_display_rule": doc["same_count_display_rule"],
        },
    )
    print(json.dumps(doc["summary"], ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    run(args.base, args.run_dir or args.base / "outputs" / "kmeans_development_v1")
