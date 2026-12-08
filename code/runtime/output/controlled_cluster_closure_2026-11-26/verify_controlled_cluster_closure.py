#!/usr/bin/env python3
"""Independent arithmetic, cohort, temporal-prefix and nearest-centroid checks."""

import argparse
import ast
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def rows(p):
    with gzip.open(p, "rt", encoding="utf-8") as h:
        for line in h:
            yield json.loads(line)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p, data):
    p.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def resolve_captured_input(name, runtime_root):
    """Map a captured historical/packaged name to exactly one current runtime file.

    A packaged absolute path may contain two ``Group`` components before its
    actual logical root. Enumerate logical suffixes rather than splitting at
    the first marker. Never read the captured external path or choose by hash.
    """
    root = Path(runtime_root).resolve(strict=True)
    parts = Path(str(name).replace("\\", "/")).parts
    if ".." in parts:
        raise ValueError(("Unsafe captured input path", name))
    candidates = set()
    recognized = False
    for index, part in enumerate(parts):
        if part not in {"Group", "output"}:
            continue
        recognized = True
        candidate = (root / Path(*parts[index:])).resolve()
        if not candidate.is_relative_to(root):
            raise ValueError(("Captured input escapes current runtime", name, str(candidate)))
        if candidate.is_file():
            candidates.add(candidate)
    if not recognized:
        raise ValueError(("Unrecognized logical captured input", name))
    if not candidates:
        raise FileNotFoundError(("Missing captured input within current runtime", name, str(root)))
    if len(candidates) != 1:
        raise ValueError(
            (
                "Ambiguous captured input within current runtime",
                name,
                sorted(str(candidate) for candidate in candidates),
            )
        )
    return candidates.pop()


def verify_captured_input_hashes(inputs, runtime_root):
    """Require byte identity for data and parsed-program identity for a known source."""
    package = Path(runtime_root).resolve().parents[1]
    source_index = read(package / "data/source_ast_fingerprints.json")
    verified = {}
    for name, expected in inputs.items():
        path = resolve_captured_input(name, runtime_root)
        actual = sha(path)
        mode = "BYTE_IDENTICAL"
        if actual != expected:
            record = source_index.get(expected)
            if path.suffix != ".py" or record is None or path != package / record["path"]:
                raise ValueError(
                    ("Captured input hash mismatch", name, str(path), expected, actual)
                )
            syntax = ast.dump(ast.parse(path.read_text(encoding="utf-8")), include_attributes=False)
            parsed_hash = hashlib.sha256(syntax.encode()).hexdigest()
            if parsed_hash != record["ast_sha256"]:
                raise ValueError(("Captured program structure changed", name))
            mode = "PARSED_PROGRAM_IDENTICAL"
        verified[name] = {
            "comparison": mode,
            "expected_byte_sha256": expected,
            "current_byte_sha256": actual,
        }
    return verified


def main(args):
    out, source = args.results, args.source
    fs = list(rows(out / "same_cohort_feature_ledger.jsonl.gz"))
    fmap = {r["episode_id"]: r for r in fs}
    aa = list(rows(out / "all_arrival_assignments.jsonl.gz"))
    assigned = [a for a in aa if a["episode_id"] in fmap]
    ids = {
        s: sorted(eid for eid, f in fmap.items() if f["split"] == s)
        for s in ["development", "validation"]
    }
    assert len(aa) == 23102 and len(fs) == 14112 and len(assigned) == 14112
    assert len(ids["development"]) == 9833 and len(ids["validation"]) == 4279
    assert all(
        all(v is None for v in a["controlled_labels"].values())
        for a in aa
        if a["episode_id"] not in fmap
    )
    amap = {a["episode_id"]: a for a in aa}
    original = {a["episode_id"]: a for a in rows(source / "episode_assignments.jsonl.gz")}
    assert set(amap) == set(original)
    assert all(
        a["status"] == original[eid]["status"]
        and a["reasons"] == original[eid]["reasons"]
        and a["current_frozen_K3"] == original[eid]["cluster_label"]
        for eid, a in amap.items()
    )
    metrics = read(out / "metrics.json")
    centroids = read(out / "fitted_centroids.json")
    bs = list(csv.DictReader((out / "bootstrap_stability.csv").open(encoding="utf-8-sig")))
    assert len(metrics) == 12 and len(bs) == 144
    samples = read(out / "silhouette_episode_ids.json")
    devpos = {eid: i for i, eid in enumerate(ids["development"])}
    sampleidx = np.array([devpos[eid] for eid in samples])
    predicted = 0
    checkrows = []
    matrices = {}
    with threadpool_limits(limits=1):
        for m in metrics:
            branch, k = m["branch"], m["k"]
            tr = read(out / f"{branch}_transform.json")
            for s in ids:
                raw = np.array(
                    [
                        [
                            np.nan
                            if fmap[eid][
                                "legacy36_recomputed" if branch.startswith("legacy") else "new33"
                            ][c]
                            is None
                            else fmap[eid][
                                "legacy36_recomputed" if branch.startswith("legacy") else "new33"
                            ][c]
                            for c in tr["columns"]
                        ]
                        for eid in ids[s]
                    ]
                )
                x = np.where(np.isnan(raw), np.array(tr["mean"]), raw)
                x = np.clip((x - np.array(tr["mean"])) / np.array(tr["std"]), -4, 4) * np.array(
                    tr["factors"]
                )
                centers = np.array(centroids[f"{branch}_k{k}"])
                # All-row nearest-center computation is independent of sklearn prediction.
                dist = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
                predictedlabels = dist.argmin(axis=1)
                savedlabels = np.array(
                    [amap[eid]["controlled_labels"][f"{branch}_k{k}"] for eid in ids[s]]
                )
                assert np.array_equal(predictedlabels, savedlabels), (branch, k, s)
                predicted += len(x)
                if s == "development":
                    score = float(silhouette_score(x[sampleidx], savedlabels[sampleidx]))
                    assert abs(score - m["silhouette"]) < 1e-12
                    assert np.bincount(savedlabels, minlength=k).tolist() == m["cluster_sizes"]
            aris = np.array(
                [
                    float(r["ARI_all_development"])
                    for r in bs
                    if r["branch"] == branch and int(r["k"]) == k
                ]
            )
            assert (
                len(aris) == 12
                and abs(np.median(aris) - m["bootstrap_ARI_median"]) < 1e-12
                and abs(aris.min() - m["bootstrap_ARI_minimum"]) < 1e-12
            )
            checkrows.append(
                {
                    "branch": branch,
                    "k": k,
                    "nearest_center_all_assigned": True,
                    "silhouette_recomputed": True,
                    "bootstrap_arithmetic_recomputed": True,
                }
            )
    # Verify temporal prefix and a subset of old formulas directly from existing raw action ledger.
    representative = {r["episode_id"]: r for r in rows(out / "representative_raw_paths.jsonl.gz")}
    direct_formula_checks = 0
    for eid, r in representative.items():
        f = fmap[eid]
        actions = r["actions"]
        assert len(actions) == f["pre_first_shot_action_count"]
        assert all(
            f["first_shot_index"] is None or a["index"] < f["first_shot_index"] for a in actions
        )
        leg = f["legacy36_recomputed"]
        assert abs(leg["log1p_action_count"] - math.log1p(len(actions))) < 1e-12
        assert (
            abs(
                leg["carry_share"]
                - sum(a["action_type"] == "DRIBBLE" for a in actions) / len(actions)
            )
            < 1e-12
        )
        counts = Counter(a["geometry"]["direction"] for a in actions)
        for direction in ["forward", "backward", "lateral", "stationary"]:
            assert abs(leg[direction + "_share"] - counts[direction.upper()] / len(actions)) < 1e-12
        passes = [a for a in actions if a["action_type"] == "PASS"]
        for form in ["ground", "aerial", "cross", "header"]:
            col = form + ("_pass_share" if form != "cross" else "_share")
            if passes:
                assert abs(leg[col] - sum(a["form"] == form for a in passes) / len(passes)) < 1e-12
            else:
                assert leg[col] is None and f["legacy_structural_na"][col] == "STRUCTURAL_NA"
        direct_formula_checks += 1
    # K2 vs existing K3: show the actual cross-membership, not an imagined hierarchy.
    cross = []
    detail = []
    for s in ids:
        for c2 in [0, 1]:
            for c3 in [0, 1, 2]:
                members = [
                    eid
                    for eid in ids[s]
                    if amap[eid]["controlled_labels"]["full33_k2"] == c2
                    and amap[eid]["controlled_labels"]["full33_k3"] == c3
                ]
                cross.append(
                    {
                        "split": s,
                        "K2": c2,
                        "K3": c3,
                        "n": len(members),
                        "share_within_K2": len(members)
                        / sum(amap[eid]["controlled_labels"]["full33_k2"] == c2 for eid in ids[s]),
                    }
                )
        for n in [3, 4]:
            for c2 in [0, 1]:
                for c3 in [0, 1, 2]:
                    members = [
                        eid
                        for eid in ids[s]
                        if fmap[eid]["pre_first_shot_action_count"] == n
                        and amap[eid]["controlled_labels"]["full33_k2"] == c2
                        and amap[eid]["controlled_labels"]["full33_k3"] == c3
                    ]
                    detail.append(
                        {"split": s, "action_count": n, "K2": c2, "K3": c3, "n": len(members)}
                    )
    if args.finalize_results:
        dump(
            out / "K2_K3_membership_cross.json",
            {
                "all": cross,
                "same_length": detail,
                "interpretation": "Partitions are not nested exactly; K3 broadly separates recycle/re-entry and local ground continuation within the non-wide K2 group",
            },
        )
        for name, data in [
            ("K2_K3_membership_cross.csv", cross),
            ("K2_K3_same_length_cross.csv", detail),
        ]:
            with (out / name).open("w", encoding="utf-8-sig", newline="") as h:
                w = csv.DictWriter(h, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    prot = read(out / "protocol_before_fit.json")
    runtime_root = Path(__file__).resolve().parents[2]
    input_unchanged = verify_captured_input_hashes(prot["inputs"], runtime_root)
    if len(input_unchanged) != 7:
        raise ValueError(("Expected seven mandatory captured inputs", len(input_unchanged)))
    full2 = next(m for m in metrics if m["branch"] == "full33" and m["k"] == 2)
    full3 = next(m for m in metrics if m["branch"] == "full33" and m["k"] == 3)
    assert (
        full2["meets_previous_size_stability_gate"] and full3["meets_previous_size_stability_gate"]
    )
    assert full2["silhouette"] > full3["silhouette"] + 0.02
    historical = read(source / "model_selection_and_summary.json")["k_evaluations"]
    expanded = [full2] + historical
    passing = [
        m
        for m in expanded
        if m["minimum_cluster_share"] >= 0.05
        and m["bootstrap_ARI_median"] >= 0.75
        and m["bootstrap_ARI_minimum"] >= 0.5
    ]
    best = max(m["silhouette"] for m in passing)
    expanded_preferred_k = min(m["k"] for m in passing if m["silhouette"] >= best - 0.02)
    assert expanded_preferred_k == 2
    result = {
        "status": "PASS",
        "all_arrivals": len(aa),
        "assigned": len(fs),
        "unassigned_preserved": len(aa) - len(fs),
        "all_candidate_nearest_center_predictions_recomputed": predicted,
        "models_checked": len(checkrows),
        "fit_protocol": {
            "main_models": len(metrics),
            "bootstrap_models": len(bs),
            "total": len(metrics) + len(bs),
        },
        "all12_silhouettes_and_bootstrap_summaries_recomputed": True,
        "original_K3_labels_and_statuses_unchanged": True,
        "raw_representative_temporal_and_formula_checks": direct_formula_checks,
        "source_input_identity_checks": input_unchanged,
        "source_input_identity_checks_n": len(input_unchanged),
        "K2_beats_K3_by_original_silhouette_band": True,
        "expanded_K2_to_K7_rule_preferred_k": expanded_preferred_k,
        "scope": "Independent arithmetic, nearest-centroid, prefix/selected-formula and denominator audit; not independent football validity or causal identification",
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        dump(args.out, result)
    summary = read(out / "summary.json")
    summary["model_roles_after_control"] = {
        "coarse_K2": "Added full33 K2 is the stronger numeric coarse partition; passes stability and size gate",
        "frozen_K3_refinement": "Existing full33 K3 retained for already-established finer diagnosis; not claimed the numeric optimum",
        "historical_selection": "Earlier rule was run only on K3..7; K3 was preferred within that finite grid",
        "expanded_grid_counterevidence": "Under same gate and .02 silhouette band, including current full33 K2 with historical K3..7 would prefer K2",
        "no_retroactive_reselection": True,
        "external_validity": "No fresh90 confirmation; exploratory same-data sensitivity",
    }
    summary["independent_acceptance"] = "independent_acceptance.json"
    if args.finalize_results:
        dump(out / "summary.json", summary)
    lm = {m["branch"]: m for m in metrics if m["k"] == 3}
    interpretation = {
        "核心结论": "同33维K2数值分离更强且稳定；既有K3保留为可复核的细分诊断，不再宣称完整K2至7网格最优。",
        "K2数值证据": {
            "silhouette": full2["silhouette"],
            "bootstrap_ARI_median": full2["bootstrap_ARI_median"],
            "bootstrap_ARI_minimum": full2["bootstrap_ARI_minimum"],
            "expanded_rule_preferred_k": expanded_preferred_k,
        },
        "K3的额外用途": "K2非宽向内组在开发侧约41.65%对应K3回收重入、58.01%对应局部地面接续；应用侧约41.53%与58.14%。它们不是严格层级嵌套，边界交叉完整披露。",
        "同长度证据": "开发三动作的K2非宽向内组仍有151个K3回收重入与841个局部地面接续；四动作有161与604。说明细分超出动作总数，但不证明无长度代理。",
        "表示对照": {
            "legacy36_K3": {
                "silhouette": lm["legacy36_preshot"]["silhouette"],
                "length_NMI": lm["legacy36_preshot"]["length_bin_NMI_development"],
            },
            "legacy34_no_scale_K3": {
                "silhouette": lm["legacy34_preshot_without_scale"]["silhouette"],
                "length_NMI": lm["legacy34_preshot_without_scale"]["length_bin_NMI_development"],
            },
            "full33_K3": {
                "silhouette": lm["full33"]["silhouette"],
                "length_NMI": lm["full33"]["length_bin_NMI_development"],
            },
            "结论": "新33维较旧36维降低与长度分箱的关联，但旧去尺度34维的轮廓和长度关联指标更优；不支持新表示全面占优。",
        },
        "语义组消融": {
            "去depth与full33_K3_ARI": lm["without_depth26"]["ARI_vs_current_K3_development"],
            "去channel与full33_K3_ARI": lm["without_channel26"]["ARI_vs_current_K3_development"],
            "去supply与full33_K3_ARI": lm["without_supply27"]["ARI_vs_current_K3_development"],
            "结论": "当前三分区对显式纵深组最敏感，通道与供给去除后整体仍相近；其他组可能含代理信息，不能据此断言通道或供给无足球价值。",
        },
        "覆盖": {
            "all_arrivals": 23102,
            "assigned": 14112,
            "unassigned": 8990,
            "new_denominator_change": False,
        },
        "旧公式重算范围": "14,112个相同合格样本首脚前窗口，重算时排除1,598个原窗口后段动作；该数仅是本受控资格样本，与全体旧射门污染审计2,342动作分母不同。",
        "研究性质": "已使用原90场的后续探索；不按xG选模，不把数值分离等同足球战术真值。",
        "独立验收": "PASS；12模型全14,112样本最近质心标签、轮廓和12次bootstrap统计复核，105个独立代表片段核验时间及部分原公式。",
    }
    if args.finalize_results:
        dump(out / "interpretation_findings.json", interpretation)
        (out / "实验结论.txt").write_text(
            "受控表示与K值闭环；2026-11-26；后续探索\n\n"
            "共同资格样本：14,112（开发9,833、原90场应用4,279）；23,102入口总体与8,990未赋类保留。\n"
            "旧36维使用原公式在相同首脚前原始窗口重算，不复用旧射门后特征。6表示×K2/K3，共12主模型和144次整场重抽拟合。\n\n"
            f"新33维K2：silhouette={full2['silhouette']:.6f}，ARI中位={full2['bootstrap_ARI_median']:.6f}、最低={full2['bootstrap_ARI_minimum']:.6f}。\n"
            f"既有K3：silhouette={full3['silhouette']:.6f}，ARI中位={full3['bootstrap_ARI_median']:.6f}、最低={full3['bootstrap_ARI_minimum']:.6f}。\n"
            "完整加入K2后，原数值规则会偏好K2。成品区分“数值更强的粗K2参照”与“保留冻结标签的K3细分诊断”，不再宣称K3为完整网格最优。\n"
            "K2主要区分宽区向内与其他过程；K3进一步区分回收重入与局部地面接续。两套分区并非严格层级嵌套。开发三动作K2非宽向内组仍分151个回收重入、841个局部接续；四动作161与604。\n\n"
            "新33维K3的长度分箱NMI为0.168810，较同样本旧36维0.307884低；但旧去尺度34维为0.100321，轮廓也更高，因此不支持新表示全面优越。\n"
            "删除纵深组后与full33 K3的ARI约0.35088；删除通道和供给约0.89139、0.90720。当前分区最依赖显式纵深组；其余特征仍可能含代理，不能解释为其他组没有足球价值。\n"
            "全部原K3标签与未知状态未改变；不使用xG或进球选模。原90场已经使用，结果是后续敏感性，不是全新确认。\n"
            "独立验收PASS：12模型169,344个最近质心预测、轮廓及bootstrap汇总复算；105个代表片段核验首脚前时间及部分原公式。\n",
            encoding="utf-8",
        )
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[2]
    p.add_argument(
        "--source",
        type=Path,
        default=root / "output/football_value_redesign_2026-11-26/style_preshot_v2",
    )
    p.add_argument("--results", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument(
        "--out",
        type=Path,
        help="Acceptance JSON only; default stdout. Never changes saved results.",
    )
    p.add_argument(
        "--finalize-results",
        action="store_true",
        help="Explicit one-time creation of interpretation/cross tables and summary roles",
    )
    main(p.parse_args())
