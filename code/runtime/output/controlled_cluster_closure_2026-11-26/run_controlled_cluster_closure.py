#!/usr/bin/env python3
"""Same-cohort pre-first-shot representation ablations; exploratory, not reselection.

Legacy36 is recomputed with its original formulas on the SAME truncated raw
window as the current geometry model. Raw shot indices only define a temporal
cutoff; xG, goals, outcomes and team identity never enter a feature or decision.
No original frozen artifact is overwritten.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gzip
import hashlib
import importlib.util
import json
import math
import platform
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from threadpoolctl import threadpool_limits


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def rows(p):
    with gzip.open(p, "rt", encoding="utf-8") as h:
        for line in h:
            yield json.loads(line)


def dump(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def gzwrite(p, records):
    with gzip.open(p, "wt", encoding="utf-8") as h:
        for record in records:
            h.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                + "\n"
            )


def csvwrite(p, records):
    if not records:
        return
    with p.open("w", encoding="utf-8-sig", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def length_bin(n):
    return str(n) if n <= 4 else "5-7" if n <= 7 else "8+"


def transform(raw, columns, groups, weights):
    """Observed-dev moments; only structural NAs may receive fitted means."""
    dev = raw["development"]
    mu = np.nanmean(dev, axis=0)
    sd = np.nanstd(dev, axis=0)
    active = np.isfinite(sd) & (sd > 1e-12)
    if not np.isfinite(mu).all():
        raise AssertionError("Entirely absent feature: explicit branch required")
    sd[~active] = 1.0
    factors = np.zeros(len(columns))
    for group, names in groups.items():
        ii = [columns.index(n) for n in names if active[columns.index(n)]]
        for i in ii:
            factors[i] = math.sqrt(weights[group] / len(ii))
    z = {
        s: np.clip((np.where(np.isnan(x), mu, x) - mu) / sd, -4, 4) * factors
        for s, x in raw.items()
    }
    return z, {
        "columns": columns,
        "mean": mu.tolist(),
        "std": sd.tolist(),
        "active": active.tolist(),
        "factors": factors.tolist(),
        "groups": groups,
        "group_weights": weights,
        "structural_na_policy": "Observed development mean, masks preserved; unknowns forbidden",
    }


def main(args):
    started = time.monotonic()
    out, source, base, rawdir = args.out, args.source, args.base, args.raw
    out.mkdir(parents=True, exist_ok=True)
    sf = source / "all_geometry_features.jsonl.gz"
    af = source / "episode_assignments.jsonl.gz"
    ef = base / "outputs/preprocessing_v1/episode_first_ft.jsonl.gz"
    ff = base / "configs/feature_dictionary_v1.json"
    builder = base / "src/build_behavior_features.py"
    assignments = list(rows(af))
    by_assignment = {r["episode_id"]: r for r in assignments}
    features = {r["episode_id"]: r for r in rows(sf)}
    ids = {
        s: sorted(eid for eid, r in features.items() if r["split"] == s)
        for s in ["development", "validation"]
    }
    assert len(ids["development"]) == 9833 and len(ids["validation"]) == 4279
    assert len(assignments) == 23102 and set(features) == {
        r["episode_id"] for r in assignments if r["cluster_label"] is not None
    }
    cfg = read_json(ff)
    ngroups = read_json(source / "protocol_before_fit.json")["groups"]
    ncols = [n for names in ngroups.values() for n in names]
    lcols = [n for g in cfg["feature_groups"].values() for n in g["columns"]]
    branches = {
        "legacy36_preshot": {
            "columns": lcols,
            "groups": {g: v["columns"] for g, v in cfg["feature_groups"].items()},
            "weights": {g: v["weight"] for g, v in cfg["feature_groups"].items()},
        },
        "legacy34_preshot_without_scale": {
            "columns": [n for n in lcols if n not in cfg["feature_groups"]["scale"]["columns"]],
            "groups": {g: v["columns"] for g, v in cfg["feature_groups"].items() if g != "scale"},
            "weights": {g: v["weight"] for g, v in cfg["feature_groups"].items() if g != "scale"},
        },
    }
    for name, drop in [
        ("full33", None),
        ("without_depth26", "depth_transition"),
        ("without_channel26", "channel_transition"),
        ("without_supply27", "supply_form"),
    ]:
        gs = {g: names for g, names in ngroups.items() if g != drop}
        branches[name] = {
            "columns": [n for names in gs.values() for n in names],
            "groups": gs,
            "weights": {g: 1 / len(gs) for g in gs},
        }
    protocol = {
        "date": "2026-11-26",
        "status": "declared_before_new_model_fits",
        "purpose": "Same-cohort same-k representation sensitivity, including missing full33 K2; no main model reselection",
        "main_model_remains": "existing exploratory full33 K3, frozen labels preserved",
        "all_main_arrivals": len(assignments),
        "assigned": len(features),
        "unassigned_retained": len(assignments) - len(features),
        "development_assigned": len(ids["development"]),
        "application_assigned": len(ids["validation"]),
        "assignment_rule": "Reuse exact pre-first-shot qualification, no new exclusion or zero-filled unknown sample",
        "legacy_recompute": "Original build_episode feature formulas, same pre-first-SHOT raw action/window prefix; no legacy feature row reused",
        "outcomes": "Raw events are read for original feature formula reconstruction only; xG/goals/results never extracted or used",
        "k": [2, 3],
        "branches": branches,
        "fit": {
            "random_state": 23,
            "n_init": 20,
            "algorithm": "lloyd",
            "max_iter": 300,
            "tol": 1e-4,
        },
        "bootstrap": {
            "draws": 12,
            "seed": 2026112601,
            "fit_seeds": "2300+b",
            "n_init": 5,
            "unit": "whole development match",
            "transform": "fixed development transform",
            "scope": "descriptive refit stability, not a confidence interval",
        },
        "silhouette": {
            "max_n": 2000,
            "seed": 2026112602,
            "same_ids_all_branches": True,
            "limitation": "Cross-representation silhouette is not directly a universal quality ranking",
        },
        "interpretation": "New/legacy comparison changes formulas and group weights jointly; group ablations isolate removal within the new design, with retained weights globally renormalized",
        "ablation_caution": "Remaining groups can proxy omitted semantics. Input-feature separation is induced by fitting, not independent football validity.",
        "validation": "Original90 reused, exploratory application; not fresh independent confirmation",
        "inputs": {
            str(p): sha(p)
            for p in [
                sf,
                af,
                ef,
                ff,
                builder,
                source / "fitted_transform.json",
                source / "fitted_centroids.json",
            ]
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "threads": 1,
        },
    }
    dump(out / "protocol_before_fit.json", protocol)
    # Importing the original builder has no side effects; only build_episode is called.
    spec = importlib.util.spec_from_file_location("legacy_feature_builder", builder)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    episodes = {
        r["episode_id"]: r
        for r in rows(ef)
        if r["header_variant"] == "primary" and r["episode_id"] in features
    }
    assert set(episodes) == set(features)
    bymatch = defaultdict(list)
    for eid, ep in episodes.items():
        bymatch[ep["match_id"]].append(eid)
    legacy = {}
    masks = {}
    timing = Counter()
    for mid, eids in sorted(bymatch.items()):
        byid = {e["id"]: e for e in read_json(rawdir / f"events_{mid}.json")}
        for eid in eids:
            ep = copy.deepcopy(episodes[eid])
            stop = by_assignment[eid]["first_shot_index"]
            original_ids = ep["progression_event_ids"]
            ep["progression_event_ids"] = [
                eid2 for eid2 in original_ids if stop is None or byid[eid2]["index"] < stop
            ]
            ep["behavior_event_ids"] = [
                eid2
                for eid2 in ep["behavior_event_ids"]
                if stop is None or byid[eid2]["index"] < stop
            ]
            # Contact metadata does not enter any of the original36 numeric features.
            standard = {eid2: {} for eid2 in ep["progression_event_ids"]}
            result, ledger = mod.build_episode(ep, byid, standard, cfg)
            assert (
                result["denominators"]["progression_actions"]
                == features[eid]["action_count_descriptor_only"]
            )
            assert all(stop is None or a["index"] < stop for a in ledger)
            assert set(result["features"]) == set(lcols)
            for col, value in result["features"].items():
                if value is None and result["applicability"][col] != "STRUCTURAL_NA":
                    raise AssertionError(("Unknown cannot enter main matrix", eid, col))
            legacy[eid] = result["features"]
            masks[eid] = {
                col: v for col, v in result["applicability"].items() if v == "STRUCTURAL_NA"
            }
            timing["episodes_recomputed"] += 1
            timing["episodes_with_first_shot_cutoff"] += stop is not None
            timing["original_actions_removed"] += len(original_ids) - len(
                ep["progression_event_ids"]
            )
    gzwrite(
        out / "same_cohort_feature_ledger.jsonl.gz",
        (
            {
                "episode_id": eid,
                "match_id": features[eid]["match_id"],
                "split": features[eid]["split"],
                "squad_id": features[eid]["squad_id"],
                "pre_first_shot_action_count": features[eid]["action_count_descriptor_only"],
                "pre_first_shot_observed_progression_span_s": features[eid][
                    "observed_span_s_descriptor_only"
                ],
                "first_shot_index": by_assignment[eid]["first_shot_index"],
                "legacy36_recomputed": legacy[eid],
                "legacy_structural_na": masks[eid],
                "new33": features[eid]["features"],
            }
            for s in ids
            for eid in ids[s]
        ),
    )
    structural = {s: dict(Counter(col for eid in ids[s] for col in masks[eid])) for s in ids}
    dump(
        out / "input_reconstruction_audit.json",
        {
            "same_cohort_ids_exact": True,
            "timing": dict(timing),
            "structural_na_counts": structural,
            "unknown_imputation_n": 0,
            "no_old_feature_values_reused": True,
            "raw_reception_link_metadata_not_used": True,
            "legacy_span": "First-FT contact to last own handling before SHOT, exactly original formula on clipped window",
        },
    )
    devmid = np.array([features[eid]["match_id"] for eid in ids["development"]])
    matches = np.unique(devmid)
    assert len(matches) == 216
    midx = {m: i for i, m in enumerate(matches)}
    mi = np.array([midx[m] for m in devmid])
    draws = np.random.default_rng(2026112601).integers(0, len(matches), size=(12, len(matches)))
    ws = np.array([np.bincount(d, minlength=len(matches))[mi] for d in draws])
    sample = np.sort(
        np.random.default_rng(2026112602).choice(len(devmid), min(2000, len(devmid)), replace=False)
    )
    np.savez_compressed(
        out / "shared_bootstrap_and_silhouette.npz",
        matches=matches,
        match_draws=draws,
        silhouette_indices=sample,
    )
    dump(out / "silhouette_episode_ids.json", [ids["development"][i] for i in sample])
    metrics, boots, profiles, same_lengths, labels, models, representatives, pairwise = (
        [],
        [],
        [],
        [],
        {},
        {},
        [],
        [],
    )
    source_centroids = read_json(source / "fitted_centroids.json")["centroids"]["3"]
    source_labels = {
        s: np.array([by_assignment[eid]["cluster_label"] for eid in ids[s]]) for s in ids
    }
    nvec = {
        s: np.array([features[eid]["action_count_descriptor_only"] for eid in ids[s]]) for s in ids
    }
    qvec = {
        s: np.array([features[eid]["observed_span_s_descriptor_only"] for eid in ids[s]])
        for s in ids
    }
    nraw = {
        s: np.array([[features[eid]["features"][c] for c in ncols] for eid in ids[s]]) for s in ids
    }
    full_mom = read_json(source / "fitted_transform.json")
    full_sd = np.array(full_mom["std"])
    current_match = None
    with threadpool_limits(limits=1):
        for branch, b in branches.items():
            columns = b["columns"]
            vals = (
                legacy
                if branch.startswith("legacy")
                else {eid: r["features"] for eid, r in features.items()}
            )
            raw = {
                s: np.array(
                    [
                        [np.nan if vals[eid][col] is None else vals[eid][col] for col in columns]
                        for eid in ids[s]
                    ],
                    dtype=float,
                )
                for s in ids
            }
            z, tr = transform(raw, columns, b["groups"], b["weights"])
            dump(out / f"{branch}_transform.json", tr)
            for k in [2, 3]:
                fitstart = time.monotonic()
                key = f"{branch}_k{k}"
                model = KMeans(
                    n_clusters=k,
                    random_state=23,
                    n_init=20,
                    algorithm="lloyd",
                    max_iter=300,
                    tol=1e-4,
                ).fit(z["development"])
                labs = {"development": model.labels_, "validation": model.predict(z["validation"])}
                labels[key], models[key] = labs, model
                aris = []
                for bnum, w in enumerate(ws):
                    bm = KMeans(
                        n_clusters=k,
                        random_state=2300 + bnum,
                        n_init=5,
                        algorithm="lloyd",
                        max_iter=300,
                        tol=1e-4,
                    ).fit(z["development"], sample_weight=w)
                    ari = float(
                        adjusted_rand_score(labs["development"], bm.predict(z["development"]))
                    )
                    aris.append(ari)
                    boots.append(
                        {"branch": branch, "k": k, "replicate": bnum, "ARI_all_development": ari}
                    )
                cts = np.bincount(labs["development"], minlength=k)
                metric = {
                    "branch": branch,
                    "dimensions": len(columns),
                    "k": k,
                    "development_n": len(ids["development"]),
                    "application_n": len(ids["validation"]),
                    "silhouette": float(
                        silhouette_score(z["development"][sample], labs["development"][sample])
                    ),
                    "minimum_cluster_share": float(cts.min() / cts.sum()),
                    "cluster_sizes": cts.tolist(),
                    "bootstrap_ARI_median": float(np.median(aris)),
                    "bootstrap_ARI_minimum": min(aris),
                    "bootstrap_ARI_maximum": max(aris),
                    "ARI_vs_current_K3_development": float(
                        adjusted_rand_score(source_labels["development"], labs["development"])
                    ),
                    "length_bin_NMI_development": float(
                        normalized_mutual_info_score(
                            [length_bin(int(n)) for n in nvec["development"]], labs["development"]
                        )
                    ),
                    "runtime_s": time.monotonic() - fitstart,
                }
                metric["meets_previous_size_stability_gate"] = bool(
                    metric["minimum_cluster_share"] >= 0.05
                    and metric["bootstrap_ARI_median"] >= 0.75
                    and metric["bootstrap_ARI_minimum"] >= 0.5
                )
                metrics.append(metric)
                print(json.dumps(metric), flush=True)
                if branch == "full33" and k == 3:
                    current_match = {
                        "labels_exact_both_splits": all(
                            np.array_equal(labs[s], source_labels[s]) for s in ids
                        ),
                        "centroid_max_abs_diff": float(
                            np.max(abs(model.cluster_centers_ - np.array(source_centroids)))
                        ),
                    }
                    assert (
                        current_match["labels_exact_both_splits"]
                        and current_match["centroid_max_abs_diff"] < 1e-10
                    )
                for s in ids:
                    lab = labs[s]
                    for c in range(k):
                        ii = np.flatnonzero(lab == c)
                        mean = nraw[s][ii].mean(axis=0)
                        profiles.append(
                            {
                                "branch": branch,
                                "k": k,
                                "split": s,
                                "cluster": c,
                                "n": len(ii),
                                "action_count_mean": float(nvec[s][ii].mean()),
                                "action_count_median": float(np.median(nvec[s][ii])),
                                "observed_progression_span_mean_s": float(qvec[s][ii].mean()),
                                "length_bin_counts": dict(
                                    Counter(length_bin(int(n)) for n in nvec[s][ii])
                                ),
                                "all33_descriptor_means": dict(zip(ncols, map(float, mean))),
                            }
                        )
                        distances = ((z[s][ii] - model.cluster_centers_[c]) ** 2).sum(axis=1)
                        chosen = ii[np.argsort(distances, kind="stable")[:3]]
                        for rank, j in enumerate(chosen):
                            representatives.append(
                                {
                                    "branch": branch,
                                    "k": k,
                                    "split": s,
                                    "cluster": c,
                                    "rank": rank + 1,
                                    "episode_id": ids[s][j],
                                    "match_id": features[ids[s][j]]["match_id"],
                                    "selection": "nearest centroid, no outcome selection",
                                    "action_count": int(nvec[s][j]),
                                }
                            )
                    for count in [2, 3, 4]:
                        ii = np.flatnonzero(nvec[s] == count)
                        nn = nraw[s][ii]
                        for g, names in ngroups.items():
                            js = [ncols.index(n) for n in names]
                            # Same descriptor space across branches; describes what each learned partition preserves.
                            zz = (nn[:, js] - nn[:, js].mean(axis=0)) / full_sd[js]
                            tss = float((zz * zz).sum())
                            bss = 0.0
                            for c in range(k):
                                part = zz[lab[ii] == c]
                                if len(part):
                                    bss += len(part) * float((part.mean(axis=0) ** 2).sum())
                            same_lengths.append(
                                {
                                    "branch": branch,
                                    "k": k,
                                    "split": s,
                                    "exact_action_count": count,
                                    "n": len(ii),
                                    "descriptor_group": g,
                                    "between_fraction_same_descriptor_variance": bss / tss
                                    if tss
                                    else None,
                                    "cluster_counts": json.dumps(
                                        np.bincount(lab[ii], minlength=k).tolist()
                                    ),
                                    "interpretation": "descriptive, induced input separation; not independent semantic validation",
                                }
                            )
        for k in [2, 3]:
            keys = [f"{b}_k{k}" for b in branches]
            for i, a in enumerate(keys):
                for b in keys[i + 1 :]:
                    for s in ids:
                        pairwise.append(
                            {
                                "k": k,
                                "branch_a": a,
                                "branch_b": b,
                                "split": s,
                                "ARI": float(adjusted_rand_score(labels[a][s], labels[b][s])),
                            }
                        )
    gzwrite(
        out / "all_arrival_assignments.jsonl.gz",
        (
            {
                **{
                    k: a[k]
                    for k in [
                        "episode_id",
                        "parent_id",
                        "match_id",
                        "squad_id",
                        "split",
                        "status",
                        "reasons",
                        "action_count",
                    ]
                },
                "current_frozen_K3": a["cluster_label"],
                "controlled_labels": {
                    key: int(v[a["split"]][pos[a["split"]][a["episode_id"]]])
                    for key, v in labels.items()
                }
                if a["episode_id"] in features
                else {key: None for key in labels},
            }
            for pos in [{s: {eid: i for i, eid in enumerate(ids[s])} for s in ids}]
            for a in assignments
        ),
    )
    dump(
        out / "fitted_centroids.json",
        {key: m.cluster_centers_.tolist() for key, m in models.items()},
    )
    dump(out / "metrics.json", metrics)
    csvwrite(
        out / "metrics.csv",
        [{**m, "cluster_sizes": json.dumps(m["cluster_sizes"])} for m in metrics],
    )
    csvwrite(out / "bootstrap_stability.csv", boots)
    dump(out / "cluster_profiles.json", profiles)
    csvwrite(out / "same_length_group_decomposition.csv", same_lengths)
    csvwrite(out / "pairwise_representation_ARI.csv", pairwise)
    dump(out / "representative_episode_ids.json", representatives)
    # Raw prefix actions are retained for direct football review of every selected representative.
    selected = {r["episode_id"] for r in representatives}
    actions = defaultdict(list)
    for a in rows(base / "outputs/preprocessing_v1/behavior_action_ledger.jsonl.gz"):
        eid = a["episode_id"]
        if a["header_variant"] == "primary" and eid in selected:
            stop = by_assignment[eid]["first_shot_index"]
            if stop is None or a["index"] < stop:
                actions[eid].append(a)
    gzwrite(
        out / "representative_raw_paths.jsonl.gz",
        (
            {"episode_id": eid, "actions": sorted(aa, key=lambda a: a["index"])}
            for eid, aa in sorted(actions.items())
        ),
    )
    summary = {
        "date": "2026-11-26",
        "status": "completed_exploratory_controlled_sensitivity",
        "all_main_arrivals": len(assignments),
        "assigned": len(features),
        "unassigned": len(assignments) - len(features),
        "development_n": len(ids["development"]),
        "application_n": len(ids["validation"]),
        "representation_count": len(branches),
        "k_values": [2, 3],
        "main_fits": len(metrics),
        "bootstrap_fits": len(boots),
        "existing_K3_reproduced": current_match,
        "original_main_reselected": False,
        "outcomes_used_for_fit_or_selection": False,
        "metrics": metrics,
        "runtime_s": time.monotonic() - started,
        "interpretation_limits": [
            "Same qualification is selective: 14112 of23102; single actions and unknowns remain explicit",
            "Current K3 is unchanged; added K2 and ablations are post hoc sensitivity, not new confirmation",
            "Same-length feature separation and descriptors are not independent football truth",
            "Legacy/new comparison changes formulas and weights; group ablations isolate removal within new design",
            "No universal superiority can be declared from cross-space silhouette",
            "Remaining features may proxy removed semantic groups or sequence length",
        ],
    }
    dump(out / "summary.json", summary)
    print(
        json.dumps(
            {"status": summary["status"], "runtime_s": summary["runtime_s"]}, ensure_ascii=False
        ),
        flush=True,
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=root / "Group/IMPECT_Project_实施")
    p.add_argument(
        "--source",
        type=Path,
        default=root / "output/football_value_redesign_2026-11-26/style_preshot_v2",
    )
    p.add_argument(
        "--raw",
        type=Path,
        default=root / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events",
    )
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    main(p.parse_args())
