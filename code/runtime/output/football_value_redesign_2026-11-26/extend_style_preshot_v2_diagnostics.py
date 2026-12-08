# Resolve portable paths before importing local analysis modules.
# ruff: noqa: E402
#!/usr/bin/env python3

# PORTABLE_RUNTIME_ROOT_V1
from pathlib import Path as _PortablePath


def _portable_runtime_root():
    for _candidate in _PortablePath(__file__).resolve().parents:
        if (_candidate / "Group/IMPECT_Project_实施").is_dir() and (_candidate / "output").is_dir():
            return _candidate
    raise FileNotFoundError("Cannot find packaged code/runtime containing Group and output")


_PORTABLE_RUNTIME_ROOT_TEXT = str(_portable_runtime_root())
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

ROOT = Path(_PORTABLE_RUNTIME_ROOT_TEXT)
OUT = ROOT / "output/football_value_redesign_2026-11-26/style_preshot_v2"
PRE = ROOT / "Group/IMPECT_Project_实施/outputs/preprocessing_v1"


def rows(p):
    with gzip.open(p, "rt") as f:
        for item_record in f:
            yield json.loads(item_record)


def save(n, x):
    (OUT / n).write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def csvw(n, rs):
    with (OUT / n).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)


f = {r["episode_id"]: r for r in rows(OUT / "all_geometry_features.jsonl.gz")}
ass = list(rows(OUT / "episode_assignments.jsonl.gz"))
tr = json.loads((OUT / "fitted_transform.json").read_text())
cols = tr["columns"]
colsidx = {c: i for i, c in enumerate(cols)}
ids = {s: sorted(e for e, r in f.items() if r["split"] == s) for s in ["development", "validation"]}
x = {s: np.array([[f[e]["features"][c] for c in cols] for e in ids[s]]) for s in ids}
z = {s: np.clip((v - tr["mean"]) / tr["std"], -4, 4) * tr["factors"] for s, v in x.items()}
pred = np.load(OUT / "all_candidate_predictions.npz")
k = 3
flat = []
for a in ass:
    r = {
        kk: a[kk]
        for kk in [
            "episode_id",
            "parent_id",
            "match_id",
            "squad_id",
            "split",
            "status",
            "action_count",
            "original_full_episode_action_count",
            "original_cluster_eligible",
            "first_shot_index",
            "shot_at_arrival",
            "legacy_k2",
            "selected_qualified_k",
            "display_k",
            "cluster_label",
        ]
    }
    for q in [3, 4, 5, 6, 7]:
        r["k" + str(q) + "_label"] = a["all_candidate_labels"].get(str(q))
    r["eligibility_reasons"] = "|".join(a["reasons"])
    flat.append(r)
csvw("episode_assignments.csv", flat)
# Same action count profiles: rows remain grouped by exactly the same N, not xG filtered.
length = []
focus = [
    "ft_to_behind_share",
    "behind_to_ft_share",
    "retreat_return_flag",
    "ft_to_deeper_share",
    "box_endpoint_share",
    "wide_to_inside_share",
    "ground_share",
    "low_cross_share",
    "high_cross_share",
    "mean_action_distance_m",
    "log_median_progression_start_gap_s",
]
for s in ids:
    ns = np.array([f[e]["action_count_descriptor_only"] for e in ids[s]])
    labs = pred[s + "_k3"]
    for n in [2, 3, 4, 5, 6, 7, 8, 9, 10]:
        for c in range(3):
            ii = np.flatnonzero((ns == n) & (labs == c))
            if not len(ii):
                continue
            r = {"split": s, "exact_action_count": n, "cluster": c, "n": len(ii)}
            for field in focus:
                r[field] = float(x[s][ii, colsidx[field]].mean())
            length.append(r)
csvw("same_length_profiles.csv", length)
# Supplementary ablations use k3; diagnostic only, never select by outcomes.
abl = []
branches = {
    "remove_tempo": [c for c in cols if not c.startswith("log_")],
    "remove_recycle_flag": [c for c in cols if c != "retreat_return_flag"],
    "remove_tempo_and_recycle_flag": [
        c for c in cols if not c.startswith("log_") and c != "retreat_return_flag"
    ],
    "remove_box_endpoint_and_ft_to_box": [
        c for c in cols if c not in {"box_endpoint_share", "ft_to_deeper_share"}
    ],
}
with threadpool_limits(limits=1):
    for branch, cs in branches.items():
        ii = [colsidx[c] for c in cs]
        m = KMeans(n_clusters=3, random_state=23, n_init=20, max_iter=300, algorithm="lloyd").fit(
            z["development"][:, ii]
        )
        lab = m.labels_
        abl.append(
            {
                "branch": branch,
                "input_feature_n": len(ii),
                "ARI_vs_full33_dev": float(adjusted_rand_score(pred["development_k3"], lab)),
                "ARI_vs_full33_app": float(
                    adjusted_rand_score(pred["validation_k3"], m.predict(z["validation"][:, ii]))
                ),
                "sizes_dev": np.bincount(lab).tolist(),
            }
        )
save(
    "feature_ablation_diagnostics.json",
    {
        "selection_or_change_to_original_model": False,
        "note": "Transforms retained equal-group factors from full33 to isolate removed coordinates; fixed k3. No results read.",
        "branches": abl,
    },
)
# Profile all numeric K variants. Retain all, no choose winner by downstream outcome.
allprof = []
for s in ids:
    for kk in [3, 4, 5, 6, 7]:
        for c in range(kk):
            ii = np.flatnonzero(pred[s + "_k" + str(kk)] == c)
            allprof.append(
                {
                    "split": s,
                    "k": kk,
                    "cluster": c,
                    "n": len(ii),
                    "mean_features": dict(zip(cols, map(float, x[s][ii].mean(0)))),
                    "median_action_count": float(
                        np.median([f[ids[s][j]]["action_count_descriptor_only"] for j in ii])
                    ),
                }
            )
save("all_candidate_profiles.json", allprof)
# Simple single-action regime is interpretable by raw form and start/end region; profile separately without K-means.
single = {a["episode_id"]: a for a in ass if a["status"] == "SIMPLE_ONE_ACTION_SEPARATE"}
sc = Counter()
single_actions = []
for a in rows(PRE / "behavior_action_ledger.jsonl.gz"):
    if a["header_variant"] != "primary" or a["episode_id"] not in single:
        continue
    if (
        single[a["episode_id"]]["first_shot_index"] is not None
        and a["index"] >= single[a["episode_id"]]["first_shot_index"]
    ):
        continue
    key = (a["split"], a["raw_action"], a["start_zone"], a["end_zone"])
    sc[key] += 1
    single_actions.append(
        {
            "episode_id": a["episode_id"],
            "parent_id": a["parent_id"],
            "match_id": a["match_id"],
            "split": a["split"],
            "form": a["form"],
            "raw_action": a["raw_action"],
            "start_depth": a["start_zone"],
            "end_depth": a["end_zone"],
            "start_lane": a["start_lane"],
            "end_lane": a["end_lane"],
        }
    )
csvw(
    "single_action_form_depth_profiles.csv",
    [
        {"split": s, "raw_action": a, "start_depth": sd, "end_depth": ed, "n": n}
        for (s, a, sd, ed), n in sorted(sc.items())
    ],
)
csvw("single_action_assignments.csv", single_actions)
print(
    json.dumps(
        {
            "labels_csv": str(OUT / "episode_assignments.csv"),
            "ablations": abl,
            "single_action_rows": len(single_actions),
            "same_length_rows": len(length),
        },
        ensure_ascii=False,
    )
)
