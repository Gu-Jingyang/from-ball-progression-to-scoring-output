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
import json
import gzip
import csv
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(_PORTABLE_RUNTIME_ROOT_TEXT)
BASE = ROOT / "Group/IMPECT_Project_实施"
PRE = BASE / "outputs/preprocessing_v1"
OUT = ROOT / "output/football_value_redesign_2026-11-26/style_prototype"


def rows(p):
    with gzip.open(p, "rt") as f:
        for item_record in f:
            yield json.loads(item_record)


assign = {r["episode_id"]: r for r in rows(OUT / "episode_assignments.jsonl.gz")}
shotindex = {
    r["shot_id"]: r["index"]
    for r in rows(BASE / "outputs/analysis_join_v0_1/shot_outcome.jsonl.gz")
}
ai = defaultdict(list)
for a in rows(PRE / "behavior_action_ledger.jsonl.gz"):
    if a["header_variant"] == "primary" and a["episode_id"] in assign:
        ai[a["episode_id"]].append(a["index"])
impact = []
groups = defaultdict(Counter)
for ep in rows(PRE / "episode_first_ft.jsonl.gz"):
    if ep["episode_id"] not in assign:
        continue
    a = assign[ep["episode_id"]]
    inds = ai[ep["episode_id"]]
    shots = sorted(shotindex[sid] for sid in ep["window_shot_ids"])
    first = shots[0] if shots else None
    r = {
        "episode_id": ep["episode_id"],
        "split": a["split"],
        "old_status": a["status"],
        "old_k3": a["cluster_label"],
        "shot_at_arrival": ep["first_ft_anchor_action_type"] == "SHOT",
        "first_shot_index": first,
        "feature_action_n": len(inds),
        "pre_first_shot_action_n": sum(i < first for i in inds) if first is not None else len(inds),
        "feature_action_after_first_shot_n": sum(i > first for i in inds)
        if first is not None
        else 0,
        "last_feature_action_index": max(inds) if inds else None,
        "has_shot_before_or_at_last_feature_action": bool(
            inds and first is not None and first <= max(inds)
        ),
    }
    impact.append(r)
    for g in (
        [a["status"], "K3_" + str(a["cluster_label"])]
        if a["status"] == "ASSIGNED_EXPLORATORY_GEOMETRY"
        else [a["status"]]
    ):
        c = groups[(a["split"], g)]
        c["episodes"] += 1
        c["shot_before_or_at_last_feature"] += r["has_shot_before_or_at_last_feature_action"]
        c["shot_at_arrival"] += r["shot_at_arrival"]
        c["after_shot_action_n"] += r["feature_action_after_first_shot_n"]
        c["pre_shot_ge2"] += r["pre_first_shot_action_n"] >= 2
summary = []
for (s, g), c in groups.items():
    summary.append(
        {
            "split": s,
            "group": g,
            **dict(c),
            "affected_fraction": c["shot_before_or_at_last_feature"] / c["episodes"],
        }
    )
report = {
    "status": "TEMPORAL_LEAKAGE_IDENTIFIED_REVIEW_REQUIRED",
    "scope": "Full episode process labels can use post-first-SHOT actions; not safe for initial-chance-creation evaluation. No xG values used in this audit.",
    "summary": summary,
    "required_repair": "Terminate initial process features strictly before first window SHOT. Arrival-at-SHOT separates. Post-shot second-ball process remains separately audit-able, not merged into initial creation.",
}
(OUT / "shot_order_impact_audit.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2) + "\n"
)
with (OUT / "shot_order_impact_ledger.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(impact[0]))
    w.writeheader()
    w.writerows(impact)
print(json.dumps(report, ensure_ascii=False))
