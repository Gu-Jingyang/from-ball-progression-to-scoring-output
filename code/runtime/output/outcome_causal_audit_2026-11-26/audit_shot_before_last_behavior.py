import gzip
import json
import collections
from pathlib import Path

p = Path("Group/IMPECT_Project_实施/outputs")
o = Path("output/outcome_causal_audit_2026-11-26")
sp = Path("output/football_value_redesign_2026-11-26/style_prototype/episode_assignments.jsonl.gz")


def jl(x):
    with gzip.open(x, "rt") as f:
        for item_record in f:
            yield json.loads(item_record)


labels = {r["episode_id"]: r for r in jl(sp)}
shots = {r["shot_id"]: r for r in jl(p / "analysis_join_v0_1/shot_outcome.jsonl.gz")}
rows = []
counts = collections.Counter()
groups = collections.defaultdict(collections.Counter)
for a in jl(p / "preprocessing_v1/episode_first_ft.jsonl.gz"):
    eid = a["episode_id"]
    if eid not in labels:
        continue
    label = labels[eid]
    idx = dict(zip(a["behavior_event_ids"], a["behavior_event_indices"]))
    prog = [(i, idx[i]) for i in a["progression_event_ids"]]
    sids = a["window_shot_ids"]
    first = min((shots[i]["index"] for i in sids), default=None)
    last = max((i for _, i in prog), default=None)
    counts["audited_main"] += 1
    contaminated = bool(first is not None and last is not None and first < last)
    if contaminated:
        after = [i for i, k in prog if k > first]
        before = [i for i, k in prog if k < first]
        r = {
            "episode_id": eid,
            "match_id": a["match_id"],
            "squad_id": a["squad_id"],
            "split": a["split"],
            "original_status": label["status"],
            "cluster_label": label["cluster_label"],
            "first_shot_index": first,
            "last_progression_index": last,
            "arrival_shot": bool(a["shots_at_anchor_ids"]),
            "progressions_before_first_shot": len(before),
            "progressions_after_first_shot": len(after),
            "post_first_shot_progression_ids": after,
            "window_shot_ids": sids,
        }
        rows.append(r)
        counts["affected_all"] += 1
        counts["affected_arrival_shot"] += r["arrival_shot"]
        counts["affected_not_arrival_shot"] += not r["arrival_shot"]
        counts["affected_assigned"] += label["status"] == "ASSIGNED_EXPLORATORY_GEOMETRY"
        counts["affected_unassigned"] += label["status"] != "ASSIGNED_EXPLORATORY_GEOMETRY"
        groups[(a["split"], label["status"])]["affected"] += 1
        groups[(a["split"], label["status"])]["arrival_shot"] += r["arrival_shot"]
        groups[(a["split"], label["status"])]["strictly_after_arrival_first_shot"] += not r[
            "arrival_shot"
        ]
(o / "shot_before_last_behavior_audit.json").write_text(
    json.dumps(
        {
            "counts": dict(counts),
            "by_group": [{"split": k[0], "status": k[1], **dict(v)} for k, v in groups.items()],
            "rule": "Any first observed SHOT raw index earlier than last PASS/DRIBBLE raw index; no clock tolerance; complete and incomplete windows kept",
            "rows": rows,
        },
        ensure_ascii=False,
        indent=2,
    )
    + "\n"
)
print(
    json.dumps(
        {
            "counts": dict(counts),
            "by_group": [{"split": k[0], "status": k[1], **dict(v)} for k, v in groups.items()],
        },
        indent=2,
    )
)
