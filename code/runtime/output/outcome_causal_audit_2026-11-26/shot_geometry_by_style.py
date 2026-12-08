# Resolve portable paths before importing local analysis modules.
# ruff: noqa: E402
# PORTABLE_RUNTIME_ROOT_V1
from pathlib import Path as _PortablePath


def _portable_runtime_root():
    for _candidate in _PortablePath(__file__).resolve().parents:
        if (_candidate / "Group/IMPECT_Project_实施").is_dir() and (_candidate / "output").is_dir():
            return _candidate
    raise FileNotFoundError("Cannot find packaged code/runtime containing Group and output")


_PORTABLE_RUNTIME_ROOT_TEXT = str(_portable_runtime_root())
from pathlib import Path
import collections
import json
import gzip
import csv
import statistics
import math

B = Path(_PORTABLE_RUNTIME_ROOT_TEXT)
OUTPUT_DIR = B / "output/outcome_causal_audit_2026-11-26"
P = B / "Group/IMPECT_Project_实施/outputs"
R = B / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"


def jl(p):
    with gzip.open(p, "rt") as f:
        for item_record in f:
            yield json.loads(item_record)


assign = {
    r["episode_id"]: r
    for r in jl(
        B
        / "output/football_value_redesign_2026-11-26/style_preshot_v2/episode_assignments.jsonl.gz"
    )
}
sh = {r["shot_id"]: r for r in jl(P / "analysis_join_v0_1/shot_outcome.jsonl.gz")}
gm = {r["shot_id"] for r in json.loads((OUTPUT_DIR / "shot_goal_exact_mapping.json").read_text())}
wanted = {}
keys = collections.defaultdict(list)
for a in jl(P / "opportunity_state_v1/all_main_arrival_portraits.jsonl.gz"):
    if a["squad_id"] not in [41, 432]:
        continue
    lab = assign[a["episode_id"]]
    if (
        lab["status"] != "ASSIGNED_EXPLORATORY_GEOMETRY"
        or lab["cluster_label"] not in [1, 2]
        or not a["shot_ids"]
    ):
        continue
    i = min(a["shot_ids"], key=lambda i: sh[i]["index"])
    if sh[i]["is_penalty"]:
        continue
    wanted[i] = {
        "episode_id": a["episode_id"],
        "shot_id": i,
        "match_id": a["match_id"],
        "squad_id": a["squad_id"],
        "style_group": "C" + str(lab["cluster_label"]),
        "xg": sh[i]["xg_pre_shot"],
        "goal": i in gm,
    }
for mid in sorted({r["match_id"] for r in wanted.values()}):
    for e in json.loads((R / f"events_{mid}.json").read_text()):
        if e["id"] not in wanted:
            continue
        d = wanted[e["id"]]
        assert e["actionType"] == "SHOT"
        s = e.get("start") or {}
        xy = s.get("adjCoordinates") or {}
        x, y = xy.get("x"), xy.get("y")
        shot = e.get("shot") or {}
        body = e.get("bodyPart")
        ext = e.get("bodyPartExtended")
        lane = s.get("lane")
        depth = s.get("pitchPosition")
        d.update(
            {
                "raw_index": e["index"],
                "distance_m": shot.get("distance"),
                "angle_deg_provider_raw": shot.get("angle"),
                "shot_depth": depth,
                "shot_lane": lane,
                "box_start": depth == "OPPONENT_BOX",
                "body_part_raw": body,
                "body_part_extended_raw": ext,
                "pressure": e.get("pressure"),
                "distance_to_opponent_raw": e.get("distanceToOpponent"),
                "adj_x": x,
                "adj_y": y,
            }
        )
        if x is not None and y is not None:
            d["computed_goalcentre_distance_m"] = math.hypot(52.5 - x, y)
            d["computed_offcentre_angle_deg"] = math.degrees(math.atan2(abs(y), 52.5 - x))
        keys[d["squad_id"], d["style_group"]].append(d)
assert len(wanted) == sum(map(len, keys.values()))
rows = []
for (sid, st), ss in keys.items():

    def med(k):
        v = [r[k] for r in ss if r.get(k) is not None]
        return statistics.median(v) if v else None

    def dist(k):
        return dict(collections.Counter(str(r[k]) for r in ss))

    def frac(k, v):
        return sum(r.get(k) in v for r in ss) / len(ss)

    lane_counts = collections.Counter(
        "UNKNOWN" if not r["shot_lane"] else r["shot_lane"] for r in ss
    )
    foot = sum(
        r["body_part_raw"] in ["FOOT", "FOOT_LEFT", "FOOT_RIGHT", "FOOT_HIGH"]
        or (r["body_part_raw"] is None and r["body_part_extended_raw"] == "FOOT")
        for r in ss
    )
    head = sum(
        r["body_part_raw"] in ["HEAD", "HEADER"]
        or (r["body_part_raw"] is None and r["body_part_extended_raw"] == "HEAD")
        for r in ss
    )
    row = {
        "squad_id": sid,
        "team_name": "Bayer 04 Leverkusen" if sid == 41 else "1. FC Heidenheim 1846",
        "style_group": st,
        "n_first_nonpenalty_shots": len(ss),
        "n_unique_matches": len({r["match_id"] for r in ss}),
        "mean_xg": sum(r["xg"] for r in ss) / len(ss),
        "sum_xg": sum(r["xg"] for r in ss),
        "goals": sum(r["goal"] for r in ss),
        "distance_m_median": med("distance_m"),
        "distance_unknown": sum(r["distance_m"] is None for r in ss),
        "offcentre_angle_provider_median_deg": med("angle_deg_provider_raw"),
        "angle_unknown": sum(r["angle_deg_provider_raw"] is None for r in ss),
        "box_count": sum(r["box_start"] for r in ss),
        "box_share": sum(r["box_start"] for r in ss) / len(ss),
        "central_count": lane_counts["CENTER"],
        "halfspace_count": sum(v for k, v in lane_counts.items() if "HALF" in k),
        "wing_count": sum(v for k, v in lane_counts.items() if "WING" in k),
        "lane_unknown": lane_counts["UNKNOWN"],
        "foot_count": foot,
        "head_count": head,
        "body_other_or_unknown": len(ss) - foot - head,
        "body_raw_extended_conflict": sum(
            (r["body_part_raw"] in ["HEAD", "HEADER"] and r["body_part_extended_raw"] == "FOOT")
            or (
                r["body_part_raw"] in ["FOOT", "FOOT_LEFT", "FOOT_RIGHT", "FOOT_HIGH"]
                and r["body_part_extended_raw"] == "HEAD"
            )
            for r in ss
        ),
        "pressure_median": med("pressure"),
        "pressure_unknown": sum(r["pressure"] is None for r in ss),
        "nearest_defender_distribution_json": json.dumps(
            dist("distance_to_opponent_raw"), ensure_ascii=False
        ),
        "raw_lane_distribution_json": json.dumps(dict(lane_counts), ensure_ascii=False),
        "raw_body_distribution_json": json.dumps(dist("body_part_raw"), ensure_ascii=False),
    }
    for k in ["central_count", "halfspace_count", "wing_count", "foot_count", "head_count"]:
        row[k.replace("_count", "_share")] = row[k] / len(ss)
    rows.append(row)
rows.sort(key=lambda r: (r["squad_id"], r["style_group"]))
(OUTPUT_DIR / "first_shot_geometry_by_team_style.json").write_text(
    json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
)
with (OUTPUT_DIR / "first_shot_geometry_by_team_style.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
(OUTPUT_DIR / "first_shot_geometry_event_ledger.json").write_text(
    json.dumps(list(wanted.values()), ensure_ascii=False, indent=2) + "\n"
)
audit = {
    "shots": len(wanted),
    "raw_matches_read": len({r["match_id"] for r in wanted.values()}),
    "max_distance_minus_goalcentre_geometry_abs_error_m": max(
        abs(r["distance_m"] - r["computed_goalcentre_distance_m"])
        for r in wanted.values()
        if r.get("distance_m") is not None
    ),
    "max_angle_minus_offcentre_geometry_abs_error_deg": max(
        abs(r["angle_deg_provider_raw"] - r["computed_offcentre_angle_deg"])
        for r in wanted.values()
        if r.get("angle_deg_provider_raw") is not None
    ),
    "interpretation": "SHOT angle is broadly consistent with off-centre angle relative to goal centre (atan2(abs(adj_y),52.5-adj_x)), not goal-mouth opening angle; smaller means more central relative to goal centre. Pressure and distanceToOpponent are provider event fields, not full defender tracking. Raw unknown values preserved.",
}
(OUTPUT_DIR / "first_shot_geometry_audit.json").write_text(
    json.dumps(audit, ensure_ascii=False, indent=2) + "\n"
)
print(json.dumps(rows, ensure_ascii=False, indent=2))
print(json.dumps(audit, ensure_ascii=False, indent=2))
