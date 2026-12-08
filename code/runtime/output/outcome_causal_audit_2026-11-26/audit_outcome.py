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
import argparse
import csv
import gzip
import json
import collections
import math
from pathlib import Path

ROOT = Path(_PORTABLE_RUNTIME_ROOT_TEXT)
OUT = ROOT / "output/outcome_causal_audit_2026-11-26"
RAW = ROOT / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data"
B = ROOT / "Group/IMPECT_Project_实施/outputs"
parser = argparse.ArgumentParser(description="Audit the shot-to-goal links and season outcomes.")
parser.add_argument("--arrivals", type=Path, default=B / "opportunity_state_v1/all_main_arrival_portraits.jsonl.gz")
parser.add_argument("--out", type=Path, default=OUT)
args = parser.parse_args()
OUT = args.out
OUT.mkdir(parents=True, exist_ok=True)


def jl(p):
    with gzip.open(p, "rt") as f:
        for s in f:
            yield json.loads(s)


def save(name, x):
    (OUT / name).write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n")


matches = {r["id"]: r for r in json.loads((RAW / "matches/matches_743.json").read_text())}
names = {r["id"]: r["name"] for r in json.loads((RAW / "squads/squads_743.json").read_text())}
counts = collections.Counter()
results = collections.Counter()
goalmap = {}
exceptions = []
own_goals = []
goal_events = []
team = collections.defaultdict(collections.Counter)
match_team = {}
goal_rows = []
for mid, match in sorted(matches.items()):
    events = json.loads((RAW / f"events/events_{mid}.json").read_text())
    hid, aid = match["homeSquadId"], match["awaySquadId"]
    ms = collections.Counter()
    counts["matches"] += 1
    counts["events"] += len(events)
    for i, e in enumerate(events):
        at = e["actionType"]
        sid = e.get("squadId")
        if at == "SHOT":
            counts["shots"] += 1
            results[e.get("result")] += 1
            team[sid]["all_shots"] += 1
            if e.get("result") == "SUCCESS":
                nxt = events[i + 1] if i + 1 < len(events) else None
                ok = bool(
                    nxt
                    and nxt["actionType"] == "GOAL"
                    and nxt["squadId"] == sid
                    and nxt.get("player", {}).get("id") == e.get("player", {}).get("id")
                    and nxt["periodId"] == e["periodId"]
                    and nxt.get("sequenceIndex") == e.get("sequenceIndex")
                    and nxt["index"] == e["index"] + 1
                )
                counts["successful_shots"] += 1
                counts["successful_shot_exact_next_same_identity_goal"] += ok
                if not ok:
                    exceptions.append(
                        {
                            "type": "SUCCESS_SHOT_NO_EXACT_NEXT_GOAL",
                            "match_id": mid,
                            "event": e,
                            "next": nxt,
                        }
                    )
        elif at == "GOAL":
            counts["goals"] += 1
            ms[sid] += 1
            team[sid]["normal_goals"] += 1
            goal_events.append(e["id"])
            prev = events[i - 1] if i else None
            ok = bool(
                prev
                and prev["actionType"] == "SHOT"
                and prev.get("result") == "SUCCESS"
                and prev["squadId"] == sid
                and prev.get("player", {}).get("id") == e.get("player", {}).get("id")
                and prev["periodId"] == e["periodId"]
                and prev.get("sequenceIndex") == e.get("sequenceIndex")
                and e["index"] == prev["index"] + 1
            )
            counts["goals_exact_prev_success_same_identity_shot"] += ok
            if ok:
                goalmap[prev["id"]] = e["id"]
                goal_rows.append(
                    {
                        "match_id": mid,
                        "shot_id": prev["id"],
                        "goal_event_id": e["id"],
                        "squad_id": sid,
                        "shot_index": prev["index"],
                        "goal_index": e["index"],
                        "period_id": e["periodId"],
                        "sequence_index": e.get("sequenceIndex"),
                        "player_id": e.get("player", {}).get("id"),
                    }
                )
            else:
                exceptions.append(
                    {
                        "type": "GOAL_NO_EXACT_PREV_SUCCESS_SHOT",
                        "match_id": mid,
                        "event": e,
                        "previous": prev,
                    }
                )
        elif at == "OWN_GOAL":
            counts["own_goals"] += 1
            awarded = aid if sid == hid else hid
            ms[awarded] += 1
            team[awarded]["own_goal_for"] += 1
            team[sid]["own_goal_against"] += 1
            own_goals.append(
                {"match_id": mid, "event": e, "previous": events[i - 1] if i else None}
            )
    for sid, opp in [(hid, aid), (aid, hid)]:
        d = {
            "match_id": mid,
            "squad_id": sid,
            "opponent_id": opp,
            "is_home": sid == hid,
            "goals_for": ms[sid],
            "goals_against": ms[opp],
            "points": 3 if ms[sid] > ms[opp] else 1 if ms[sid] == ms[opp] else 0,
            "win": ms[sid] > ms[opp],
        }
        match_team[mid, sid] = d
        team[sid]["matches"] += 1
        team[sid]["goals_for"] += ms[sid]
        team[sid]["goals_against"] += ms[opp]
        team[sid]["points"] += d["points"]
        team[sid]["wins"] += d["win"]
shots = {r["shot_id"]: r for r in jl(B / "analysis_join_v0_1/shot_outcome.jsonl.gz")}
assert len(shots) == 8069
for shid, s in shots.items():
    t = team[s["squad_id"]]
    t["xg"] += s["xg_pre_shot"]
    t["nonpenalty_shots"] += not s["is_penalty"]
    t["nonpenalty_xg"] += 0 if s["is_penalty"] else s["xg_pre_shot"]
    t["nonpenalty_goals"] += shid in goalmap and not s["is_penalty"]
    mt = match_team[s["match_id"], s["squad_id"]]
    mt.setdefault("shots", 0)
    mt["shots"] += 1
    mt.setdefault("xg", 0)
    mt["xg"] += s["xg_pre_shot"]
    mt.setdefault("nonpenalty_xg", 0)
    mt["nonpenalty_xg"] += 0 if s["is_penalty"] else s["xg_pre_shot"]
arrivals = list(jl(args.arrivals))
arr_counts = collections.Counter()
arrival_goals = []
cluster = collections.defaultdict(collections.Counter)
all_arrival_shots = set()
complete_arrival_shots = set()
for a in arrivals:
    sid = a["squad_id"]
    t = team[sid]
    c = cluster[str(a["cluster_label"])]
    arr_counts["arrivals"] += 1
    t["main_arrivals"] += 1
    c["arrivals"] += 1
    arr_counts["complete_arrivals"] += a["all_arrival_complete"]
    t["complete_arrivals"] += a["all_arrival_complete"]
    c["complete_arrivals"] += a["all_arrival_complete"]
    ids = a["shot_ids"]
    all_arrival_shots.update(ids)
    gs = [i for i in ids if i in goalmap]
    ngs = [i for i in gs if not shots[i]["is_penalty"]]
    arr_counts["goals_in_main_arrivals"] += len(gs)
    t["observed_main_arrival_goals"] += len(gs)
    t["observed_main_arrival_np_goals"] += len(ngs)
    c["observed_goals"] += len(gs)
    if a["all_arrival_complete"]:
        complete_arrival_shots.update(ids)
        t["complete_arrival_shots"] += len(ids)
        t["complete_arrival_npxg"] += a["nonpenalty_xg_if_complete"]
        t["complete_arrival_np_goals"] += len(ngs)
        t["complete_arrival_box"] += bool(a["observed_box"])
        c["shots"] += len(ids)
        c["npxg"] += a["nonpenalty_xg_if_complete"]
        c["goals"] += len(gs)
        c["np_goals"] += len(ngs)
    arrival_goals.append(
        {
            "episode_id": a["episode_id"],
            "parent_id": a["parent_id"],
            "match_id": a["match_id"],
            "squad_id": sid,
            "split": a["split"],
            "cluster_label": a["cluster_label"],
            "all_arrival_complete": a["all_arrival_complete"],
            "goal_shot_ids": gs,
            "nonpenalty_goal_shot_ids": ngs,
            "goals": len(gs),
            "nonpenalty_goals": len(ngs),
            "window_shot_ids": ids,
            "nonpenalty_xg_if_complete": a["nonpenalty_xg_if_complete"],
        }
    )
for shid, s in shots.items():
    if shid not in all_arrival_shots:
        team[s["squad_id"]]["shots_outside_main_arrivals"] += 1
        team[s["squad_id"]]["xg_outside_main_arrivals"] += s["xg_pre_shot"]
        team[s["squad_id"]]["goals_outside_main_arrivals"] += shid in goalmap
for sid, t in team.items():
    t["xga"] = sum(v.get("xg", 0) for (mid, s), v in match_team.items() if v["opponent_id"] == sid)
    t["npxga"] = sum(
        v.get("nonpenalty_xg", 0) for (mid, s), v in match_team.items() if v["opponent_id"] == sid
    )
    t["npxgd"] = t["nonpenalty_xg"] - t["npxga"]
    t["npxg_per_100_complete_arrivals"] = 100 * t["complete_arrival_npxg"] / t["complete_arrivals"]
    t["shots_per_100_complete_arrivals"] = (
        100 * t["complete_arrival_shots"] / t["complete_arrivals"]
    )
    t["np_goals_minus_xg"] = t["nonpenalty_goals"] - t["nonpenalty_xg"]
rows = [{"squad_id": sid, "team_name": names[sid], **dict(t)} for sid, t in team.items()]
rows.sort(key=lambda r: (-r["points"], -(r["goals_for"] - r["goals_against"]), -r["goals_for"]))
summary = {
    "counts": counts,
    "shot_results": dict(results),
    "exact_goal_mapping_count": len(goalmap),
    "exceptions_count": len(exceptions),
    "arrivals": arr_counts,
    "arrival_unique_shots": len(all_arrival_shots),
    "complete_arrival_unique_shots": len(complete_arrival_shots),
    "arrival_unique_goal_shots": len(set(goalmap) & all_arrival_shots),
    "season_shot_xg_total": sum(s["xg_pre_shot"] for s in shots.values()),
    "cluster_outcomes": dict(cluster),
}
save("summary.json", summary)
save("goal_mapping_exceptions.json", exceptions)
save("own_goal_events.json", own_goals)
save("shot_goal_exact_mapping.json", goal_rows)
save("team_season_outcomes.json", rows)
save("match_team_outcomes.json", list(match_team.values()))
with gzip.open(OUT / "all_main_arrival_goal_ledger.jsonl.gz", "wt") as f:
    for r in arrival_goals:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
with (OUT / "team_season_outcomes.csv").open("w") as f:
    cols = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
print(json.dumps(summary, ensure_ascii=False, indent=2))
print(json.dumps(rows, ensure_ascii=False, indent=2))
