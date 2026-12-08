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
from pathlib import Path
import json
import gzip
import csv
import collections
import math

BASE = Path(_PORTABLE_RUNTIME_ROOT_TEXT)
OUTPUT_DIR = BASE / "output/outcome_causal_audit_2026-11-26"
P = BASE / "Group/IMPECT_Project_实施/outputs"
parser = argparse.ArgumentParser(description="Rebuild the season opportunity and outcome accounting.")
parser.add_argument("--arrivals", type=Path, default=P / "opportunity_state_v1/all_main_arrival_portraits.jsonl.gz")
parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
args = parser.parse_args()
OUTPUT_DIR = args.out


def jl(p):
    with gzip.open(p, "rt") as f:
        for s in f:
            yield json.loads(s)


def save(n, x):
    (OUTPUT_DIR / n).write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n")


sh = {r["shot_id"]: r for r in jl(P / "analysis_join_v0_1/shot_outcome.jsonl.gz")}
gm = {r["shot_id"] for r in json.loads((OUTPUT_DIR / "shot_goal_exact_mapping.json").read_text())}
arr = list(jl(args.arrivals))
tm = {
    (r["match_id"], r["squad_id"]): r
    for r in json.loads((OUTPUT_DIR / "match_team_outcomes.json").read_text())
}
ts = {r["squad_id"]: r for r in json.loads((OUTPUT_DIR / "team_season_outcomes.json").read_text())}
seen = {i for a in arr for i in a["shot_ids"]}
rows = []
mtaux = collections.defaultdict(collections.Counter)
aux = collections.defaultdict(collections.Counter)
residual = collections.defaultdict(collections.Counter)
atarrival = collections.defaultdict(collections.Counter)
group_stats = collections.defaultdict(collections.Counter)
for i, s in sh.items():
    sid = s["squad_id"]
    mid = s["match_id"]
    np = not s["is_penalty"]
    g = i in gm
    v = mtaux[mid, sid]
    v["npg"] += g and np
    v["pg"] += g and not np
    if i not in seen:
        t = aux[sid]
        t["outside_main_shots"] += 1
        t["outside_main_npshots"] += np
        t["outside_main_xg"] += s["xg_pre_shot"]
        t["outside_main_npxg"] += s["xg_pre_shot"] if np else 0
        t["outside_main_goals"] += g
        t["outside_main_npgoals"] += g and np
        t["outside_main_penalty_goals"] += g and not np
        key = "PENALTY" if s["is_penalty"] else str(s["phase"])
        q = residual[key]
        q["shots"] += 1
        q["xg"] += s["xg_pre_shot"]
        q["goals"] += g
for a in arr:
    sid = a["squad_id"]
    t = aux[sid]
    ids = a["shot_ids"]
    npids = [i for i in ids if not sh[i]["is_penalty"]]
    atids = a["shot_ids_at_arrival"]
    afterids = a["shot_ids_strictly_after_arrival"]
    complete = a["all_arrival_complete"]
    t["observed_main_shots"] += len(ids)
    t["observed_main_npshots"] += len(npids)
    t["observed_main_npxg"] += sum(sh[i]["xg_pre_shot"] for i in npids)
    t["observed_main_npgoals"] += sum(i in gm for i in npids)
    t["complete_arrivals_with_any_shot"] += complete and bool(ids)
    t["complete_arrivals_with_npshot"] += complete and bool(npids)
    t["main_arrivals_shot_at_anchor"] += bool(atids)
    t["main_shots_at_anchor"] += len(atids)
    t["main_npgoals_at_anchor"] += sum(i in gm and not sh[i]["is_penalty"] for i in atids)
    t["main_npxg_at_anchor"] += sum(sh[i]["xg_pre_shot"] for i in atids if not sh[i]["is_penalty"])
    t["main_npshots_at_anchor"] += sum(not sh[i]["is_penalty"] for i in atids)
    for label, xids in [("AT_ARRIVAL", atids), ("STRICTLY_AFTER_ARRIVAL", afterids)]:
        q = atarrival[label]
        q["shots"] += len(xids)
        q["npshots"] += sum(not sh[i]["is_penalty"] for i in xids)
        q["goals"] += sum(i in gm for i in xids)
        q["npgoals"] += sum(i in gm and not sh[i]["is_penalty"] for i in xids)
        q["npxg"] += sum(sh[i]["xg_pre_shot"] for i in xids if not sh[i]["is_penalty"])
    g = group_stats[(a["split"], str(a["cluster_label"]))]
    g["arrivals"] += 1
    g["complete_arrivals"] += complete
    g["complete_npshots"] += len(npids) if complete else 0
    g["complete_npgoals"] += sum(i in gm for i in npids) if complete else 0
    g["complete_npxg"] += sum(sh[i]["xg_pre_shot"] for i in npids) if complete else 0
for sid, t in ts.items():
    a = aux[sid]
    n = t["complete_arrivals"]
    oppnp = sum(mtaux[mid, s]["npg"] for (mid, s), r in tm.items() if r["opponent_id"] == sid)
    opppg = sum(mtaux[mid, s]["pg"] for (mid, s), r in tm.items() if r["opponent_id"] == sid)
    pg = t["normal_goals"] - t["nonpenalty_goals"]
    ownfor = t.get("own_goal_for", 0)
    ownagainst = t.get("own_goal_against", 0)
    r = {
        "squad_id": sid,
        "team_name": t["team_name"],
        "matches": t["matches"],
        "points": t["points"],
        "wins": t["wins"],
        "goals_for": t["goals_for"],
        "goals_against": t["goals_against"],
        "goal_difference": t["goals_for"] - t["goals_against"],
        "season_npxg_for": t["nonpenalty_xg"],
        "season_npxg_against": t["npxga"],
        "season_npxg_difference": t["npxgd"],
        "season_nonpenalty_goals_for": t["nonpenalty_goals"],
        "season_nonpenalty_goals_against": oppnp,
        "attack_nonpenalty_goals_minus_xg": t["nonpenalty_goals"] - t["nonpenalty_xg"],
        "defense_nonpenalty_goals_conceded_minus_xga": oppnp - t["npxga"],
        "penalty_goals_for": pg,
        "penalty_goals_against": opppg,
        "penalty_goal_difference": pg - opppg,
        "own_goals_for": ownfor,
        "own_goals_against": ownagainst,
        "own_goal_difference": ownfor - ownagainst,
        "N_FT_arrivals": t["main_arrivals"],
        "N_FT_per_match": t["main_arrivals"] / t["matches"],
        "N_complete": n,
        "complete_fraction": n / t["main_arrivals"],
        "N_complete_np_shots": t["complete_nonpenalty_shots"],
        "N_complete_np_goals": t["complete_arrival_np_goals"],
        "N_complete_npxg": t["complete_arrival_npxg"],
        "complete_shot_any_np_fraction": a["complete_arrivals_with_npshot"] / n,
        "complete_np_shots_per_arrival": t["complete_nonpenalty_shots"] / n,
        "complete_xg_per_np_shot": t["complete_arrival_mean_npxg_per_np_shot"],
        "complete_npxg_per_100_arrivals": t["npxg_per_100_complete_arrivals"],
        "complete_np_goals_minus_xg": t["complete_arrival_np_goals"] - t["complete_arrival_npxg"],
        "complete_main_npxg_share_of_season_npxg": t["complete_arrival_npxg"] / t["nonpenalty_xg"],
        **dict(a),
    }
    r["observed_main_npgoals_minus_xg"] = r["observed_main_npgoals"] - r["observed_main_npxg"]
    r["observed_main_npxg_share_of_season_npxg"] = r["observed_main_npxg"] / r["season_npxg_for"]
    r["outside_main_npgoals_minus_xg"] = r["outside_main_npgoals"] - r["outside_main_npxg"]
    r["identity_GD_error"] = r["goal_difference"] - (
        r["season_npxg_difference"]
        + r["attack_nonpenalty_goals_minus_xg"]
        - r["defense_nonpenalty_goals_conceded_minus_xga"]
        + r["penalty_goal_difference"]
        + r["own_goal_difference"]
    )
    assert abs(r["identity_GD_error"]) < 1e-10
    assert abs(r["season_npxg_for"] - r["observed_main_npxg"] - r["outside_main_npxg"]) < 1e-10
    assert (
        r["season_nonpenalty_goals_for"] == r["observed_main_npgoals"] + r["outside_main_npgoals"]
    )
    assert (
        abs(
            r["complete_npxg_per_100_arrivals"]
            - 100 * r["complete_np_shots_per_arrival"] * r["complete_xg_per_np_shot"]
        )
        < 1e-10
    )
    rows.append(r)
rows.sort(key=lambda r: -r["points"])
save("team_season_decomposition.json", rows)
with (OUTPUT_DIR / "team_season_decomposition.csv").open("w") as f:
    cols = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
summary = {
    "scope": "Descriptive accounting; no causal coefficients estimated",
    "main_arrival_outcome_residual_by_shot_phase": dict(residual),
    "main_arrival_shot_at_anchor_and_after": dict(atarrival),
    "cluster_by_split_outcomes": [
        {"split": k[0], "cluster_label": k[1], **dict(v)} for k, v in group_stats.items()
    ],
    "identities_verified": {
        "all18_goal_difference_npxgd_finishing_penalty_own_goal": True,
        "all18_main_plus_outside_npxg_and_npgoals": True,
        "all18_shot_frequency_times_quality": True,
    },
}
save("decomposition_checks.json", summary)
print(json.dumps(summary, ensure_ascii=False, indent=2))
for r in rows:
    if r["squad_id"] in [41, 432, 33, 46]:
        print(json.dumps(r, ensure_ascii=False, indent=2))
