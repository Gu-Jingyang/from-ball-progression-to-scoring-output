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
import argparse
import csv
import gzip
import json
import collections
import hashlib
import statistics

b = Path(_PORTABLE_RUNTIME_ROOT_TEXT)
o = b / "output/outcome_causal_audit_2026-11-26"
p = b / "Group/IMPECT_Project_实施/outputs"
raw = b / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data"
parser = argparse.ArgumentParser(description="Complete the season shot and outcome totals.")
parser.add_argument("--arrivals", type=Path, default=p / "opportunity_state_v1/all_main_arrival_portraits.jsonl.gz")
parser.add_argument("--out", type=Path, default=o)
parser.add_argument("--skip-external-score-check", action="store_true", help="Use the provider scores without the optional separate Football-Data check.")
args = parser.parse_args()
o = args.out


def jl(x):
    with gzip.open(x, "rt") as f:
        for s in f:
            yield json.loads(s)


def sv(n, x):
    (o / n).write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n")


def check_external_scores():
    matches = {r["id"]: r for r in json.loads((raw / "matches/matches_743.json").read_text())}
    mt = {
        (r["match_id"], r["squad_id"]): r
        for r in json.loads((o / "match_team_outcomes.json").read_text())
    }
    audit = json.loads((p / "state_v0_1/match_state_audit.json").read_text())
    mapping = {
        r["impect_squad_id"]: r["football_data_name"]
        for r in audit["independent_external_check"]["explicit_team_mapping"]
    }
    external = {}
    with (p / "state_v0_1/external/football_data_2324_D1.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            d = r["Date"].split("/")
            key = (f"{d[2]}-{d[1]}-{d[0]}", r["HomeTeam"], r["AwayTeam"])
            external[key] = r
    checks = []
    for mid, m in matches.items():
        r = external[(m["scheduledDate"][:10], mapping[m["homeSquadId"]], mapping[m["awaySquadId"]])]
        h = mt[mid, m["homeSquadId"]]
        a = mt[mid, m["awaySquadId"]]
        checks.append(
            {
                "match_id": mid,
                "home_score_match": h["goals_for"] == int(r["FTHG"]),
                "away_score_match": a["goals_for"] == int(r["FTAG"]),
            }
        )
    sv(
        "independent_external_final_score_check.json",
        {
            "matches": len(checks),
            "all_home_match": all(r["home_score_match"] for r in checks),
            "all_away_match": all(r["away_score_match"] for r in checks),
            "csv_sha256": hashlib.sha256(
                (p / "state_v0_1/external/football_data_2324_D1.csv").read_bytes()
            ).hexdigest(),
            "rows": checks,
        },
    )
    return all(r["home_score_match"] and r["away_score_match"] for r in checks)


external_checked = check_external_scores() if not args.skip_external_score_check else None
if external_checked is None:
    print("Optional external score cross-check skipped; using IMPECT events.")
shots = {r["shot_id"]: r for r in jl(p / "analysis_join_v0_1/shot_outcome.jsonl.gz")}
goalmap = {r["shot_id"]: r for r in json.loads((o / "shot_goal_exact_mapping.json").read_text())}
teams = {r["squad_id"]: r for r in json.loads((o / "team_season_outcomes.json").read_text())}
arr = list(jl(args.arrivals))
seen = collections.Counter()
by = collections.defaultdict(collections.Counter)
coverage = collections.Counter()
for a in arr:
    for shid in a["shot_ids"]:
        seen[shid] += 1
    t = by[a["squad_id"]]
    for shid in a["shot_ids"]:
        s = shots[shid]
        np = not s["is_penalty"]
        coverage["main_all_xg"] += s["xg_pre_shot"]
        coverage["main_npxg"] += s["xg_pre_shot"] if np else 0
        if a["all_arrival_complete"]:
            t["complete_nonpenalty_shots"] += np
            t["complete_xg"] += s["xg_pre_shot"]
            t["complete_nonpenalty_goals"] += shid in goalmap and np
for sid, t in teams.items():
    t.update(by[sid])
    t["complete_arrival_mean_npxg_per_np_shot"] = (
        t["complete_arrival_npxg"] / t["complete_nonpenalty_shots"]
    )
    t["np_shots_per_100_complete_arrivals"] = (
        100 * t["complete_nonpenalty_shots"] / t["complete_arrivals"]
    )
    t["npxg_covered_fraction_by_complete_main_arrivals"] = (
        t["complete_arrival_npxg"] / t["nonpenalty_xg"]
    )
rows = list(teams.values())
rows.sort(key=lambda r: -r["points"])
sv("team_season_outcomes.json", rows)
with (o / "team_season_outcomes.csv").open("w") as f:
    cols = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
coverage.update(
    {
        "main_unique_shots": len(seen),
        "duplicate_shot_membership": sum(v - 1 for v in seen.values()),
        "all_nonpenalty_shots": sum(not s["is_penalty"] for s in shots.values()),
        "all_npxg": sum(s["xg_pre_shot"] for s in shots.values() if not s["is_penalty"]),
        "main_unique_goal_shots": len(set(goalmap) & set(seen)),
    }
)
sv("coverage.json", coverage)
print(json.dumps(coverage, indent=2))
if external_checked is not None:
    print("FT", external_checked)
for t in rows:
    print(
        t["team_name"],
        "pts",
        t["points"],
        "xG",
        round(t["xg"], 2),
        "npxG",
        round(t["nonpenalty_xg"], 2),
        "npxGA",
        round(t["npxga"], 2),
        "fullnpg",
        t["nonpenalty_goals"],
        "arrivals",
        t["main_arrivals"],
        "complete",
        t["complete_arrivals"],
        "shots/100",
        round(t["np_shots_per_100_complete_arrivals"], 3),
        "meanNPS",
        round(t["complete_arrival_mean_npxg_per_np_shot"], 4),
        "npxg100",
        round(t["npxg_per_100_complete_arrivals"], 3),
        "completegoals",
        t["complete_arrival_np_goals"],
        "coverage",
        round(t["npxg_covered_fraction_by_complete_main_arrivals"], 3),
    )
