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
import csv
import json
import gzip
import collections

B = Path(_PORTABLE_RUNTIME_ROOT_TEXT)
OUTPUT_DIR = B / "output/outcome_causal_audit_2026-11-26"
P = B / "Group/IMPECT_Project_实施/outputs"
parser = argparse.ArgumentParser(description="Rebuild the season opportunity and outcome accounting.")
parser.add_argument("--arrivals", type=Path, default=P / "opportunity_state_v1/all_main_arrival_portraits.jsonl.gz")
parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
args = parser.parse_args()
OUTPUT_DIR = args.out


def jl(p):
    with gzip.open(p, "rt") as f:
        for s in f:
            yield json.loads(s)


def sv(n, x):
    (OUTPUT_DIR / n).write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n")


shots = {r["shot_id"]: r for r in jl(P / "analysis_join_v0_1/shot_outcome.jsonl.gz")}
gm = {r["shot_id"] for r in json.loads((OUTPUT_DIR / "shot_goal_exact_mapping.json").read_text())}
old = json.loads((OUTPUT_DIR / "team_season_decomposition.json").read_text())
a = collections.defaultdict(collections.Counter)
penrows = []
for r in jl(args.arrivals):
    sid = r["squad_id"]
    penanchor = any(shots[i]["is_penalty"] for i in r["shot_ids_at_arrival"])
    c = r["all_arrival_complete"]
    npids = [i for i in r["shot_ids"] if not shots[i]["is_penalty"]]
    if penanchor:
        q = a[sid]
        q["excluded_penalty_at_arrival"] += 1
        q["excluded_complete_penalty_at_arrival"] += c
        q["excluded_observed_later_npshots"] += len(npids)
        q["excluded_observed_later_npxg"] += r["observed_nonpenalty_xg"]
        q["excluded_observed_later_npgoals"] += sum(i in gm for i in npids)
        q["excluded_complete_later_npshots"] += len(npids) if c else 0
        q["excluded_complete_later_npxg"] += r["nonpenalty_xg_if_complete"] if c else 0
        q["excluded_complete_later_npgoals"] += sum(i in gm for i in npids) if c else 0
        penrows.append(r["episode_id"])
    else:
        q = a[sid]
        q["nonpenalty_anchor_arrivals"] += 1
        q["complete_nonpenalty_anchor_arrivals"] += c
        q["complete_nonpenalty_anchor_np_shots"] += len(npids) if c else 0
        q["complete_nonpenalty_anchor_npxg"] += r["nonpenalty_xg_if_complete"] if c else 0
        q["complete_nonpenalty_anchor_np_goals"] += sum(i in gm for i in npids) if c else 0
        q["observed_nonpenalty_anchor_np_shots"] += len(npids)
        q["observed_nonpenalty_anchor_npxg"] += r["observed_nonpenalty_xg"]
        q["observed_nonpenalty_anchor_np_goals"] += sum(i in gm for i in npids)
new = []
for r in old:
    sid = r["squad_id"]
    q = a[sid]
    v = dict(r)
    v.update(q)
    v["nonpenalty_anchor_arrivals_per_match"] = q["nonpenalty_anchor_arrivals"] / r["matches"]
    v["complete_nonpenalty_anchor_shots_per100"] = (
        100 * q["complete_nonpenalty_anchor_np_shots"] / q["complete_nonpenalty_anchor_arrivals"]
    )
    v["complete_nonpenalty_anchor_mean_npxg_per_shot"] = (
        q["complete_nonpenalty_anchor_npxg"] / q["complete_nonpenalty_anchor_np_shots"]
    )
    v["complete_nonpenalty_anchor_npxg_per100"] = (
        100 * q["complete_nonpenalty_anchor_npxg"] / q["complete_nonpenalty_anchor_arrivals"]
    )
    v["complete_nonpenalty_anchor_np_goals_minus_xg"] = (
        q["complete_nonpenalty_anchor_np_goals"] - q["complete_nonpenalty_anchor_npxg"]
    )
    v["observed_nonpenalty_anchor_np_goals_minus_xg"] = (
        q["observed_nonpenalty_anchor_np_goals"] - q["observed_nonpenalty_anchor_npxg"]
    )
    v["observed_nonpenalty_anchor_npxg_share_of_season"] = (
        q["observed_nonpenalty_anchor_npxg"] / r["season_npxg_for"]
    )
    v["outside_nonpenalty_anchor_npxg_residual"] = (
        r["season_npxg_for"] - q["observed_nonpenalty_anchor_npxg"]
    )
    v["outside_nonpenalty_anchor_npgoals_residual"] = (
        r["season_nonpenalty_goals_for"] - q["observed_nonpenalty_anchor_np_goals"]
    )
    assert q["nonpenalty_anchor_arrivals"] + q["excluded_penalty_at_arrival"] == r["N_FT_arrivals"]
    assert (
        q["complete_nonpenalty_anchor_arrivals"] + q["excluded_complete_penalty_at_arrival"]
        == r["N_complete"]
    )
    new.append(v)
sv("team_season_decomposition_nonpenalty_arrival.json", new)
with (OUTPUT_DIR / "team_season_decomposition_nonpenalty_arrival.csv").open("w") as f:
    cols = list(dict.fromkeys(k for r in new for k in r))
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(new)
checks = {
    "version": "nonpenalty_arrival_benchmark_v1",
    "preserved_legacy_table": "team_season_decomposition.json/csv",
    "reason": "PENALTY_KICK anchors carry non-SET_PIECE provider phases and null setPiece; exact football-semantic penalty exclusion needed for ordinary chance-creation denominator. Frozen samples unchanged.",
    "all_arrival_count_old": sum(r["N_FT_arrivals"] for r in old),
    "complete_count_old": sum(r["N_complete"] for r in old),
    "penalty_at_arrival_count_excluded": sum(r["excluded_penalty_at_arrival"] for r in new),
    "complete_penalty_at_arrival_count_excluded": sum(
        r["excluded_complete_penalty_at_arrival"] for r in new
    ),
    "nonpenalty_anchor_count_new": sum(r["nonpenalty_anchor_arrivals"] for r in new),
    "complete_nonpenalty_anchor_count_new": sum(
        r["complete_nonpenalty_anchor_arrivals"] for r in new
    ),
    "removed_later_nonpenalty_shots": sum(r["excluded_complete_later_npshots"] for r in new),
    "removed_later_npxg": sum(r["excluded_complete_later_npxg"] for r in new),
    "removed_later_nonpenalty_goals": sum(r["excluded_complete_later_npgoals"] for r in new),
    "new_complete_npxg_total": sum(r["complete_nonpenalty_anchor_npxg"] for r in new),
    "rows": len(new),
    "excluded_episode_ids": penrows,
}
sv("nonpenalty_arrival_benchmark_protocol_and_audit.json", checks)
print(
    json.dumps(
        {k: v for k, v in checks.items() if k != "excluded_episode_ids"},
        ensure_ascii=False,
        indent=2,
    )
)
for r in new:
    if r["squad_id"] in [41, 432]:
        keys = [
            "team_name",
            "N_FT_arrivals",
            "N_complete",
            "excluded_penalty_at_arrival",
            "nonpenalty_anchor_arrivals",
            "complete_nonpenalty_anchor_arrivals",
            "nonpenalty_anchor_arrivals_per_match",
            "complete_nonpenalty_anchor_np_shots",
            "complete_nonpenalty_anchor_npxg",
            "complete_nonpenalty_anchor_np_goals",
            "complete_nonpenalty_anchor_shots_per100",
            "complete_nonpenalty_anchor_mean_npxg_per_shot",
            "complete_nonpenalty_anchor_npxg_per100",
            "complete_nonpenalty_anchor_np_goals_minus_xg",
        ]
        print(json.dumps({k: r[k] for k in keys}, ensure_ascii=False, indent=2))
