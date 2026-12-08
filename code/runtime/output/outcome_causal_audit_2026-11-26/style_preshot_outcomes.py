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
import json
import gzip
import csv
import collections
import hashlib
import argparse

B = Path(_PORTABLE_RUNTIME_ROOT_TEXT)
A = B / "output/outcome_causal_audit_2026-11-26"
P = B / "Group/IMPECT_Project_实施/outputs"
ap = argparse.ArgumentParser()
ap.add_argument(
    "--assignments",
    type=Path,
    default=B
    / "output/football_value_redesign_2026-11-26/style_preshot_v2/episode_assignments.jsonl.gz",
)
ap.add_argument("--out", type=Path, default=A / "style_preshot_v2_outcomes")
ap.add_argument("--arrivals", type=Path, default=P / "opportunity_state_v1/all_main_arrival_portraits.jsonl.gz")
ap.add_argument("--season-outcomes", type=Path, default=A)
args = ap.parse_args()
S = args.assignments
A = args.season_outcomes
OUTPUT_DIR = args.out
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)


def jl(p):
    with gzip.open(p, "rt") as f:
        for s in f:
            yield json.loads(s)


def sv(n, x):
    (OUTPUT_DIR / n).write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n")


def tab(n, rs):
    sv(n + ".json", rs)
    with (OUTPUT_DIR / (n + ".csv")).open("w") as f:
        cols = list(dict.fromkeys(k for r in rs for k in r))
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rs)


labels = {r["episode_id"]: r for r in jl(S)}
arr = list(jl(args.arrivals))
shots = {r["shot_id"]: r for r in jl(P / "analysis_join_v0_1/shot_outcome.jsonl.gz")}
goals = {r["shot_id"] for r in json.loads((A / "shot_goal_exact_mapping.json").read_text())}
teams = {r["squad_id"]: r for r in json.loads((A / "team_season_decomposition.json").read_text())}
NAMES = {
    "C0": "回收再进前场型",
    "C1": "局部地面传持型",
    "C2": "宽区向内供给型",
    "SINGLE": "单步推进（单独保留）",
    "NO_PAIR": "多动作但跨局部链无连续动作对",
    "ARRIVAL_SHOT": "到达即起脚（点球另列计数）",
    "OTHER_UNASSIGNED": "其他未赋类（保留未知/不足）",
}
CLASS_ORDER = list(NAMES)
d = collections.defaultdict(collections.Counter)
covers = collections.defaultdict(set)
sources = collections.defaultdict(collections.Counter)
ledger = []
den = collections.Counter()
compden = collections.Counter()
originalstatus = collections.Counter()
cross = collections.Counter()
for a in arr:
    item_record = labels[a["episode_id"]]
    assert (
        item_record["parent_id"],
        item_record["match_id"],
        item_record["squad_id"],
        item_record["split"],
    ) == (
        a["parent_id"],
        a["match_id"],
        a["squad_id"],
        a["split"],
    )
    st = item_record["status"]
    sid = a["squad_id"]
    split = a["split"]
    ids = a["shot_ids"]
    complete = a["all_arrival_complete"]
    npids = [i for i in ids if not shots[i]["is_penalty"]]
    pg = sum(i in goals and shots[i]["is_penalty"] for i in ids)
    ng = sum(i in goals for i in npids)
    gx = sum(i in goals for i in ids)
    first_id = min(ids, key=lambda i: shots[i]["index"]) if ids else None
    first_np = first_id is not None and not shots[first_id]["is_penalty"]
    first_xg = shots[first_id]["xg_pre_shot"] if first_np else 0.0
    first_npg = first_np and first_id in goals
    first_known = first_id is not None or complete
    penalty_anchor = any(shots[i]["is_penalty"] for i in a["shot_ids_at_arrival"])
    if a["shot_ids_at_arrival"]:
        cl = "ARRIVAL_SHOT"
    elif st == "ASSIGNED_EXPLORATORY_GEOMETRY":
        cl = "C" + str(item_record["cluster_label"])
    elif st == "SIMPLE_ONE_ACTION_SEPARATE":
        cl = "SINGLE"
    elif st == "MULTI_ACTION_BUT_NO_WITHIN_CHAIN_PAIR":
        cl = "NO_PAIR"
    else:
        cl = "OTHER_UNASSIGNED"
    originalstatus[st] += 1
    cross[st + "|" + cl] += 1
    for tm in [str(sid), "league"]:
        for sp in [split, "season"]:
            k = (tm, sp, cl)
            r = d[k]
            den[tm, sp] += 1
            compden[tm, sp] += complete
            covers[k].add(a["match_id"])
            sources[k][a["state"]["phase"]] += 1
            r["arrivals"] += 1
            r["complete_arrivals"] += complete
            r["incomplete_arrivals"] += not complete
            r["observed_shots"] += len(ids)
            r["observed_nonpenalty_shots"] += len(npids)
            r["observed_nonpenalty_xg"] += a["observed_nonpenalty_xg"]
            r["observed_goals"] += gx
            r["observed_nonpenalty_goals"] += ng
            r["observed_penalty_shots"] += len(ids) - len(npids)
            r["observed_penalty_goals"] += pg
            r["first_shot_assessable_arrivals"] += first_known
            r["first_shot_np_count"] += first_np
            r["first_shot_npxg"] += first_xg
            r["first_shot_np_goals"] += first_npg
            r["first_shot_unknown_arrivals"] += not first_known
            r["nonpenalty_anchor_arrivals"] += not penalty_anchor
            r["first_shot_assessable_nonpenalty_anchor_arrivals"] += (
                first_known and not penalty_anchor
            )
            r["complete_nonpenalty_anchor_arrivals"] += complete and not penalty_anchor
            r["penalty_anchor_arrivals"] += penalty_anchor
            if complete:
                r["complete_shots"] += len(ids)
                r["complete_nonpenalty_shots"] += len(npids)
                r["complete_nonpenalty_xg"] += a["nonpenalty_xg_if_complete"]
                r["complete_goals"] += gx
                r["complete_nonpenalty_goals"] += ng
                r["complete_penalty_shots"] += len(ids) - len(npids)
                r["complete_penalty_goals"] += pg
                r["complete_with_nonpenalty_shot"] += bool(npids)
    ledger.append(
        {
            "episode_id": a["episode_id"],
            "parent_id": a["parent_id"],
            "match_id": a["match_id"],
            "squad_id": sid,
            "split": split,
            "original_style_status": st,
            "style_group": cl,
            "style_name": NAMES[cl],
            "original_k3_label": item_record["cluster_label"],
            "action_count": item_record["action_count"],
            "first_shot_id": first_id,
            "first_shot_assessable": first_known,
            "first_shot_np": first_np,
            "first_shot_npxg": first_xg,
            "first_shot_np_goal": first_npg,
            "penalty_anchor": penalty_anchor,
            "complete": complete,
            "observed_shots": len(ids),
            "observed_nonpenalty_shots": len(npids),
            "observed_nonpenalty_xg": a["observed_nonpenalty_xg"],
            "observed_goals": gx,
            "observed_nonpenalty_goals": ng,
            "penalty_shots": len(ids) - len(npids),
            "penalty_goals": pg,
            "shot_ids": ids,
        }
    )
rows = []
for tm in ["league"] + list(map(str, teams)):
    for sp in ["development", "validation", "season"]:
        for cl in CLASS_ORDER:
            k = (tm, sp, cl)
            r = d[k]
            n = r["complete_arrivals"]
            nps = r["complete_nonpenalty_shots"]
            x = r["complete_nonpenalty_xg"]
            ng = r["complete_nonpenalty_goals"]
            a = r["arrivals"]
            row = {
                "squad_id": tm,
                "team_name": "全联赛" if tm == "league" else teams[int(tm)]["team_name"],
                "split": sp,
                "style_group": cl,
                "style_name": NAMES[cl],
                "unique_matches": len(covers[k]),
                **{
                    c: r[c]
                    for c in [
                        "arrivals",
                        "complete_arrivals",
                        "incomplete_arrivals",
                        "observed_shots",
                        "observed_nonpenalty_shots",
                        "observed_nonpenalty_xg",
                        "observed_goals",
                        "observed_nonpenalty_goals",
                        "observed_penalty_shots",
                        "observed_penalty_goals",
                        "complete_shots",
                        "complete_nonpenalty_shots",
                        "complete_nonpenalty_xg",
                        "complete_goals",
                        "complete_nonpenalty_goals",
                        "complete_penalty_shots",
                        "complete_penalty_goals",
                        "complete_with_nonpenalty_shot",
                        "first_shot_assessable_arrivals",
                        "first_shot_np_count",
                        "first_shot_npxg",
                        "first_shot_np_goals",
                        "first_shot_unknown_arrivals",
                        "nonpenalty_anchor_arrivals",
                        "first_shot_assessable_nonpenalty_anchor_arrivals",
                        "complete_nonpenalty_anchor_arrivals",
                        "penalty_anchor_arrivals",
                    ]
                },
                "share_all_team_arrivals": a / den[tm, sp] if den[tm, sp] else None,
                "share_complete_team_arrivals": n / compden[tm, sp] if compden[tm, sp] else None,
                "nonpenalty_shots_per_100_complete": 100 * nps / n if n else None,
                "nonpenalty_shot_probability_complete": r["complete_with_nonpenalty_shot"] / n
                if n
                else None,
                "mean_nonpenalty_xg_per_shot": x / nps if nps else None,
                "nonpenalty_xg_per_100_complete": 100 * x / n if n else None,
                "nonpenalty_goals_per_100_complete": 100 * ng / n if n else None,
                "nonpenalty_goals_minus_xg_complete": ng - x if n else None,
                "complete_npxg_contribution_to_team_per_100_complete_arrivals": 100
                * x
                / compden[tm, sp]
                if compden[tm, sp]
                else None,
                "firstFT_inpossession": sources[k]["IN_POSSESSION"],
                "firstFT_transition": sources[k]["ATTACKING_TRANSITION"],
                "firstFT_second_ball": sources[k]["SECOND_BALL"],
            }
            fden = r["first_shot_assessable_arrivals"]
            fc = r["first_shot_np_count"]
            row.update(
                {
                    "first_shot_np_probability_assessable": fc / fden if fden else None,
                    "first_shot_npxg_per100_assessable": 100 * r["first_shot_npxg"] / fden
                    if fden
                    else None,
                    "first_shot_mean_npxg": r["first_shot_npxg"] / fc if fc else None,
                    "first_shot_np_goals_per100_assessable": 100 * r["first_shot_np_goals"] / fden
                    if fden
                    else None,
                    "first_shot_np_goals_minus_xg": r["first_shot_np_goals"] - r["first_shot_npxg"]
                    if fden
                    else None,
                }
            )
            if nps:
                assert (
                    abs(
                        row["nonpenalty_xg_per_100_complete"]
                        - row["nonpenalty_shots_per_100_complete"]
                        * row["mean_nonpenalty_xg_per_shot"]
                    )
                    < 1e-10
                )
            rows.append(row)
# All7 categories form a disjoint partition with original complete/observed metrics conserved.
checks = []
for sid in teams:
    ss = [r for r in rows if r["squad_id"] == str(sid) and r["split"] == "season"]
    t = teams[sid]
    q = {
        "squad_id": sid,
        "arrivals_match": sum(r["arrivals"] for r in ss) == t["N_FT_arrivals"],
        "complete_match": sum(r["complete_arrivals"] for r in ss) == t["N_complete"],
        "np_shots_match": sum(r["complete_nonpenalty_shots"] for r in ss)
        == t["N_complete_np_shots"],
        "np_goals_match": sum(r["complete_nonpenalty_goals"] for r in ss)
        == t["N_complete_np_goals"],
        "npxg_error": sum(r["complete_nonpenalty_xg"] for r in ss) - t["N_complete_npxg"],
    }
    assert (
        all(q[k] for k in ["arrivals_match", "complete_match", "np_shots_match", "np_goals_match"])
        and abs(q["npxg_error"]) < 1e-10
    )
    checks.append(q)
tab("all18_style_outcomes", rows)
with gzip.open(OUTPUT_DIR / "style_outcome_episode_ledger.jsonl.gz", "wt") as f:
    for r in ledger:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
sv(
    "style_outcome_join_audit.json",
    {
        "labels_source": str(S),
        "labels_sha256": hashlib.sha256(S.read_bytes()).hexdigest(),
        "main_arrivals": len(arr),
        "unique_labels": len(labels),
        "matched": len(ledger),
        "original_status_counts": dict(originalstatus),
        "original_status_to_mutually_exclusive_group": dict(cross),
        "row_count_18plusleague_x3splits_x7groups": len(rows),
        "all18_conservation_checks": checks,
        "classification_explanation": "V2 ARRIVAL_AT_SHOT is kept separately; first-SHOT cutoff removes all subsequent actions from cluster features. Every firstFT episode belongs to exactly one of seven groups; ZERO_ACTION_INITIAL_PROCESS and INPUT_INCOMPLETE_OR_UNKNOWN stay in OTHER_UNASSIGNED with their distinct original statuses in ledger. Single action/no-within-chain-pair/other unassigned are retained, not reclassified into K3.",
        "interpretation": "Post hoc retrospective initial-process outcome profile, no causal estimate. Labels use only actions strictly before first SHOT, or whole observed process if no SHOT. Primary first-shot outcome is known when first SHOT observed or no SHOT and full original window complete; otherwise unknown retained. Whole-window complete metrics are secondary and may include second-ball followups. Category labels are whole realized pre-shot phenotypes, not a pre-decision treatment or same-window predictive input.",
    },
)
# Descriptive exact Kitagawa comparison for all7 groups. Zeros only for genuinely empty cell counts, no unknown outcomes filled.
for sid in [41, 432]:
    print("\nTEAM", teams[sid]["team_name"])
    for r in rows:
        if r["squad_id"] == str(sid) and r["split"] == "season":
            print(
                r["style_group"],
                r["arrivals"],
                r["complete_arrivals"],
                round(100 * r["share_all_team_arrivals"], 2),
                r["complete_nonpenalty_shots"],
                round(r["complete_nonpenalty_xg"], 4),
                r["complete_nonpenalty_goals"],
                round(r["nonpenalty_shots_per_100_complete"], 3)
                if r["nonpenalty_shots_per_100_complete"] is not None
                else None,
                round(r["mean_nonpenalty_xg_per_shot"], 4)
                if r["mean_nonpenalty_xg_per_shot"] is not None
                else None,
                round(r["nonpenalty_xg_per_100_complete"], 3)
                if r["nonpenalty_xg_per_100_complete"] is not None
                else None,
            )
print("\nLEAGUE")
for r in rows:
    if r["squad_id"] == "league" and r["split"] == "season":
        print(
            r["style_group"],
            r["arrivals"],
            r["complete_nonpenalty_shots"],
            r["complete_nonpenalty_xg"],
            r["complete_nonpenalty_goals"],
            r["nonpenalty_xg_per_100_complete"],
        )
