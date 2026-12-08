"""Leave-team-out, same-context descriptive benchmarks of frozen pre-shot classes."""

from pathlib import Path
from collections import Counter, defaultdict
import argparse
import csv
import gzip
import hashlib
import json
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
P = ROOT / "Group/IMPECT_Project_实施/outputs"
UPGRADE = OUT.parent
OUTCOME = ROOT / "output/outcome_causal_audit_2026-11-26"
parser = argparse.ArgumentParser(description="Recalculate the same-context club benchmarks.")
parser.add_argument("--out", type=Path, default=OUT)
parser.add_argument("--assignments", type=Path, default=UPGRADE / "style_preshot_v2/episode_assignments.jsonl.gz")
parser.add_argument("--style-outcomes", type=Path, default=OUTCOME / "style_preshot_v2_outcomes/style_outcome_episode_ledger.jsonl.gz")
parser.add_argument("--season-outcomes", type=Path, default=OUTCOME)
args = parser.parse_args()
OUT = args.out
OUT.mkdir(parents=True, exist_ok=True)
OUTCOME = args.season_outcomes


def read(path):
    with gzip.open(path, "rt") as f:
        for line in f:
            yield json.loads(line)


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def csvsave(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def band(pressure):
    if pressure is None:
        return "UNKNOWN"
    if pressure <= 20:
        return "LOW_0_20"
    if pressure <= 40:
        return "MEDIUM_30_40"
    return "HIGH_50_100"


assigned = {
    r["episode_id"]: r for r in read(args.assignments)
}
episodes = {
    r["episode_id"]: r
    for r in read(P / "preprocessing_v1/episode_first_ft.jsonl.gz")
    if r["episode_id"] in assigned
}
anchor_ids = {
    e["first_ft_event_id"]
    for eid, e in episodes.items()
    if assigned[eid]["cluster_label"] is not None
}
actions = {
    a["event_id"]: a
    for a in read(P / "representation_v0_1/standard_action.jsonl.gz")
    if a["event_id"] in anchor_ids
}
contexts = {}
for eid, a in assigned.items():
    if a["cluster_label"] is None:
        continue
    e = episodes[eid]
    anchor = actions[e["first_ft_event_id"]]
    loc = anchor.get("start_raw_and_adjusted") or {}
    state = e["state_at_first_ft"]
    lane = loc.get("lane")
    broad_lane = (
        "WIDE"
        if lane in ("LEFT_WING", "RIGHT_WING")
        else ("INSIDE" if lane in ("LEFT_HALF_SPACE", "RIGHT_HALF_SPACE", "CENTER") else "UNKNOWN")
    )
    contexts[eid] = dict(
        phase=e["first_ft_phase"],
        score=state["score_state"],
        arrival_depth=loc.get("pitchPosition") or "UNKNOWN",
        lane=broad_lane,
        pressure=band(anchor["pressure"]),
        personnel=f"{state['team_players']}v{state['opponent_players']}",
        source=e["first_ft_source"],
        minute=e["first_ft_strict_regulation_clock_s"] / 60,
        home=state["is_home"],
        opponent_id=state["opponent_id"],
        anchor_id=e["first_ft_event_id"],
    )

# Freeze all matching choices before joining shot/xG/goals.
protocol = {
    "date": "2026-11-26",
    "status": "frozen_after_schema_before_outcome_join",
    "purpose": "Descriptive same-style opportunity-production reference; not causal effect of selecting a realized process class",
    "original_denominator": 23102,
    "nonpenalty_anchor_denominator": 23027,
    "frozen_k3_arrivals": len(contexts),
    "style_model_refitted": False,
    "outcome_used_to_select_style_or_matching": False,
    "population": "All frozen C0/C1/C2 pre-first-SHOT labels; nonpenalty anchor, first-shot outcome assessable. Other branches retained in coverage table.",
    "primary_cell": ["phase", "score", "arrival_depth", "lane", "pressure", "personnel"],
    "pressure_bands": {
        "LOW_0_20": "0 through20",
        "MEDIUM_30_40": "30 and40",
        "HIGH_50_100": "50 through100",
        "UNKNOWN": "preserved",
    },
    "lane": "WIDE=left/right wing; INSIDE=half spaces/center; unknown separate",
    "personnel": "exact team-player count v opponent-player count",
    "reference": "other17 teams in same realized style and same cell; exclude evaluated team entirely",
    "reference_minimums": {"arrivals": 20, "independent_matches": 8, "distinct_teams": 4},
    "target": "Own team observed context distribution among supported cells; no filling unsupported cells or borrowing across cells",
    "coverage_flag": "COVERAGE_AT_LEAST80_PERCENT if >=80% target arrivals matched and n_matched>=50; COVERAGE_LIMITED otherwise; NO_SUPPORT if zero",
    "metrics": [
        "first NP shot probability",
        "first-shot NPxG/100 arrivals",
        "NPxG/first NP shot",
        "observed-reference difference",
        "symmetric frequency/quality accounting of yield difference",
    ],
    "secondary_context_tables": "all phases for all54 team-style combinations; small target count disclosed, no winner selection",
    "sensitivity": [
        {
            "name": "primary",
            "fields": ["phase", "score", "arrival_depth", "lane", "pressure", "personnel"],
            "min_reference_arrivals": 20,
        },
        {
            "name": "without_pressure",
            "fields": ["phase", "score", "arrival_depth", "lane", "personnel"],
            "min_reference_arrivals": 20,
        },
        {
            "name": "strict_reference50",
            "fields": ["phase", "score", "arrival_depth", "lane", "pressure", "personnel"],
            "min_reference_arrivals": 50,
        },
    ],
    "uncertainty": "300 whole-match season bootstrap draws; fixed learned labels, fixed observed support mask; reweight target cells and recompute leave-team-out reference. Shared match multiplicities retain opponent correlation. No refitting clustering.",
    "bootstrap_seed": 2026112617,
    "not_adjusted": [
        "opponent ability/schedule",
        "player ability",
        "full passing options and defensive block",
        "coach instruction",
        "at-event pressure timing not independently verified pre-action",
        "within-cell continuous position/time and left-right differences",
    ],
    "interpretation": "A same-context descriptive benchmark, not a fully fair ability ranking or guaranteed training gain. Full realized class is retrospective.",
}
save("protocol_before_outcome_join.json", protocol)

outcome = {
    r["episode_id"]: r
    for r in read(args.style_outcomes)
}
team_rows = json.loads((OUTCOME / "team_season_decomposition_nonpenalty_arrival.json").read_text())
team_ids = sorted(r["squad_id"] for r in team_rows)
team_names = {r["squad_id"]: r["team_name"] for r in team_rows}
rows = []
coverage = []
for team in team_ids:
    rr = [r for r in outcome.values() if r["squad_id"] == team]
    coverage.append(
        {
            "squad_id": team,
            "team_name": team_names[team],
            "all_arrivals": len(rr),
            "penalty_anchors": sum(r["penalty_anchor"] for r in rr),
            "all_k3_arrivals": sum(r["style_group"] in ("C0", "C1", "C2") for r in rr),
            "unassigned_and_single_branches": sum(
                r["style_group"] not in ("C0", "C1", "C2") for r in rr
            ),
            "unknown_first_shot": sum(not r["first_shot_assessable"] for r in rr),
        }
    )
for eid, c in contexts.items():
    o = outcome[eid]
    assert o["first_shot_assessable"] and not o["penalty_anchor"]
    rows.append(
        {
            "episode_id": eid,
            "match_id": o["match_id"],
            "squad_id": o["squad_id"],
            "style": o["style_group"],
            **c,
            "n": 1,
            "shot": int(o["first_shot_np"]),
            "npxg": o["first_shot_npxg"],
            "goal": int(o["first_shot_np_goal"]),
        }
    )
assert len(rows) == 14112
assert sum(r["all_arrivals"] for r in coverage) == 23102
csvsave("overall_denominator_coverage.csv", coverage)
with gzip.open(OUT / "context_outcome_ledger.jsonl.gz", "wt") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
matches = sorted({r["match_id"] for r in rows})
midx = {m: i for i, m in enumerate(matches)}
tidx = {t: i for i, t in enumerate(team_ids)}
rng = np.random.default_rng(protocol["bootstrap_seed"])
boot = np.array(
    [
        np.bincount(rng.integers(0, len(matches), len(matches)), minlength=len(matches))
        for _ in range(300)
    ],
    dtype=float,
)
np.savez_compressed(OUT / "bootstrap_match_counts.npz", match_ids=np.array(matches), counts=boot)


def metrics(target, reference):
    n = target[:, 0].sum()
    ns = target[:, 1].sum()
    xg = target[:, 2].sum()
    if n <= 0:
        return None
    if np.any(reference[:, 0] <= 0):
        return None
    expected_shot = (target[:, 0] * reference[:, 1] / reference[:, 0]).sum()
    expected_xg = (target[:, 0] * reference[:, 2] / reference[:, 0]).sum()
    sr = ns / n
    er = expected_shot / n
    y = xg / n
    ey = expected_xg / n
    q = xg / ns if ns else None
    eq = expected_xg / expected_shot if expected_shot else None
    ans = {
        "matched_arrivals": float(n),
        "observed_first_shots": float(ns),
        "observed_first_npxg": float(xg),
        "observed_first_shot_rate": float(sr),
        "benchmark_first_shot_rate": float(er),
        "shot_rate_delta_pp": float((sr - er) * 100),
        "observed_first_npxg_per100": float(y * 100),
        "benchmark_first_npxg_per100": float(ey * 100),
        "first_npxg_per100_delta": float((y - ey) * 100),
        "observed_mean_npxg_per_shot": q,
        "benchmark_mean_npxg_per_shot": eq,
        "quality_delta": None if q is None or eq is None else float(q - eq),
    }
    if q is not None and eq is not None:
        ans["shot_frequency_component_per100"] = float(100 * (sr - er) * (q + eq) / 2)
        ans["shot_quality_component_per100"] = float(100 * (q - eq) * (sr + er) / 2)
        assert (
            abs(
                ans["shot_frequency_component_per100"]
                + ans["shot_quality_component_per100"]
                - ans["first_npxg_per100_delta"]
            )
            < 1e-9
        )
    return ans


def interval(draws, key):
    vals = [d[key] for d in draws if d is not None and d.get(key) is not None]
    return {
        "valid": len(vals),
        "lower": float(np.quantile(vals, 0.025)) if vals else None,
        "upper": float(np.quantile(vals, 0.975)) if vals else None,
    }


summary = []
cell_table = []
phase_table = []
support_ledger = []
for branch in protocol["sensitivity"]:
    branch_name = branch["name"]
    fields = branch["fields"]
    threshold = branch["min_reference_arrivals"]
    for style in ("C0", "C1", "C2"):
        sr = [r for r in rows if r["style"] == style]
        keys = sorted({tuple(r[f] for f in fields) for r in sr})
        ci = {c: i for i, c in enumerate(keys)}
        mat = np.zeros((len(matches), len(team_ids), len(keys), 4), float)
        cell_match = defaultdict(set)
        cell_team = defaultdict(set)
        for r in sr:
            k = ci[tuple(r[f] for f in fields)]
            t = tidx[r["squad_id"]]
            m = midx[r["match_id"]]
            mat[m, t, k] += [1, r["shot"], r["npxg"], r["goal"]]
            cell_match[(t, k)].add(r["match_id"])
            cell_team[k].add(t)
        total = mat.sum(0)
        league = total.sum(0)
        # Matrix multiplication reuses the identical match draws for every evaluated team.
        boot_total = (boot @ mat.reshape(len(matches), -1)).reshape(
            300, len(team_ids), len(keys), 4
        )
        boot_league = boot_total.sum(1)
        for t, team in enumerate(team_ids):
            target = total[t]
            ref = league - target
            ownn = target[:, 0].sum()
            nmatch = np.array(
                [
                    len(
                        set().union(
                            *(cell_match[(tt, k)] for tt in range(len(team_ids)) if tt != t)
                        )
                    )
                    for k in range(len(keys))
                ]
            )
            nteam = np.array([len(cell_team[k] - {t}) for k in range(len(keys))])
            supported = (ref[:, 0] >= threshold) & (nmatch >= 8) & (nteam >= 4)
            active = supported & (target[:, 0] > 0)
            m = metrics(target[active], ref[active]) if active.any() else None
            support_fraction = float(target[active, 0].sum() / ownn) if ownn else 0
            flag = (
                "NO_SUPPORT"
                if m is None
                else (
                    "COVERAGE_AT_LEAST80_PERCENT"
                    if support_fraction >= 0.8 and m["matched_arrivals"] >= 50
                    else "COVERAGE_LIMITED"
                )
            )
            rec = {
                "branch": branch_name,
                "squad_id": team,
                "team_name": team_names[team],
                "style": style,
                "all_style_arrivals": int(ownn),
                "supported_context_cells": int(active.sum()),
                "all_target_context_cells": int((target[:, 0] > 0).sum()),
                "supported_fraction": support_fraction,
                "unsupported_arrivals": int(target[~supported, 0].sum()),
                "support_status": flag,
                "min_reference_arrivals_in_used_cell": int(ref[active, 0].min())
                if active.any()
                else None,
                "min_reference_matches_in_used_cell": int(nmatch[active].min())
                if active.any()
                else None,
                "min_reference_teams_in_used_cell": int(nteam[active].min())
                if active.any()
                else None,
                **(m or {}),
            }
            draws = (
                [
                    metrics(boot_total[b, t, active], (boot_league[b] - boot_total[b, t])[active])
                    for b in range(300)
                ]
                if active.any()
                else []
            )
            for key in ("shot_rate_delta_pp", "first_npxg_per100_delta", "quality_delta"):
                iv = interval(draws, key)
                rec[key + "_ci_low"] = iv["lower"]
                rec[key + "_ci_high"] = iv["upper"]
                rec[key + "_boot_valid"] = iv["valid"]
            summary.append(rec)
            if branch_name != "primary":
                continue
            for k in np.flatnonzero(target[:, 0] > 0):
                cm = metrics(target[k : k + 1], ref[k : k + 1]) if supported[k] else None
                cell_table.append(
                    {
                        "squad_id": team,
                        "team_name": team_names[team],
                        "style": style,
                        **dict(zip(fields, keys[k])),
                        "target_arrivals": int(target[k, 0]),
                        "reference_arrivals": int(ref[k, 0]),
                        "reference_matches": int(nmatch[k]),
                        "reference_teams": int(nteam[k]),
                        "supported": bool(supported[k]),
                        **(cm or {}),
                    }
                )
            for phase in ("IN_POSSESSION", "ATTACKING_TRANSITION", "SECOND_BALL"):
                pm = np.array([c[fields.index("phase")] == phase for c in keys])
                pa = active & pm
                denom = target[pm, 0].sum()
                mm = metrics(target[pa], ref[pa]) if pa.any() else None
                dd = (
                    [
                        metrics(boot_total[b, t, pa], (boot_league[b] - boot_total[b, t])[pa])
                        for b in range(300)
                    ]
                    if pa.any()
                    else []
                )
                pr = {
                    "squad_id": team,
                    "team_name": team_names[team],
                    "style": style,
                    "phase": phase,
                    "all_phase_arrivals": int(denom),
                    "supported_fraction": float(target[pa, 0].sum() / denom) if denom else None,
                    "support_status": "NO_SUPPORT"
                    if mm is None
                    else ("ADEQUATE_N" if mm["matched_arrivals"] >= 30 else "SMALL_TARGET"),
                    **(mm or {}),
                }
                for key in ("shot_rate_delta_pp", "first_npxg_per100_delta", "quality_delta"):
                    iv = interval(dd, key)
                    pr[key + "_ci_low"] = iv["lower"]
                    pr[key + "_ci_high"] = iv["upper"]
                    pr[key + "_boot_valid"] = iv["valid"]
                phase_table.append(pr)
            for r in sr:
                if r["squad_id"] != team:
                    continue
                k = ci[tuple(r[f] for f in fields)]
                support_ledger.append(
                    {
                        "episode_id": r["episode_id"],
                        "squad_id": team,
                        "style": style,
                        "context": dict(zip(fields, keys[k])),
                        "supported": bool(supported[k]),
                        "reference_arrivals": int(ref[k, 0]),
                        "reference_matches": int(nmatch[k]),
                        "reference_teams": int(nteam[k]),
                    }
                )
        print(branch_name, style, "done", flush=True)

save("all18_style_context_benchmarks.json", summary)
csvsave("all18_style_context_benchmarks.csv", summary)
save("all18_style_phase_benchmarks.json", phase_table)
csvsave("all18_style_phase_benchmarks.csv", phase_table)
csvsave("all18_full_context_cells.csv", cell_table)
with gzip.open(OUT / "primary_support_ledger.jsonl.gz", "wt") as f:
    for r in support_ledger:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
audit = {
    "all_assigned_windows": len(rows),
    "original_all_arrivals": 23102,
    "coverage_conserved": sum(r["all_arrivals"] for r in coverage) == 23102,
    "all54_primary_rows": sum(r["branch"] == "primary" for r in summary),
    "all162_phase_rows": len(phase_table),
    "all3_branches_rows": len(summary),
    "own_team_excluded_from_reference": True,
    "matched_outcomes_and_benchmark_same_target_denominator": True,
    "primary_support_ledger_rows": len(support_ledger),
    "bootstrap_draws": 300,
    "all18_primary_support_status": dict(
        Counter(r["support_status"] for r in summary if r["branch"] == "primary")
    ),
    "sources": {
        (p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.name):
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            args.assignments,
            P / "preprocessing_v1/episode_first_ft.jsonl.gz",
            args.style_outcomes,
        ]
    },
}
save("audit.json", audit)
print(json.dumps(audit, ensure_ascii=False, indent=2))
for r in summary:
    if r["branch"] == "primary" and r["squad_id"] in (41, 432):
        print(json.dumps(r, ensure_ascii=False))
