# Resolve portable paths before importing local analysis modules.
# ruff: noqa: E402
#!/usr/bin/env python3
"""Compare observed passing networks and ball geometry in 15-minute team windows.

The saved protocol sets the units, two axes and chronological split. All raw
fixtures are from the historical development period. Run with --audit to check
published ledgers and totals, or --out DIR for a portable independent rerun.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import statistics as st
import sys

sys.dont_write_bytecode = True
import numpy as np
from scipy.stats import rankdata
from style_feature_feasibility import (
    BASE,
    DATA,
    OPEN_PHASES,
    TEAM_RECEPTION,
    csv_output,
    directed_network,
    load,
    regulated_time,
    replay_status,
)

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "results/final_upgrade/team_windows"
FEAS = ROOT / "results/final_upgrade/style_feasibility/development_team_15minute_networks.csv.gz"
META = BASE / "outputs/state_v0_1/match_state_audit.json"
AXES = ("connectivity_axis", "geography_axis")
STATES = ("trailing", "level", "leading")
QUADRANTS = (
    "high_conn_high_lateral",
    "high_conn_low_lateral",
    "low_conn_high_lateral",
    "low_conn_low_lateral",
)
MAX_GAP = 90
BOOTSTRAPS = 999


def write_table(p, rows):
    with p.open("w", encoding="utf-8", newline="") as output:
        table = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def write_json(p, d):
    p.write_text(
        json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def version_hash(p):
    with p.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def mean(xs):
    xs = list(xs)
    return st.mean(xs) if xs else None


def divide(a, b):
    return a / b if b else None


def rho(x, y):
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def summarize_block(passes):
    edges = Counter((p[0], p[1]) for p in passes)
    network = directed_network(edges)
    valid = [p for p in passes if p[2] is not None]
    side = [abs(p[5] - p[3]) for p in valid]
    locations = [y for p in valid for y in (p[3], p[5])]
    if len(valid) != len(passes):
        return None
    q10, q90 = np.quantile(locations, [0.1, 0.9])
    return dict(
        connectivity_axis=network["directed_cc"],
        geography_axis=mean(side),
        conditional_recipient_entropy=network["receiver_entropy_bits"],
        middle_80pct_lateral_span_m=float(q90 - q10),
        mean_net_forward_m=mean(p[4] - p[2] for p in valid),
    )


def fixed_pass_axes(passes, n):
    """Consecutive confirmed edges in three locations, gaps in regulation time allowed."""
    if len(passes) < n:
        return {}, {}, {}
    last = len(passes) - n
    indices = sorted({0, last // 2, last})
    blocks = [summarize_block(passes[i : i + n]) for i in indices]
    if any(b is None for b in blocks):
        return {"axis_issue": "missing_coordinates"}, {}, {}
    stats = {
        key: (mean(b[key] for b in blocks) if all(b[key] is not None for b in blocks) else None)
        for key in blocks[0]
    }
    stats["axis_issue"] = None if stats["connectivity_axis"] is not None else "undefined_network"
    return stats, blocks[0], blocks[-1]


def window_state(team, opp, period, i, changes, intervals, subs):
    start = (period - 1) * 10000 + i * 900
    stop = start + 900
    before = [r for r in changes if r[0] < start]
    inside = [r for r in changes if start <= r[0] < stop]
    score = Counter(r[2] for r in before if r[1] == "score")
    reds = Counter(r[2] for r in before if r[1] == "red")
    goals_inside = [r for r in inside if r[1] == "score"]
    unknown = any(
        q["start_raw_time"] < stop and (q["end_raw_time"] is None or q["end_raw_time"] >= start)
        for q in intervals
    )
    diff = score[team] - score[opp]
    return {
        "score_at_start_own": score[team],
        "score_at_start_against": score[opp],
        "score_state": "trailing" if diff < 0 else "leading" if diff > 0 else "level",
        "goals_in_window": len(goals_inside),
        "known_11v11_throughout": int(
            not unknown and not reds and all(r[1] != "red" for r in inside)
        ),
        "manpower_interval_unknown": int(unknown),
        "substitutes_entering_for_team": sum(start <= t < stop and s == team for t, s in subs),
        "substitutes_entering_for_opponent": sum(start <= t < stop and s == opp for t, s in subs),
    }


def match_inputs(fixture, previous, match_state, unknown, split_name, names):
    mid = fixture["id"]
    teams = [fixture["homeSquadId"], fixture["awaySquadId"]]
    epath, lpath = DATA / f"events/events_{mid}.json", DATA / f"lineups/lineups_{mid}.json"
    events = load(epath)
    lineups = load(lpath)
    groups = defaultdict(list)
    changes = []
    attempts, missing, spill = Counter(), Counter(), Counter()
    for e in events:
        action, t, i, s = e["actionType"], regulated_time(e), e["index"], e["squadId"]
        if action in ("GOAL", "OWN_GOAL", "RED_CARD"):
            assert s in teams
            who = teams[1 - teams.index(s)] if action == "OWN_GOAL" else s
            changes.append(
                (e["gameTime"]["gameTimeInSec"], "red" if action == "RED_CARD" else "score", who)
            )
        if action != "PASS" or e["phase"] not in OPEN_PHASES or t >= 2700:
            continue
        phase_key = s, e["periodId"], int(t // 900)
        attempts[phase_key] += 1
        receiver = events[i + 1] if i + 1 < len(events) else None
        status = replay_status(e, receiver)
        if status.startswith(("UNKNOWN", "CONFLICT")):
            missing[phase_key] += 1
        if status != TEAM_RECEPTION:
            continue
        if regulated_time(receiver) >= (phase_key[2] + 1) * 900:
            spill[phase_key] += 1
            continue
        start, end = [(e[k] or {}).get("adjCoordinates") or {} for k in ("start", "end")]
        xy = (start.get("x"), start.get("y"), end.get("x"), end.get("y"))
        if None in xy:
            xy = (None,) * 4
        groups[phase_key].append((e["player"]["id"], receiver["player"]["id"], *xy, e["id"]))
    for cutoff, expected in [(10000, "half_time_score"), (float("inf"), "full_time_score")]:
        observed = Counter(t for tm, tag, t in changes if tm < cutoff and tag == "score")
        assert [observed[s] for s in teams] == match_state[expected], (mid, expected)
    all_reds = Counter(t for _, tag, t in changes if tag == "red")
    assert [all_reds[s] for s in teams] == [
        match_state["home_red_cards"],
        match_state["away_red_cards"],
    ]
    subs = [
        (v["gameTime"]["gameTimeInSec"], side["id"])
        for side in [lineups["squadHome"], lineups["squadAway"]]
        for v in side["substitutions"]
        if v["fromPosition"] == "BANK" and v["toPosition"] != "BANK"
    ]
    result = []
    for s, opp in [(teams[0], teams[1]), (teams[1], teams[0])]:
        for period in (1, 2):
            for i in range(3):
                key = (s, period, i)
                orig = previous[mid, s, period, i * 15]
                passes = groups[key]
                assert len(passes) == int(orig["strict_edges"]) and attempts[key] == int(
                    orig["attempted_open_phase_passes"]
                )
                assert missing[key] == int(orig["unknown_or_conflict"]) and spill[key] == int(
                    orig["strict_receipts_across_window_end"]
                )
                p20, first, last = fixed_pass_axes(passes, 20)
                p30, _, _ = fixed_pass_axes(passes, 30)
                gap = float(orig["gap_seconds"])
                flags = []
                if len(passes) < 20:
                    flags.append("under_20_confirmed")
                if p20.get("axis_issue"):
                    flags.append(p20["axis_issue"])
                if gap > MAX_GAP:
                    flags.append("recording_gap_above_90s")
                geo_all = mean(abs(p[5] - p[3]) for p in passes if p[2] is not None)
                r = {
                    "match_id": mid,
                    "squad_id": s,
                    "period_id": period,
                    "start_minute_in_half": i * 15,
                    "club": names[s],
                    "opponent_id": opp,
                    "is_home": int(s == teams[0]),
                    "scheduled_kickoff_utc": fixture["scheduledDate"],
                    "split": split_name,
                    "attempted_open_play_passes": attempts[key],
                    "strict_edges": len(passes),
                    "unknown_or_conflict": missing[key],
                    "strict_receipts_across_boundary": spill[key],
                    "no_video_seconds": gap,
                    "eligible": int(not flags),
                    "exclusion_reasons": "|".join(flags),
                    **window_state(s, opp, period, i, changes, unknown, subs),
                    "first_confirmed_pass_id": passes[0][-1] if passes else None,
                    "last_confirmed_pass_id": passes[-1][-1] if passes else None,
                    "all_passes_directed_cc": float(orig["directed_cc"])
                    if orig["directed_cc"]
                    else None,
                    "all_passes_mean_lateral_m": geo_all,
                }
                for feature in (
                    *AXES,
                    "conditional_recipient_entropy",
                    "middle_80pct_lateral_span_m",
                    "mean_net_forward_m",
                ):
                    r[feature] = p20.get(feature)
                for feature in AXES:
                    r[feature + "_30"] = p30.get(feature)
                    r[feature + "_first_20"] = first.get(feature)
                    r[feature + "_last_20"] = last.get(feature)
                result.append(r)
    return result, [(mid, version_hash(epath), version_hash(lpath))]


def quadrant(r, cuts):
    labels = ["high" if r[k] >= cuts[k] else "low" for k in AXES]
    return labels[0] + "_conn_" + labels[1] + "_lateral"


def profiles(subsets, club_names):
    output = []
    for population, subset in subsets.items():
        for sid, club in club_names.items():
            rr = [r for r in subset if r["squad_id"] == sid]
            keep = [r for r in rr if r["eligible"]]
            counts = Counter(r["quadrant"] for r in keep)
            matches = {r["match_id"] for r in keep}
            record = {
                "scope": population,
                "squad_id": sid,
                "club": club,
                "windows": len(rr),
                "eligible_windows": len(keep),
                "matches_with_windows": len({r["match_id"] for r in rr}),
                "eligible_matches": len(matches),
                "coverage": divide(len(keep), len(rr)),
                "strict_passes": sum(r["strict_edges"] for r in rr),
                "attempted_passes": sum(r["attempted_open_play_passes"] for r in rr),
                **{k: mean(r[k] for r in keep) for k in AXES},
            }
            for name in QUADRANTS:
                record[name + "_count"] = counts[name]
                record[name + "_share"] = divide(counts[name], len(keep))
            output.append(record)
    return output


def paired_rank(rows, ids, side_by_side, name, rng):
    """Sample fixtures with replacement. For chronological groups resample each separately."""
    match_ids = sorted({r["match_id"] for r in rows})
    mi = {v: i for i, v in enumerate(match_ids)}
    ti = {v: i for i, v in enumerate(ids)}
    data = np.zeros((len(match_ids), len(ids), 2, 3))
    for r in rows:
        if r["eligible"]:
            group = side_by_side(r)
            idx = mi[r["match_id"]], ti[r["squad_id"]], group
            data[idx] += [1, r[AXES[0]], r[AXES[1]]]
    split = [[mi[m] for m in match_ids if data[mi[m], :, i].sum(axis=(0,))[0] > 0] for i in (0, 1)]
    if name == "early_later":
        assert not set(split[0]).intersection(split[1]) and set(split[0]) | set(split[1]) == set(
            mi.values()
        )

    def both(matrix):
        totals = matrix.sum(axis=0)
        if (totals[:, :, 0] == 0).any():
            return None, None
        club_means = totals[:, :, 1:] / totals[:, :, 0, None]
        return tuple(rho(club_means[:, 0, j], club_means[:, 1, j]) for j in range(2))

    estimates = both(data)
    dist = [[], []]
    for _ in range(BOOTSTRAPS):
        if name == "early_later":
            choice = np.concatenate([rng.choice(pool, len(pool), replace=True) for pool in split])
        else:
            choice = rng.integers(0, len(match_ids), size=len(match_ids))
        stats = both(data[choice])
        for i, x in enumerate(stats):
            if x is not None:
                dist[i].append(x)
    return {
        k: {
            "club_rank_spearman": v,
            "whole_match_bootstrap_95": list(map(float, np.quantile(ds, [0.025, 0.975]))),
            "replicates_with_all_18_clubs_on_both_sides": len(ds),
        }
        for k, v, ds in zip(AXES, estimates, dist)
    }


def volume_sensitivity(rows, club_names):
    common = [
        r
        for r in rows
        if r["eligible"]
        and r["connectivity_axis_30"] is not None
        and r["geography_axis_30"] is not None
    ]
    no_overlap = [r for r in common if r["strict_edges"] >= 40]
    output = []
    for axis, unadjusted in zip(AXES, ["all_passes_directed_cc", "all_passes_mean_lateral_m"]):
        for comparison, fit, check, cohort in [
            ("20_vs_30", axis, axis + "_30", common),
            ("20_vs_full_window", axis, unadjusted, common),
            ("first_vs_last_nonoverlapping_20", axis + "_first_20", axis + "_last_20", no_overlap),
        ]:
            clubs = sorted(club_names)
            x = [r[fit] for r in cohort]
            y = [r[check] for r in cohort]

            def by_team(k):
                return [mean(r[k] for r in cohort if r["squad_id"] == club) for club in clubs]

            output.append(
                {
                    "axis": axis,
                    "comparison": comparison,
                    "common_windows": len(cohort),
                    "matches": len({r["match_id"] for r in cohort}),
                    "window_spearman": rho(x, y),
                    "club_mean_spearman": rho(by_team(fit), by_team(check)),
                    "first_mean": mean(x),
                    "second_mean": mean(y),
                    "first_vs_window_pass_count_spearman": rho(
                        x, [r["strict_edges"] for r in cohort]
                    ),
                    "second_vs_window_pass_count_spearman": rho(
                        y, [r["strict_edges"] for r in cohort]
                    ),
                }
            )
    return output


def context_results(rows, ids):
    stable = [r for r in rows if r["goals_in_window"] == 0 and r["known_11v11_throughout"]]
    weight_counts = Counter(
        r["score_state"] for r in stable if r["eligible"] and r["split"] == "calibration"
    )
    weights = {s: weight_counts[s] / sum(weight_counts.values()) for s in STATES}
    by_team = {}
    for sid in ids:
        categories = {
            s: [
                r
                for r in stable
                if r["eligible"] and r["squad_id"] == sid and r["score_state"] == s
            ]
            for s in STATES
        }
        summary = {
            "squad_id": sid,
            "eligible_windows_per_state": {s: len(group) for s, group in categories.items()},
            "eligible_matches_per_state": {
                s: len({r["match_id"] for r in group}) for s, group in categories.items()
            },
        }
        enough = all(
            len(group) >= 3 and len({r["match_id"] for r in group}) >= 2
            for group in categories.values()
        )
        summary["all_states_supported"] = enough
        for k in AXES:
            summary[k] = (
                sum(weights[s] * mean(r[k] for r in group) for s, group in categories.items())
                if enough
                else None
            )
        by_team[sid] = summary
    return stable, weights, by_team


def audit(directory):
    summary = load(directory / "summary.json")
    with gzip.open(directory / "windows.csv.gz", "rt", newline="") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 2592 and len(
        {(r["match_id"], r["squad_id"], r["period_id"], r["start_minute_in_half"]) for r in rows}
    ) == len(rows)

    def key(r):
        return (r["scope"], r["squad_id"])

    with (directory / "club_profiles.csv").open(newline="") as f:
        clubs = {key(r): r for r in csv.DictReader(f)}
    cuts = summary["thresholds_from_first_162_fixtures"]
    for k in AXES:
        calibration = [
            float(r[k]) for r in rows if r["split"] == "calibration" and r["eligible"] == "1"
        ]
        assert abs(st.median(calibration) - cuts[k]) < 1e-10
    for r in rows:
        if r["eligible"] == "1":
            assert (
                not r["exclusion_reasons"]
                and int(r["strict_edges"]) >= 20
                and float(r["no_video_seconds"]) <= 90
            )
            assert quadrant({k: float(r[k]) for k in AXES}, cuts) == r["quadrant"]
        else:
            assert r["quadrant"] == "unclassified" and r["exclusion_reasons"]
    assert len(clubs) == 5 * 18 and len(rows) == sum(
        int(c["windows"]) for c in clubs.values() if c["scope"] == "all_development"
    )
    for (scope, sid), c in clubs.items():
        if scope == "all_development":
            eligible = [r for r in rows if r["squad_id"] == sid and r["eligible"] == "1"]
            assert len(eligible) == int(c["eligible_windows"]) and all(
                abs(mean(float(r[k]) for r in eligible) - float(c[k])) < 1e-10 for k in AXES
            )
            assert sum(int(c[label + "_count"]) for label in QUADRANTS) == len(eligible)
    errors = [p for p, h in summary["output_sha256"].items() if version_hash(directory / p) != h]
    assert not errors, errors
    return {
        "status": "PASS",
        "windows": len(rows),
        "eligible": sum(r["eligible"] == "1" for r in rows),
        "clubs": len({r["squad_id"] for r in rows}),
    }


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(FEAS, "rt", newline="") as source:
        previous = {
            (
                int(r["match_id"]),
                int(r["squad_id"]),
                int(r["period"]),
                int(r["start_minute_in_half"]),
            ): r
            for r in csv.DictReader(source)
        }
    assert len(previous) == 2592
    split = load(BASE / "configs/match_split_v1.json")
    ids = set(split["development"]["match_ids"])
    fixtures = sorted(
        [m for m in load(DATA / "matches/matches_743.json") if m["id"] in ids],
        key=lambda m: (m["scheduledDate"], m["id"]),
    )
    assert len(fixtures) == 216 and ids.isdisjoint(split["validation"]["match_ids"])
    state = load(META)
    match_states = {r["match_id"]: r for r in state["match_rows"]}
    intervals = defaultdict(list)
    for r in state["unknown_manpower_intervals"]:
        intervals[r["match_id"]].append(r)
    names = {r["id"]: r["name"] for r in load(DATA / "squads/squads_743.json")}
    teams = {v for f in fixtures for v in [f["homeSquadId"], f["awaySquadId"]]}
    names = {t: names[t] for t in sorted(teams)}
    rows, sources = [], []
    for index, f in enumerate(fixtures):
        mid = f["id"]
        match_rows, digests = match_inputs(
            f,
            previous,
            match_states[mid],
            intervals[mid],
            "calibration" if index < 162 else "later_development",
            names,
        )
        rows.extend(match_rows)
        sources.extend(digests)
    cuts = {
        k: st.median(r[k] for r in rows if r["eligible"] and r["split"] == "calibration")
        for k in AXES
    }
    for r in rows:
        for k in AXES:
            r[k + "_band"] = ("high" if r[k] >= cuts[k] else "low") if r["eligible"] else ""
        r["quadrant"] = quadrant(r, cuts) if r["eligible"] else "unclassified"
    subs = {
        "all_development": rows,
        "calibration": [r for r in rows if r["split"] == "calibration"],
        "later_development": [r for r in rows if r["split"] == "later_development"],
        "first_half": [r for r in rows if r["period_id"] == 1],
        "second_half": [r for r in rows if r["period_id"] == 2],
    }
    clubs = profiles(subs, names)
    stable, weights, adjusted = context_results(rows, names)
    states = profiles({s: [r for r in stable if r["score_state"] == s] for s in STATES}, names)
    for r in clubs:
        for k in AXES:
            r[k + "_standardised_state_mix"] = (
                adjusted[r["squad_id"]][k] if r["scope"] == "all_development" else None
            )
    volume = volume_sensitivity(rows, names)
    rng = np.random.default_rng(20261127)
    stability = {
        "early_later": paired_rank(
            rows,
            sorted(teams),
            lambda r: int(r["split"] == "later_development"),
            "early_later",
            rng,
        ),
        "first_second_half": paired_rank(
            rows, sorted(teams), lambda r: r["period_id"] - 1, "first_second_half", rng
        ),
        "reference_game_state_weights": weights,
        "standardisation_support_minimum": "All three states, >=3 eligible windows in >=2 matches per team/state.",
        "team_context_support": list(adjusted.values()),
        "bootstrap_design": f"{BOOTSTRAPS} fixture draws with replacement per run, retaining both teams and both halves. Chronological strata sampled separately. Rank uncertainty within this one schedule is conditional on measurable windows.",
    }
    club_summary = {r["squad_id"]: r for r in clubs if r["scope"] == "all_development"}
    standard_clubs = [s for s, t in adjusted.items() if t["all_states_supported"]]
    no_subs = [
        r
        for r in stable
        if r["eligible"]
        and r["substitutes_entering_for_team"] + r["substitutes_entering_for_opponent"] == 0
    ]
    stability["state_sensitivity"] = {
        "all_states_supported_clubs": len(standard_clubs),
        "stable_known_11v11_windows": len(stable),
        "stable_11v11_no_substitution_eligible_windows": len(no_subs),
        "rank_comparison": {
            k: {
                "full_vs_state_standardised_club_spearman": rho(
                    [club_summary[s][k] for s in standard_clubs],
                    [adjusted[s][k] for s in standard_clubs],
                ),
                "full_vs_stable_no_substitutions_club_spearman": rho(
                    [club_summary[s][k] for s in names],
                    [mean(r[k] for r in no_subs if r["squad_id"] == s) for s in names],
                ),
            }
            for k in AXES
        },
    }
    csv_output(out / "windows.csv.gz", rows)
    write_table(out / "club_profiles.csv", clubs)
    write_table(out / "state_profiles.csv", states)
    write_table(out / "volume_sensitivity.csv", volume)
    write_json(out / "stability.json", stability)
    protocol = load(DEST / "protocol.json")
    if out.resolve() != DEST.resolve():
        write_json(out / "protocol.json", protocol)
    summary = {
        "population": "All 216 historical development matches of this season; no later-season raw match read.",
        "phase_definitions": sorted(OPEN_PHASES),
        "split": {
            s: {
                "matches": len({r["match_id"] for r in rr}),
                "windows": len(rr),
                "eligible": sum(r["eligible"] for r in rr),
                "first_kickoff": min(r["scheduled_kickoff_utc"] for r in rr),
                "last_kickoff": max(r["scheduled_kickoff_utc"] for r in rr),
            }
            for s, rr in subs.items()
            if s in ("calibration", "later_development")
        },
        "thresholds_from_first_162_fixtures": cuts,
        "total_windows": len(rows),
        "eligible_windows": sum(r["eligible"] for r in rows),
        "all_18_clubs": len(names),
        "quadrants": dict(Counter(r["quadrant"] for r in rows)),
        "exclusion_reason_combinations": dict(
            Counter(r["exclusion_reasons"] for r in rows if not r["eligible"])
        ),
        "club_eligibility_range": [
            min(c["coverage"] for c in club_summary.values()),
            max(c["coverage"] for c in club_summary.values()),
        ],
        "conditional_entropy_measurable_main_windows": sum(
            r["conditional_recipient_entropy"] is not None and r["eligible"] for r in rows
        ),
        "raw_event_and_lineup_sha256_digest": hashlib.sha256(
            json.dumps(sources).encode()
        ).hexdigest(),
        "original_windows_input_sha256": version_hash(FEAS),
        "verified_checks": "All 2,592 bin denominators and strict receipts matched the previous independent feasibility ledger. Scores were reconciled to each halftime and final score, dismissals to the source audit.",
        "output_sha256": {
            file: version_hash(out / file)
            for file in [
                "windows.csv.gz",
                "club_profiles.csv",
                "state_profiles.csv",
                "volume_sensitivity.csv",
                "stability.json",
            ]
        },
    }
    write_json(out / "summary.json", summary)
    return audit(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(args.out) if args.audit else run(args.out), ensure_ascii=False))
