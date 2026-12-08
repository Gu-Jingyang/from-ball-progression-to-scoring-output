#!/usr/bin/env python3
"""Join an entry, its contemporaneous 15-minute team context, four pre-shot actions and its first shot.

Run from any directory with --out DIR for a separate rebuild or --audit to verify the saved tables.
The published sequence and window models are read as fixed inputs.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import combinations, product
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "code/runtime"
PIPE = RUNTIME / "Group/IMPECT_Project_实施"
RAW = RUNTIME / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"
RESULTS = ROOT / "results/final_upgrade"
DEST = RESULTS / "style_bridge"
SOURCES = {
    "split": PIPE / "configs/match_split_v1.json",
    "entries": PIPE / "outputs/preprocessing_v1/episode_first_ft.jsonl.gz",
    "shots": PIPE / "outputs/analysis_join_v0_1/shot_outcome.jsonl.gz",
    "outcomes": RUNTIME
    / "output/outcome_causal_audit_2026-11-26/style_preshot_v2_outcomes/style_outcome_episode_ledger.jsonl.gz",
    "windows": RESULTS / "team_windows/windows.csv.gz",
    "sequences": RESULTS / "sequence_process/episode_assignments.csv.gz",
    "examples": RESULTS / "sequence_process/examples.json",
}
QUADRANTS = (
    "high_conn_high_lateral",
    "high_conn_low_lateral",
    "low_conn_high_lateral",
    "low_conn_low_lateral",
)
WINDOW_STATES = (*QUADRANTS, "ineligible_regulation", "stoppage")
COMPONENTS = ("0", "1", "2")
GROUPS = (*COMPONENTS, "unassigned")
COHORTS = ("all_development", "fit", "assessment")
PROTOCOL = {
    "population": "One row per primary, main-observation-eligible first final-third entry in the 216 historical development fixtures. The preset first 162 / next 54 partition is checked by fixture across both inputs. The historical final 90 supply no observations or outcomes to this analysis.",
    "window": "Join by match, team, half and raw half-local entry time using [0,900), [900,1800), [1800,2700) seconds. Added time at or after 2700 seconds is its own category. A regulation window below its original eligibility threshold keeps its exclusion reason. The entire window contributes to triangle closure and lateral distance. These descriptors can include later passes and qualify as contemporaneous context for retrospective review.",
    "sequence": "Components 0–2 refer to the published four-action model, with maximum posterior assignments from the full prefix. Keep its original nonassignment reason. A 15-minute boundary can fall inside the prefix. The entry time sets the window for the whole record. The historical geometry K3 assignment is recorded separately.",
    "outcomes": "Primary denominator requires a complete observation, assessable first shot and a nonpenalty entry. Count the first nonpenalty shot and pre-shot xG (KPI 82) within the original episode, including shots at entry when no four-action prefix exists. All scored entries with a component have their first shot strictly after the fourth action in event order. A complete episode without a shot contributes zero. An observed shot followed by a recording interruption retains its observed xG but is outside the primary denominator. Missing follow-up without an observed shot retains a blank primary result.",
    "rates": "For each team/window category, component share among assigned entries uses only episodes with a four-action assignment. Overall share within window uses all entries in that category. First shots and first-shot NPxG per 100 both use the complete, assessable nonpenalty entry count. Mean xG per shot uses its observed nonpenalty first shots. A rate with a zero denominator is blank. Table cells for all 18 clubs include empty combinations.",
    "comparisons": "The 54 later development matches supply descriptive differences for every component pair among the four eligible window quadrants pooled. 1,999 paired bootstrap draws resample whole matches with both teams together, conditioning on fitted labels. Unadjusted, unweighted by club and without multiplicity correction. No label or example is chosen using xG. Selection for a four-action continuation changes the tactical population.",
    "window_mix": "In both temporal subsets, compare high and low sides of each published window axis among four-action assignments in eligible regulation windows. Report all three component shares and the high-minus-low percentage-point difference with 1,999 whole-match bootstrap resamples. Context and sequence share passes, so the overlap can contribute to association.",
    "cases": "Take all published assessment example IDs, selected by their respective component’s median assignment confidence. Verify their four events against the original positions, action families and clocks. Join the outcome only after selecting the cases.",
}


def csv_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def json_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def keyed(rows, key):
    out = {}
    for row in rows:
        identity = key(row)
        if identity in out:
            raise ValueError(f"Duplicate key {identity}")
        out[identity] = row
    return out


def as_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def write_csv(path, rows):
    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    if path.suffix == ".gz":
        with (
            path.open("wb") as file,
            gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as compressed,
        ):
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
                write(stream)
    else:
        with path.open("w", encoding="utf-8", newline="") as stream:
            write(stream)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def period_clock(event):
    return Decimal(str(event["gameTime"]["gameTimeInSec"])) - 10000 * (event["periodId"] - 1)


def time_bin(seconds):
    assert seconds >= 0
    return min(3, int(seconds // 900))


def slim_entry(row):
    return {
        k: row[k]
        for k in (
            "episode_id",
            "parent_id",
            "match_id",
            "squad_id",
            "period_id",
            "first_ft_event_id",
            "first_ft_index",
            "first_ft_strict_period_elapsed_s",
            "first_ft_anchor_action_type",
            "state_at_first_ft",
            "first_ft_observation_relation",
            "window_context_end_index",
            "window_end_reason",
        )
    }


def inputs():
    mids = json.loads(SOURCES["split"].read_text())["development"]["match_ids"]
    fixture = {mid: "fit" if i < 162 else "assessment" for i, mid in enumerate(mids)}
    assert len(fixture) == 216
    sequence = keyed(csv_rows(SOURCES["sequences"]), lambda r: r["episode_id"])
    windows = keyed(
        csv_rows(SOURCES["windows"]),
        lambda r: tuple(
            int(r[col]) for col in ("match_id", "squad_id", "period_id", "start_minute_in_half")
        ),
    )
    assert {key[0] for key in windows} == set(fixture) and len(windows) == len(fixture) * 12
    assert all(
        (r["split"], fixture[key[0]])
        in [("calibration", "fit"), ("later_development", "assessment")]
        for key, r in windows.items()
    )
    entries = keyed(
        (
            slim_entry(r)
            for r in json_rows(SOURCES["entries"])
            if r["match_id"] in fixture
            and r["split"] == "development"
            and r["header_variant"] == "primary"
            and r["main_observation_eligible"]
        ),
        lambda r: r["episode_id"],
    )
    outcomes = keyed(
        (r for r in json_rows(SOURCES["outcomes"]) if r["match_id"] in fixture),
        lambda r: r["episode_id"],
    )
    shots = keyed(
        (r for r in json_rows(SOURCES["shots"]) if r["match_id"] in fixture), lambda r: r["shot_id"]
    )
    assert set(entries) == set(sequence) == set(outcomes) and len(entries) == 16266
    assert len({r["parent_id"] for r in entries.values()}) == len(entries)
    examples = keyed(json.loads(SOURCES["examples"].read_text()), lambda r: r["episode_id"])
    assert len(examples) == 3 and set(examples) <= set(entries)
    return fixture, windows, entries, outcomes, sequence, shots, examples


def outcome_status(row):
    if row["penalty_anchor"]:
        return "penalty_at_entry"
    if not row["complete"]:
        return (
            "incomplete_first_np_shot_observed"
            if row["first_shot_np"]
            else "incomplete_first_shot_unknown"
        )
    if not row["first_shot_assessable"]:
        return "complete_first_shot_unknown"
    return "complete_first_np_shot" if row["first_shot_np"] else "complete_no_shot"


def mark(event):
    if event["actionType"] == "DRIBBLE":
        return "carry"
    assert event["actionType"] == "PASS"
    action = event["action"]
    if action == "LOW_PASS":
        return "ground_pass"
    if action in ("HIGH_CROSS", "LOW_CROSS"):
        return "cross"
    assert action in ("DIAGONAL_PASS", "CHIPPED_PASS", "SHORT_AERIAL_PASS", "HEADER"), action
    return "other_pass"


def event_excerpt(event):
    return {
        "id": event["id"],
        "index": event["index"],
        "player_id": (event["player"] or {}).get("id"),
        "time_seconds_in_half": float(period_clock(event)),
        "action_type": event["actionType"],
        "action": event["action"],
        "start_xy_metres": (event["start"] or {}).get("adjCoordinates"),
        "end_xy_metres": (event["end"] or {}).get("adjCoordinates"),
    }


def bridge_entry(ep, source, seq, window, club, by_id, by_index, shots, example):
    mid, sid, half = (ep[k] for k in ("match_id", "squad_id", "period_id"))
    anchor = by_index[ep["first_ft_index"]]
    assert (anchor["id"], anchor["squadId"], anchor["periodId"], anchor["actionType"]) == (
        ep["first_ft_event_id"],
        sid,
        half,
        ep["first_ft_anchor_action_type"],
    )
    clock = period_clock(anchor)
    assert (
        clock
        == Decimal(str(ep["first_ft_strict_period_elapsed_s"]))
        == Decimal(seq["anchor_seconds_in_half"])
    )
    assert (mid, sid, half) == tuple(int(seq[k]) for k in ("match_id", "squad_id", "period_id"))
    assert (mid, sid, ep["parent_id"], source["split"]) == (
        source["match_id"],
        source["squad_id"],
        source["parent_id"],
        "development",
    )
    bin_id = time_bin(clock)
    assert (bin_id == 3) == (window is None)
    state = ep["state_at_first_ft"]
    if window:
        assert (
            window["club"],
            int(window["opponent_id"]),
            int(window["start_minute_in_half"]),
        ) == (
            club,
            state["opponent_id"],
            bin_id * 15,
        )
    quadrant = "stoppage"
    if window is not None:
        quadrant = window["quadrant"] if window["eligible"] == "1" else "ineligible_regulation"
    assert quadrant in WINDOW_STATES
    ids = list(map(int, seq["action_ids"].split("|"))) if seq["action_ids"] else []
    assert len(ids) == int(seq["modelled_actions"]) == (4 if seq["status"] == "included" else 0)
    assert bool(ids) == (seq["component"] in COMPONENTS) == bool(seq["posterior_max"])
    actions = [by_id[i] for i in ids]
    if actions:
        assert all((a["squadId"], a["periodId"]) == (sid, half) for a in actions)
        assert all(
            b["index"] > a["index"] and period_clock(b) > period_clock(a)
            for a, b in zip(actions, actions[1:])
        )
        assert (
            anchor["index"]
            <= actions[0]["index"]
            <= actions[-1]["index"]
            <= ep["window_context_end_index"]
        )
        assert "|".join(map(mark, actions)) == seq["observed_mark_path"]
    shot = by_id[source["first_shot_id"]] if source["first_shot_id"] is not None else None
    status = outcome_status(source)
    primary = status in ("complete_no_shot", "complete_first_np_shot")
    assert primary == (
        source["complete"] and source["first_shot_assessable"] and not source["penalty_anchor"]
    )
    if shot:
        assert (shot["actionType"], shot["squadId"], shot["periodId"]) == ("SHOT", sid, half)
        assert anchor["index"] <= shot["index"] <= ep["window_context_end_index"] and (
            not actions or shot["index"] > actions[-1]["index"]
        )
        canonical = shots[shot["id"]]
        assert (canonical["match_id"], canonical["index"], canonical["is_penalty"]) == (
            mid,
            shot["index"],
            not source["first_shot_np"],
        )
        if source["first_shot_np"]:
            assert (
                canonical["xg_kpi_id"] == 82
                and canonical["xg_pre_shot"] == source["first_shot_npxg"]
            )
    else:
        assert source["first_shot_npxg"] == 0 and not source["first_shot_np"]
    hist = source["original_k3_label"]
    assert (hist in (0, 1, 2)) == (source["style_group"] in ("C0", "C1", "C2"))
    row = {
        "episode_id": ep["episode_id"],
        "parent_id": ep["parent_id"],
        "match_id": mid,
        "squad_id": sid,
        "club": club,
        "opponent_id": state["opponent_id"],
        "period_id": half,
        "development_split": seq["split"],
        "anchor_event_id": anchor["id"],
        "anchor_index": anchor["index"],
        "anchor_seconds_in_half": str(clock),
        "anchor_type": anchor["actionType"],
        "entry_score_state": state["score_state"],
        "entry_team_score": state["team_score"],
        "entry_opponent_score": state["opponent_score"],
        "entry_observation_relation": ep["first_ft_observation_relation"],
        "window_start_minute_in_half": bin_id * 15 if window else None,
        "window_context": quadrant,
        "window_exclusion_reason": window["exclusion_reasons"]
        if window
        else "after_45_minutes_in_half",
        "window_connectivity_axis": window["connectivity_axis"] if window else None,
        "window_mean_abs_lateral_m": window["geography_axis"] if window else None,
        "window_strict_edges": window["strict_edges"] if window else None,
        "window_score_state_at_start": window["score_state"] if window else None,
        "window_goals_during_bin": window["goals_in_window"] if window else None,
        "window_11v11_throughout": window["known_11v11_throughout"] if window else None,
        "sequence_status": seq["status"],
        "observed_preshot_actions": seq["observed_preshot_actions"],
        "sequence_component": seq["component"],
        "sequence_component_group": seq["component"] or "unassigned",
        "assignment_probability": seq["posterior_max"],
        "four_action_ids": seq["action_ids"],
        "mark_path": seq["observed_mark_path"],
        "fourth_action_leaves_anchor_bin": int(time_bin(period_clock(actions[-1])) != bin_id)
        if actions
        else None,
        "historical_k3_label": hist,
        "historical_style_status": source["original_style_status"],
        "historical_style_group": source["style_group"],
        "end_reason": ep["window_end_reason"],
        "complete": int(source["complete"]),
        "first_shot_assessable": int(source["first_shot_assessable"]),
        "penalty_at_entry": int(source["penalty_anchor"]),
        "outcome_status": status,
        "outcome_eligible": int(primary),
        "observed_first_shot_id": source["first_shot_id"],
        "observed_first_shot_index": shot["index"] if shot else None,
        "observed_first_shot_seconds_in_half": str(period_clock(shot)) if shot else None,
        "observed_first_np_shot_xg": source["first_shot_npxg"] if source["first_shot_np"] else None,
        "shot_at_anchor": int(shot["index"] == anchor["index"]) if shot else None,
        "shot_leaves_anchor_bin": int(time_bin(period_clock(shot)) != bin_id) if shot else None,
        "primary_first_np_shot": int(source["first_shot_np"]) if primary else None,
        "primary_first_npxg": source["first_shot_npxg"] if primary else None,
    }
    case = None
    if example:
        assert [a["id"] for a in actions] == list(map(int, example["action_ids"].split("|")))
        for event, xy, raw_clock in zip(
            actions, example["pitch_starts_xy_m"], example["raw_clocks"]
        ):
            pos = event["start"]["adjCoordinates"]
            assert [pos["x"], pos["y"]] == xy and event["gameTime"]["gameTimeInSec"] == raw_clock
        case = {
            "entry": row,
            "window": window,
            "anchor": event_excerpt(anchor),
            "four_actions": [event_excerpt(a) for a in actions],
            "first_shot": event_excerpt(shot) if shot else None,
            "last_covered_event": event_excerpt(by_index[ep["window_context_end_index"]]),
        }
    return row, case


def rate(a, b):
    return a / b if b else None


def statistics(rows):
    eligible = [r for r in rows if r["outcome_eligible"]]
    shots = sum(r["primary_first_np_shot"] for r in eligible)
    xg = math.fsum(r["primary_first_npxg"] for r in eligible)
    return {
        "entries": len(rows),
        "matches_with_entries": len({r["match_id"] for r in rows}),
        "assigned_entries": sum(r["sequence_component_group"] != "unassigned" for r in rows),
        "count_outcome_eligible": len(eligible),
        "matches_with_eligible_outcomes": len({r["match_id"] for r in eligible}),
        "complete_no_shot": len(eligible) - shots,
        "first_np_shots": shots,
        "first_npxg": round(xg, 8),
        "first_np_shots_per100_eligible": rate(100 * shots, len(eligible)),
        "first_npxg_per100_eligible": rate(100 * xg, len(eligible)),
        "mean_first_npxg_per_np_shot": rate(xg, shots),
    }


def tables(ledger, clubs):
    league, teams, marginals = [], [], []
    for cohort in COHORTS:
        pop = (
            ledger
            if cohort == "all_development"
            else [r for r in ledger if r["development_split"] == cohort]
        )
        byclub = defaultdict(list)
        for r in pop:
            byclub[r["squad_id"]].append(r)
        for sid, records in [(None, pop)] + [(k, byclub[k]) for k in sorted(clubs)]:
            dest = league if sid is None else teams
            cells = defaultdict(list)
            for r in records:
                cells[r["window_context"], r["sequence_component_group"]].append(r)
            scope = (
                {"cohort": cohort}
                if sid is None
                else {"cohort": cohort, "squad_id": sid, "club": clubs[sid]}
            )
            for quad in WINDOW_STATES:
                counts = {g: len(cells[quad, g]) for g in GROUPS}
                for g in GROUPS:
                    dest.append(
                        {
                            **scope,
                            "window_context": quad,
                            "sequence_component_group": g,
                            **statistics(cells[quad, g]),
                            "share_of_all_context_entries": rate(counts[g], sum(counts.values())),
                            "share_among_assigned_in_context": rate(
                                counts[g], sum(counts[c] for c in COMPONENTS)
                            )
                            if g != "unassigned"
                            else None,
                        }
                    )
        for population in ("all_entries", "eligible_regulation_windows"):
            group = (
                pop
                if population == "all_entries"
                else [r for r in pop if r["window_context"] in QUADRANTS]
            )
            for comp in ("all", *GROUPS):
                selected = (
                    group
                    if comp == "all"
                    else [r for r in group if r["sequence_component_group"] == comp]
                )
                marginals.append(
                    {
                        "cohort": cohort,
                        "window_population": population,
                        "sequence_component_group": comp,
                        **statistics(selected),
                    }
                )
    return league, teams, marginals


def bootstrap_contrasts(rows):
    later = [r for r in rows if r["development_split"] == "assessment"]
    mids = sorted({r["match_id"] for r in later})
    assert len(mids) == 54
    lookup = {mid: i for i, mid in enumerate(mids)}
    values = np.zeros((len(mids), len(COMPONENTS), 3))
    for r in later:
        if (
            r["window_context"] in QUADRANTS
            and r["sequence_component_group"] in COMPONENTS
            and r["outcome_eligible"]
        ):
            values[lookup[r["match_id"]], int(r["sequence_component"])] += [
                1,
                r["primary_first_np_shot"],
                r["primary_first_npxg"],
            ]
    rng = np.random.default_rng(27317)
    weights = rng.multinomial(len(mids), np.full(len(mids), 1 / len(mids)), size=1999)
    totals = np.concatenate([values.sum(0)[None], np.einsum("bi,icm->bcm", weights, values)])
    rates = {
        "first_np_shots_per100_eligible": 100 * totals[:, :, 1] / totals[:, :, 0],
        "first_npxg_per100_eligible": 100 * totals[:, :, 2] / totals[:, :, 0],
        "mean_first_npxg_per_np_shot": totals[:, :, 2] / totals[:, :, 1],
    }
    result = []
    for a, b in combinations(range(len(COMPONENTS)), 2):
        for metric, y in rates.items():
            diff = y[:, a] - y[:, b]
            assert np.isfinite(diff).all()
            low, high = np.quantile(diff[1:], [0.025, 0.975])
            result.append(
                {
                    "cohort": "assessment",
                    "window_population": "eligible_regulation_windows",
                    "component_a": a,
                    "component_b": b,
                    "metric": metric,
                    "a_minus_b": float(diff[0]),
                    "match_bootstrap_low95": float(low),
                    "match_bootstrap_high95": float(high),
                    "resamples": len(weights),
                }
            )
    return result


def window_component_mix(ledger):
    """Compare component shares at opposite ends of each original window axis."""
    output = []
    for split_number, split in enumerate(("fit", "assessment")):
        population = [row for row in ledger if row["development_split"] == split]
        fixtures = sorted({row["match_id"] for row in population})
        index = {match_id: i for i, match_id in enumerate(fixtures)}
        rng = np.random.default_rng(28317 + split_number)
        n = len(fixtures)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=1999)
        for axis in ("connectivity", "lateral_distance"):
            counts = np.zeros((n, 2, len(COMPONENTS)), dtype=int)
            for row in population:
                quadrant = row["window_context"]
                component = row["sequence_component"]
                if quadrant not in QUADRANTS or component not in COMPONENTS:
                    continue
                high = (
                    quadrant.startswith("high_conn")
                    if axis == "connectivity"
                    else quadrant.endswith("high_lateral")
                )
                counts[index[row["match_id"]], int(high), int(component)] += 1
            boot = np.einsum("bi,isc->bsc", weights, counts)
            draws = np.concatenate([counts.sum(axis=0)[None], boot])
            denominators = draws.sum(axis=2, keepdims=True)
            assert (denominators > 0).all()
            share = 100 * draws / denominators
            for i, component in enumerate(COMPONENTS):
                difference = share[:, 1, i] - share[:, 0, i]
                low, high = np.quantile(difference[1:], [0.025, 0.975])
                output.append(
                    {
                        "cohort": split,
                        "axis": axis,
                        "sequence_component_group": component,
                        "low_assigned_entries": int(denominators[0, 0, 0]),
                        "high_assigned_entries": int(denominators[0, 1, 0]),
                        "low_component_entries": int(draws[0, 0, i]),
                        "high_component_entries": int(draws[0, 1, i]),
                        "low_component_pct": float(share[0, 0, i]),
                        "high_component_pct": float(share[0, 1, i]),
                        "high_minus_low_percentage_points": float(difference[0]),
                        "match_bootstrap_low95": float(low),
                        "match_bootstrap_high95": float(high),
                        "resamples": len(boot),
                    }
                )
    return output


def audit(out):
    rows = list(csv_rows(out / "entry_ledger.csv.gz"))
    totals = json.loads((out / "summary.json").read_text())
    assert (
        len(rows)
        == len({r["episode_id"] for r in rows})
        == len({r["parent_id"] for r in rows})
        == 16266
    )
    assert all(
        totals["output_sha256"][name] == sha256(out / name) for name in totals["output_sha256"]
    )
    for r in rows:
        assert (
            (r["sequence_component_group"] == "unassigned")
            == (r["sequence_status"] != "included")
            == (not r["sequence_component"])
        )
        assert (
            bool(r["primary_first_npxg"])
            == bool(r["primary_first_np_shot"])
            == (r["outcome_eligible"] == "1")
        )
        if r["outcome_status"] == "complete_no_shot":
            assert r["primary_first_np_shot"] == "0" and not r["observed_first_shot_id"]
        if r["outcome_status"] == "incomplete_first_shot_unknown":
            assert not r["observed_first_shot_id"] and not r["primary_first_npxg"]
        assert (
            (r["window_context"] == "stoppage")
            == (not r["window_start_minute_in_half"])
            == (Decimal(r["anchor_seconds_in_half"]) >= 2700)
        )
    byclub = list(csv_rows(out / "all18_window_component_outcomes.csv"))
    byleague = list(csv_rows(out / "league_window_component_outcomes.csv"))
    assert len(byleague) == len(COHORTS) * len(WINDOW_STATES) * len(GROUPS) and len(
        byclub
    ) == 18 * len(byleague)
    for co in COHORTS:
        sub = [r for r in rows if co == "all_development" or r["development_split"] == co]
        teams = {r["squad_id"] for r in sub}
        for dataset, level in ((byleague, False), (byclub, True)):
            published = keyed(
                (r for r in dataset if r["cohort"] == co),
                lambda r: (
                    r["squad_id"] if level else None,
                    r["window_context"],
                    r["sequence_component_group"],
                ),
            )
            assert set(published) == set(
                product(teams if level else (None,), WINDOW_STATES, GROUPS)
            )
            counts = defaultdict(Counter)
            for r in sub:
                key = (
                    r["squad_id"] if level else None,
                    r["window_context"],
                    r["sequence_component_group"],
                )
                cc = counts[key]
                cc["entries"] += 1
                cc["count_outcome_eligible"] += int(r["outcome_eligible"])
                cc["first_np_shots"] += int(r["primary_first_np_shot"] or 0)
                cc["first_npxg"] += Decimal(r["primary_first_npxg"] or "0")
            for key, r in published.items():
                c = counts[key]
                assert all(
                    Decimal(r[k]) == c[k]
                    for k in ["entries", "count_outcome_eligible", "first_np_shots", "first_npxg"]
                )
                for k, found in [
                    (
                        "first_np_shots_per100_eligible",
                        rate(100 * c["first_np_shots"], c["count_outcome_eligible"]),
                    ),
                    (
                        "first_npxg_per100_eligible",
                        rate(100 * c["first_npxg"], c["count_outcome_eligible"]),
                    ),
                    ("mean_first_npxg_per_np_shot", rate(c["first_npxg"], c["first_np_shots"])),
                ]:
                    assert (not r[k]) if found is None else math.isclose(float(r[k]), float(found))
    mixes = list(csv_rows(out / "window_component_mix.csv"))
    assert len(mixes) == 2 * 2 * len(COMPONENTS)
    for split, axis in product(("fit", "assessment"), ("connectivity", "lateral_distance")):
        subset = [r for r in mixes if r["cohort"] == split and r["axis"] == axis]
        assert {r["sequence_component_group"] for r in subset} == set(COMPONENTS)
        assert all(
            math.isclose(sum(float(r[f"{side}_component_pct"]) for r in subset), 100)
            for side in ("low", "high")
        )
    return {
        "status": "PASS",
        "entries": len(rows),
        "teams": 18,
        "matches": len({r["match_id"] for r in rows}),
        "complete_assessable_nonpenalty": sum(r["outcome_eligible"] == "1" for r in rows),
        "raw_verified_representatives": len(
            json.loads((out / "representative_cases.json").read_text())
        ),
    }


def run(out):
    fixture, windows, entries, outcomes, sequences, shots, examples = inputs()
    clubs = {int(r["squad_id"]): r["club"] for r in windows.values()}
    assert len(clubs) == 18
    grouped = defaultdict(list)
    for ep in entries.values():
        grouped[ep["match_id"]].append(ep)
    ledger, cases = [], []
    raw_hash = hashlib.sha256()
    for mid in fixture:
        data = (RAW / f"events_{mid}.json").read_bytes()
        raw_hash.update(f"{mid}:{hashlib.sha256(data).hexdigest()}\n".encode())
        events = json.loads(data)
        by_id, by_index = keyed(events, lambda e: e["id"]), keyed(events, lambda e: e["index"])
        for ep in grouped[mid]:
            eid, sid = ep["episode_id"], ep["squad_id"]
            seq = sequences[eid]
            assert seq["split"] == fixture[mid]
            slot = time_bin(Decimal(str(ep["first_ft_strict_period_elapsed_s"])))
            window = windows[mid, sid, ep["period_id"], 15 * slot] if slot < 3 else None
            row, case = bridge_entry(
                ep,
                outcomes[eid],
                seq,
                window,
                clubs[sid],
                by_id,
                by_index,
                shots,
                examples.get(eid),
            )
            ledger.append(row)
            if case:
                cases.append(case)
    ledger.sort(key=lambda r: (r["match_id"], r["anchor_index"], r["episode_id"]))
    cases.sort(key=lambda r: r["entry"]["sequence_component"])
    assert len(cases) == len(examples)
    league, teams, marginals = tables(ledger, clubs)
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "entry_ledger.csv.gz", ledger)
    write_csv(out / "league_window_component_outcomes.csv", league)
    write_csv(out / "all18_window_component_outcomes.csv", teams)
    write_csv(out / "component_marginals.csv", marginals)
    write_csv(out / "assessment_component_contrasts.csv", bootstrap_contrasts(ledger))
    write_csv(out / "window_component_mix.csv", window_component_mix(ledger))
    as_json(out / "representative_cases.json", cases)
    as_json(out / "protocol.json", PROTOCOL)
    names = (
        "entry_ledger.csv.gz",
        "league_window_component_outcomes.csv",
        "all18_window_component_outcomes.csv",
        "component_marginals.csv",
        "assessment_component_contrasts.csv",
        "window_component_mix.csv",
        "representative_cases.json",
        "protocol.json",
    )
    summary = {
        "all_development": statistics(ledger),
        "clubs": len(clubs),
        "fixtures": len(fixture),
        "regulation_entries": sum(r["window_context"] != "stoppage" for r in ledger),
        "window_context": dict(sorted(Counter(r["window_context"] for r in ledger).items())),
        "sequence_status": dict(sorted(Counter(r["sequence_status"] for r in ledger).items())),
        "historical_style_group": dict(
            sorted(Counter(r["historical_style_group"] for r in ledger).items())
        ),
        "outcome_status": dict(sorted(Counter(r["outcome_status"] for r in ledger).items())),
        "jointly_assigned_context_and_component": sum(
            r["window_context"] in QUADRANTS and r["sequence_component_group"] in COMPONENTS
            for r in ledger
        ),
        "jointly_assigned_with_primary_outcome": sum(
            r["window_context"] in QUADRANTS
            and r["sequence_component_group"] in COMPONENTS
            and r["outcome_eligible"]
            for r in ledger
        ),
        "fourth_action_reached_next_bin_from_entry": sum(
            r["fourth_action_leaves_anchor_bin"] or 0 for r in ledger
        ),
        "first_shot_reached_next_bin_from_entry": sum(
            r["shot_leaves_anchor_bin"] or 0 for r in ledger
        ),
        "clock_and_event_verification": "Each anchor ID, index, squad, period and exact decimal clock reconciled to raw events. Each modelled pre-shot action ID, mark, event order and observed first-shot ID were checked. The xG on every observed nonpenalty first shot agrees with the pre-shot KPI 82 ledger.",
        "source_sha256": {k: sha256(v) for k, v in SOURCES.items()},
        "development_raw_digests_sha256": raw_hash.hexdigest(),
        "output_sha256": {name: sha256(out / name) for name in names},
    }
    as_json(out / "summary.json", summary)
    return audit(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(args.out) if args.audit else run(args.out), indent=2))
