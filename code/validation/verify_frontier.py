# Resolve portable paths before importing local analysis modules.
# ruff: noqa: E402
#!/usr/bin/env python3
"""Verify saved football process, team-window and DEC evidence without fitting models.

Run with the course project's core environment. The default invocation only reads
files. Pass --write to replace checks/frontier_method_acceptance.json after every
check passes. The audit does not need torch or a network connection.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import combinations
from pathlib import Path

sys.dont_write_bytecode = True
GROUP = Path(__file__).resolve().parents[2]
MODEL_DIR = GROUP / "code/final_upgrade"
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

import sequence_process
import sequence_process_audit
import team_window_styles
import window_dec
import window_sequence_bridge as bridge

RESULTS = GROUP / "results/final_upgrade"
ACCEPTANCE = GROUP / "checks/frontier_method_acceptance.json"
FIXTURES = sequence_process_audit.RAW / "matches/matches_743.json"
TRANSFERS = sequence_process_audit.BASE / "outputs/temporal_recheck_v1"
AXES = ("connectivity_axis", "geography_axis")


def read_json(path):
    return json.loads(path.read_bytes())


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compare(actual, expected, location):
    """CSV strings, JSON numbers and null/blank round-trip across these outputs."""
    if isinstance(expected, dict):
        assert set(actual) == set(expected), (location, set(actual) ^ set(expected))
        for field, value in expected.items():
            compare(actual[field], value, f"{location}.{field}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), (location, len(actual), len(expected))
        for idx, value in enumerate(expected):
            compare(actual[idx], value, f"{location}[{idx}]")
    elif expected is None:
        assert actual in ("", None), (location, actual, expected)
    elif isinstance(expected, (bool, int, np.integer)):
        assert actual not in ("", None), (location, actual, expected)
        found = int(actual) if isinstance(actual, bool) else Decimal(str(actual))
        assert found == int(expected), (location, actual, expected)
    elif isinstance(expected, (float, np.floating)):
        assert actual not in ("", None) and math.isclose(
            float(actual), float(expected), rel_tol=1e-8, abs_tol=1e-9
        ), (location, actual, expected)
    else:
        assert str(actual) == str(expected), (location, actual, expected)


def unique_index(records, key):
    result = {key(r): r for r in records}
    assert len(result) == len(records), "Duplicate key in audit source"
    return result


def fixture_scope():
    fixtures = sorted(read_json(FIXTURES), key=lambda f: (f["scheduledDate"], f["id"]))
    official = read_json(bridge.SOURCES["split"])
    ids = [f["id"] for f in fixtures]
    assert len(ids) == len(set(ids)) == 306
    assert file_hash(FIXTURES) == official["match_source_sha256"]
    assert ids[:216] == official["development"]["match_ids"]
    assert ids[216:] == official["validation"]["match_ids"]
    clubs = {t for f in fixtures for t in (f["homeSquadId"], f["awaySquadId"])}
    assert len(clubs) == 18
    pairs = {(f["homeSquadId"], f["awaySquadId"]) for f in fixtures}
    assert len(pairs) == 306 and all(h != a for h, a in pairs)
    frozen = read_json(TRANSFERS / "audit/temporal_acceptance_gate.json")
    assert frozen["all_48_retained"] and not any(
        frozen[k] for k in ("refit", "vocabulary_expansion", "winner_reselection")
    )
    transfer = rows(TRANSFERS / "all48_readable_summary.csv")
    assert len(transfer) == len({r["pattern_id"] for r in transfer}) == 48
    three = {
        "inner_fit": fixtures[:162],
        "inner_assessment": fixtures[162:216],
        "original_later": fixtures[216:],
    }
    summary = {
        name: {
            "matches": len(ff),
            "first_kickoff": ff[0]["scheduledDate"],
            "last_kickoff": ff[-1]["scheduledDate"],
        }
        for name, ff in three.items()
    }
    return fixtures[:216], {
        "season_fixtures": len(ids),
        "schedule_sha256": file_hash(FIXTURES),
        "clubs": len(clubs),
        "frozen_pattern_records": len(transfer),
        **summary,
    }


def audit_sequence():
    folder = RESULTS / "sequence_process"
    result = sequence_process_audit.audit(folder)
    compare(read_json(folder / "acceptance.json"), result, "independent process replay")
    summary = read_json(folder / "fit_summary.json")
    assert not summary["data"]["official_last90_used"]
    assert all(file_hash(GROUP / p) == d for p, d in summary["source_sha256"].items())
    assignments = rows(folder / "episode_assignments.csv.gz")
    # Replay the inclusion gate for every entry, including quick shots and broken chains.
    # The extraction step uses official action/episode ledgers and estimates no parameters.
    extracted, usable = sequence_process.load_data()
    by_entry = unique_index(assignments, lambda r: r["episode_id"])
    assert (
        len(extracted) == len(by_entry) and len(usable) == result["fitted_memberships_recomputed"]
    )
    for source in extracted:
        record = by_entry[source["episode_id"]]
        for field in (
            "status",
            "observed_preshot_actions",
            "modelled_actions",
            "action_ids",
            "observed_mark_path",
        ):
            compare(record[field], source[field], f"{record['episode_id']}.{field}")
    counts = Counter((r["split"], r["status"]) for r in assignments)
    split_summary = {}
    for split in ("fit", "assessment"):
        sub = [r for r in assignments if r["split"] == split]
        eligible = counts[split, "included"]
        assert (
            summary["data"]["all_" + split] == len(sub)
            and summary["data"]["eligible_" + split] == eligible
        )
        split_summary[split] = {
            "all_entries": len(sub),
            "four_action_entries": eligible,
            "coverage": round(eligible / len(sub), 8),
            "excluded_by_reason": dict(
                sorted((s, n) for (k, s), n in counts.items() if k == split and s != "included")
            ),
        }
    scores = {
        r["baseline"]: {k: round(float(r[k]), 8) for k in ("delta", "low", "high")}
        for r in rows(folder / "paired_differences.csv")
        if r["metric"] == "fourth_joint_log_density"
    }
    profiles = rows(folder / "component_profiles.csv")
    for row in profiles:
        entries = [
            s
            for s in assignments
            if s["split"] == row["split"] and s["component"] == row["component"]
        ]
        assert len(entries) == int(row["prefixes"])
        compare(
            row["mean_MAP_probability"],
            statistics.mean(float(r["posterior_max"]) for r in entries),
            "component posterior mean",
        )
        compare(
            row["pct_cross_in_first_four"],
            100
            * sum("cross" in r["observed_mark_path"].split("|") for r in entries)
            / len(entries),
            "component cross %",
        )
    compare(
        [r for r in profiles if r["split"] == "assessment"],
        summary["assessment_profiles"],
        "assessment profiles",
    )
    return {
        **result,
        "eligibility_decisions_replayed": len(extracted),
        "coverage": split_summary,
        "fourth_joint_delta_versus": scores,
    }


def audit_windows(fixtures):
    folder = RESULTS / "team_windows"
    result = team_window_styles.audit(folder)
    records = rows(folder / "windows.csv.gz")
    index = unique_index(records, window_dec.key)
    expected = set()
    for i, f in enumerate(fixtures):
        home, away, match = f["homeSquadId"], f["awaySquadId"], f["id"]
        for squad, other in ((home, away), (away, home)):
            for half in (1, 2):
                for minute in (0, 15, 30):
                    key = (match, squad, half, minute)
                    r = index[key]
                    assert (int(r["opponent_id"]), r["scheduled_kickoff_utc"], r["split"]) == (
                        other,
                        f["scheduledDate"],
                        "calibration" if i < 162 else "later_development",
                    )
                    expected.add(key)
    assert set(index) == expected
    clubs = {r["squad_id"] for r in records}
    profiles = rows(folder / "club_profiles.csv")
    scopes = {
        "all_development": records,
        "calibration": [r for r in records if r["split"] == "calibration"],
        "later_development": [r for r in records if r["split"] == "later_development"],
        "first_half": [r for r in records if r["period_id"] == "1"],
        "second_half": [r for r in records if r["period_id"] == "2"],
    }
    states = rows(folder / "state_profiles.csv")
    stable = [
        r for r in records if r["goals_in_window"] == "0" and r["known_11v11_throughout"] == "1"
    ]
    scopes.update(
        {s: [r for r in stable if r["score_state"] == s] for s in ("trailing", "leading", "level")}
    )
    assert len(profiles) == 5 * len(clubs) and len(states) == 3 * len(clubs)
    club_means = {}
    for row in profiles + states:
        scope, team = row["scope"], row["squad_id"]
        rr = [r for r in scopes[scope] if r["squad_id"] == team]
        eligible = [r for r in rr if r["eligible"] == "1"]
        assert len(rr) == int(row["windows"]) and len(eligible) == int(row["eligible_windows"])
        for axis in AXES:
            value = statistics.mean(float(r[axis]) for r in eligible) if eligible else None
            compare(row[axis], value, f"club profile {scope}/{team}/{axis}")
            club_means[scope, team, axis] = value
        quadrants = Counter(r["quadrant"] for r in eligible)
        for q in bridge.QUADRANTS:
            assert int(row[q + "_count"]) == quadrants[q]
    published = read_json(folder / "stability.json")
    teams = sorted(clubs, key=int)
    periods = (
        ("early_later", "calibration", "later_development"),
        ("first_second_half", "first_half", "second_half"),
    )
    correlations = {}
    for name, before, after in periods:
        correlations[name] = {}
        for axis in AXES:
            rho = float(
                spearmanr(
                    [club_means[before, t, axis] for t in teams],
                    [club_means[after, t, axis] for t in teams],
                ).statistic
            )
            compare(published[name][axis]["club_rank_spearman"], rho, f"club rank {name}/{axis}")
            correlations[name][axis] = round(rho, 8)
    # Re-run the four rank intervals from independent team/fixture/window rows.
    # The fixed seed is shared by the two period comparisons, in this order.
    eligible_numeric = [
        dict(
            r,
            match_id=int(r["match_id"]),
            squad_id=int(r["squad_id"]),
            period_id=int(r["period_id"]),
            eligible=1,
            **{axis: float(r[axis]) for axis in AXES},
        )
        for r in records
        if r["eligible"] == "1"
    ]
    rng = np.random.default_rng(20261127)
    groupings = (
        ("early_later", lambda r: int(r["split"] == "later_development")),
        ("first_second_half", lambda r: r["period_id"] - 1),
    )
    for name, group_idx in groupings:
        replay = team_window_styles.paired_rank(
            eligible_numeric, sorted(map(int, clubs)), group_idx, name, rng
        )
        compare(published[name], replay, f"team ranks, whole-fixture intervals {name}")
    earlier = rows(team_window_styles.FEAS)
    assert len(earlier) == len(index)
    for item in earlier:
        r = index[
            tuple(int(item[k]) for k in ("match_id", "squad_id", "period", "start_minute_in_half"))
        ]
        for field, source_field in [
            ("strict_edges", "strict_edges"),
            ("attempted_open_play_passes", "attempted_open_phase_passes"),
            ("unknown_or_conflict", "unknown_or_conflict"),
            ("strict_receipts_across_boundary", "strict_receipts_across_window_end"),
        ]:
            assert int(r[field]) == int(item[source_field]), (r["match_id"], field)
    adjacent = Counter()
    for (mid, sid, half, minute), first in index.items():
        if minute < 30:
            second = index[mid, sid, half, minute + 15]
            if first["eligible"] == second["eligible"] == "1":
                adjacent["both_measurable"] += 1
                adjacent["quadrant_changed"] += first["quadrant"] != second["quadrant"]
            adjacent["all_within_half_pairs"] += 1
    return {
        **result,
        "club_and_state_rows_checked": len(profiles) + len(states),
        "rank_correlations": correlations,
        "rank_intervals_replayed": len(periods) * len(AXES),
        "strict_pass_denominators_reconciled": len(earlier),
        "adjacent_15min_pairs_retaining_team_and_half": dict(adjacent),
    }


def audit_dec():
    folder = RESULTS / "window_dec"
    source = RESULTS / "team_windows/windows.csv.gz"
    raw, meta, x, train, mu, scale = window_dec.data(source)
    with np.load(folder / "fitted_parameters.npz", allow_pickle=False) as archive:
        np.testing.assert_allclose(archive["mean"], mu)
        np.testing.assert_allclose(archive["scale"], scale)
        labels = {}
        for seed in window_dec.SEEDS:
            tag = f"{seed}__"
            parameters = {
                name[len(tag) :]: archive[name] for name in archive.files if name.startswith(tag)
            }
            labels[seed] = window_dec.apply(x, parameters)
    stored_assignments = unique_index(rows(folder / "assignments.csv.gz"), window_dec.key)
    local_indices = {window_dec.key(r): i for i, r in enumerate(meta)}
    assert len(raw) == len(stored_assignments)
    for record in raw:
        k = window_dec.key(record)
        saved, idx = stored_assignments[k], local_indices.get(k)
        assert saved["split"] == record["split"]
        reason = record["exclusion_reasons"] or (
            "insufficient_conditional_recipient_entropy" if idx is None else ""
        )
        assert saved["exclusion_reason"] == reason
        for seed, methods in labels.items():
            for model, prediction in methods.items():
                target = "" if idx is None else str(prediction[idx])
                assert saved[f"{model}_{seed}"] == target, (k, model, seed)
    summary, metrics, stability, profiles, examples = window_dec.results(
        raw, meta, x, train, mu, scale, labels
    )
    stored = read_json(folder / "summary.json")
    assert stored["input_sha256"] == file_hash(source)
    for field, value in summary.items():
        compare(stored[field], value, f"DEC summary.{field}")
    for name, table in [
        ("metrics_all_seeds", metrics),
        ("cross_seed_stability", stability),
        ("cluster_profiles", profiles),
    ]:
        compare(rows(folder / (name + ".csv")), table, name)
    compare(read_json(folder / "representative_later_windows.json"), examples, "DEC examples")
    return {
        "whole_windows": len(raw),
        "windows_in_all_three_models": len(meta),
        "fit": int(train.sum()),
        "assessment": int((~train).sum()),
        "frozen_assignments_rescored": len(meta) * len(window_dec.SEEDS) * len(window_dec.NAMES),
        "metric_rows": len(metrics),
        "pairwise_cross_seed_rows": len(stability),
        "paired_fixture_intervals": sum(
            map(len, summary["paired_later_fixture_bootstrap"].values())
        ),
        "examples": len(examples),
        "display_seed_later": {
            r["model"]: {
                k: round(r[k], 8) for k in ("mse_original", "silhouette_original", "club_top1")
            }
            for r in summary["display_seed_later"]
        },
    }


def bridge_intervals(records, match_ids):
    """Recompute the outcome contrasts from fixture-level numerators/denominators."""
    by_match = {mid: i for i, mid in enumerate(sorted(match_ids))}
    counts = np.zeros((len(by_match), 3, 3))
    for record in records:
        if (
            record["development_split"] != "assessment"
            or record["window_context"] not in bridge.QUADRANTS
        ):
            continue
        if not record["sequence_component"] or record["outcome_eligible"] != "1":
            continue
        i = by_match[int(record["match_id"])]
        k = int(record["sequence_component"])
        counts[i, k] += (
            1,
            int(record["primary_first_np_shot"]),
            float(record["primary_first_npxg"]),
        )
    nr = len(by_match)
    weights = np.random.default_rng(27317).multinomial(nr, np.full(nr, 1 / nr), size=1999)
    all_weights = np.vstack([np.ones((1, nr)), weights])
    entries, shots, xg = (all_weights @ counts[:, :, i] for i in range(3))
    assert np.all(entries > 0) and np.all(shots > 0)
    measures = {
        "first_np_shots_per100_eligible": 100 * shots / entries,
        "first_npxg_per100_eligible": 100 * xg / entries,
        "mean_first_npxg_per_np_shot": xg / shots,
    }
    published = unique_index(
        rows(RESULTS / "style_bridge/assessment_component_contrasts.csv"),
        lambda r: (int(r["component_a"]), int(r["component_b"]), r["metric"]),
    )
    assert len(published) == 9
    for a, b in combinations(range(3), 2):
        for name, estimate in measures.items():
            row = published[a, b, name]
            assert (
                row["cohort"] == "assessment"
                and row["window_population"] == "eligible_regulation_windows"
            )
            assert int(row["resamples"]) == len(weights)
            delta = estimate[:, a] - estimate[:, b]
            values = [delta[0], *np.quantile(delta[1:], [0.025, 0.975])]
            for field, value in zip(
                ("a_minus_b", "match_bootstrap_low95", "match_bootstrap_high95"), values
            ):
                compare(row[field], value, f"bridge pair {a}/{b}/{name}.{field}")
    return len(published)


def check_marginals(records):
    table = rows(RESULTS / "style_bridge/component_marginals.csv")
    by_key = unique_index(
        table, lambda r: (r["cohort"], r["window_population"], r["sequence_component_group"])
    )
    assert len(by_key) == 3 * 2 * 5
    for (cohort, population, comp), row in by_key.items():
        pool = [
            r
            for r in records
            if (cohort == "all_development" or cohort == r["development_split"])
            and (population == "all_entries" or r["window_context"] in bridge.QUADRANTS)
            and (comp == "all" or comp == r["sequence_component_group"])
        ]
        scored = [r for r in pool if r["outcome_eligible"] == "1"]
        shots = sum(int(r["primary_first_np_shot"]) for r in scored)
        xg = math.fsum(float(r["primary_first_npxg"]) for r in scored)
        summary = {
            "entries": len(pool),
            "matches_with_entries": len({r["match_id"] for r in pool}),
            "assigned_entries": sum(bool(r["sequence_component"]) for r in pool),
            "count_outcome_eligible": len(scored),
            "matches_with_eligible_outcomes": len({r["match_id"] for r in scored}),
            "complete_no_shot": len(scored) - shots,
            "first_np_shots": shots,
            "first_npxg": xg,
            "first_np_shots_per100_eligible": 100 * shots / len(scored) if scored else None,
            "first_npxg_per100_eligible": 100 * xg / len(scored) if scored else None,
            "mean_first_npxg_per_np_shot": xg / shots if shots else None,
        }
        for field, value in summary.items():
            compare(row[field], value, f"marginal {cohort}/{population}/{comp}.{field}")
    return len(table)


def audit_bridge(fixtures):
    folder = RESULTS / "style_bridge"
    check = bridge.audit(folder)
    totals = read_json(folder / "summary.json")
    assert all(
        totals["source_sha256"][key] == file_hash(path) for key, path in bridge.SOURCES.items()
    )
    fixture, windows, entries, outcomes, sequences, shots, examples = bridge.inputs()
    assert list(fixture) == [f["id"] for f in fixtures]
    later = {f["id"] for f in fixtures[162:]}
    saved = unique_index(rows(folder / "entry_ledger.csv.gz"), lambda r: r["episode_id"])
    cases = unique_index(
        read_json(folder / "representative_cases.json"), lambda r: r["entry"]["episode_id"]
    )
    assert set(saved) == set(entries) and set(cases) == set(examples)
    for eid, ex in examples.items():
        comp_records = [
            s
            for s in sequences.values()
            if s["split"] == "assessment" and s["component"] == str(ex["component"])
        ]
        median = statistics.median(float(s["posterior_max"]) for s in comp_records)
        least_deviation = min(abs(float(s["posterior_max"]) - median) for s in comp_records)
        compare(
            abs(float(sequences[eid]["posterior_max"]) - median),
            least_deviation,
            "outcome-blind example selection",
        )
    by_match = defaultdict(list)
    for ep in entries.values():
        by_match[ep["match_id"]].append(ep)
    assert set(by_match) == set(fixture)
    digest = hashlib.sha256()
    for f in fixtures:
        mid = f["id"]
        raw = (bridge.RAW / f"events_{mid}.json").read_bytes()
        digest.update(f"{mid}:{hashlib.sha256(raw).hexdigest()}\n".encode())
        events = json.loads(raw)
        by_id = unique_index(events, lambda e: e["id"])
        by_index = unique_index(events, lambda e: e["index"])
        for ep in by_match[mid]:
            eid, sid, half = ep["episode_id"], ep["squad_id"], ep["period_id"]
            row = saved[eid]
            assert int(row["match_id"]) == mid and row["development_split"] == (
                "assessment" if mid in later else "fit"
            )
            # Raw IMPECT seconds use a 10,000-second second-half base.
            t = bridge.period_clock(by_id[ep["first_ft_event_id"]])
            assert t >= 0
            slot = int(t // 900) * 15
            window = windows.get((mid, sid, half, slot))
            assert (window is None) == (slot >= 45)
            reference = windows[mid, sid, half, 0]
            replay, case = bridge.bridge_entry(
                ep,
                outcomes[eid],
                sequences[eid],
                window,
                reference["club"],
                by_id,
                by_index,
                shots,
                examples.get(eid),
            )
            compare(row, replay, eid)
            if case is not None:
                compare(cases[eid], case, f"{eid}.raw example")
    assert digest.hexdigest() == totals["development_raw_digests_sha256"]
    ledger = list(saved.values())
    joint = [
        r for r in ledger if r["window_context"] in bridge.QUADRANTS and r["sequence_component"]
    ]
    denom = [r for r in ledger if r["outcome_eligible"] == "1"]
    missing = [r for r in denom if not r["sequence_component"]]
    shots_all = sum(int(r["primary_first_np_shot"]) for r in denom)
    shots_no_prefix = sum(int(r["primary_first_np_shot"]) for r in missing)
    assert len(joint) == totals["jointly_assigned_context_and_component"]
    assert (
        sum(r["outcome_eligible"] == "1" for r in joint)
        == totals["jointly_assigned_with_primary_outcome"]
    )
    assert (
        sum(r["fourth_action_leaves_anchor_bin"] == "1" for r in ledger)
        == totals["fourth_action_reached_next_bin_from_entry"]
    )
    assert (
        sum(r["shot_leaves_anchor_bin"] == "1" for r in ledger)
        == totals["first_shot_reached_next_bin_from_entry"]
    )
    assert Counter(r["outcome_status"] for r in ledger) == totals["outcome_status"]
    assert Counter(r["window_context"] for r in ledger) == totals["window_context"]
    assert Counter(r["sequence_status"] for r in ledger) == totals["sequence_status"]
    return {
        **check,
        "all_source_entry_rows_compared": len(ledger),
        "marginals_checked": check_marginals(ledger),
        "paired_outcome_intervals_recomputed": bridge_intervals(ledger, later),
        "both_team_window_and_sequence": len(joint),
        "both_with_complete_nonpenalty_outcome": totals["jointly_assigned_with_primary_outcome"],
        "observed_first_nonpenalty_shots_primary": shots_all,
        "of_which_no_four_action_assignment": shots_no_prefix,
        "share_of_primary_first_shots_without_four_action_assignment": round(
            shots_no_prefix / shots_all, 8
        ),
        "fourth_action_crosses_entry_bin_boundary": totals[
            "fourth_action_reached_next_bin_from_entry"
        ],
        "shot_crosses_entry_bin_boundary": totals["first_shot_reached_next_bin_from_entry"],
        "example_ids": sorted(cases),
    }


def audit_cli(filename):
    completed = subprocess.run(
        [sys.executable, "-B", str(MODEL_DIR / filename), "--audit"],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    return json.loads(completed.stdout)


def audit_neural():
    # The CLI replays the trained Transformer in NumPy against raw provider events.
    actual = audit_cli("neural_event_comparator.py")
    recorded = read_json(GROUP / "results/final_upgrade/neural_comparator/acceptance.json")
    # An offline replay cannot attest that the historical training run was repeated today.
    compare(
        {k: v for k, v in recorded.items() if k != "fresh_cpu_refit"}, actual, "neural acceptance"
    )
    assert actual["status"] == "PASS" and actual["retrained_models"] == 0
    return actual


def audit_lem3():
    actual = audit_cli("lem3_comparator.py")
    saved = read_json(GROUP / "results/final_upgrade/lem3_comparator/acceptance.json")
    refit_fields = {"fresh_full_refit_identical_artifacts", "refit_seeds_for_each_implementation"}
    compare({k: v for k, v in saved.items() if k not in refit_fields}, actual, "LEM3 acceptance")
    assert actual["status"] == "PASS" and actual["models_retrained"] == 0
    return actual


def audit():
    """Entry point for the package verifier. No subprocess, write, download or fit."""
    if not __debug__:
        raise RuntimeError("Run without python -O. Audit assertions must be enabled.")
    with threadpool_limits(limits=1):
        fixtures, scope = fixture_scope()
        return {
            "status": "PASS",
            "schedule": scope,
            "sequence_process": audit_sequence(),
            "neural_comparator": audit_neural(),
            "lem3_comparator": audit_lem3(),
            "team_windows": audit_windows(fixtures),
            "window_dec": audit_dec(),
            "style_bridge": audit_bridge(fixtures),
            "club_review_table": audit_cli("club_review_table.py"),
            "original_final_90_observations_used_by_new_models": 0,
            "evaluation": "Retrospective within-development analysis in a single Bundesliga season. Full team windows can contain passes after the entry. Whole-match intervals condition on the fitted models.",
            "retrained_models": 0,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--write", action="store_true", help="save the completed acceptance record atomically"
    )
    mode.add_argument(
        "--check-saved",
        action="store_true",
        help="also require agreement with the released acceptance record",
    )
    args = parser.parse_args()
    result = audit()
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.check_saved:
        compare(read_json(ACCEPTANCE), result, "published acceptance")
    if args.write:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=ACCEPTANCE.parent, delete=False
        ) as tmp:
            tmp.write(text)
            os.fchmod(tmp.fileno(), 0o644)
        try:
            os.replace(tmp.name, ACCEPTANCE)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    print(text, end="")


if __name__ == "__main__":
    main()
