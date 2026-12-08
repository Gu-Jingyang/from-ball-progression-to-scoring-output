#!/usr/bin/env python3
"""Rebuild first-shot coverage, same-context contrasts and the 18-club season identity."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNTIME = HERE / "runtime"
PRE = RUNTIME / "Group/IMPECT_Project_实施/outputs"
RAW = RUNTIME / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data"
AUDIT = RUNTIME / "output/outcome_causal_audit_2026-11-26"
BENCHMARK_SCRIPT = (
    RUNTIME / "output/football_value_redesign_2026-11-26/team_style_benchmark_v3"
    / "run_team_style_benchmark.py"
)
DEFAULT_OUT = ROOT / "local_work/teacher-replay/outcomes"
DEFAULT_ASSIGNMENTS = DEFAULT_OUT.parent / "kmeans/episode_assignments.jsonl.gz"
PUBLISHED = ROOT / "results/final_upgrade"


def read_jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def keyed(rows, field):
    result = {}
    for row in rows:
        key = row[field]
        if key in result:
            raise ValueError(f"Duplicate {field}: {key}")
        result[key] = row
    return result


def build_arrivals(assignments_file, out):
    """Project only the main-arrival fields needed for the outcome replay.

    The historical opportunity/state ledger also depends on the original cluster and
    temporal-pattern audits. Those joins are unnecessary for this outcome cohort.
    """
    assignments = keyed(read_jsonl(assignments_file), "episode_id")
    if len(assignments) != 23_102 or Counter(
        row["cluster_label"] for row in assignments.values()
    ) != {0: 4_412, 1: 6_011, 2: 3_689, None: 8_990}:
        raise ValueError("Expected the complete, reproduced 33-feature K3 assignment ledger.")

    def primary(path):
        return (
            row for row in read_jsonl(path)
            if row["header_variant"] == "primary" and row["main_observation_eligible"]
        )

    results = keyed(primary(PRE / "preprocessing_v1/episode_result.jsonl.gz"), "episode_id")
    identities = ("match_id", "parent_id", "squad_id", "split")
    count = Counter()
    shot_ids = set()
    with gzip.open(out, "wt", encoding="utf-8") as stream:
        for entry in primary(PRE / "preprocessing_v1/episode_first_ft.jsonl.gz"):
            key = entry["episode_id"]
            result, label = results.pop(key), assignments.pop(key)
            if any(not entry[f] == result[f] == label[f] for f in identities):
                raise ValueError(f"First-shot outcome identity changed for {key}")
            if result["window_shot_ids"] != entry["window_shot_ids"]:
                raise ValueError(f"First-shot outcome window changed for {key}")
            ids = result["window_shot_ids"]
            if len(ids) != len(set(ids)) or shot_ids.intersection(ids):
                raise ValueError(f"A shot belongs to more than one primary entry: {key}")
            shot_ids.update(ids)
            row = {
                "episode_id": key,
                **{f: entry[f] for f in identities},
                "cluster_label": label["cluster_label"],
                "state": {"phase": entry["first_ft_phase"]},
                "all_arrival_complete": bool(entry["window_followup_complete"]),
                "shot_ids": ids,
                "shot_ids_at_arrival": result["shots_at_anchor_ids"],
                "shot_ids_strictly_after_arrival": result["shots_strictly_after_anchor_ids"],
                "observed_nonpenalty_xg": result["observed_nonpenalty_xg"],
                "nonpenalty_xg_if_complete": result["nonpenalty_xg_if_complete"],
                "observed_box": bool(result["window_box_anchor_ids"]),
            }
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            count[entry["split"]] += 1
    if results or assignments or count != {"development": 16_266, "validation": 6_836}:
        raise ValueError(f"Main first-entry cohort differs across inputs: {dict(count)}")
    return dict(count)


def run_script(script, logs, *arguments):
    print(f"Running {script.stem}...", flush=True)
    log = logs / (script.stem + ".log")
    with log.open("wb") as stream:
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(script), *map(str, arguments)],
            cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False,
        )
    if result.returncode:
        tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-22:])
        raise RuntimeError(f"{script.name} failed (exit {result.returncode}); see {log}\n{tail}")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def audit_table(new, reference, identity, *, skip=(), tolerance=1e-9):
    def read(path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = {}
            for row in csv.DictReader(stream):
                key = tuple(row[field] for field in identity)
                if key in rows:
                    raise ValueError(f"Duplicate CSV identity {key} in {path.name}")
                rows[key] = {field: value for field, value in row.items() if field not in skip}
            return rows

    actual, expected = read(new), read(reference)
    if actual.keys() != expected.keys():
        raise ValueError(f"Row keys differ for {reference.name}")
    maximum = 0.0
    for key, wanted in expected.items():
        got = actual[key]
        if got.keys() != wanted.keys():
            raise ValueError(f"Columns differ for {reference.name}")
        for field, value in wanted.items():
            if got[field] == value:
                continue
            try:
                if value.lstrip("-+").isdecimal():
                    raise ValueError("Integer counts and identifiers must match exactly")
                delta = abs(float(got[field]) - float(value))
            except ValueError:
                delta = math.inf
            if not math.isfinite(delta) or delta > tolerance:
                raise ValueError(
                    f"{reference.name} {key} {field}: rebuilt {got[field]}, published {value}"
                )
            maximum = max(maximum, delta)
    return {"rows": len(actual), "maximum_absolute_difference": maximum}


def run(out=DEFAULT_OUT, assignments=DEFAULT_ASSIGNMENTS):
    if not __debug__:
        raise RuntimeError("Run without -O so the outcome checks are enabled.")
    out, assignments = Path(out).resolve(), Path(assignments).resolve()
    if out.is_relative_to(ROOT) and not out.is_relative_to(ROOT / "local_work"):
        raise ValueError("Choose an output directory under local_work or outside the repository.")
    required = (
        assignments, PRE / "preprocessing_v1/episode_first_ft.jsonl.gz",
        PRE / "preprocessing_v1/episode_result.jsonl.gz",
        PRE / "analysis_join_v0_1/shot_outcome.jsonl.gz",
        RAW / "matches/matches_743.json", RAW / "squads/squads_743.json",
    )
    if missing := [str(p) for p in required if not p.is_file()]:
        raise FileNotFoundError("Run full preprocessing and K3 replay first. Missing: " + ", ".join(missing))

    # These analysis modules import each other from the existing source directory.
    sys.path.insert(0, str(HERE / "final_upgrade"))
    import coverage_context
    import league_diagnostics as league
    from tactical_media import waterfall_data
    from threadpoolctl import threadpool_limits

    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    acceptance_file = out / "acceptance.json"
    acceptance_file.unlink(missing_ok=True)
    arrivals, season, style, bench, coverage = (
        out / name for name in ("arrival_outcomes.jsonl.gz", "season", "style", "benchmark", "coverage")
    )
    print("Rebuilding the entry outcome ledger from the original analytic cohort...", flush=True)
    counts = build_arrivals(assignments, arrivals)
    for name, extra in (
        ("audit_outcome", ()),
        ("post_audit", ("--skip-external-score-check",)),
        ("season_decomposition", ()),
        ("nonpenalty_arrival_sensitivity", ()),
    ):
        run_script(AUDIT / f"{name}.py", logs, "--arrivals", arrivals, "--out", season, *extra)
    rows, season_errors = waterfall_data(season / "team_season_decomposition_nonpenalty_arrival.csv")
    waterfall = out / "all18_season_waterfall.csv"
    write_csv(waterfall, rows)
    run_script(
        AUDIT / "style_preshot_outcomes.py", logs, "--assignments", assignments,
        "--arrivals", arrivals, "--season-outcomes", season, "--out", style,
    )
    run_script(
        BENCHMARK_SCRIPT, logs, "--assignments", assignments, "--season-outcomes", season,
        "--style-outcomes", style / "style_outcome_episode_ledger.jsonl.gz", "--out", bench,
    )
    sources = {
        **coverage_context.SOURCES,
        "outcomes": style / "style_outcome_episode_ledger.jsonl.gz",
        "context": bench / "context_outcome_ledger.jsonl.gz",
        "support": bench / "primary_support_ledger.jsonl.gz",
        "benchmarks": bench / "all18_style_context_benchmarks.json",
        "protocol": bench / "protocol_before_outcome_join.json",
    }
    print("Recomputing coverage and simultaneous intervals over 162 comparisons...", flush=True)
    coverage_context.run(out=coverage, sources=sources)
    matches = league.read_json(sources["benchmarks"])
    primary = {(r["squad_id"], r["style"]): r for r in matches if r["branch"] == "primary"}
    sensitivity = {(r["squad_id"], r["style"], r["branch"]): r for r in matches}
    context = keyed(read_jsonl(sources["context"]), "episode_id")
    support = keyed(read_jsonl(sources["support"]), "episode_id")
    if len(primary) != 54 or len(context) != 14_112 or support.keys() != context.keys():
        raise ValueError("Context benchmark does not cover the frozen 18-club, three-style cohort.")
    with threadpool_limits(limits=1):
        bands, multiple = league.joint_bands(context, support, primary, bench=bench)
    if multiple["joint_excludes_zero"] != [[36, "C0", "quality_delta"]]:
        raise ValueError("The simultaneous-interval result differs from the published finding.")
    context_table = out / "all54_context_contrasts.csv"
    write_csv(context_table, league.context_contrasts(primary, sensitivity, bands))
    table_checks = {
        context_table.name: audit_table(context_table, PUBLISHED / "league" / context_table.name,
            ("squad_id", "style"), skip=("card_focus_outcome_blind",)),
        waterfall.name: audit_table(waterfall, PUBLISHED / "media" / waterfall.name,
            ("squad_id", "stage")),
    }
    for file, identity in (
        ("all_arrival_accounting.csv", ("squad_id",)),
        ("entry_threat_by_team.csv", ("squad_id", "coverage_group")),
        ("darmstadt_pressure_decomposition.csv", ("branch", "target_population")),
    ):
        table_checks[file] = audit_table(coverage / file, PUBLISHED / "coverage" / file, identity)
    summary = league.read_json(coverage / "coverage_audit.json")
    acceptance = {
        "status": "PASS",
        "main_entries_by_split": counts,
        "entry_coverage": summary["league_accounting"],
        "complete_nonpenalty_first_shots_by_group": summary["league_complete_first_shots"],
        "simultaneous_intervals": multiple,
        "season_clubs": len(season_errors),
        "season_max_goal_difference_accounting_error": max(season_errors.values()),
        "published_table_comparisons": table_checks,
        "external_score_check": "Not repeated: the replay uses verified IMPECT events.",
        "scope": "Core first-shot coverage, same-context comparisons and season accounting; excludes route-specific and optional diagnostics.",
    }
    acceptance_file.write_text(json.dumps(acceptance, indent=2) + "\n", encoding="utf-8")
    return acceptance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--assignments", type=Path, default=DEFAULT_ASSIGNMENTS)
    args = parser.parse_args()
    print(json.dumps(run(args.out, args.assignments), indent=2))


if __name__ == "__main__":
    main()
