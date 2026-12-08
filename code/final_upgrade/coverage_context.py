"""Account for first-shot threat for each club and isolate Darmstadt's reference and sample changes.

Run from any directory. --audit verifies the saved outputs without writing them.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "code/runtime"
OUT = ROOT / "results/final_upgrade/coverage"
BENCH = RUNTIME / "output/football_value_redesign_2026-11-26/team_style_benchmark_v3"
SOURCES = {
    "outcomes": RUNTIME
    / "output/outcome_causal_audit_2026-11-26/style_preshot_v2_outcomes/style_outcome_episode_ledger.jsonl.gz",
    "support": BENCH / "primary_support_ledger.jsonl.gz",
    "context": BENCH / "context_outcome_ledger.jsonl.gz",
    "benchmarks": BENCH / "all18_style_context_benchmarks.json",
    "protocol": BENCH / "protocol_before_outcome_join.json",
    "shots": RUNTIME / "Group/IMPECT_Project_实施/outputs/analysis_join_v0_1/shot_outcome.jsonl.gz",
    "clubs": RUNTIME
    / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/squads/squads_743.json",
}
STRATA = ("matched_k3", "unsupported_k3", "unassigned")
REASONS = {
    "ARRIVAL_AT_SHOT": "Entry coincides with first shot",
    "SIMPLE_ONE_ACTION_SEPARATE": "One recorded pre-shot action",
    "ZERO_ACTION_INITIAL_PROCESS": "No recorded pre-shot action in the initial process",
    "MULTI_ACTION_BUT_NO_WITHIN_CHAIN_PAIR": "Multiple actions without a same-chain pair",
    "INPUT_INCOMPLETE_OR_UNKNOWN": "Inputs incomplete or unknown",
}


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return [json.loads(line) for line in stream]
    return json.loads(path.read_text(encoding="utf-8"))


def keyed(rows, key):
    result = {r[key]: r for r in rows}
    assert len(result) == len(rows), f"Duplicate {key}"
    return result


def aggregate(rows):
    return {
        "arrivals": len(rows),
        "first_np_shots": sum(r["first_shot_np"] for r in rows),
        "first_npxg": round(math.fsum(r["first_shot_npxg"] for r in rows), 8),
        "first_np_goals": sum(r["first_shot_np_goal"] for r in rows),
    }


def fraction(num, den):
    return num / den if den else None


def coverage(outcomes, support, clubs, shot_events):
    ids = {r["episode_id"] for r in outcomes if r["style_group"] in {"C0", "C1", "C2"}}
    assert ids == set(support) and all(
        not r["penalty_anchor"] and r["first_shot_assessable"]
        for r in outcomes
        if r["episode_id"] in ids
    )
    complete = [r for r in outcomes if r["complete"] and not r["penalty_anchor"]]
    first_ids = []
    for r in complete:
        assert r["first_shot_assessable"]
        if r["first_shot_np"]:
            first_ids.append(r["first_shot_id"])
            shot = shot_events[r["first_shot_id"]]
            assert (
                shot["squad_id"] == r["squad_id"]
                and shot["match_id"] == r["match_id"]
                and not shot["is_penalty"]
            )
            assert shot["xg_pre_shot"] == r["first_shot_npxg"]
        else:
            assert r["first_shot_id"] is None and r["first_shot_npxg"] == 0
    assert len(set(first_ids)) == len(first_ids)
    assert {r["squad_id"] for r in complete} == set(clubs)
    assert len(outcomes) == len(complete) + sum(r["penalty_anchor"] for r in outcomes) + sum(
        not r["complete"] and not r["penalty_anchor"] for r in outcomes
    )

    rows = []
    reason_rows = []
    reconciled = []
    for squad, label in [(None, "League"), *sorted(clubs.items())]:
        all_for = [r for r in outcomes if squad is None or r["squad_id"] == squad]
        selected = [r for r in all_for if not r["penalty_anchor"] and r["complete"]]
        group = defaultdict(list)
        for r in selected:
            entry = support.get(r["episode_id"])
            key = (
                "unassigned"
                if entry is None
                else ("matched_k3" if entry["supported"] else "unsupported_k3")
            )
            group[key].append(r)
        totals = aggregate(selected)
        parts = {k: aggregate(group[k]) for k in STRATA}
        assert all(
            math.isclose(sum(x[key] for x in parts.values()), total, rel_tol=0, abs_tol=1e-8)
            for key, total in totals.items()
        )
        prefix = {"squad_id": squad, "club": label}
        for k, component in [("all_complete_np", totals), *parts.items()]:
            rows.append(
                {
                    **prefix,
                    "coverage_group": k,
                    **component,
                    "share_complete_arrivals": fraction(component["arrivals"], totals["arrivals"]),
                    "share_complete_first_shots": fraction(
                        component["first_np_shots"], totals["first_np_shots"]
                    ),
                    "share_complete_first_npxg": fraction(
                        component["first_npxg"], totals["first_npxg"]
                    ),
                }
            )
        missing = group["unassigned"]
        for reason, definition in REASONS.items():
            reason_rows.append(
                {
                    **prefix,
                    "reason": reason,
                    "definition": definition,
                    **aggregate([r for r in missing if r["original_style_status"] == reason]),
                }
            )
        assert {r["original_style_status"] for r in missing} <= set(REASONS)
        interrupted_supported = [
            r
            for r in all_for
            if not r["complete"] and support.get(r["episode_id"], {}).get("supported")
        ]
        assert all(r["first_shot_np"] for r in interrupted_supported)
        reconciled.append(
            {
                **prefix,
                "all_arrivals": len(all_for),
                "penalty_anchor": sum(r["penalty_anchor"] for r in all_for),
                "incomplete_np": sum(
                    not r["penalty_anchor"] and not r["complete"] for r in all_for
                ),
                "complete_np": len(selected),
                "all_assigned": sum(r["episode_id"] in ids for r in all_for),
                "all_primary_matched": sum(
                    support.get(r["episode_id"], {}).get("supported", False) for r in all_for
                ),
                "complete_primary_matched": parts["matched_k3"]["arrivals"],
                "interrupted_matched_first_shot_observed": len(interrupted_supported),
            }
        )
        assert reconciled[-1]["all_primary_matched"] == parts["matched_k3"]["arrivals"] + len(
            interrupted_supported
        )
    return rows, reason_rows, reconciled


def darmstadt(contexts, protocol, source_benchmarks, support, outcomes):
    own = {r["episode_id"]: r for r in contexts if r["squad_id"] == 36 and r["style"] == "C0"}
    others = [r for r in contexts if r["squad_id"] != 36 and r["style"] == "C0"]
    minimum = protocol["reference_minimums"]

    def make_reference(branch):
        spec = next(s for s in protocol["sensitivity"] if s["name"] == branch)

        def key(r):
            return tuple(r[f] for f in spec["fields"])

        cells = defaultdict(list)
        for r in others:
            cells[key(r)].append(r)
        eligible_cells = {}
        for k, rows in cells.items():
            if (
                len(rows) >= spec["min_reference_arrivals"]
                and len({r["match_id"] for r in rows}) >= minimum["independent_matches"]
                and len({r["squad_id"] for r in rows}) >= minimum["distinct_teams"]
            ):
                eligible_cells[k] = (
                    sum(r["shot"] for r in rows) / len(rows),
                    math.fsum(r["npxg"] for r in rows) / len(rows),
                )
        return {eid: eligible_cells[key(r)] for eid, r in own.items() if key(r) in eligible_cells}

    six, five = make_reference("primary"), make_reference("without_pressure")
    assert six.keys() <= five.keys() and set(six) == {
        eid for eid in own if support[eid]["supported"]
    }
    extra = sorted(five.keys() - six.keys())
    comparisons = []
    for branch, population, ids, ref in [
        ("six_fields_primary", "primary_targets", sorted(six), six),
        ("five_fields_same_primary_targets", "primary_targets", sorted(six), five),
        ("five_fields_all_supported", "five_field_targets", sorted(five), five),
        ("five_fields_added_targets", "new_five_field_targets", extra, five),
    ]:
        total_shots = sum(own[e]["shot"] for e in ids)
        total_xg = math.fsum(own[e]["npxg"] for e in ids)
        expected_shots = math.fsum(ref[e][0] for e in ids)
        expected_xg = math.fsum(ref[e][1] for e in ids)
        own_quality = total_xg / total_shots
        reference_quality = expected_xg / expected_shots
        comparisons.append(
            {
                "branch": branch,
                "target_population": population,
                "arrivals": len(ids),
                "shots": total_shots,
                "first_npxg": total_xg,
                "own_quality": own_quality,
                "expected_shots": expected_shots,
                "expected_npxg": expected_xg,
                "reference_quality": reference_quality,
                "quality_delta": own_quality - reference_quality,
            }
        )
    for i, b in [(0, "primary"), (2, "without_pressure")]:
        old = next(
            r
            for r in source_benchmarks
            if r["squad_id"] == 36 and r["style"] == "C0" and r["branch"] == b
        )
        assert (
            old["matched_arrivals"] == comparisons[i]["arrivals"]
            and old["observed_first_shots"] == comparisons[i]["shots"]
        )
        assert math.isclose(old["quality_delta"], comparisons[i]["quality_delta"], abs_tol=1e-11)
    added = [
        {
            "episode_id": e,
            "match_id": own[e]["match_id"],
            "first_shot_id": outcomes[e]["first_shot_id"],
            "first_np_shot": own[e]["shot"],
            "first_npxg": own[e]["npxg"],
            "expected_shots_without_pressure": five[e][0],
            "expected_npxg_without_pressure": five[e][1],
        }
        for e in extra
    ]
    return comparisons, added


def tables(sources=SOURCES):
    outcomes = keyed(read(sources["outcomes"]), "episode_id")
    support = keyed(read(sources["support"]), "episode_id")
    clubs = {r["id"]: r["name"] for r in read(sources["clubs"])}
    scope, reasons, observed = coverage(
        list(outcomes.values()), support, clubs, keyed(read(sources["shots"]), "shot_id")
    )
    effects, extra = darmstadt(
        read(sources["context"]),
        read(sources["protocol"]),
        read(sources["benchmarks"]),
        support,
        outcomes,
    )
    tables = {
        "entry_threat_by_team.csv": scope,
        "unassigned_reasons_by_team.csv": reasons,
        "all_arrival_accounting.csv": observed,
        "darmstadt_pressure_decomposition.csv": effects,
        "darmstadt_added_targets.csv": extra,
    }

    def result_counts(key):
        return {r["coverage_group"]: r[key] for r in scope if r["squad_id"] is None}

    shot_totals = result_counts("first_np_shots")
    xg_totals = result_counts("first_npxg")
    summary = {
        "population": "All eligible first final-third entries. Threat coverage uses complete, non-penalty entries and first non-penalty shots only.",
        "league_accounting": observed[0],
        "clubs": len(clubs),
        "league_complete_first_shots": shot_totals,
        "league_complete_first_npxg": xg_totals,
        "share_first_shots_outside_primary": 1
        - shot_totals["matched_k3"] / shot_totals["all_complete_np"],
        "share_first_npxg_outside_primary": 1
        - xg_totals["matched_k3"] / xg_totals["all_complete_np"],
        "validated_unique_first_shot_ids": shot_totals["all_complete_np"],
        "darmstadt_population": "C0, same-context conditional reference with the other 17 teams. Six-field and five-field published totals are reproduced; same-target and added-target comparisons are post hoc point estimates.",
        "darmstadt": effects,
        "sources_sha256": {
            p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.name:
            hashlib.sha256(p.read_bytes()).hexdigest() for p in sources.values()
        },
    }
    return tables, summary


def run(audit=False, *, out=OUT, sources=SOURCES):
    outputs, summary = tables(sources)
    if not audit:
        out.mkdir(parents=True, exist_ok=True)
        for name, rows in outputs.items():
            with (out / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        (out / "coverage_audit.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    for name, rows in outputs.items():
        with (out / name).open(encoding="utf-8", newline="") as stream:
            saved = list(csv.DictReader(stream))
        assert saved == [{k: "" if v is None else str(v) for k, v in r.items()} for r in rows], name
    assert read(out / "coverage_audit.json") == summary
    print(
        json.dumps(
            {
                "status": "PASS",
                "club_count": summary["clubs"],
                "verified_first_shots": summary["validated_unique_first_shot_ids"],
                "tables": {k: len(v) for k, v in outputs.items()},
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit", action="store_true", help="Read and verify the existing tables without writing."
    )
    run(parser.parse_args().audit)
