#!/usr/bin/env python3
"""Independent numeric/coverage QA for the rendered football reporting layer."""

import gzip
import hashlib
import json
import re
from pathlib import Path

BASE = Path(__file__).resolve().parents[3]
OUT = BASE / "outputs/football_diagnostics_v1"
OPP = BASE / "outputs/opportunity_state_v1"
CHECKS = []


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(name, condition, detail=None):
    CHECKS.append({"name": name, "pass": bool(condition), "detail": detail})


def displayed(cell):
    return [float(x) for x in re.findall(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?", cell)]


def numerical(name, cell, expected, tolerance=0.00500001):
    values = displayed(cell)
    check(
        name,
        len(values) == len(expected)
        and all(abs(x - y) <= tolerance for x, y in zip(values, expected)),
        {"displayed": cell, "expected": expected},
    )


def table(md, header):
    lines = md.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header))
    result = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        result.append([x.strip() for x in line.split("|")[1:-1]])
    return result


def metric(name, cell, obj, scale=100):
    if obj is None:
        check(name, cell == "—", cell)
    else:
        numerical(
            name, cell, [obj["estimate"] * scale, obj["ci95"][0] * scale, obj["ci95"][1] * scale]
        )


def main():
    doc = OUT / "90场机会与球队技术诊断报告_v1.md"
    md = doc.read_text(encoding="utf-8")
    registry = read(
        BASE / "outputs/joint_pattern_freeze_v2/evidence/display_pattern_registry.json"
    )["patterns"]
    aliases = read(OUT / "all48_alias_registry.json")
    meta = {r["pattern_id"]: r for r in aliases}
    pats = {
        r["pattern_id"]: r
        for r in rows(OPP / "all48_pattern_opportunity_summary.jsonl.gz")
        if r["split"] == "validation"
    }
    teams = {
        r["team_name"]: r
        for r in rows(OPP / "all18_team_arrival_portraits.jsonl.gz")
        if r["split"] == "validation"
    }
    team_order = [r["team_name"] for r in sorted(teams.values(), key=lambda x: x["squad_id"])]
    usage = {
        (r["squad_id"], r["pattern_id"]): r
        for r in rows(OPP / "all18_teams_all48_usage.jsonl.gz")
        if r["split"] == "validation"
    }
    plan = read(OUT / "reporting_plan.json")
    brief = read(OUT / "diagnostic_summary.json")
    audit = read(OPP / "independent_review/final_opportunity_independent_audit.json")
    check("independent_opportunity_audit_PASS", audit["status"] == "PASS")
    check(
        "48_alias_registry_exact_pattern_order",
        [r["pattern_id"] for r in aliases] == [r["pattern_id"] for r in registry],
    )
    check("48_alias_unique", len(meta) == 48 and len({r["alias"] for r in aliases}) == 48)
    team_table = table(md, "| 球队 | 主到达/完整 |")
    check("whole_arrival_table_all18_provider_order", [r[0] for r in team_table] == team_order)
    for cells in team_table:
        t = teams[cells[0]]
        prefix = f"team:{cells[0]}"
        numerical(
            prefix + ":arrival_and_complete",
            cells[1],
            [t["main_arrivals"], t["complete_defined_windows"]],
            0,
        )
        numerical(
            prefix + ":unknown",
            cells[2],
            [100 * (1 - t["known_whole_episode_pattern_absence"] / t["main_arrivals"])],
            0.05000001,
        )
        numerical(
            prefix + ":unassigned",
            cells[3],
            [100 * t["unassigned_cluster_arrivals"] / t["main_arrivals"]],
            0.05000001,
        )
        metric(prefix + ":raw_shots_complete", cells[4], t["complete_shots_per_arrival"])
        metric(prefix + ":raw_npxg_complete", cells[5], t["complete_nonpenalty_xg_per_arrival"])
        numerical(
            prefix + ":all_observed_shot_quality_and_n",
            cells[6],
            [t["conditional_shot_xg"]["mean"], t["conditional_shot_xg"]["count"]],
        )
    fixed_team = table(md, "| 球队 | 横传→横向带球 PS-C02 |")
    check("fixed3_processes_all18_provider_order", [r[0] for r in fixed_team] == team_order)
    for cells in fixed_team:
        t = teams[cells[0]]
        for i, spec in enumerate(plan["expository_coarse_routes"]):
            d = usage[(t["squad_id"], spec["pattern_id"])]["direct_standardization_observed_use"]
            numerical(
                f"fixed3_usage:{cells[0]}:{i}",
                cells[i + 1],
                [d["team_standardized_use_per100"], d["difference_percentage_points"]],
            )
            check(
                f"fixed3_no_CI:{cells[0]}:{i}", "[" not in cells[i + 1] and "]" not in cells[i + 1]
            )
        numerical(f"fixed3_coverage:{cells[0]}", cells[-1], [100 * d["reference_coverage"]])
    full = table(md, "| 别名 / 固定ID |")
    ids = [re.search(r"`([^`]+)`", cells[0]).group(1) for cells in full]
    check(
        "all48_opportunity_table_exact_registry_order", ids == [r["pattern_id"] for r in registry]
    )
    for pid, cells in zip(ids, full):
        r = pats[pid]
        check(pid + ":alias", cells[0].startswith(meta[pid]["alias"] + " "))
        numerical(
            pid + ":completion_denominator",
            cells[1],
            [r["completion_arrivals"], r["complete_followup_completions"]],
            0,
        )
        numerical(pid + ":matches", cells[2], [r["unique_matches"]], 0)
        metric(pid + ":shot_rate", cells[3], r["complete_any_shot_rate"])
        metric(pid + ":npxg", cells[4], r["complete_nonpenalty_xg_per_completion"])
        numerical(
            pid + ":BOX_actual_risk_and_rate",
            cells[5],
            [r["first_BOX_known_outcome_count"], 100 * r["first_BOX_known_rate"]["estimate"]],
        )
        numerical(
            pid + ":all_shot_quality",
            cells[6],
            [r["conditional_shot_xg"]["mean"], r["conditional_shot_xg"]["count"]],
        )
    fixed = table(md, "| 固定过程（全比分） |")
    check(
        "semantic3_fixed_allscore_rows",
        [r[0] for r in fixed]
        == [meta[r["pattern_id"]]["alias"] for r in plan["expository_coarse_routes"]],
    )
    for spec, cells in zip(plan["expository_coarse_routes"], fixed):
        r = pats[spec["pattern_id"]]
        numerical(
            r["pattern_id"] + ":expository_completion", cells[1], [r["completion_arrivals"]], 0
        )
        metric(r["pattern_id"] + ":expository_shots", cells[2], r["complete_any_shot_rate"])
        numerical(
            r["pattern_id"] + ":expository_NP_quality",
            cells[3],
            [
                r["conditional_nonpenalty_shot_xg"]["mean"],
                r["conditional_nonpenalty_shot_xg"]["count"],
            ],
            0.00050001,
        )
        metric(
            r["pattern_id"] + ":expository_npxg",
            cells[4],
            r["complete_nonpenalty_xg_per_completion"],
        )
        numerical(
            r["pattern_id"] + ":expository_remaining",
            cells[5],
            [r["remaining_observed_seconds"]["median"]],
        )
    state = {
        (meta[r["pattern_id"]]["alias"], tuple(r["value"])): r
        for r in rows(OPP / "all48_completion_state_strata.jsonl.gz")
        if r["split"] == "validation" and r["dimension"] == "score_time_11v11"
    }
    st = table(md, "| 固定路径 | 完成时比分 / 分钟 |")
    check("all3x9_score_time_rows", len(st) == 27)
    for cells in st:
        key = cells[0], tuple(cells[1].split(" / "))
        r = state[key]
        numerical(
            str(key) + ":state_actual_complete",
            cells[2],
            [r["completion_arrivals"], r["complete_followup_completions"]],
            0,
        )
        metric(str(key) + ":state_shots", cells[3], r["complete_any_shot_rate"])
        metric(str(key) + ":state_npxg", cells[4], r["complete_nonpenalty_xg_per_completion"])
        if r["remaining_observed_seconds"]["median"] is None:
            check(str(key) + ":state_empty_remaining", cells[5] == "—")
        else:
            numerical(
                str(key) + ":state_remaining", cells[5], [r["remaining_observed_seconds"]["median"]]
            )
    cards = read(OUT / "all18_football_diagnostic_cards.json")
    check("all18_json_cards_provider_order", [r["team_name"] for r in cards] == team_order)
    check(
        "all18_cards_same_whole_arrival_facts",
        all(r["whole_arrival_portrait"] == teams[r["team_name"]] for r in cards),
    )
    check(
        "all18_cards_all3_fixed_semantic_processes",
        all(
            [x["pattern_id"] for x in r["fixed_semantic_process_views"]]
            == [x["pattern_id"] for x in plan["expository_coarse_routes"]]
            for r in cards
        ),
    )
    check(
        "no_finishing_claim_fields",
        all(r["goal_finishing_status"] == "NOT_AUDITED_NULL" for r in cards),
    )
    check(
        "summary_all48_all18_actual_denominators",
        brief["validation_main_arrivals"] == 6836
        and brief["validation_complete_arrival_windows"] == 6724
        and brief["validation_whole_episode_absence_known"] == 6125
        and brief["team_pattern_cells"] == 864
        and brief["all48_league_complete_outcome_threshold_met"] == 48,
    )
    check(
        "score_time_432_and_actual_eligible",
        brief["score_time_11v11_cells"] == len(state) == 432
        and brief["score_time_11v11_cells_threshold_met"]
        == sum(r["descriptive_interpretation_eligible"] for r in state.values()),
    )
    base = {
        meta[r["ordered_pattern_id"]]["alias"]: r
        for r in rows(OPP / "ordered_unordered_completion_context.jsonl.gz")
        if r["split"] == "validation"
    }
    bt = table(md, "| 有序解释项 |")
    check("ordered_unordered_all3_expository_rows", len(bt) == 3)
    for cells in bt:
        r = base[cells[0]]
        check(
            cells[0] + ":unordered_alias",
            cells[1] == meta[r["unordered_baseline_pattern_id"]]["alias"],
        )
        numerical(
            cells[0] + ":unordered_matched_parents",
            cells[2],
            [r["paired_parent_count"], r["ordered_parent_count"]],
            0,
        )
        numerical(
            cells[0] + ":unordered_same_event", cells[3], [r["same_completion_event_count"]], 0
        )
        numerical(
            cells[0] + ":unordered_anchor_delta",
            cells[4],
            [r["ordered_minus_set_completion_seconds"]["median"]],
        )
    supply = {
        r["supply_type"]: r
        for r in rows(OPP / "supply_type_contact_observability.jsonl.gz")
        if r["split"] == "validation" and r["squad_id"] == "ALL"
    }
    st = table(md, "| 供球类型 |")
    check("all_supply_types_retained", {r[0] for r in st} == set(supply) and len(st) == len(supply))
    for cells in st:
        r = supply[cells[0]]
        numerical(cells[0] + ":supply_action_denominator", cells[1], [r["all_supply_actions"]], 0)
        for i, key in enumerate(
            [
                "confirmed_teammate_contact_fraction",
                "confirmed_opponent_contact_fraction",
                "unresolved_contact_fraction",
            ],
            start=2,
        ):
            numerical(cells[0] + ":" + key, cells[i], [100 * r[key]])
    for path, declared in brief["sources"].items():
        check("source_binding:" + path, sha(BASE / path) == declared)
    forbidden = ["证明传中更优", "证明有效套路", "验证集纯外部测试"]
    check("no_forbidden_positive_claims", not any(x in md for x in forbidden))
    for literal in [
        "没有标准化CI",
        "全部已见SHOT（含点球",
        "550个唯一射门",
        "3,711条",
        "后次修复发生在部分验证读取后",
        "PS-C08/PS-C09",
        "PS-C11",
    ]:
        check("required_disclosure:" + literal, literal in md)
    images = {}
    for name in ["all18_arrival_opportunity.png", "all18_all24_ordered_usage.png"]:
        p = OUT / name
        check("plot_exists:" + name, p.exists() and p.stat().st_size > 10000)
        images[name] = {"bytes": p.stat().st_size, "sha256": sha(p)}
    failures = [r for r in CHECKS if not r["pass"]]
    result = {
        "schema_version": "football_reporting_numeric_review_v1",
        "status": "PASS" if not failures else "FAIL",
        "date": "2026-11-25",
        "reviewer": "opportunity_protocol_prep",
        "script_sha256": sha(BASE / "src/report_football_diagnostics_v1.py"),
        "report_sha256": sha(doc),
        "opportunity_manifest_sha256": sha(OPP / "delivery_manifest.json"),
        "independent_opportunity_audit_sha256": sha(
            OPP / "independent_review/final_opportunity_independent_audit.json"
        ),
        "check_count": len(CHECKS),
        "failure_count": len(failures),
        "failures": failures,
        "plots": images,
        "checks": CHECKS,
        "visual_inspection": "SEPARATE_REVIEW_REQUIRED",
        "limits": "Reporting QA does not establish causal tactical effectiveness or remove cohort selectivity.",
    }
    path = OUT / "review/numeric_and_coverage_review.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in {"checks", "plots"}},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
