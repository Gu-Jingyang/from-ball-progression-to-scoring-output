#!/usr/bin/env python3
"""Summarise the 216 development fixtures, one row per team. Run with --audit to check the saved files."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path


BASE = Path(__file__).resolve().parents[2] / "results/final_upgrade"
BRIDGE = BASE / "style_bridge"
WINDOWS = BASE / "team_windows"
TABLE = "18队技术复盘.csv"
GUIDE = "18队字段说明.txt"
GROUPS = ("0", "1", "2", "unassigned")
LABELS = dict(zip(GROUPS, ("短距快接续", "大范围接续", "中等移动接续", "未赋类")))


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def pct(count, denominator):
    return f"{100 * count / denominator:.2f}" if denominator else ""


def sum_fields(items):
    total = Counter()
    for item in items:
        total.update(item)
    return total


def build():
    # Only the team ID and its Chinese display name are used from the published season cards.
    names = {r["squad_id"]: r["球队"] for r in rows(BASE / "league/club_scorecards_18.csv")}
    profiles = {
        r["squad_id"]: r
        for r in rows(WINDOWS / "club_profiles.csv")
        if r["scope"] == "all_development"
    }
    assert len(names) == len(profiles) == 18 and set(names) == set(profiles)
    parts = defaultdict(Counter)
    context = defaultdict(Counter)
    entry_ids, observed_shot_ids = set(), set()
    fixture_ids = set()
    for entry in rows(BRIDGE / "entry_ledger.csv.gz"):
        sid = entry["squad_id"]
        assert sid in names and entry["club"] == profiles[sid]["club"]
        eid = entry["episode_id"]
        assert eid not in entry_ids
        entry_ids.add(eid)
        fixture_ids.add(entry["match_id"])
        group = entry["sequence_component_group"]
        assert group in LABELS
        counts = parts[sid, group]
        counts["entries"] += 1
        context[sid][entry["window_context"]] += 1
        status = entry["outcome_status"]
        if entry["observed_first_shot_id"]:
            shot_id = entry["observed_first_shot_id"]
            assert shot_id not in observed_shot_ids
            observed_shot_ids.add(shot_id)
            counts["observed_shots"] += 1
        counts[status] += 1
        if entry["outcome_eligible"] == "1":
            counts["assessable"] += 1
            counts["shots"] += int(entry["primary_first_np_shot"])
            counts["xg"] += Decimal(entry["primary_first_npxg"])
        else:
            assert not entry["primary_first_np_shot"] and not entry["primary_first_npxg"]
    assert len(fixture_ids) == 216
    # Cross-check each team's component totals against the existing 1,296-row reference.
    reference = defaultdict(Counter)
    for cell in rows(BRIDGE / "all18_window_component_outcomes.csv"):
        if cell["cohort"] == "all_development":
            bucket = reference[cell["squad_id"], cell["sequence_component_group"]]
            for field, col in [
                ("entries", "entries"),
                ("assessable", "count_outcome_eligible"),
                ("shots", "first_np_shots"),
                ("xg", "first_npxg"),
            ]:
                bucket[field] += Decimal(cell[col])
    assert all(
        parts[key][field] == val for key, check in reference.items() for field, val in check.items()
    )

    output = []
    for sid in sorted(profiles, key=int):
        profile = profiles[sid]
        total = sum_fields(parts[sid, group] for group in GROUPS)
        assigned = total["entries"] - parts[sid, "unassigned"]["entries"]
        eligible_windows = int(profile["eligible_windows"])
        all_windows = int(profile["windows"])
        assert all_windows == 6 * int(profile["matches_with_windows"])
        assert (
            total["observed_shots"]
            == total["shots"]
            + total["incomplete_first_np_shot_observed"]
            + total["penalty_at_entry"]
        )
        assert (
            total["entries"]
            == total["assessable"]
            + total["incomplete_first_np_shot_observed"]
            + total["incomplete_first_shot_unknown"]
            + total["penalty_at_entry"]
        )
        result = {
            "球队": names[sid],
            "可测窗口": eligible_windows,
            "全部窗口": all_windows,
            "窗口可测率(%)": pct(eligible_windows, all_windows),
            "每脚平均横移(米)": f"{Decimal(profile['geography_axis']):.2f}",
            "有向三角闭合系数": f"{Decimal(profile['connectivity_axis']):.4f}",
            "全部入口": total["entries"],
            "可测窗口内入口": total["entries"]
            - context[sid]["ineligible_regulation"]
            - context[sid]["stoppage"],
            "四步入组": assigned,
            "四步入组占全部入口(%)": pct(assigned, total["entries"]),
            "可评入口": total["assessable"],
            "全部已记录首射": total["observed_shots"],
            "可评非点球首射": total["shots"],
            "可评首射NPxG": f"{total['xg']:.5f}",
            "每百可评入口首射": f"{100 * total['shots'] / total['assessable']:.2f}",
            "每百可评入口首射NPxG": f"{100 * total['xg'] / total['assessable']:.3f}",
        }
        for group in GROUPS:
            label = LABELS[group]
            counts = parts[sid, group]
            result[label + "入口"] = counts["entries"]
            if group != "unassigned":
                result[label + "占四步(%)"] = pct(counts["entries"], assigned)
            result[label + "可评入口"] = counts["assessable"]
            result[label + "首射"] = counts["shots"]
            result[label + "首射NPxG"] = f"{counts['xg']:.5f}"
        result["未赋类占可评首射(%)"] = pct(parts[sid, "unassigned"]["shots"], total["shots"])
        output.append(result)
    overall = sum_fields(parts.values())
    published = json.loads((BRIDGE / "summary.json").read_text(encoding="utf-8"))["all_development"]
    assert len(entry_ids) == overall["entries"] == published["entries"]
    assert len(observed_shot_ids) == overall["observed_shots"]
    assert overall["shots"] == published["first_np_shots"] and overall["xg"] == Decimal(
        str(published["first_npxg"])
    )
    assert overall["assessable"] == published["count_outcome_eligible"]
    assert sum(r["四步入组"] for r in output) == published["assigned_entries"]
    return output, overall


def make_guide(table, total):
    by_name = {row["球队"]: row for row in table}
    dortmund, leverkusen = by_name["多特蒙德"], by_name["勒沃库森"]
    assigned = sum(r["四步入组"] for r in table)
    no_label_shots = sum(r["未赋类首射"] for r in table)
    return f"""18队技术复盘 · 2023/24德甲开发期

范围与读法
本表统计2023年8月18日至2024年3月3日的216场比赛，每队24场。18行按供应商球队编号排列。先读球队在常规时间怎样传球，再读其全部前场入口有多少次形成首射，再用右侧分组查这些首射来自哪些接续。

球队传球环境
每队每半场分三个15分钟常规时间窗，每队共144个窗口。可测率是可测窗口数除以全部窗口数。所有球队共有{sum(r["可测窗口"] for r in table):,}/{sum(r["全部窗口"] for r in table):,}个可测窗口。可测窗口至少有20次在同一窗口内确认队友接到的开放比赛传球，并通过位置信息和录像缺口等检查。先在20传样本上测量，再对一个窗口的首、中、末样本取平均，最后对该队可测窗口等权平均。
“每脚平均横移”以米计，取传球起点与终点的横向坐标差的绝对值。“有向三角闭合系数”度量不同队友之间实际传球联系形成三角的程度，取值0至1。三次联系可以发生在不同回合。比如勒沃库森在{leverkusen["可测窗口"]}个可测窗口平均每脚横移{leverkusen["每脚平均横移(米)"]}米，多特蒙德在{dortmund["可测窗口"]}个窗口为{dortmund["每脚平均横移(米)"]}米。前者的三角系数为{leverkusen["有向三角闭合系数"]}，后者为{dortmund["有向三角闭合系数"]}。

进攻入口与首射
“全部入口”是每个已登记控球过程首次进入进攻三区的次数，含补时和所在窗口未达画像门槛的入口。“可测窗口内入口”计算其中落在可测常规时间窗口内的入口。“四步入组”要求同一局部进攻链在首射前有连续四次可核验传带，既可刚好四步，也可有后续动作。四步入组占全部入口的百分比与三类接续分别占入组入口的百分比使用不同分母。
“全部已记录首射”包含每个入口在其进攻过程中实际看见的首脚，包括点球和首射已看见但随后记录中断的过程。“可评入口”要求全过程观察完整、首射结局可判断且入口并非点球。该分母内形成的第一脚非点球射门计入“可评非点球首射”。逐脚累加供应商记录的起脚前 xG（KPI 82），得到“可评首射NPxG”。完整无射门者数值为零。每百入口的两列都除以该队的可评入口数并乘100。

四种接续分组
以原始时空模型的已保存归属为准。短距快接续（成分0）、大范围接续（成分1）和中等移动接续（成分2）描述四次动作之间三个过渡的时间间隔和动作起点的移动特点。“大范围”一类在复核期横移更远、包含传中的比例较高，每个实例仍以其真实事件为准。各组“入口”是该类型所有入口，“占四步”以该队四步入组数为分母。“可评入口”“首射”“首射NPxG”给出该组的完整非点球分母、首射分子和对应的起脚前xG总和。用首射除以该组可评入口可得形成率，用首射NPxG除以首射可得单脚质量。
未赋类包括射门前不足四次动作以及前四步跨过局部链断点的入口。最后一列以该队所有可评非点球首射为分母。四种分组各自的入口、可评入口、首射和首射NPxG分别相加，逐队可核回球队总数。完整窗口可能包含入场后的传球，环境与四步会共用动作。比较适用于回顾这批比赛中出现的阶段和结果，训练收益需另有验证。

联赛对账
18队共有{total["entries"]:,}个入口，{assigned:,}个四步入组，{total["assessable"]:,}个入口可评。全部已观察首射有{total["observed_shots"]:,}脚，其中{total["shots"]:,}脚来自可评非点球入口，{total["incomplete_first_np_shot_observed"]}脚出现在随后中断的观察，另有{total["penalty_at_entry"]}脚点球。{total["incomplete_first_shot_unknown"]}个中断入口没有可确认的首射结局。可评首射NPxG合计{total["xg"]:.5f}，其中未赋类入口贡献{no_label_shots:,}脚首射。

复算来源
球队窗口数据取自 results/final_upgrade/team_windows/club_profiles.csv 的 all_development 行。入口与首射取自 results/final_upgrade/style_bridge/entry_ledger.csv.gz。逐队四类汇总同时对回 all18_window_component_outcomes.csv。程序使用既有球队手册中的中文队名。在 Group 根目录运行 python code/final_upgrade/club_review_table.py --audit 可复算全部18行并比较两个交付文件。
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BRIDGE)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    table, total = build()
    csv_text = io.StringIO(newline="")
    writer = csv.DictWriter(csv_text, fieldnames=table[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    files = {
        TABLE: csv_text.getvalue().encode("utf-8-sig"),
        GUIDE: make_guide(table, total).encode("utf-8"),
    }
    if args.audit:
        for name, data in files.items():
            assert (args.out / name).read_bytes() == data, name
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            (args.out / name).write_bytes(data)
    print(
        json.dumps(
            {
                "teams": len(table),
                "entries": total["entries"],
                "assessable": total["assessable"],
                "primary_first_shots": total["shots"],
                "first_npxg": str(total["xg"]),
                "status": "PASS",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
