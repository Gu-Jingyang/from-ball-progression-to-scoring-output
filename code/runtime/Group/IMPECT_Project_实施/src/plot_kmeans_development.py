#!/usr/bin/env python3
"""Export development-only scientific K-means figures from saved diagnostics.

This plotting script neither fits nor selects a model.  It displays every
cluster of the frozen full36 k=2 baseline and k=7 complete candidate diagnostic,
including the unassigned population. Conditional supply means with fewer than 20 applicable windows
are masked visually but retained, unmodified, in the source-value table.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np


BRANCHES = ["full36", "without_scale34", "scale_only2"]
BRANCH_LABELS = {
    "full36": "含规模：36维",
    "without_scale34": "去规模：34维",
    "scale_only2": "仅规模：2维",
}
GROUPS = ["space", "direction", "depth", "supply", "carry", "continuation", "scale"]
GROUP_LABELS = {
    "space": "横向空间",
    "direction": "方向/位移",
    "depth": "纵深",
    "supply": "供球形式",
    "carry": "持球构成",
    "continuation": "动作接续",
    "scale": "动作数/时长",
}
GROUP_COLORS = ["#96B5C5", "#BBD1DC", "#9CBF9C", "#3C8A9D", "#D49A55", "#B4A5C7", "#D87066"]
FEATURES = [
    "carry_share",
    "cross_share",
    "ground_pass_share",
    "aerial_pass_share",
    "header_pass_share",
    "start_middle_third_share",
    "end_opponent_box_share",
    "backward_share",
    "depth_advance_share",
]
FEATURE_LABELS = [
    "持球占比",
    "传中*",
    "地面传球*",
    "空中传球*",
    "头球传球*",
    "中场起点",
    "禁区终点†",
    "后向动作",
    "跨层推进",
]
SUPPLY_FEATURES = {"cross_share", "ground_pass_share", "aerial_pass_share", "header_pass_share"}
MAIN_N, ELIGIBLE_N, UNASSIGNED_N = 16266, 14317, 1949
MASK_APPLICABLE_N = 20


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def configure_font():
    candidates = [
        Path("/System/Library/Fonts/STHeiti Medium.ttc"),
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
    ]
    font_path = next((p for p in candidates if p.exists()), None)
    if font_path is None:
        raise RuntimeError("No verified CJK font found; specify an installed font before plotting")
    font_manager.fontManager.addfont(str(font_path))
    font = font_manager.FontProperties(fname=str(font_path))
    plt.rcParams.update(
        {
            "font.family": font.get_name(),
            "font.size": 11,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#273642",
            "text.color": "#273642",
            "xtick.color": "#50606C",
            "ytick.color": "#50606C",
            "axes.edgecolor": "#C8D1D8",
            "savefig.facecolor": "white",
        }
    )
    return str(font_path)


def save(fig, output, stem):
    # Missing glyphs are an export failure, rather than silently delivering tofu.
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Glyph .* missing from font")
        fig.canvas.draw()
        fig.savefig(output / f"{stem}.png", dpi=190)
        fig.savefig(output / f"{stem}.pdf")
    plt.close(fig)


def figure_grid(summary, results, output):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.9))
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.25, top=0.72, wspace=0.30)
    fig.suptitle(
        "开发候选网格：每种表示分别判断 k", x=0.065, y=0.95, ha="left", fontsize=19, weight="bold"
    )
    fig.text(
        0.065,
        0.86,
        "相同的 14,317 条开发样本；k=2–8，每个 k 为 5 个种子，silhouette 使用同一抽样ID。",
        fontsize=11,
    )
    plot_values = []
    for ax, branch, color in zip(axes, BRANCHES, ["#287B8E", "#A36E31", "#6E6298"]):
        rows = sorted([r for r in summary if r["branch"] == branch], key=lambda r: r["k"])
        x, med, low, high = [], [], [], []
        for row in rows:
            vals = [
                r["silhouette"] for r in results if r["branch"] == branch and r["k"] == row["k"]
            ]
            x.append(row["k"])
            med.append(row["median_silhouette"])
            low.append(min(vals))
            high.append(max(vals))
            plot_values.append(
                {
                    "branch": branch,
                    "k": row["k"],
                    "median": med[-1],
                    "min_seed": low[-1],
                    "max_seed": high[-1],
                    "seed_values": vals,
                }
            )
        ax.fill_between(x, low, high, color=color, alpha=0.17, linewidth=0)
        ax.vlines(x, low, high, color=color, lw=2)
        ax.plot(x, med, "o-", color=color, lw=1.8, ms=6)
        ax.set_title(BRANCH_LABELS[branch], loc="left", fontsize=13, pad=16, weight="bold")
        ax.set_xticks(x)
        ax.set_xlabel("簇数 k", labelpad=9)
        ax.set_ylabel("Silhouette（本表示空间）")
        ax.grid(axis="y", color="#DCE3E8", linewidth=0.7)
        margin = max((max(high) - min(low)) * 0.2, 0.01)
        ax.set_ylim(min(low) - margin, max(high) + margin)
        if branch == "full36":
            for k in (2, 7):
                row = next(r for r in rows if r["k"] == k)
                ax.annotate(
                    f"数值候选 k={k}",
                    (k, row["median_silhouette"]),
                    xytext=(4, 12),
                    textcoords="offset points",
                    fontsize=10,
                    color=color,
                )
    fig.text(
        0.065,
        0.13,
        "点/线：跨种子中位数；阴影及竖线：5 个种子的最小–最大值（不是置信区间）。",
        fontsize=10,
    )
    fig.text(
        0.065,
        0.075,
        "各 panel 的纵轴独立；不能按不同特征空间的 silhouette 高低裁决哪种表示更有战术价值。",
        fontsize=10,
        weight="bold",
    )
    save(fig, output, "01_candidate_grid")
    return plot_values


def figure_profiles(diagnostics, output):
    fig = plt.figure(figsize=(17.3, 11.8))
    fig.subplots_adjust(left=0.07, right=0.95, bottom=0.22, top=0.80)
    gs = fig.add_gridspec(
        2, 3, width_ratios=[3.2, 9.5, 1.35], height_ratios=[3, 8], hspace=0.52, wspace=0.17
    )
    fig.suptitle(
        "full36：完整簇构成与行为画像", x=0.07, y=0.955, ha="left", fontsize=20, weight="bold"
    )
    fig.text(
        0.07, 0.905, "k=2 保留为粗行为基线，k=7 为完整候选诊断；均不作战术风格命名。", fontsize=11
    )
    fig.text(
        0.07,
        0.865,
        "全部 16,266 次主到达：14,317 条可赋类 + 1,949 条未赋类；簇编号只在各自方案内有意义。",
        fontsize=11,
    )
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#F3F5F6")
    raw_values = []
    image = None
    for section, k in enumerate((2, 7)):
        profiles = sorted(diagnostics[f"full36:k{k}"]["profiles"], key=lambda r: r["cluster"])
        if sum(p["n"] for p in profiles) != ELIGIBLE_N:
            raise ValueError(f"profile population mismatch k={k}")
        nrows = k + 1
        axbar, axheat, axcount = [fig.add_subplot(gs[section, j]) for j in range(3)]
        labels = [f"C{p['cluster']}" for p in profiles] + ["未赋类"]
        counts = [p["n"] for p in profiles] + [UNASSIGNED_N]
        shares = np.array(counts) / MAIN_N
        y = np.arange(nrows)
        bar_colors = ["#338298"] * k + ["#B9C1C8"]
        bars = axbar.barh(y, shares, height=0.66, color=bar_colors)
        bars[-1].set_hatch("///")
        bars[-1].set_edgecolor("#909AA3")
        for idx, (n, share) in enumerate(zip(counts, shares)):
            axbar.text(share + 0.018, idx, f"{n:,}  /  {share:.1%}", va="center", fontsize=10)
        axbar.set_xlim(0, 0.94)
        axbar.set_yticks(y, labels)
        axbar.invert_yaxis()
        axbar.set_xticks([0, 0.3, 0.6, 0.9])
        axbar.xaxis.set_major_formatter(PercentFormatter(1))
        axbar.set_title(f"k={k} · 占全部主到达", loc="left", fontsize=13, weight="bold", pad=16)
        axbar.grid(axis="x", color="#E4E9ED", lw=0.7)
        axbar.set_axisbelow(True)
        axbar.spines["left"].set_visible(False)
        values = np.full((nrows, len(FEATURES)), np.nan)
        for i, p in enumerate(profiles):
            for j, feature in enumerate(FEATURES):
                stat = p["features"][feature]
                masked = stat["mean"] is None or (
                    feature in SUPPLY_FEATURES and stat["n"] < MASK_APPLICABLE_N
                )
                if not masked:
                    values[i, j] = stat["mean"]
                raw_values.append(
                    {
                        "model": f"full36:k{k}",
                        "cluster": p["cluster"],
                        "cluster_n": p["n"],
                        "main_denominator": MAIN_N,
                        "share_all_main": p["n"] / MAIN_N,
                        "feature": feature,
                        "applicable_windows_n": stat["n"],
                        "mean_original": stat["mean"],
                        "visually_masked": masked,
                        "mask_reason": "supply_applicable_n_below_20"
                        if masked and stat["mean"] is not None
                        else ("unknown" if masked else "none"),
                        "action_count_median": p["action_count"]["median"],
                    }
                )
        for feature in FEATURES:
            raw_values.append(
                {
                    "model": f"full36:k{k}",
                    "cluster": "UNASSIGNED",
                    "cluster_n": UNASSIGNED_N,
                    "main_denominator": MAIN_N,
                    "share_all_main": UNASSIGNED_N / MAIN_N,
                    "feature": feature,
                    "applicable_windows_n": None,
                    "mean_original": None,
                    "visually_masked": True,
                    "mask_reason": "unassigned_population_no_cluster_profile",
                    "action_count_median": None,
                }
            )
        image = axheat.imshow(
            values, vmin=0, vmax=1, cmap=cmap, aspect="auto", interpolation="none"
        )
        axheat.set_xticks(np.arange(len(FEATURES)), FEATURE_LABELS, fontsize=10)
        axheat.tick_params(
            axis="x", top=True, labeltop=True, bottom=False, labelbottom=False, length=0, pad=9
        )
        axheat.set_yticks([])
        axheat.set_xticks(np.arange(-0.5, len(FEATURES)), minor=True)
        axheat.set_yticks(np.arange(-0.5, nrows), minor=True)
        axheat.grid(which="minor", color="white", lw=2)
        axheat.tick_params(which="minor", bottom=False, left=False)
        for spine in axheat.spines.values():
            spine.set_visible(False)
        for i, p in enumerate(profiles):
            for j, feature in enumerate(FEATURES):
                stat = p["features"][feature]
                if np.isnan(values[i, j]):
                    label = f"遮罩\nn={stat['n']}" if feature in SUPPLY_FEATURES else "未知"
                    color = "#6F7A83"
                else:
                    label = f"{values[i, j]:.1%}" + (
                        f"\nn={stat['n']:,}" if feature in SUPPLY_FEATURES else ""
                    )
                    color = "white" if values[i, j] > 0.60 else "#273642"
                axheat.text(j, i, label, ha="center", va="center", fontsize=9.2, color=color)
        axheat.text(
            (len(FEATURES) - 1) / 2,
            k,
            "未赋类单列；未补零或按簇均值填补",
            ha="center",
            va="center",
            fontsize=9,
            color="#6F7A83",
        )
        axcount.set_xlim(0, 1)
        axcount.set_ylim(nrows - 0.5, -0.5)
        axcount.set_xticks([])
        axcount.set_yticks([])
        axcount.set_title("动作数\n中位数", fontsize=10, pad=8)
        for i, p in enumerate(profiles):
            axcount.text(
                0.5, i, f"{p['action_count']['median']:g}", ha="center", va="center", fontsize=12
            )
        axcount.text(0.5, k, "—", ha="center", va="center", color="#929CA4")
        for spine in axcount.spines.values():
            spine.set_visible(False)
    cax = fig.add_axes([0.40, 0.143, 0.38, 0.014])
    fig.colorbar(
        image,
        cax=cax,
        orientation="horizontal",
        ticks=[0, 0.25, 0.5, 0.75, 1],
        label="适用窗口的特征比例均值（0–1）",
    )
    fig.text(
        0.07,
        0.092,
        "* 供球形式为含 PASS 的适用窗口等权条件均值，n 为适用窗口数；并非全部动作中的传中/地面球发生率。",
        fontsize=10,
    )
    fig.text(
        0.07,
        0.060,
        "供球适用 n<20 时仅遮罩显示，原值保留于附表；C6 的 n=2 不足以支撑其供球画像，样本未删除。",
        fontsize=10,
    )
    fig.text(
        0.07,
        0.028,
        "† 禁区终点仅为记录动作端点，不能直接认定本队确认进入；未赋类具有选择性。动作数独立列示，不与0–1比例混色。",
        fontsize=10,
    )
    save(fig, output, "02_complete_cluster_profiles")
    with (output / "figure02_profile_values.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(raw_values[0]))
        writer.writeheader()
        writer.writerows(raw_values)
    return raw_values


def figure_stability(diagnostics, stability, comparisons, output):
    keys = ["full36:k2", "without_scale34:k2", "full36:k7", "without_scale34:k7"]
    labels = ["含规模36 · k=2", "去规模34 · k=2", "含规模36 · k=7", "去规模34 · k=7"]
    fig, (ax, axgroups) = plt.subplots(
        2, 1, figsize=(14.3, 10), gridspec_kw={"height_ratios": [1.2, 1]}
    )
    fig.subplots_adjust(left=0.17, right=0.96, top=0.80, bottom=0.24, hspace=0.62)
    fig.suptitle(
        "稳定性、低尾风险与行为组分解", x=0.065, y=0.96, ha="left", fontsize=20, weight="bold"
    )
    fig.text(
        0.065,
        0.905,
        "216 场开发比赛，50 次整场 bootstrap；重拟合后对同一批原开发观察赋类，并与原方案比较。",
        fontsize=11,
    )
    fig.text(
        0.065,
        0.865,
        "区间是重抽样 ARI 的经验 2.5%–97.5% 范围，不是战术收益的置信区间。",
        fontsize=11,
    )
    for i, key in enumerate(keys):
        row = stability[key]["ari"]
        color = "#287B8E" if key.startswith("full36") else "#B47D42"
        ax.hlines(i, row["p025"], row["p975"], color=color, lw=3)
        ax.plot(row["median"], i, "o", color=color, ms=8, zorder=3)
        ax.plot(row["minimum"], i, "x", color="#BC423D", ms=9, mew=2, zorder=4)
        ax.text(
            1.04,
            i,
            f"{row['median']:.3f}  [{row['p025']:.3f}, {row['p975']:.3f}]",
            va="center",
            fontsize=10,
        )
        ax.annotate(
            f"min {row['minimum']:.4f}",
            (row["minimum"], i),
            xytext=(4, -19),
            textcoords="offset points",
            fontsize=9,
            color="#A33834",
        )
    ax.set_yticks(np.arange(4), labels)
    ax.set_ylim(3.55, -0.65)
    ax.set_xlim(-0.02, 1.50)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.axvline(0.6, color="#A2ACB4", ls="--", lw=1)
    ax.text(0.605, -0.48, "预设中位数参考 0.6", fontsize=9, color="#7A858D")
    ax.set_xlabel("与原开发划分的 ARI", labelpad=10)
    ax.set_title(
        "A  点：中位数；线：经验范围；红叉：50 次中的最小值",
        loc="left",
        fontsize=12,
        weight="bold",
        pad=18,
    )
    ax.grid(axis="x", color="#E0E6EA", lw=0.7)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.text(1.04, -0.65, "中位数 [经验范围]", fontsize=10)
    left = np.zeros(4)
    group_values = []
    for group, color in zip(GROUPS, GROUP_COLORS):
        vals = []
        for key in keys:
            data = next(
                (g for g in diagnostics[key]["group_decomposition"] if g["group"] == group), None
            )
            vals.append(data["share_of_between_ss"] if data else 0)
            group_values.append(
                {
                    "model": key,
                    "group": group,
                    "included": data is not None,
                    "share_of_between_ss": data["share_of_between_ss"] if data else None,
                    "between_ss": data["between_ss"] if data else None,
                }
            )
        axgroups.barh(
            np.arange(4),
            vals,
            left=left,
            color=color,
            height=0.65,
            label=GROUP_LABELS[group],
            edgecolor="white",
            lw=0.8,
        )
        for i, value in enumerate(vals):
            if value >= 0.045:
                axgroups.text(
                    left[i] + value / 2,
                    i,
                    f"{value:.1%}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if group in {"supply", "scale"} else "#273642",
                )
        left += vals
    if not np.allclose(left, 1):
        raise ValueError("between-SS contribution does not sum to one")
    axgroups.set_yticks(np.arange(4), labels)
    axgroups.invert_yaxis()
    axgroups.set_xlim(0, 1)
    axgroups.xaxis.set_major_formatter(PercentFormatter(1))
    axgroups.set_xlabel("各模型已包含行为组对加权空间 between-SS 的构成", labelpad=10)
    axgroups.set_title(
        "B  簇间平方和构成：描述分离由哪些输入组形成",
        loc="left",
        fontsize=12,
        weight="bold",
        pad=18,
    )
    axgroups.spines["left"].set_visible(False)
    axgroups.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=4, frameon=False, fontsize=10
    )
    c = {r["k"]: r for r in comparisons}
    fig.text(
        0.065,
        0.115,
        f"同 k 表示对照 ARI：full/去规模 k2={c[2]['full_vs_no_scale_ari']:.3f}、k7={c[7]['full_vs_no_scale_ari']:.3f}；full/仅规模 k2={c[2]['full_vs_scale_only_ari']:.3f}、k7={c[7]['full_vs_scale_only_ari']:.3f}。",
        fontsize=10,
    )
    fig.text(
        0.065,
        0.077,
        "k2 的持球构成与规模耦合较强，不能称纯长度聚类；删除规模组仍可能留下比例颗粒度、适用性等长度代理。",
        fontsize=10,
    )
    fig.text(
        0.065,
        0.039,
        "组贡献为当前输入与权重下的描述分解，不能作独立战术证据或因果重要性；去规模方案未包含规模组。",
        fontsize=10,
    )
    save(fig, output, "03_stability_and_group_decomposition")
    return {
        "bootstrap": {key: stability[key]["ari"] for key in keys},
        "group_decomposition": group_values,
        "representation_comparisons": [c[2], c[7]],
    }


def run(base):
    source = base / "outputs" / "kmeans_development_v1"
    output = source / "figures"
    output.mkdir(parents=True, exist_ok=True)
    names = [
        "candidate_k_summary",
        "candidate_results",
        "model_diagnostics",
        "representation_comparisons",
        "stability_summary",
    ]
    inputs = {name: source / (name + ".json") for name in names}
    hashes = {
        name: {"path": str(path.relative_to(base)), "sha256": sha(path)}
        for name, path in inputs.items()
    }
    data = {name: load(path) for name, path in inputs.items()}
    font_path = configure_font()
    plot_data = {
        "scope": "216 primary development matches; frozen full36 k2 coarse baseline and k7 complete candidate diagnostics; no validation or tactical-style naming",
        "main_denominator": MAIN_N,
        "eligible": ELIGIBLE_N,
        "unassigned": UNASSIGNED_N,
        "font_path": font_path,
        "supply_mask_rule": "hide displayed mean when applicable windows n<20; retain original value and all samples",
        "inputs": hashes,
        "figure01": figure_grid(data["candidate_k_summary"], data["candidate_results"], output),
        "figure02": figure_profiles(data["model_diagnostics"], output),
        "figure03": figure_stability(
            data["model_diagnostics"],
            data["stability_summary"],
            data["representation_comparisons"],
            output,
        ),
    }
    for name, path in inputs.items():
        if sha(path) != hashes[name]["sha256"]:
            raise ValueError(f"plot input changed: {path}")
    write_json(output / "plot_data.json", plot_data)
    write_json(
        output / "figure_manifest.json",
        {
            "script_sha256": sha(Path(__file__)),
            "source_inputs": hashes,
            "font_path": font_path,
            "missing_glyph_warnings_treated_as_errors": True,
            "artifacts": [
                {"path": str(p.relative_to(base)), "bytes": p.stat().st_size, "sha256": sha(p)}
                for p in sorted(output.iterdir())
                if p.is_file() and p.name != "figure_manifest.json"
            ],
        },
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "png_n": 3,
                "pdf_n": 3,
                "font": font_path,
                "inputs_unchanged": True,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path(__file__).resolve().parents[1])
    run(parser.parse_args().base.resolve())
