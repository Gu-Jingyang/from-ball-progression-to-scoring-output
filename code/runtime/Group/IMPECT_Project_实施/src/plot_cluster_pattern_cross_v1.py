#!/usr/bin/env python3
"""Draw the fixed, post hoc within-cluster order contrast (no model computation)."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1] / "outputs/cluster_pattern_cross_v1"


def read(name):
    with (BASE / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    broad = read("fixed_AP_F01_order_contrast.csv")
    exact = read("fixed_AP_F01_exact_action_counts.csv")
    cats = ["ONLY_A", "ONLY_B", "BOTH", "NEITHER_WITHIN_FROZEN_CONSTRAINT"]
    labels = ["Pass → carry only", "Carry → pass only", "Both orders", "Neither within constraints"]
    colors = ["#2277a5", "#cc7434", "#32988a", "#d2d9de"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.4))
    panels = [
        (
            [r for r in broad if r["cluster"] == "C0" and r["chain_action_band"] == "ALL"],
            "All chain lengths within frozen C0 and AP-F01",
            "AP_F01_chain_denominator",
        ),
        (
            [r for r in exact if r["cluster"] == "C0" and r["original_chain_action_count"] == "3"],
            "Exactly 3 progression actions, same frozen C0 and AP-F01",
            "AP_F01_exact_count_denominator",
        ),
    ]
    for ax, (data, title, denominator) in zip(axes, panels):
        for y, split in enumerate(("development", "validation")):
            subset = {r["category"]: r for r in data if r["split"] == split}
            n = int(subset[cats[0]][denominator])
            left = 0
            for cat, label, color in zip(cats, labels, colors):
                count = int(subset[cat]["chain_count"])
                width = 100 * count / n
                ax.barh(
                    y,
                    width,
                    left=left,
                    height=0.56,
                    color=color,
                    edgecolor="white",
                    label=label if y == 0 else None,
                )
                if width > 7:
                    ax.text(
                        left + width / 2,
                        y,
                        f"{count}\n{width:.1f}%",
                        ha="center",
                        va="center",
                        fontsize=10,
                        color="white" if cat != cats[-1] else "#253e50",
                    )
                left += width
            ax.text(101, y, f"n={n}", va="center", fontsize=10)
        ax.set_yticks([0, 1], ["216 development matches", "90 application matches"])
        ax.invert_yaxis()
        ax.set_xlim(0, 108)
        ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=10)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper left",
        bbox_to_anchor=(0.03, 0.90),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    fig.suptitle(
        "Same coarse behavior group, different on-ball orderings",
        x=0.03,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.03,
        0.04,
        "Scope: AP-F01 right-final-third lateral ground pass + lateral carry. A=PS-F02; B=PS-F04.\n"
        "Four categories are disjoint within this subset; not shares of all attacks. Frozen ≤1 skipped action / ≤20s.\n"
        "Post hoc description of already inspected splits. Equal action counts do not imply equal full feature vectors or causal control.",
        fontsize=9,
        color="#455c6c",
        va="bottom",
        linespacing=1.4,
    )
    fig.subplots_adjust(left=0.26, right=0.94, top=0.72, bottom=0.26, hspace=0.95)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(BASE / f"fixed_order_contrast.{suffix}", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
