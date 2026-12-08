#!/usr/bin/env python3
"""Build and validate football coordinates from frozen pre-first-shot event data.

Run with the Group Python requirements. The two coordinate formulas are fixed,
expressed in pitch units, and computed independently of cluster or shot outcome.
The classifier below measures how much of the *existing* segmentation a coach's
map retains. Its target is a frozen cluster ID, never a human tactical label.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GROUP = Path(__file__).resolve().parents[2]
RUNTIME = GROUP / "code/runtime"
STYLE = RUNTIME / "output/football_value_redesign_2026-11-26/style_preshot_v2"
LEDGER = (
    RUNTIME / "Group/IMPECT_Project_实施/outputs/preprocessing_v1/behavior_action_ledger.jsonl.gz"
)
OUTCOMES = (
    RUNTIME
    / "output/outcome_causal_audit_2026-11-26/style_preshot_v2_outcomes/style_outcome_episode_ledger.jsonl.gz"
)
SQUADS = RUNTIME / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/squads/squads_743.json"
RESULTS = GROUP / "results/final_upgrade/axes"
FIGURES = GROUP / "results/figures"
SEED = 2026112607
AXES = ["vertical_metres_per_100m", "infield_moves_per_100_actions"]
PROBES = [
    "exit_and_return",
    "any_exit_to_midfield",
    "any_ft_to_box",
    "any_cross",
    "any_low_ground_pass",
    "any_wing_to_inside",
]
KEYS = ["recycle", "ground", "wide"]
NAMES = ["Exit & re-entry", "Local ground combinations", "Wide supply infield"]
COLS = ["#31628d", "#96711a", "#008278"]
SQUAD_CODES = {
    27: "KOE",
    29: "BVB",
    30: "WOB",
    31: "TSG",
    32: "BMG",
    33: "FCB",
    34: "SCF",
    35: "SGE",
    36: "SVD",
    37: "RBL",
    38: "SVW",
    39: "FCA",
    41: "B04",
    42: "M05",
    46: "VFB",
    416: "BOC",
    432: "FCH",
    446: "FCU",
}
PITCH_LANES_WIDE = {"LEFT_WING", "RIGHT_WING"}
PITCH_LANES_INSIDE = {"LEFT_HALF_SPACE", "CENTER", "RIGHT_HALF_SPACE"}
ALL = "season"
DEV = "development"
LATE = "validation"


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def save_json(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def save_csv(path, data):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def fraction(n, d):
    return n / d if d else None


def coordinates():
    """Reconstruct the mapped rows and safeguard undefined ordination independently."""
    assignments = {r["episode_id"]: r for r in rows(STYLE / "episode_assignments.jsonl.gz")}
    geometry = {r["episode_id"]: r for r in rows(STYLE / "all_geometry_features.jsonl.gz")}
    assert set(geometry) == {
        eid for eid, r in assignments.items() if r["cluster_label"] is not None
    }
    mapped = {}
    for eid, row in sorted(geometry.items()):
        f = row["features"]
        a = assignments[eid]
        assert (row["split"], row["match_id"], row["squad_id"]) == (
            a["split"],
            a["match_id"],
            a["squad_id"],
        )
        n = row["action_count_descriptor_only"]
        assert n >= 2 and row["same_local_pair_count"] >= 1 and n == a["action_count"]
        if f["mean_action_distance_m"] <= 0:
            continue  # X has no physical denominator; stay in main-arrival audit.
        mapped[eid] = {
            "episode_id": eid,
            "match_id": row["match_id"],
            "squad_id": row["squad_id"],
            "split": row["split"],
            "cluster": a["cluster_label"],
            "n_actions": n,
            AXES[0]: 100 * (f["forward_distance_share"] - f["backward_distance_share"]),
            AXES[1]: 100 * f["wide_to_inside_share"],
            "exit_and_return": int(f["retreat_return_flag"]),
            "any_exit_to_midfield": int(f["ft_to_behind_share"] > 0),
            "any_ft_to_box": int(f["ft_to_deeper_share"] > 0),
            "any_cross": int(f["low_cross_share"] + f["high_cross_share"] > 0),
            "any_low_ground_pass": int(f["ground_share"] > 0),
            "any_wing_to_inside": int(f["wide_to_inside_share"] > 0),
        }
    return assignments, geometry, mapped


def rebuilt_actions(mapped, assignments):
    """Independently reconstruct physical coordinates and markers from raw-action ledger."""
    info = defaultdict(lambda: [0, 0.0, 0.0, 0, False, False, False, False, False, False])
    exited_chains = defaultdict(set)
    four = defaultdict(list)
    prev = {}
    for a in rows(LEDGER):
        eid = a["episode_id"]
        if eid not in mapped or a["header_variant"] != "primary":
            continue
        cutoff = assignments[eid]["first_shot_index"]
        if cutoff is not None and a["index"] >= cutoff:
            continue
        assert a["action_type"] in {"PASS", "DRIBBLE"} and a["index"] > prev.get(eid, -1)
        prev[eid] = a["index"]
        r = info[eid]
        sx, sy = (a["start"]["adjCoordinates"][i] for i in ("x", "y"))
        ex, ey = (a["end"]["adjCoordinates"][i] for i in ("x", "y"))
        dx, dy = ex - sx, ey - sy
        r[0] += 1
        r[1] += dx
        r[2] += float(np.hypot(dx, dy))
        infield = a["start_lane"] in PITCH_LANES_WIDE and a["end_lane"] in PITCH_LANES_INSIDE
        r[3] += int(infield)
        start_d, end_d = a["start_depth_rank"], a["end_depth_rank"]
        leaves = start_d >= 3 and end_d < 3
        if leaves:
            exited_chains[eid].add(a["chain_id"])
        r[4] |= a["chain_id"] in exited_chains[eid] and start_d < 3 and end_d >= 3
        r[5] |= leaves
        r[6] |= start_d == 3 and end_d == 4
        r[7] |= a["raw_action"] in ("LOW_CROSS", "HIGH_CROSS")
        r[8] |= a["form"] == "ground"
        r[9] |= infield
        if mapped[eid]["split"] == DEV and mapped[eid]["n_actions"] == 4:
            contact = a["pass_contact_link"] or {}
            four[eid].append(
                {
                    "event_id": a["event_id"],
                    "event_index": a["index"],
                    "period": a["period_id"],
                    "raw_time": a["raw_time"],
                    "chain_id": a["chain_id"],
                    "action": a["raw_action"],
                    "start_depth": a["start_zone"],
                    "end_depth": a["end_zone"],
                    "start_lane": a["start_lane"],
                    "end_lane": a["end_lane"],
                    "xy_start": [sx, sy],
                    "xy_end": [ex, ey],
                    "contact_status": contact.get("status"),
                    "linked_contact_event_id": contact.get("linked_contact_event_id"),
                }
            )
    err = np.zeros(2)
    for eid, r in mapped.items():
        z = info[eid]
        reconstructed = [100 * z[1] / z[2], 100 * z[3] / z[0]]
        err = np.maximum(err, np.abs(np.array(reconstructed) - [r[k] for k in AXES]))
        assert r["n_actions"] == z[0] and [bool(r[k]) for k in PROBES] == list(z[4:])
        assert -100.00000001 <= r[AXES[0]] <= 100.00000001 and 0 <= r[AXES[1]] <= 100
    assert len(info) == len(mapped) and np.max(err) < 1e-8
    return four, {
        "raw_episode_ids_checked": len(info),
        "raw_actions_checked": sum(z[0] for z in info.values()),
        "max_absolute_raw_reconstruction_error": dict(zip(AXES, err.tolist())),
        "marker_reconstruction": "all six flags agree",
    }


def example_paths(four, geometry, mapped):
    tr = json.loads((STYLE / "fitted_transform.json").read_text())
    cols = tr["columns"]
    cent = np.array(json.loads((STYLE / "fitted_centroids.json").read_text())["centroids"]["3"])
    examples = []
    for label in (0, 1, 2):
        candidates = []
        for eid, actions in four.items():
            r = mapped[eid]
            if r["cluster"] != label or len({a["chain_id"] for a in actions}) != 1:
                continue
            f = geometry[eid]["features"]
            highlight = (
                r["exit_and_return"],
                r["any_low_ground_pass"] and f["carry_share"] > 0 and not r["any_cross"],
                r["any_wing_to_inside"] and r["any_ft_to_box"] and r["any_cross"],
            )[label]
            if highlight:
                raw = np.array([f[c] for c in cols])
                v = np.clip((raw - tr["mean"]) / tr["std"], -4, 4) * tr["factors"]
                candidates.append((float(np.linalg.norm(v - cent[label])), eid))
        dist, eid = min(candidates)
        examples.append(
            {
                **mapped[eid],
                "eligible_illustrations": len(candidates),
                "distance_to_frozen_centroid": dist,
                "match_actions": four[eid],
            }
        )
    return examples


def grouped_summary(items):
    arr = np.array([[r[k] for k in AXES] for r in items])
    result = {"assigned": len(arr), "matches": len({r["match_id"] for r in items})}
    for i, k in enumerate(AXES):
        for n, v in zip(
            ("mean", "q25", "median", "q75"),
            (arr[:, i].mean(), *np.percentile(arr[:, i], (25, 50, 75))),
        ):
            result[f"{k}_{n}"] = float(v)
    for key in PROBES:
        result[key + "_pct"] = 100 * sum(r[key] for r in items) / len(items)
    return result


def fidelity(data):
    train = [r for r in data if r["split"] == DEV]
    test = [r for r in data if r["split"] == LATE]
    train_y = np.array([r["cluster"] for r in train])
    test_y = np.array([r["cluster"] for r in test])

    def assess(name, p):
        cm = confusion_matrix(test_y, p, labels=[0, 1, 2])
        return {
            "probe": name,
            "dev": len(train),
            "later": len(test),
            "accuracy": float(accuracy_score(test_y, p)),
            "balanced_accuracy": float(balanced_accuracy_score(test_y, p)),
            "macro_F1": float(f1_score(test_y, p, average="macro")),
            "recall_C0_C1_C2": (cm.diagonal() / cm.sum(axis=1)).tolist(),
            "confusion_rows_true_columns_pred": cm.tolist(),
        }

    result = [assess("development_majority", np.full(len(test), np.argmax(np.bincount(train_y))))]
    for name, keys in [
        ("pre_shot_action_count_only", ["n_actions"]),
        ("two_physical_axes", AXES),
        ("axes_plus_witnessed_exit_return_and_cross", AXES + ["exit_and_return", "any_cross"]),
    ]:

        def matrix(rr):
            return np.array([[r[k] for k in keys] for r in rr], dtype=float)

        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", class_weight="balanced"),
        )
        clf.fit(matrix(train), train_y)
        p = clf.predict(matrix(test))
        res = assess(name, p)
        res["inputs"] = keys
        res["fit_dev_only"] = True
        result.append(res)
    return result


def coordinates_and_teams(data, assignments, teams):
    dev = [r for r in data if r["split"] == DEV]
    ref = {k: float(np.mean([r[k] for r in dev])) for k in AXES}
    profiles = []
    clubs = []
    reasons = []
    splits = (ALL, DEV, LATE)
    unique_matches = sorted({r["match_id"] for r in data})
    match_index = {m: i for i, m in enumerate(unique_matches)}
    rng = np.random.default_rng(SEED)
    B = 1000
    # One common whole-match bootstrap for the whole-season atlas; both teams from a drawn match move together.
    bs = rng.multinomial(
        len(unique_matches), np.repeat(1 / len(unique_matches), len(unique_matches)), size=B
    )
    for split in splits:
        population = [r for r in data if split == ALL or r["split"] == split]
        for lab in (0, 1, 2):
            profiles.append(
                {
                    "split": split,
                    "cluster": lab,
                    "label": NAMES[lab],
                    **grouped_summary([r for r in population if r["cluster"] == lab]),
                }
            )
        for squad, name in sorted(teams.items(), key=lambda x: x[1]):
            rr = [r for r in population if r["squad_id"] == squad]
            a = [
                r
                for r in assignments.values()
                if r["squad_id"] == squad and (split == ALL or r["split"] == split)
            ]
            result = {
                "split": split,
                "squad_id": squad,
                "squad": name,
                "short": SQUAD_CODES[squad],
                "all_arrivals": len(a),
                **grouped_summary(rr),
            }
            result["outside_map"] = len(a) - len(rr)
            result["mapped_pct"] = 100 * len(rr) / len(a)
            counts = Counter(r["cluster"] for r in rr)
            for i in (0, 1, 2):
                result[f"C{i}_count"] = counts[i]
                result[f"C{i}_pct"] = 100 * counts[i] / len(rr)
            bins = Counter(r["status"] for r in a)
            for status, n in bins.items():
                reasons.append(
                    {
                        "split": split,
                        "squad": name,
                        "squad_id": squad,
                        "status": status,
                        "arrivals": n,
                        "total": len(a),
                    }
                )
            bmat = np.zeros((len(unique_matches), 3))
            for r in rr:
                bmat[match_index[r["match_id"]]] += [1, r[AXES[0]], r[AXES[1]]]
            for k in AXES:
                result[k + "_ci_lo"] = None
                result[k + "_ci_hi"] = None
            if split == ALL:
                totals = bs @ bmat
                boot = totals[:, 1:] / totals[:, :1]
                assert np.isfinite(boot).all()
                for j, k in enumerate(AXES):
                    result[k + "_ci_lo"], result[k + "_ci_hi"] = np.percentile(
                        boot[:, j], (2.5, 97.5)
                    ).tolist()
            clubs.append(result)
    ordered = sorted(teams)
    lookup = {(r["split"], r["squad_id"]): r for r in clubs}
    stability = {
        k: float(
            spearmanr(
                [lookup[DEV, i][k + "_mean"] for i in ordered],
                [lookup[LATE, i][k + "_mean"] for i in ordered],
            ).statistic
        )
        for k in AXES
    }
    axis_dependency = {}
    for split in splits:
        team_rows = [r for r in clubs if r["split"] == split]
        x_means = [r[AXES[0] + "_mean"] for r in team_rows]
        y_means = [r[AXES[1] + "_mean"] for r in team_rows]
        axis_dependency[split] = float(spearmanr(x_means, y_means).statistic)
    dev_team_ref = {k: float(np.mean([lookup[DEV, i][k + "_mean"] for i in ordered])) for k in AXES}
    return (
        clubs,
        profiles,
        reasons,
        {
            "development_episode_means": ref,
            "development_equal_team_means_for_atlas_reference_lines": dev_team_ref,
            "development_vs_later_team_rank_spearman": stability,
            "axis_interdependence_rank_spearman_across_teams": axis_dependency,
            "match_bootstrap_season_team_means": {
                "repetitions": B,
                "seed": SEED,
                "percentiles": [2.5, 97.5],
                "resampling_unit": "whole matches, shared over all teams",
                "interval_interpretation": "unadjusted descriptive uncertainty conditional on frozen assignment",
            },
        },
    )


def join_endpoints(data, geometry_ref):
    # Separate, subsequent outcome join. Bins were defined solely by development geometry.
    dev = [r for r in data if r["split"] == DEV]
    thresholds = {k: float(np.median([r[k] for r in dev])) for k in AXES}
    outcomes = {r["episode_id"]: r for r in rows(OUTCOMES)}

    def cell(r):
        return (
            "higher" if r[AXES[0]] > thresholds[AXES[0]] else "lower_or_equal",
            "higher" if r[AXES[1]] > thresholds[AXES[1]] else "lower_or_equal",
        )

    cells = []
    tie = {k: sum(np.isclose(r[k], thresholds[k], atol=1e-9, rtol=0) for r in data) for k in AXES}
    for split in (ALL, DEV, LATE):
        eligible = [r for r in data if split == ALL or r["split"] == split]
        for x in ("lower_or_equal", "higher"):
            for y in ("lower_or_equal", "higher"):
                group = [r for r in eligible if cell(r) == (x, y)]
                oo = [outcomes[r["episode_id"]] for r in group]
                good = [o for o in oo if not o["penalty_anchor"] and o["first_shot_assessable"]]
                nshot = sum(bool(o["first_shot_np"]) for o in good)
                npxg = sum(o["first_shot_npxg"] for o in good)
                cc = Counter(r["cluster"] for r in group)
                cells.append(
                    {
                        "split": split,
                        "vertical_relative_to_dev_median": x,
                        "infield_relative_to_dev_median": y,
                        "processes": len(group),
                        **{f"C{i}_count": cc[i] for i in (0, 1, 2)},
                        "assessable_nonpenalty_anchors": len(good),
                        "nonpenalty_first_shots": nshot,
                        "shots_per100": 100 * fraction(nshot, len(good)),
                        "NPxG_per_shot": fraction(npxg, nshot),
                        "NPxG_per100": 100 * fraction(npxg, len(good)),
                    }
                )
    assert sum(z["processes"] for z in cells if z["split"] == ALL) == len(data)
    geometry_ref["descriptive_quadrants_only"] = {
        "development_medians": thresholds,
        "tie_rule": "exact ties assigned to lower_or_equal; inclusive count listed within numerical tolerance",
        "ties_all": {k: int(v) for k, v in tie.items()},
        "comparisons": "retrospective, unequal starting contexts, overlapping football conceptual styles but each eligible process occupies exactly one cell. No intervention effect.",
    }
    return cells


def save_fig(fig, out, name):
    for ext in ("pdf", "png"):
        kwargs = (
            {"dpi": 175} if ext == "png" else {"metadata": {"CreationDate": None, "ModDate": None}}
        )
        fig.savefig(out / f"{name}.{ext}", facecolor="white", **kwargs)
    plt.close(fig)


def format_axes(ax):
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
    for edge in ("bottom", "left"):
        ax.spines[edge].set_color("#aebbc3")
    ax.tick_params(colors="#445967", labelsize=8)


def style_figure(data, profiles, ref, out):
    season = [r for r in profiles if r["split"] == ALL]
    fig = plt.figure(figsize=(11.25, 5.9))
    fig.suptitle(
        "Three ways the ball travels after final-third arrival",
        x=0.085,
        y=0.97,
        ha="left",
        fontsize=17,
        fontweight="bold",
        color="#183449",
    )
    fig.text(
        0.085,
        0.90,
        "The horizontal axis measures territorial gain. The vertical axis counts wing-to-inner-lane actions.",
        fontsize=10,
        color="#516875",
    )
    gs = fig.add_gridspec(1, 3, left=0.085, right=0.979, top=0.78, bottom=0.33, wspace=0.16)
    palette_norm = Normalize(
        vmin=0, vmax=2
    )  # log10 share from 0.1% to 10%; every panel uses identical colour mapping.
    for lab in range(3):
        rr = [r for r in data if r["cluster"] == lab]
        q = season[lab]
        ax = fig.add_subplot(gs[0, lab])
        format_axes(ax)
        xx, yy = ([r[k] for r in rr] for k in AXES)
        hist, xedge, yedge = np.histogram2d(
            xx, yy, bins=(np.linspace(-100, 100, 21), np.linspace(0, 100, 21))
        )
        pct = 100 * hist.T / len(rr)
        disp = np.ma.masked_where(pct <= 0, np.log10(np.maximum(pct, 0.1) / 0.1))
        cmap = LinearSegmentedColormap.from_list(KEYS[lab], ["#e8edf0", COLS[lab]])
        ax.pcolormesh(xedge, yedge, disp, cmap=cmap, norm=palette_norm, shading="flat")
        ax.axvline(0, color="#728590", lw=0.8, ls=":")
        ax.scatter(
            q[AXES[0] + "_mean"],
            q[AXES[1] + "_mean"],
            marker="D",
            c="white",
            edgecolor="#102836",
            s=49,
            zorder=6,
        )
        ax.set(
            xlim=(-100, 100),
            ylim=(0, 100),
            xticks=[-100, -50, 0, 50, 100],
            yticks=[0, 25, 50, 75, 100],
        )
        ax.set_title(
            f"C{lab}  {NAMES[lab]}",
            loc="left",
            fontsize=11,
            fontweight="bold",
            color=COLS[lab],
            pad=9,
        )
        if lab == 0:
            ax.set_ylabel("Wing-to-inner movements\nper 100 actions", fontsize=9)
        else:
            ax.tick_params(labelleft=False)
        ax.text(
            0,
            -0.27,
            f"{len(rr):,} processes   |   mean ({q[AXES[0] + '_mean']:.1f}, {q[AXES[1] + '_mean']:.1f})",
            transform=ax.transAxes,
            fontsize=9,
            color="#263c4a",
        )
        feat = (
            ("Exit and re-enter", "exit_and_return_pct"),
            ("Any ground pass", "any_low_ground_pass_pct"),
            ("Final third to box", "any_ft_to_box_pct"),
        )[lab]
        ax.text(
            0,
            -0.37,
            f"{feat[0]} in {q[feat[1]]:.1f}% of processes",
            transform=ax.transAxes,
            fontsize=9,
            color=COLS[lab],
            weight="bold",
        )
    fig.text(
        0.53,
        0.248,
        "Signed metres toward goal per 100 m of recorded ball movement",
        ha="center",
        fontsize=9,
    )
    fig.text(
        0.085,
        0.092,
        "Each tile covers 10 × 5 units. Darker tiles hold larger shares within the same style (0.1% to 10%+, log scale). White diamonds mark means.",
        fontsize=8.5,
        color="#435b68",
    )
    fig.text(
        0.085,
        0.053,
        "The 14,112 mapped arrivals have two or more eligible pre-shot actions. An action endpoint records ball movement. Teammate control is audited separately.",
        fontsize=8.5,
        color="#435b68",
    )
    save_fig(fig, out, "upgrade_axes_processes")


def atlas_figure(clubs, reference, teams, out):
    ss = sorted((r for r in clubs if r["split"] == ALL), key=lambda r: r["squad"])
    fig = plt.figure(figsize=(11.25, 7.05))
    fig.suptitle(
        "Where each Bundesliga team moved the ball",
        x=0.088,
        y=0.96,
        ha="left",
        fontsize=18,
        color="#183449",
        weight="bold",
    )
    fig.text(
        0.088,
        0.899,
        "One point per club, averaging its eligible attacking processes. Numbered clubs also show their mix of all three styles.",
        fontsize=10,
        color="#516875",
    )
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.33, 1], left=0.089, right=0.97, top=0.802, bottom=0.19, wspace=0.24
    )
    ax = fig.add_subplot(gs[0, 0])
    format_axes(ax)
    ax.grid(lw=0.4, color="#e3e9ed", zorder=0)
    xs = np.array([r[AXES[0] + "_mean"] for r in ss])
    ys = np.array([r[AXES[1] + "_mean"] for r in ss])
    xr = reference["development_equal_team_means_for_atlas_reference_lines"]
    ax.axvline(xr[AXES[0]], lw=0.8, color="#7a8991", ls="--")
    ax.axhline(xr[AXES[1]], lw=0.8, color="#7a8991", ls="--")
    ax.set_xlim(xs.min() - 1.1, xs.max() + 1.8)
    ax.set_ylim(ys.min() - 1, ys.max() + 1.05)
    ax.set_xlabel("Signed metres toward goal per 100 m travelled", fontsize=9)
    ax.set_ylabel("Wing-to-inner movements per 100 actions", fontsize=9)
    ax.set_title(
        "Season means in physical units",
        ha="left",
        loc="left",
        fontsize=11,
        pad=12,
        weight="bold",
        color="#183449",
    )
    ax.scatter(xs, ys, c="#1d6077", s=23, alpha=0.9, zorder=3, edgecolor="white", linewidth=0.65)
    # Choose dispersed label positions in display coordinates. No point coordinates are jittered.
    fig.canvas.draw()
    locations = ax.transData.transform(np.column_stack([xs, ys]))
    chosen = []
    for i, xy in enumerate(locations):
        options = [
            (10, 9),
            (10, -10),
            (-11, 10),
            (-11, -10),
            (15, 1),
            (-15, 0),
            (0, 15),
            (0, -16),
            (19, 15),
            (-20, -15),
            (6, 22),
            (-6, -22),
        ]

        def penalty(pair):
            v = xy + np.array(pair) * fig.dpi / 72
            d_other = np.linalg.norm(locations - v, axis=1)
            overlap = sum(max(0, 19 - np.linalg.norm(v - z)) ** 2 for z in chosen)
            return (
                4 * overlap
                + sum(np.maximum(0, 12 - d_other) ** 2)
                + 0.019 * np.linalg.norm(np.array(pair)) ** 2
            )

        offset = min(options, key=penalty)
        chosen.append(xy + np.array(offset) * fig.dpi / 72)
        ax.annotate(
            f"{i + 1:02}",
            (xs[i], ys[i]),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=8.3,
            weight="bold",
            color="#183449",
            arrowprops={"arrowstyle": "-", "lw": 0.5, "color": "#83959e"},
            bbox={"boxstyle": "round,pad=.08", "fc": "white", "ec": "none", "alpha": 0.88},
            zorder=4,
        )
    table = fig.add_subplot(gs[0, 1])
    table.axis("off")
    table.set_xlim(0, 1)
    table.set_ylim(-0.9, 19.1)
    table.text(
        0, 18.95, "Season coverage and style mix", fontsize=10.5, weight="bold", color="#183449"
    )
    table.text(0.50, 18.1, "Mapped", fontsize=8.2, color="#526875", ha="center")
    table.text(0.83, 18.1, "C0  /  C1  /  C2", fontsize=8.2, color="#526875", ha="center")
    for i, r in enumerate(ss):
        yy = 17.3 - i
        table.text(0, yy, f"{i + 1:02}", fontsize=7.6, color="#6c7f8c", va="center")
        table.text(0.085, yy, short_name(r["squad"]), fontsize=8.4, color="#1e3541", va="center")
        table.text(
            0.50,
            yy,
            f"{r['assigned']:,}/{r['all_arrivals']:,}",
            fontsize=7.6,
            color="#475c69",
            va="center",
            ha="center",
        )
        left = 0.68
        for k, c in enumerate(COLS):
            width = 0.32 * r[f"C{k}_pct"] / 100
            table.add_patch(Rectangle((left, yy - 0.25), width, 0.5, fc=c, ec="white", lw=0.3))
            left += width
    fig.text(
        0.089,
        0.108,
        "Dashed guides are equally weighted team means from the first 216 matches. Axes zoom to team averages. Style proportions use mapped arrivals within each team.",
        fontsize=8.25,
        color="#435b68",
    )
    rho = reference["development_vs_later_team_rank_spearman"]
    fig.text(
        0.089,
        0.063,
        f"First 216 vs later 90 team ranks: net progress ρ = {rho[AXES[0]]:.2f}, wing-to-inner rate ρ = {rho[AXES[1]]:.2f}. Per-club intervals and split distributions are included in the data table.",
        fontsize=8.25,
        color="#435b68",
    )
    save_fig(fig, out, "upgrade_atlas_teams")


def short_name(n):
    return {
        "Borussia Mönchengladbach": "Mönchengladbach",
        "RasenBallsport Leipzig": "RB Leipzig",
        "1. FC Heidenheim 1846": "Heidenheim",
        "Bayer 04 Leverkusen": "Leverkusen",
        "FC Bayern München": "Bayern München",
        "1. FC Union Berlin": "Union Berlin",
        "1. FSV Mainz 05": "Mainz 05",
        "1. FC Köln": "Köln",
        "SV Darmstadt 98": "Darmstadt",
        "SV Werder Bremen": "Werder Bremen",
        "TSG 1899 Hoffenheim": "Hoffenheim",
        "Eintracht Frankfurt": "Frankfurt",
        "Borussia Dortmund": "Dortmund",
    }.get(n, n)


def episode_fig(examples, teams, out):
    fig, axs = plt.subplots(1, 3, figsize=(11.25, 5.25))
    fig.subplots_adjust(left=0.055, right=0.976, top=0.76, bottom=0.245, wspace=0.13)
    fig.suptitle(
        "Three four-action attacks with different ball paths",
        x=0.06,
        y=0.97,
        ha="left",
        fontsize=16,
        color="#183449",
        weight="bold",
    )
    fig.text(
        0.06,
        0.889,
        "Examples from the development matches. Each observed movement is numbered in time order. All teams attack to the right.",
        fontsize=9.7,
        color="#516875",
    )
    for ax, r in zip(axs, examples):
        lab = r["cluster"]
        acts = r["match_actions"]
        ax.set_aspect("equal")
        ax.set_xlim(-13, 55)
        ax.set_ylim(-36.5, 36.5)
        ax.axis("off")
        ax.add_patch(Rectangle((-13, -34), 65.5, 68, fc="#f2f6f4", ec="#91a79a", lw=0.8))
        ax.add_patch(Rectangle((17.5, -34), 35, 68, fc="#eaf2ef", ec="#a3b8b0", lw=0.7))
        ax.add_patch(Rectangle((36, -20.16), 16.5, 40.32, fc="#e1ece6", ec="#94aa9e", lw=0.75))
        ax.add_patch(Rectangle((47, -9.16), 5.5, 18.32, fill=False, ec="#94aa9e", lw=0.75))
        ax.add_patch(Rectangle((52.5, -3.66), 1, 7.32, fill=False, ec="#80978a", lw=0.7))
        ax.axvline(0, color="#c1ccc8", lw=0.6, ls=":")
        ax.set_title(
            f"C{lab}  {short_name(teams[r['squad_id']])}\n{('Exit, then re-enter', 'Ground pass into the box', 'High cross into the box')[lab]}",
            fontsize=10.2,
            weight="bold",
            color=COLS[lab],
            loc="left",
            pad=5,
        )
        places = []
        for i, a in enumerate(acts, 1):
            s = np.array(a["xy_start"])
            e = np.array(a["xy_end"])
            carry = a["action"] == "DRIBBLE"
            color = "#bd7820" if carry else "#096a77"
            # Start of a movement outside this standard viewport is shown by expanding that board if necessary.
            if min(s[0], e[0]) < -13:
                ax.set_xlim(min(s[0], e[0]) - 2, 55)
            ax.add_patch(
                FancyArrowPatch(
                    s,
                    e,
                    mutation_scale=8,
                    arrowstyle="-|>",
                    shrinkA=0,
                    shrinkB=0,
                    lw=1.8,
                    ls="--" if carry else "-",
                    color=color,
                    zorder=3,
                )
            )
            if i == 1:
                ax.scatter(*s, s=17, facecolor="white", edgecolor=color, lw=1, zorder=4)
            mid = (s + e) / 2
            candidates = [
                (0, 2.7),
                (0, -3.1),
                (3.1, 1.8),
                (-3.1, 1.9),
                (3.5, -2.6),
                (-3.5, -2.6),
                (0, 4.7),
            ]

            def cost(off):
                q = mid + off
                return (
                    sum(max(0, 6 - np.linalg.norm(q - p)) ** 2 for p in places)
                    + 0.045 * np.linalg.norm(off) ** 2
                )

            off = min(candidates, key=cost)
            q = mid + off
            places.append(q)
            ax.text(
                *q,
                str(i),
                ha="center",
                va="center",
                fontsize=7.4,
                color="#233b48",
                weight="bold",
                bbox={"boxstyle": "circle,pad=.18", "fc": "white", "ec": "#a3b1b7", "lw": 0.6},
                zorder=4,
            )
        ax.text(
            0.00,
            -0.09,
            f"X {r[AXES[0]]:+.1f} m / 100 m     Y {r[AXES[1]]:.0f} / 100 actions",
            transform=ax.transAxes,
            fontsize=8.6,
            color="#243d4b",
            weight="bold",
        )
        ax.text(
            0.00,
            -0.17,
            f"{r['episode_id'].split(':')[0]}  ·  {r['episode_id'].split(':')[2]}  ·  four pre-shot actions",
            transform=ax.transAxes,
            fontsize=8,
            color="#5d707b",
        )
    fig.legend(
        [Line2D([], [], c="#096a77", lw=2), Line2D([], [], c="#bd7820", ls="--", lw=2)],
        ["Recorded pass", "Recorded carry"],
        loc="lower left",
        bbox_to_anchor=(0.05, 0.063),
        ncol=2,
        frameon=False,
        fontsize=8.5,
    )
    fig.text(
        0.06,
        0.047,
        "Within each class we require the illustrated signature, then choose the eligible four-action sequence nearest its frozen centroid. All movement endpoints are recorded.",
        fontsize=8,
        color="#435b68",
    )
    save_fig(fig, out, "upgrade_axes_four_actions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--figures", type=Path, default=FIGURES)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9.5}
    )
    teams = {r["id"]: r["name"] for r in json.loads(SQUADS.read_text())}
    assert set(teams) == set(SQUAD_CODES)
    assignments, geometry, mapped = coordinates()
    data = list(mapped.values())
    four, verification = rebuilt_actions(mapped, assignments)
    examples = example_paths(four, geometry, mapped)
    clubs, profiles, reasons, reference = coordinates_and_teams(data, assignments, teams)
    studied = fidelity(data)
    cells = join_endpoints(data, reference)
    missing = Counter(r["status"] for eid, r in assignments.items() if eid not in mapped)
    status = {
        "scope": "Realised pre-first-shot PASS/DRIBBLE processes; 2023/24 Bundesliga. Physical coordinate construction is independent of outcomes and existing cluster IDs.",
        "formula": {
            "vertical_metres_per_100m": "100 * sum(adjusted x_end - adjusted x_start) / sum(Euclidean displacement). Zero total movement is undefined. Distance weighting within a process. Negative values denote net retreat. Gaps between actions contribute no displacement.",
            "infield_moves_per_100_actions": "100 * count(start in either WING and end in CENTER or either HALF_SPACE) / count(all retained PASS/DRIBBLE). Each action has one vote. An action endpoint is separate from verified reception.",
            "team_means": "Arithmetic average of the process-level coordinates. Each mapped first final-third arrival has one vote, regardless of action count or distance. Season averages use process weighting. Dashed team-atlas references weight the 18 development team means equally.",
            "exit_and_return": "Within one local chain an action first leaves final third/box for a shallower zone and a later action re-enters final third/box. A mere backward pass inside the final third does not count.",
            "any_ft_to_box": "At least one adjusted endpoint moves from final-third outside box into opponent box; proof of control requires independent contact evidence.",
            "ground_marker": "At least one ground-form pass. The display example asks for both a ground-form pass and a carry and no cross.",
            "interpretation": "The coordinates describe what the ball did. Off-ball spacing, tempo of the entire team, defender attraction and tactical intent require additional evidence.",
        },
        "cohorts": {
            "all_arrivals": len(assignments),
            "frozen_style_eligible": len(geometry),
            "axis_assigned": len(data),
            "undefined_zero_total_displacement": len(geometry) - len(data),
            "out_of_map_reason_counts": dict(missing),
            "by_split": dict(Counter(r["split"] for r in data)),
            "matches_by_split": {
                s: len({r["match_id"] for r in data if r["split"] == s}) for s in (DEV, LATE)
            },
        },
        "chronology": "The original development/later split is reused for post-hoc interpretability diagnostics, not a new independent validation season.",
        "reference": reference,
        "class_label_readout": {
            "target": "frozen algorithmic C0/C1/C2 labels; measures interpretive fidelity, does not validate human labels or effectiveness",
            "procedure": "Fixed balanced multinomial logistic model, C=1, dev-fitted scale and weights, later temporal evaluation; no adjustments after looking at label scores. Uses fixed majority and action-count comparators.",
            "results": studied,
        },
        "examples_selection": "Four actions, all in one chain, development only. C0 requires same-chain exit and return. C1 requires ground pass plus carry and no cross. C2 requires wing-to-inner, final-third-to-box move and a cross somewhere in the same process. Closest eligible frozen 33-D centroid, ties by episode ID. Outcome never enters selection.",
        "verification": verification,
        "inputs_sha256": {
            str(p.relative_to(GROUP)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                STYLE / "episode_assignments.jsonl.gz",
                STYLE / "all_geometry_features.jsonl.gz",
                STYLE / "fitted_centroids.json",
                STYLE / "fitted_transform.json",
                LEDGER,
                SQUADS,
                OUTCOMES,
            )
        },
    }
    assert len(data) == 14112 and len(clubs) == 54 and len(profiles) == 9 and len(examples) == 3
    assert len(assignments) == 23102 and len({r["match_id"] for r in data}) == 306
    assert sum(r["all_arrivals"] for r in clubs if r["split"] == ALL) == len(assignments)
    assert all(sum(r[f"C{j}_count"] for j in range(3)) == r["assigned"] for r in clubs)
    assert all(len(x["match_actions"]) == 4 for x in examples)
    # Store the episode IDs and scores for independent checks and custom plots. Avoid gzip timestamps for reproducibility.
    with (args.output / "episode_coordinates.csv.gz").open("wb") as raw:
        import io

        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
    save_csv(args.output / "all18_coordinates.csv", clubs)
    save_csv(args.output / "cluster_signatures.csv", profiles)
    save_csv(args.output / "coverage_by_team_and_status.csv", reasons)
    save_csv(args.output / "coordinate_cells_and_first_shots.csv", cells)
    save_json(args.output / "same_length_traceable_cases.json", examples)
    save_json(args.output / "axes_audit.json", status)
    style_figure(data, profiles, reference, args.figures)
    atlas_figure(clubs, reference, teams, args.figures)
    episode_fig(examples, teams, args.figures)
    print(
        json.dumps(
            {
                "processes": len(data),
                "out_of_map": len(assignments) - len(data),
                "raw_actions": verification["raw_actions_checked"],
                "team_rank_consistency": reference["development_vs_later_team_rank_spearman"],
                "later_balanced_accuracy": {r["probe"]: r["balanced_accuracy"] for r in studied},
                "four_action_examples": [r["episode_id"] for r in examples],
            }
        )
    )


if __name__ == "__main__":
    main()
