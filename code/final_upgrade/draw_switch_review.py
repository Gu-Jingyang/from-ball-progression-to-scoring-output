#!/usr/bin/env python3
"""Draw the Augsburg switch and the saved three-event forecast. No model is refit.

Run from any directory with Python, numpy and matplotlib. An optional --output
changes the location of the PNG while preserving the packaged inputs.
"""

from __future__ import annotations

import argparse
import csv
from datetime import date
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, FancyArrowPatch, Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np


GROUP = Path(__file__).resolve().parents[2]
RESULTS = GROUP / "results" / "final_upgrade"
RAW = GROUP / "code/runtime/Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data"
EPISODE = "123037:primary:P250:FT:EP1"
MODEL = "nmstpp_17"
OUTPUT = RESULTS / "style_bridge/augsburg_switch_review.png"
# Same boundaries, coordinate frame, ordering and upper-bin edge convention as neural_event_comparator.zone.
X_EDGES = np.linspace(-52.5, 52.5, 6)
Y_EDGES = np.linspace(-34, 34, 5)
PAPER, INK, MUTED = "#F7F5EF", "#172C31", "#415959"
TURF, LINE = "#193C38", "#819C92"
PASS, CARRY, SHOT = "#8FECCE", "#FFD27A", "#FF9D93"
TOP, OBSERVED = "#CAFBFF", "#FFC678"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def xy(event, key):
    point = event[key]
    return np.array([point["x"], point["y"]], dtype=float)


def read_case():
    (case,) = (
        r
        for r in read_json(RESULTS / "style_bridge/representative_cases.json")
        if r["entry"]["episode_id"] == EPISODE
    )
    entry = case["entry"]
    with gzip.open(
        RESULTS / "neural_comparator/assessment_predictions.csv.gz", "rt", newline=""
    ) as f:
        (prediction,) = (
            r for r in csv.DictReader(f) if r["episode_id"] == EPISODE and r["model"] == MODEL
        )
    actions, shot = case["four_actions"], case["first_shot"]
    assert [a["action"] for a in actions] == ["LOW_PASS", "DRIBBLE", "LOW_PASS", "DRIBBLE"]
    assert [a["id"] for a in actions] == list(map(int, entry["four_action_ids"].split("|")))
    assert (entry["anchor_event_id"], entry["observed_first_shot_id"]) == (
        actions[0]["id"],
        shot["id"],
    )
    assert (
        shot["action"] == "LONG_RANGE_SHOT" and entry["outcome_status"] == "complete_first_np_shot"
    )
    assert int(prediction["match_id"]) == entry["match_id"] and entry["period_id"] == 2
    starts = np.stack([xy(a, "start_xy_metres") for a in actions])
    ends = np.stack([xy(a, "end_xy_metres") for a in actions])
    times = np.array([a["time_seconds_in_half"] for a in actions])
    probs = np.array([float(prediction[f"p_zone_{z}"]) for z in range(20)])
    assert np.all((probs >= 0) & (probs <= 1)) and np.isclose(probs.sum(), 1, rtol=0, atol=1e-6)
    assert np.all(np.diff(times) > 0) and np.isclose(
        float(prediction["true_wait_s"]), times[-1] - times[-2]
    )
    true_zone = 4 * np.searchsorted(X_EDGES[1:-1], starts[-1, 0], side="right")
    true_zone += np.searchsorted(Y_EDGES[1:-1], starts[-1, 1], side="right")
    assert true_zone == int(prediction["true_zone"]) == 15 and starts[-1, 1] == 17
    shot_delay = shot["time_seconds_in_half"] - times[0]
    delta = starts[-1] - starts[0]
    pass3_lateral = abs(ends[2, 1] - starts[2, 1])
    assert np.allclose(delta, [-10.7, 46.4]) and np.isclose(pass3_lateral, 30.4)
    assert np.isclose(shot_delay, 11.85) and np.isclose(entry["observed_first_np_shot_xg"], 0.01373)

    raw_events = read_json(RAW / f"events/events_{entry['match_id']}.json")
    by_id = {r["id"]: r for r in raw_events}
    for record in [*actions, shot]:
        raw = by_id[record["id"]]
        assert (raw["index"], raw["periodId"], raw["squadId"], raw["action"]) == (
            record["index"],
            entry["period_id"],
            entry["squad_id"],
            record["action"],
        )
        for source, target in [("start", "start_xy_metres"), ("end", "end_xy_metres")]:
            assert np.allclose(xy(raw[source], "adjCoordinates"), xy(record, target))
    intervening = [
        r["actionType"]
        for r in raw_events
        if actions[-1]["index"] < r["index"] < shot["index"] and r["actionType"] != "RECEPTION"
    ]
    assert intervening == ["PASS", "DRIBBLE", "PASS"]
    (opponent,) = (
        r["name"]
        for r in read_json(RAW / "squads/squads_743.json")
        if r["id"] == entry["opponent_id"]
    )
    return (
        case,
        starts,
        ends,
        shot,
        delta,
        pass3_lateral,
        shot_delay,
        probs,
        int(true_zone),
        opponent,
    )


def draw_pitch(ax):
    ax.set(xlim=(-54.2, 54.2), ylim=(-35.3, 35.3), aspect="equal")
    ax.axis("off")
    # Keep the two margins the same, with rightward attack and positive y up.
    ax.add_patch(Rectangle((-54.2, -35.3), 108.4, 70.6, facecolor=TURF, edgecolor="none", zorder=0))

    def outline(shape):
        shape.set(fill=False, edgecolor=LINE, linewidth=0.85, zorder=2)
        ax.add_patch(shape)

    outline(Rectangle((-52.5, -34), 105, 68))
    ax.plot([0, 0], [-34, 34], color=LINE, lw=0.85, zorder=2)
    outline(Circle((0, 0), 9.15))
    theta = np.degrees(np.arccos(5.5 / 9.15))
    for side in (-1, 1):
        for depth, width in ((16.5, 40.32), (5.5, 18.32)):
            outline(Rectangle(((-52.5 if side == -1 else 52.5 - depth), -width / 2), depth, width))
        spot_x = side * 41.5
        ax.plot(spot_x, 0, "o", ms=1.8, color=LINE, zorder=2)
        middle_angle = 0 if side == -1 else 180
        outline(
            Arc((spot_x, 0), 18.3, 18.3, theta1=middle_angle - theta, theta2=middle_angle + theta)
        )
        outline(Rectangle(((-54 if side == -1 else 52.5), -3.66), 1.5, 7.32))
    ax.plot(0, 0, "o", ms=2, color=LINE, zorder=2)


def draw_sequence(ax, starts, ends, shot, pass3_lateral):
    draw_pitch(ax)
    for i, (start, end) in enumerate(zip(starts, ends)):
        carry = i in (1, 3)
        col = CARRY if carry else PASS
        arrow = FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12 if carry else 14,
            lw=2.15,
            linestyle=(0, (1.3, 0.9)) if carry else "-",
            shrinkA=0,
            shrinkB=0,
            color=col,
            zorder=4 + i / 10,
        )
        ax.add_patch(arrow)
        ax.scatter(*start, s=16, color=col, edgecolor=TURF, linewidth=0.5, zorder=5)
    # Callout numbers sit off the measured coordinates so the very short carries remain visible.
    labels = [(31, -29.5), (7.5, -20.5), (24.0, -10), (8, 22)]
    for n, (start, label) in enumerate(zip(starts, labels), start=1):
        ax.annotate(
            str(n),
            xy=start,
            xytext=label,
            ha="center",
            va="center",
            fontsize=9,
            weight="bold",
            color="white",
            bbox=dict(boxstyle="circle,pad=.24", fc="#284943", ec="#ABBCAD", lw=0.75),
            arrowprops=dict(arrowstyle="-", color="#ACC4B3", lw=0.75, shrinkA=2, shrinkB=3),
            zorder=6,
        )
    ax.text(-33, 23, "ACTION 3  /  GROUND PASS", fontsize=8.5, color=PASS, weight="bold", zorder=3)
    ax.text(
        -33,
        18,
        f"{pass3_lateral:.1f} m across",
        fontsize=12.5,
        color="white",
        weight="bold",
        zorder=3,
    )
    shot_xy = xy(shot, "start_xy_metres")
    ax.scatter(*shot_xy, s=76, marker="D", color=SHOT, edgecolor=INK, lw=1, zorder=6)
    ax.annotate(
        "First shot",
        xy=shot_xy,
        xytext=(31, 8.7),
        color=SHOT,
        fontsize=9.3,
        weight="bold",
        zorder=5,
    )


def draw_forecast(ax, starts, probs, observed):
    draw_pitch(ax)
    cmap = LinearSegmentedColormap.from_list(
        "zone_probability", ["#193731", "#246655", "#368879", "#5A9DA4"]
    )
    upper = np.ceil(float(probs.max()) * 10) / 10
    norm = Normalize(vmin=0, vmax=upper)
    heat = ax.pcolormesh(
        X_EDGES,
        Y_EDGES,
        probs.reshape(5, 4).T,
        shading="flat",
        cmap=cmap,
        norm=norm,
        edgecolors="#59766C",
        linewidth=0.55,
        zorder=1,
    )
    top = int(np.argmax(probs))
    for zone_id, edge_color, dashed in [(top, TOP, False), (observed, OBSERVED, True)]:
        ix, iy = divmod(zone_id, 4)
        left, bottom = X_EDGES[ix], Y_EDGES[iy]
        ax.add_patch(
            Rectangle(
                (left + 0.25, bottom + 0.25),
                20.5,
                16.5,
                fill=False,
                edgecolor=edge_color,
                linewidth=2.1,
                linestyle=(0, (4, 1.8)) if dashed else "-",
                zorder=4,
            )
        )
        ax.text(
            left + 10.5,
            bottom + (10.0 if dashed else 12.0),
            f"Z{zone_id}",
            fontsize=10,
            weight="bold",
            ha="center",
            va="center",
            color=edge_color,
            zorder=5,
        )
    # Only observed action STARTS 1–3 appear. Pass 3's end would reveal start 4 in this case.
    ax.scatter(
        starts[:3, 0],
        starts[:3, 1],
        s=32,
        facecolor="white",
        edgecolor=INK,
        linewidth=1.1,
        zorder=6,
    )
    return heat, top


def draw(output):
    case, starts, ends, shot, delta, pass3_lateral, delay, probs, observed, opponent = read_case()
    entry, window = case["entry"], case["window"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "savefig.facecolor": PAPER})
    fig = plt.figure(figsize=(16, 9), facecolor=PAPER)
    left, right = 0.045, 0.523
    axes = [fig.add_axes([x, 0.270, 0.432, 0.495]) for x in (left, right)]

    def label(x, y, text, size, color=INK, weight="normal"):
        fig.text(x, y, text, fontsize=size, color=color, weight=weight, ha="left", va="center")

    def rule(y):
        fig.add_artist(
            Line2D([left, 0.955], [y, y], color="#CBD4CA", linewidth=1, transform=fig.transFigure)
        )

    fixture_date = date.fromisoformat(window["scheduled_kickoff_utc"][:10]).strftime("%d %b %Y")
    entry_time = float(entry["anchor_seconds_in_half"])
    label(left, 0.958, "BUNDESLIGA  2023/24     /     SEQUENCE REVIEW", 10.3, "#356855", "bold")
    label(left, 0.904, "Augsburg switched play, then shot from range", 30, weight="bold")
    label(
        left,
        0.850,
        f"{entry['club']} vs {opponent}    ·    {fixture_date}    ·    "
        f"{entry['entry_team_score']}–{entry['entry_opponent_score']} at entry    ·    "
        f"Second half, {int(entry_time // 60):02d}:{entry_time % 60:06.3f}    ·    Augsburg attacks →",
        12,
        MUTED,
    )
    rule(0.815)
    label(left, 0.785, "What Augsburg played", 18, weight="bold")
    label(right, 0.785, "Where would action 4 start?", 18, weight="bold")
    draw_sequence(axes[0], starts, ends, shot, pass3_lateral)
    heat, top = draw_forecast(axes[1], starts, probs, observed)
    left_keys = [
        Line2D([], [], color="#147D60", lw=2.5, label="Ground pass"),
        Line2D([], [], color="#A56C10", lw=2.5, linestyle=(0, (2, 1.2)), label="Carry"),
        Line2D(
            [],
            [],
            marker="D",
            color="none",
            markerfacecolor=SHOT,
            markeredgecolor=INK,
            ms=7,
            label="First shot",
        ),
    ]
    fig.legend(
        handles=left_keys,
        loc="center left",
        bbox_to_anchor=(left - 0.003, 0.247),
        bbox_transform=fig.transFigure,
        frameon=False,
        ncol=3,
        borderpad=0,
        columnspacing=1.8,
        handlelength=2.1,
        labelcolor=INK,
    )
    label(right, 0.247, "Zone probability", 10, MUTED)
    cax = fig.add_axes([right + 0.105, 0.243, 0.142, 0.0125])
    bar = fig.colorbar(
        heat,
        cax=cax,
        orientation="horizontal",
        ticks=[0, heat.norm.vmax / 2, heat.norm.vmax],
        format=PercentFormatter(1, decimals=0),
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, colors=MUTED, length=2, pad=1)
    label(right + 0.271, 0.247, "White dots = starts 1–3", 10, MUTED)
    label(
        left, 0.187, f"{abs(delta[1]):.1f} m across, {abs(delta[0]):.1f} m back", 20, weight="bold"
    )
    label(
        left, 0.145, "From the first action start to the fourth. A pass, carry and pass", 11, MUTED
    )
    label(
        left,
        0.116,
        f"then led to the first shot, {delay:.2f} s after entry ({entry['observed_first_np_shot_xg']:.5f} NPxG).",
        11,
        MUTED,
    )
    label(
        right,
        0.187,
        f"Z{top} led at {probs[top]:.1%}. The ball went to Z{observed}.",
        20,
        weight="bold",
    )
    label(
        right,
        0.145,
        "The solid outline marks the top forecast. The dashed outline marks",
        11,
        MUTED,
    )
    label(
        right,
        0.116,
        f"the observed zone ({probs[observed]:.1%}). Inputs were action type, start and time for events 1–3.",
        11,
        MUTED,
    )
    rule(0.084)
    label(
        left,
        0.051,
        f"IMPECT Open Data   ·   {EPISODE}   ·   Case selected by proximity to median component confidence before inspecting xG.",
        9.5,
        MUTED,
    )
    label(right + 0.218, 0.051, "NMSTPP adaptation   /   seed 17   /   20 zones", 9.5, MUTED)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output,
        dpi=160,
        metadata={
            "Software": "Matplotlib",
            "Title": "Augsburg switch of play and next-zone forecast",
        },
    )
    plt.close(fig)
    print(
        f"{output}\n{EPISODE}, {MODEL}: Z{top}={probs[top]:.6f}, observed Z{observed}={probs[observed]:.6f}, "
        f"sum={probs.sum():.9f}, lateral={delta[1]:.1f}m, forward={delta[0]:.1f}m, shot after {delay:.2f}s"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    draw(parser.parse_args().output)
