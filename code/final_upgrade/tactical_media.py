#!/usr/bin/env python3
"""Render two observed low-cross finishes and reconcile all 18 season goal differences."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from PIL import Image, ImageDraw, ImageFont

GROUP = Path(__file__).resolve().parents[2]
CASES = (
    GROUP
    / "code/runtime/output/football_value_redesign_2026-11-26/football_mechanisms_v3/C2_low_cross_mechanism_casecards.json"
)
SEASON = (
    GROUP
    / "code/runtime/output/outcome_causal_audit_2026-11-26/team_season_decomposition_nonpenalty_arrival.csv"
)
W, H = 1440, 820
INK, MUTED, BG = "#172f41", "#496171", "#f8fafb"
PASS, CARRY, SHOT, UNKNOWN, KEEPER = "#006a71", "#b06a0e", "#ac3152", "#964598", "#3d5b84"
FONTDIR = Path(matplotlib.get_data_path()) / "fonts/ttf"
FONTS = {}


def font(size, bold=False):
    key = size, bold
    if key not in FONTS:
        path = FONTDIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        FONTS[key] = ImageFont.truetype(str(path), size)
    return FONTS[key]


def write_text(draw, xy, text, size=22, bold=False, color=INK, anchor="la"):
    draw.text(xy, text, fill=color, font=font(size, bold), anchor=anchor)


def save_json(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def make_trace(source_cases):
    selection = {c["episode_id"]: c for c in source_cases}
    positive = selection["123009:primary:P87:FT:EP1"]
    counter = selection["122840:primary:P278:FT:EP1"]
    assert positive["squad_id"] == counter["squad_id"] == 432
    # Both tails begin at the last observed wide reception before the low cross.
    traces = []
    for case in (positive, counter):
        (cross,) = case["low_cross_passes"]
        raw = case["raw_context_events"]
        low_idx = next(i for i, e in enumerate(raw) if e["event_id"] == cross["event_id"])
        first = max(
            i
            for i in range(low_idx)
            if raw[i]["action_type"] == "RECEPTION"
            and raw[i]["start"]["lane"] in ("RIGHT_WING", "LEFT_WING")
        )
        shown = raw[first:]
        last = case["boundary_event_excluded_from_episode"]
        shot = case["first_shot"]
        if shot is None:
            assert last["action_type"] == "GK_CATCH" and last["squad_id"] != case["squad_id"]
            shown = [*shown, last]
        assert [e["index"] for e in shown] == sorted({e["index"] for e in shown})
        assert [e["game_time"]["gameTimeInSec"] for e in shown] == sorted(
            e["game_time"]["gameTimeInSec"] for e in shown
        )
        assert [e["action_type"] for e in shown[:3]] == ["RECEPTION", "DRIBBLE", "PASS"]
        assert shown[2]["action"] == "LOW_CROSS"
        trace = []
        for e in shown:
            # The provider normalises x and y to each event owner's attack direction.
            # Reorient the opponent keeper's recorded point into the attacking side's frame.
            sign = 1 if e["squad_id"] == case["squad_id"] else -1

            def location(where):
                point = e.get(where)
                if not point:
                    return None
                return [sign * point["adjCoordinates"][coord] for coord in ("x", "y")]

            trace.append(
                {
                    "event_id": e["event_id"],
                    "event_index": e["index"],
                    "squad_id": e["squad_id"],
                    "kind": e["action_type"],
                    "action": e["action"],
                    "period": e["period"],
                    "clock": e["game_time"]["gameTime"],
                    "start": location("start"),
                    "end": location("end"),
                    "external_boundary": e["event_id"] == last["event_id"],
                }
            )
        status = cross["pass_contact_link"]["status"]
        if shot:
            assert (
                trace[3]["event_id"] == cross["pass_contact_link"]["linked_contact_event_id"]
                and trace[3]["kind"] == "RECEPTION"
            )
            assert trace[-1]["event_id"] == shot["shot_id"]
        else:
            assert (
                status == "UNKNOWN_RECEIVER_MISSING"
                and trace[-1]["external_boundary"]
                and trace[2]["end"] == trace[-1]["start"]
            )
        traces.append(
            {
                "match_id": case["match_id"],
                "episode_id": case["episode_id"],
                "team": case["team_name"],
                "club_id": case["squad_id"],
                "cross_contact_status": status,
                "first_shot_xg": shot["xg_pre_shot"] if shot else None,
                "window_end": case["window_end_reason"],
                "events": trace,
            }
        )
    return traces


def pitch(d, panel):
    # Crop both attacking halves identically. A single scale keeps metres square.
    left, top = 42 + panel * 706, 180
    d.rounded_rectangle((left, top, left + 653, top + 353), radius=12, fill="#e5eeea")

    # Rotate plane for a wider pitch: attack toward the top. X is opponent-goal depth, Y is lateral.
    # Mapping stays the same for both excerpts; no paths are interpolated.
    def pos(xy):
        x, y = xy
        return left + 326.5 - 8.7 * y, top + 335 - 8.7 * (x - 17.5)

    a = pos((52.5, 34))
    b = pos((17.5, -34))
    d.rectangle((*a, *b), fill="#e8f1eb", outline="#849e8e", width=2)
    a = pos((52.5, 20.16))
    b = pos((36, -20.16))
    d.rectangle((*a, *b), fill="#d5e7db", outline="#8ca595", width=2)
    a = pos((52.5, 9.16))
    b = pos((47, -9.16))
    d.rectangle((*a, *b), outline="#8ca595", width=2)
    a = pos((54, 3.66))
    b = pos((52.5, -3.66))
    d.rectangle((*a, *b), fill="#f7faf8", outline="#6d887b", width=2)
    a = pos((41.5, 0))
    d.ellipse((a[0] - 2, a[1] - 2, a[0] + 2, a[1] + 2), fill="#769082")
    return pos


def event_arrow(draw, start, end, color, dashed=False):
    sx, sy = start
    ex, ey = end
    dx = ex - sx
    dy = ey - sy
    n = math.hypot(dx, dy)
    if not n:
        return
    ux, uy = dx / n, dy / n
    if dashed:
        for i in range(0, int(n), 12):
            end_i = min(i + 8, n)
            draw.line(
                (sx + ux * i, sy + uy * i, sx + ux * end_i, sy + uy * end_i), fill=color, width=4
            )
    else:
        draw.line((sx, sy, ex, ey), fill=color, width=4)
    draw.polygon(
        [
            (ex, ey),
            (ex - 13 * ux + 5.7 * uy, ey - 13 * uy - 5.7 * ux),
            (ex - 13 * ux - 5.7 * uy, ey - 13 * uy + 5.7 * ux),
        ],
        fill=color,
    )


def mark(draw, xy, kind):
    x, y = xy
    if kind == "contact":
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill="white", outline=PASS, width=3)
    elif kind == "unknown":
        for sign in (-1, 1):
            draw.line((x - 7, y - sign * 7, x + 7, y + sign * 7), fill=UNKNOWN, width=4)
    elif kind == "catch":
        draw.line(
            [(x, y - 13), (x + 13, y), (x, y + 13), (x - 13, y), (x, y - 13)], fill=KEEPER, width=4
        )
    elif kind == "shot":
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill="white", outline=SHOT, width=3)
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=SHOT)


STAGES = [
    "Wide reception",
    "Carry from the wing",
    "Low delivery",
    "Who meets the ball?",
    "First-shot outcome",
]
CAPTIONS = [
    [
        "Receives wide of the box",
        "Carries close to the goal line",
        "Plays a low ball back across the box",
        "A teammate receives in the centre",
        "Central first shot, 0.190 xG",
    ],
    [
        "Receives wide of the box",
        "Advances briefly on the wing",
        "Plays a low ball earlier from the wing",
        "Opponent keeper catches the delivery",
        "Window closes without a first shot",
    ],
]


def draw_frame(traces, stage):
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    write_text(d, (42, 24), "After the low cross, who gets the next touch?", 36, True)
    write_text(
        d,
        (44, 83),
        f"HEIDENHEIM   /   TWO OBSERVED ATTACKS      •      {stage + 1} OF 5    {STAGES[stage]}",
        19,
        True,
        MUTED,
    )
    for j, trace in enumerate(traces):
        left = 42 + j * 706
        ev = trace["events"]
        upto = min(stage, len(ev) - 1)
        write_text(
            d,
            (left + 4, 139),
            f"{'A' if j == 0 else 'B'}   Match {trace['match_id']}   ·   {trace['episode_id'].split(':')[2]}",
            25,
            True,
        )
        pos = pitch(d, j)
        for e in ev[: upto + 1]:
            typ = e["kind"]
            sp = pos(e["start"])
            ep = pos(e["end"]) if e["end"] else None
            if typ == "RECEPTION":
                mark(d, sp, "contact")
            if typ in ("DRIBBLE", "PASS", "SHOT"):
                event_arrow(
                    d,
                    sp,
                    ep,
                    {"PASS": PASS, "DRIBBLE": CARRY, "SHOT": SHOT}[typ],
                    dashed=typ == "DRIBBLE",
                )
                if typ == "SHOT":
                    mark(d, sp, "shot")
            if typ == "GK_CATCH":
                mark(d, sp, "catch")
        if j == 1 and stage >= 3:
            mark(d, pos(ev[2]["end"]), "unknown")
        write_text(d, (left + 4, 551), CAPTIONS[j][stage], 24, True)
        raw = ev[upto]
        write_text(
            d,
            (left + 4, 600),
            f"{raw['clock'][:9]}   ·   event {raw['event_id']}",
            19,
            False,
            MUTED,
        )
        if stage == 3:
            details = (
                "Verified reception follows the low cross"
                if j == 0
                else "Teammate reception unconfirmed at the endpoint"
            )
            write_text(d, (left + 4, 635), details, 18, False, MUTED)
        if stage == 4 and j == 1:
            write_text(
                d,
                (left + 4, 635),
                "The keeper catch is the observed boundary event.",
                18,
                False,
                MUTED,
            )
    d.line((42, 688, W - 42, 688), fill="#d6e0e4", width=2)
    for start, label, color, kind in [
        (48, "Carry", CARRY, "carry"),
        (220, "Pass / cross", PASS, "pass"),
        (460, "Teammate touch", PASS, "contact"),
        (746, "Unknown reception", UNKNOWN, "unknown"),
        (1060, "Keeper catch", KEEPER, "catch"),
        (1270, "Shot", SHOT, "shot"),
    ]:
        if kind in ("carry", "pass"):
            event_arrow(d, (start, 730), (start + 25, 730), color, dashed=kind == "carry")
        elif kind == "shot":
            event_arrow(d, (start, 730), (start + 25, 730), SHOT)
        else:
            mark(d, (start + 11, 730), kind)
        write_text(d, (start + 38, 718), label, 19, False, INK)
    write_text(
        d,
        (46, 778),
        "Both attacks go up the page. Each event appears in recorded order. Frame timing is slowed for comparison.",
        17,
        False,
        MUTED,
    )
    return canvas


def animation(source, out):
    traces = make_trace(json.loads(source.read_text()))
    frames = [draw_frame(traces, i) for i in range(5)]
    times = [1500, 1700, 1900, 2200, 4200]
    gif = out / "heidenheim_low_cross_comparison.gif"
    poster = out / "heidenheim_low_cross_final_frame.png"
    frames[-1].save(poster)
    frames[0].save(
        gif,
        save_all=True,
        append_images=frames[1:],
        duration=times,
        loop=0,
        disposal=2,
        optimize=False,
    )
    with Image.open(gif) as test:
        assert test.n_frames == 5 and test.size == (W, H) and test.info.get("loop") == 0
        for i, t in enumerate(times):
            test.seek(i)
            assert test.info.get("duration") == t
    return {
        "team": "1. FC Heidenheim 1846",
        "frame_duration_ms": times,
        "orientation": "Attacking toward top of page for both excerpts. Opponent point rotated 180 degrees into attacking coordinates.",
        "stage_alignment": "Analogous event types aligned for comparison. Original clock and event index shown. The right panel holds its boundary during the left shot.",
        "source_coordinates": "Observed adjusted endpoints, no path interpolation. The right endpoint has distinct unknown-teammate and recorded-keeper evidence at identical coordinates.",
        "traces": traces,
    }


def waterfall_data(source):
    ledger = []
    errors = {}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for team in csv.DictReader(stream):
            # A positive defensive contribution means fewer NPG conceded than NPxGA predicted.
            gd = float(team["goal_difference"])
            steps = [
                ("Non-penalty chance balance", float(team["season_npxg_difference"])),
                ("Attack residual", float(team["attack_nonpenalty_goals_minus_xg"])),
                (
                    "Defence residual contribution",
                    -float(team["defense_nonpenalty_goals_conceded_minus_xga"]),
                ),
                ("Penalty balance", float(team["penalty_goal_difference"])),
                ("Own-goal balance", float(team["own_goal_difference"])),
            ]
            cumulative = 0.0
            for idx, (label, component) in enumerate(steps, 1):
                before = cumulative
                cumulative += component
                ledger.append(
                    {
                        "squad_id": int(team["squad_id"]),
                        "team": team["team_name"],
                        "stage": idx,
                        "component": label,
                        "contribution": component,
                        "start_total": before,
                        "end_total": cumulative,
                        "actual_GD": int(gd),
                    }
                )
            errors[team["team_name"]] = abs(cumulative - gd)
    assert len(errors) == 18 and len(ledger) == 90 and max(errors.values()) < 1e-10
    assert all(
        abs(sum(r["contribution"] for r in ledger if r["stage"] == idx)) < 1e-9 for idx in (1, 4, 5)
    )
    return ledger, errors


def draw_waterfall(ledger, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 5.55))
    fig.subplots_adjust(left=0.07, right=0.988, bottom=0.25, top=0.75, wspace=0.16)
    fig.suptitle(
        "How non-penalty chances became season goal difference",
        x=0.07,
        y=0.975,
        ha="left",
        fontsize=16.4,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.07,
        0.883,
        "Each floating bar adds to the previous total. The final bar equals the recorded season goal difference.",
        fontsize=10.3,
        color=MUTED,
    )
    examples = [(33, "Bayern München"), (29, "Borussia Dortmund"), (42, "Mainz 05")]
    labels = ["Chance\nbalance", "Attack\nresid.", "Defence\nresid.", "Pen.", "Own", "Actual\nGD"]
    for ax, (squad, name) in zip(axes, examples):
        rr = [r for r in ledger if r["squad_id"] == squad]
        starts = [r["start_total"] for r in rr] + [0.0]
        ends = [r["end_total"] for r in rr] + [rr[0]["actual_GD"]]
        deltas = [e - s for e, s in zip(ends, starts)]
        for i, (start, end, delta) in enumerate(zip(starts, ends, deltas)):
            col = (
                "#587c94"
                if i == 0
                else (
                    "#213f58"
                    if i == 5
                    else "#168579"
                    if delta > 0
                    else "#a64443"
                    if delta < 0
                    else "#718591"
                )
            )
            ax.bar(i, delta, bottom=start, width=0.68, color=col, zorder=3)
            if delta == 0:
                ax.hlines(start, i - 0.34, i + 0.34, color=col, linewidth=2, zorder=4)
            if i < 5:
                ax.plot([i + 0.34, i + 1 - 0.34], [end, end], color="#94a0aa", ls=":", lw=1.0)
            if i == 5:
                v = f"{delta:+.0f}"
            else:
                v = f"{delta:+.1f}" if delta else "0"
            # Put short segment labels outside the stack to keep their signs legible.
            ax.text(
                i,
                max(start, end) + 1.5 if delta >= 0 else min(start, end) - 1.65,
                v,
                ha="center",
                va="bottom" if delta >= 0 else "top",
                fontsize=8.1,
                color=INK,
                weight="bold" if i in (0, 5) else "normal",
            )
        ax.axhline(0, color="#7e8b92", lw=0.9)
        ax.grid(axis="y", lw=0.45, color="#dce4e8", zorder=0)
        ax.set(
            xlim=(-0.55, 5.55),
            ylim=(-20, 65),
            xticks=range(6),
            xticklabels=labels,
            yticks=[-20, 0, 20, 40, 60],
        )
        ax.tick_params(axis="both", labelsize=8, color="#9aa7ae", labelcolor=MUTED, length=2)
        for edge in ("top", "right", "left"):
            ax.spines[edge].set_visible(False)
        ax.spines["bottom"].set_color("#a8b5bc")
        ax.set_title(name, loc="left", color=INK, fontsize=12, fontweight="bold", pad=9)
    axes[0].set_ylabel("Goals", fontsize=9, color=MUTED)
    fig.text(
        0.07,
        0.11,
        "Attack residual = non-penalty goals scored − NPxG. Defence contribution = NPxGA − non-penalty goals conceded.",
        fontsize=9,
        color=MUTED,
    )
    fig.text(
        0.07,
        0.062,
        "Penalty and own-goal balances are added separately. Figures use all season shots and goals. The downloadable calculation includes all 18 clubs.",
        fontsize=8.6,
        color=MUTED,
    )
    fig.savefig(out / "upgrade_season_waterfall.png", dpi=175, facecolor="white")
    fig.savefig(
        out / "upgrade_season_waterfall.pdf",
        facecolor="white",
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media", type=Path, default=GROUP / "results/media")
    parser.add_argument("--figures", type=Path, default=GROUP / "results/figures")
    parser.add_argument("--data", type=Path, default=GROUP / "results/final_upgrade/media")
    args = parser.parse_args()
    for out in (args.media, args.figures, args.data):
        out.mkdir(exist_ok=True, parents=True)
    anim = animation(CASES, args.media)
    ledger, errors = waterfall_data(SEASON)
    with (args.data / "all18_season_waterfall.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ledger[0]))
        writer.writeheader()
        writer.writerows(ledger)
    draw_waterfall(ledger, args.figures)
    save_json(
        args.data / "media_audit.json",
        {
            "animation": anim,
            "source_SHA256": {
                str(p.relative_to(GROUP)): sha256(p.read_bytes()).hexdigest()
                for p in (CASES, SEASON)
            },
            "season": {
                "teams": len(errors),
                "steps_per_team": 5,
                "reconciliation_error_by_team": errors,
                "primary_score_ledger": "all season shots/goals; process-level or short-decision outcomes are excluded",
            },
            "animation_checks": "five frames, exact event ID/index and chronological order, low-cross receive status and goalkeeper location and time, checked against raw source extracts. Frame timing is deliberately schematic.",
        },
    )
    print(
        json.dumps(
            {
                "teams": len(errors),
                "max_GD_reconstruction_error": max(errors.values()),
                "animation_frames": len(anim["frame_duration_ms"]),
                "duration_seconds": sum(anim["frame_duration_ms"]) / 1000,
                "episodes": [t["episode_id"] for t in anim["traces"]],
            }
        )
    )


if __name__ == "__main__":
    main()
