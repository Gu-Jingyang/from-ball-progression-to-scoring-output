#!/usr/bin/env python3
"""Expand frozen process/sequence diagnostics to every Bundesliga club.

Run from any directory: python Group/code/final_upgrade/league_diagnostics.py
Requires NumPy and Matplotlib. No estimator is refit. The reproducible selection
rules and the scope of each denominator are in the adjacent results protocol.
"""

import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np

from preshot_route_states import path_states

GROUP = Path(__file__).resolve().parents[2]
RUNTIME = GROUP / "code/runtime"
DATA = RUNTIME / "Group/IMPECT_Project_实施/outputs"
RAW = RUNTIME / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"
REDESIGN = RUNTIME / "output/football_value_redesign_2026-11-26"
BENCH = REDESIGN / "team_style_benchmark_v3"
MECH = REDESIGN / "football_mechanisms_v3"
STYLE = REDESIGN / "style_preshot_v2"
SHOT = RUNTIME / "output/outcome_causal_audit_2026-11-26/style_preshot_v2_outcomes"
OUT = GROUP / "results/final_upgrade/league"
FIG = OUT / "figures"
STYLES = ("C0", "C1", "C2")
STYLE_ZH = {"C0": "回到较浅区域后再组织", "C1": "在局部通过地面传带接续", "C2": "从宽区往内侧供球"}
PHASE_ZH = {
    "IN_POSSESSION": "既有控球",
    "ATTACKING_TRANSITION": "攻守转换",
    "SECOND_BALL": "二点球",
}
NAMES = {
    27: ("Köln", "科隆"),
    29: ("Dortmund", "多特蒙德"),
    30: ("Wolfsburg", "沃尔夫斯堡"),
    31: ("Hoffenheim", "霍芬海姆"),
    32: ("Mönchengladbach", "门兴格拉德巴赫"),
    33: ("Bayern München", "拜仁慕尼黑"),
    34: ("Freiburg", "弗赖堡"),
    35: ("Frankfurt", "法兰克福"),
    36: ("Darmstadt", "达姆施塔特"),
    37: ("RB Leipzig", "莱比锡"),
    38: ("Werder Bremen", "云达不来梅"),
    39: ("Augsburg", "奥格斯堡"),
    41: ("Leverkusen", "勒沃库森"),
    42: ("Mainz", "美因茨"),
    46: ("Stuttgart", "斯图加特"),
    416: ("Bochum", "波鸿"),
    432: ("Heidenheim", "海登海姆"),
    446: ("Union Berlin", "柏林联合"),
}
METRICS = ("shot_rate_delta_pp", "quality_delta", "first_npxg_per100_delta")
FIELD = ("phase", "score", "arrival_depth", "lane", "pressure", "personnel")
INK = "#203544"
COLOURS = ("#805310", "#17786e", "#6b5da3")


def read_jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(name, obj):
    (OUT / name).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def save_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def metric_arrays(target, other):
    """Input (..., active contexts, 3) gives N, first shots and first-shot xG."""
    n, shots, xg = target.sum(axis=-2).T
    if np.min(other[..., 0]) <= 0 or np.min(shots) <= 0:
        raise ValueError("A bootstrap reference cell or target first-shot denominator vanished")
    expected_shots = (target[..., 0] * other[..., 1] / other[..., 0]).sum(axis=-1)
    expected_xg = (target[..., 0] * other[..., 2] / other[..., 0]).sum(axis=-1)
    return np.stack(
        [
            100 * (shots - expected_shots) / n,
            xg / shots - expected_xg / expected_shots,
            100 * (xg - expected_xg) / n,
        ],
        axis=-1,
    )


def joint_bands(context, support, primary, *, bench=BENCH):
    """Recompute saved contrasts per draw, with one multiplicity correction over all 162."""
    with np.load(bench / "bootstrap_match_counts.npz") as weights:
        match_ids = weights["match_ids"]
        boot = weights["counts"]
    match_index = {int(k): i for i, k in enumerate(match_ids)}
    teams = sorted(NAMES)
    team_index = {k: i for i, k in enumerate(teams)}
    keys = []
    estimates = []
    draws = []
    for style in STYLES:
        season = [r for r in context.values() if r["style"] == style]
        cell_index = {
            k: i for i, k in enumerate(sorted({tuple(r[f] for f in FIELD) for r in season}))
        }
        shape = (len(match_index), len(teams), len(cell_index), 3)
        mat = np.zeros(shape, dtype=float)
        active = defaultdict(set)
        for r in season:
            t = team_index[r["squad_id"]]
            k = cell_index[tuple(r[f] for f in FIELD)]
            mat[match_index[r["match_id"]], t, k] += [1, r["shot"], r["npxg"]]
            if support[r["episode_id"]]["supported"]:
                active[t].add(k)
        # Use each fixture as a resampling unit to retain within-match dependence.
        counts = mat.sum(axis=0)
        league = counts.sum(axis=0)
        boot_counts = (boot @ mat.reshape(shape[0], -1)).reshape(len(boot), *shape[1:])
        boot_league = boot_counts.sum(axis=1)
        for t, team in enumerate(teams):
            used = sorted(active[t])
            cell = counts[t, used, :]
            est = metric_arrays(cell[None], (league[used] - cell)[None])[0]
            draw = metric_arrays(
                boot_counts[:, t, used, :], (boot_league - boot_counts[:, t])[:, used, :]
            )
            r = primary[team, style]
            np.testing.assert_allclose(est, [r[k] for k in METRICS], atol=1e-10)
            for im, k in enumerate(METRICS):
                np.testing.assert_allclose(
                    np.quantile(draw[:, im], [0.025, 0.975]),
                    [r[k + "_ci_low"], r[k + "_ci_high"]],
                    atol=1e-10,
                )
            keys.append((team, style))
            estimates.append(est)
            draws.append(draw)
    est = np.array(estimates)
    dist = np.stack(draws, axis=1)
    sd = dist.std(axis=0, ddof=1)
    assert est.shape == (54, 3) and dist.shape == (300, 54, 3) and np.all(sd > 0)
    # Each draw contributes its largest standardized error across the 162 contrasts.
    critical = float(np.quantile(np.max(np.abs((dist - est) / sd), axis=(1, 2)), 0.95))
    result = {}
    marked = []
    point = []
    for i, key in enumerate(keys):
        d = {}
        base = primary[key]
        for j, m in enumerate(METRICS):
            lo = float(est[i, j] - critical * sd[i, j])
            hi = float(est[i, j] + critical * sd[i, j])
            d[m] = (lo, hi)
            if lo > 0 or hi < 0:
                marked.append([*key, m])
            if base[m + "_ci_low"] > 0 or base[m + "_ci_high"] < 0:
                point.append([*key, m])
        result[key] = d
    return result, {
        "n_draws": len(boot),
        "n_contrasts": int(est.size),
        "critical_value": critical,
        "pointwise_excludes_zero": point,
        "joint_excludes_zero": marked,
    }


def pattern_table(ctx, metadata, registry, present, fully_known):
    """Each registered entry-pattern pair belongs to one and only one evidence state."""
    by_team = defaultdict(set)
    by_league = defaultdict(set)
    for eid, row in ctx.items():
        style = row["style"]
        by_team[row["squad_id"], style].add(eid)
        for split in ("season", metadata[eid]["split"]):
            by_league[split, style].add(eid)

    def counts(ids):
        n = len(ids)
        shots = sum(ctx[e]["shot"] for e in ids)
        xg = math.fsum(ctx[e]["npxg"] for e in ids)
        return {
            "arrivals": n,
            "first_shots": shots,
            "first_npxg_sum": xg,
            "first_shots_per100": 100 * shots / n if n else None,
            "npxg_per_first_shot": xg / shots if shots else None,
            "first_npxg_per100": 100 * xg / n if n else None,
        }

    def row_for(base, pid, meta):
        # A witnessed match establishes presence. Absence requires complete observation.
        yes = base & present[pid]
        no = (base & fully_known) - yes
        unknown = base - yes - no
        a, b, u = counts(yes), counts(no), counts(unknown)
        assert not (yes & no or yes & unknown or no & unknown)
        assert a["arrivals"] + b["arrivals"] + u["arrivals"] == len(base)
        return {
            "pattern_id": pid,
            "method": meta["method"],
            "representation": meta["representation"],
            "semantic_status": meta["interpretation_class"],
            "actions": (" → " if meta["method"] == "prefixspan" else " + ").join(
                meta["token_strings"]
            ),
            "assigned_arrivals": len(base),
            "coverage": len(yes) / len(base),
            "present_matches": len({ctx[e]["match_id"] for e in yes}),
            **{"present_" + k: v for k, v in a.items()},
            **{"absent_" + k: v for k, v in b.items()},
            **{"unknown_" + k: v for k, v in u.items()},
        }

    rows = []
    indexed = {}
    for (team, style), base in sorted(by_team.items()):
        for pid, meta in registry.items():
            row = {
                "squad_id": team,
                "club": NAMES[team][0],
                "style": style,
                **row_for(base, pid, meta),
            }
            rows.append(row)
            indexed[team, style, pid] = row
    assert len(rows) == 18 * 3 * 48
    save_csv("all18_48_patterns_by_style.csv", rows)
    league = {}
    rows = []
    for (split, style), base in sorted(by_league.items()):
        for pid, meta in registry.items():
            row = {"split": split, "style": style, **row_for(base, pid, meta)}
            rows.append(row)
            if split == "season":
                league[style, pid] = row
    assert len(rows) == 3 * 3 * 48
    save_csv("league_48_patterns_by_style_and_split.csv", rows)
    return indexed, league, {k: len(v) for k, v in by_team.items()}


def freeze_focus(registry, patterns, total):
    league = Counter()
    n = sum(total.values())
    focus = {}
    for (_, style), v in total.items():
        league[style] += v
    for team in sorted(NAMES):
        own = sum(total[team, s] for s in STYLES)
        excess = {
            s: 100 * (total[team, s] / own - (league[s] - total[team, s]) / (n - own))
            for s in STYLES
        }
        order = sorted(STYLES, key=lambda s: (-excess[s], -total[team, s], s))
        style = order[0]
        candidates = [
            p
            for p in registry.values()
            if p["method"] == "prefixspan"
            and p["representation"] == "coarse4"
            and p["interpretation_class"] == "REPEATED_ONBALL_CONTINUATION"
        ]
        route = min(
            candidates,
            key=lambda p: (
                -patterns[team, style, p["pattern_id"]]["coverage"],
                p["frozen_display_rank"],
                p["pattern_id"],
            ),
        )
        focus[team] = {
            "style": style,
            "own_style_share": total[team, style] / own,
            "other17_style_share": (league[style] - total[team, style]) / (n - own),
            "excess_pp": excess[style],
            "near_tied_style_1pp": [s for s in order[1:] if excess[style] - excess[s] <= 1],
            "route_id": route["pattern_id"],
            "route_name_zh": route["football_name"],
        }
    return focus


def choose_pair(team, focal, ctx, support, metadata, present):
    style = focal["style"]
    route = present[focal["route_id"]]
    ids = [
        e
        for e, v in ctx.items()
        if v["squad_id"] == team and v["style"] == style and support[e]["supported"]
    ]
    pos = [e for e in ids if ctx[e]["shot"] and metadata[e]["first_shot_assessable"]]
    neg = [
        e
        for e in ids
        if not ctx[e]["shot"] and metadata[e]["complete"] and metadata[e]["observed_shots"] == 0
    ]

    def pair_score(x, y):
        same = tuple(ctx[x][f] for f in FIELD) == tuple(ctx[y][f] for f in FIELD)
        matched = x in route and y in route
        tier = 0 if same and matched else 1 if same else 2 if matched else 3
        diff = abs(metadata[x]["action_count"] - metadata[y]["action_count"])
        return tier, diff

    best = min(pair_score(x, y) for x in pos for y in neg)
    candidates = ((x, y) for x in pos for y in neg if pair_score(x, y) == best)
    x, y = min(
        candidates,
        key=lambda pair: hashlib.sha256(("league-v1|" + "|".join(pair)).encode()).hexdigest(),
    )
    return {"tier": best[0], "length_diff": best[1], "shot_id": x, "no_shot_id": y}


def slim_event(row):
    return {
        k: row.get(k)
        for k in (
            "id",
            "index",
            "periodId",
            "gameTime",
            "squadId",
            "player",
            "actionType",
            "action",
            "phase",
            "start",
            "end",
            "result",
            "bodyPart",
        )
    }


def get_cases(pairs, ctx, metadata, selection, present, fully_known):
    picked = {eid for p in pairs.values() for eid in (p["shot_id"], p["no_shot_id"])}
    episodes = {
        r["episode_id"]: r
        for r in read_jsonl(DATA / "preprocessing_v1/episode_first_ft.jsonl.gz")
        if r["episode_id"] in picked
    }
    rawdir = RAW
    shotfile = DATA / "analysis_join_v0_1/shot_outcome.jsonl.gz"
    chosen_shots = {metadata[e]["first_shot_id"] for e in picked} - {None}
    shots = {r["shot_id"]: r for r in read_jsonl(shotfile) if r["shot_id"] in chosen_shots}
    behavior = defaultdict(list)
    for a in read_jsonl(DATA / "preprocessing_v1/behavior_action_ledger.jsonl.gz"):
        if a["episode_id"] in picked:
            behavior[a["episode_id"]].append(a)
    cases = {}
    by_match = defaultdict(list)
    for e in sorted(picked):
        by_match[ctx[e]["match_id"]].append(e)
    for mid, group in sorted(by_match.items()):
        rawrows = read_json(rawdir / f"events_{mid}.json")
        raw = {a["id"]: a for a in rawrows}
        assert len(raw) == len(rawrows)
        for eid in group:
            e = episodes[eid]
            c = ctx[eid]
            t = c["squad_id"]
            meta = metadata[eid]
            shot = shots.get(meta["first_shot_id"])
            rows = []
            for a in sorted(behavior[eid], key=lambda z: z["index"]):
                if shot and a["index"] >= shot["index"]:
                    continue
                if a["action_type"] not in ("PASS", "DRIBBLE"):
                    continue
                raw_a = raw[a["event_id"]]
                assert (
                    raw_a["index"] == a["index"]
                    and raw_a["action"] == a["raw_action"]
                    and raw_a["squadId"] == t
                )
                assert raw_a["start"] == a["start"] and raw_a["end"] == a["end"]
                link = a["pass_contact_link"]
                recipient = None
                if link and link["status"] == "VERIFIED_TEAMMATE_RECEPTION":
                    rc = raw[link["linked_contact_event_id"]]
                    assert (
                        rc["squadId"] == t
                        and rc["actionType"] == "RECEPTION"
                        and rc["periodId"] == e["period_id"]
                    )
                    recipient = slim_event(rc)
                rows.append(
                    {
                        "event": slim_event(raw_a),
                        "chain_id": a["chain_id"],
                        "direction": a["geometry"]["direction"],
                        "contact_status": link["status"] if link else None,
                        "verified_contact_event": recipient,
                    }
                )
            assert rows and len(rows) == meta["action_count"], (
                eid,
                len(rows),
                meta["action_count"],
            )
            if shot:
                assert shot["shot_id"] in e["window_shot_ids"] and not shot["is_penalty"]
                assert (
                    abs(c["npxg"] - shot["xg_pre_shot"]) < 1e-10
                    and raw[shot["shot_id"]]["actionType"] == "SHOT"
                )
            else:
                assert (
                    e["window_followup_complete"] and not e["window_shot_ids"] and meta["complete"]
                )
            boundary_id = e["exclusive_stop_event_id"] or e["parent_scope"]["boundary_event_id"]
            boundary = raw.get(boundary_id)
            anchor = raw[c["anchor_id"]]
            ref = pairs[t]
            route_present = eid in present[selection[t]["route_id"]]
            cases[eid] = {
                "team": NAMES[t][0],
                "squad_id": t,
                "opponent": NAMES[c["opponent_id"]][0],
                "episode_id": eid,
                "match_id": mid,
                "style": c["style"],
                "role": "first_shot" if shot else "complete_no_shot",
                "context": {f: c[f] for f in FIELD},
                "anchor": slim_event(anchor),
                "route_id": selection[t]["route_id"],
                "pre_shot_route_status": (
                    "present" if route_present else "absent" if eid in fully_known else "unknown"
                ),
                "contains_pre_shot_route": True
                if route_present
                else False
                if eid in fully_known
                else None,
                "pair_tier": ref["tier"],
                "pair_length_diff": ref["length_diff"],
                "period": e["period_id"],
                "pre_shot_actions": rows,
                "action_count": len(rows),
                "first_shot": slim_event(raw[shot["shot_id"]]) if shot else None,
                "first_shot_npxg": c["npxg"] if shot else None,
                "window_end_reason": e["window_end_reason"],
                "boundary": slim_event(boundary) if boundary else None,
                "raw_file": str((rawdir / f"events_{mid}.json").relative_to(GROUP)),
            }
    assert len(cases) == 36
    save_json("paired_real_event_cases.json", list(cases.values()))
    return cases


def save_figure(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(
            FIG / (stem + "." + ext),
            dpi=180 if ext == "png" else None,
            bbox_inches="tight",
            facecolor="white",
            metadata={
                "Creator": "IMPECT coursework analysis",
                "CreationDate": None,
                "ModDate": None,
            }
            if ext == "pdf"
            else {},
        )
    plt.close(fig)


def heatmap(primary, bands, coverage, mark):
    teams = sorted(NAMES, key=lambda t: NAMES[t][0])
    n = len(teams)
    fig = plt.figure(figsize=(11.5, 8.6))
    gs = fig.add_gridspec(
        1,
        4,
        width_ratios=[2.9, 2.7, 2.7, 1.7],
        wspace=0.14,
        left=0.145,
        right=0.975,
        top=0.849,
        bottom=0.13,
    )
    cmap = LinearSegmentedColormap.from_list("rustTeal", ["#a65933", "#f9f7ef", "#267e7b"])
    headings = ["A  First shots / 100", "B  NPxG / first shot", "C  First-shot NPxG / 100"]
    formats = ["+.1f", "+.3f", "+.2f"]
    for j, (m, heading) in enumerate(zip(METRICS, headings)):
        ax = fig.add_subplot(gs[0, j])
        a = np.array([[primary[t, s][m] for s in STYLES] for t in teams])
        limit = float(np.abs(a).max())
        ax.imshow(a, cmap=cmap, aspect="auto", vmin=-limit, vmax=limit, interpolation="none")
        for i, t in enumerate(teams):
            for k, s in enumerate(STYLES):
                val = a[i, k]
                point = primary[t, s]
                joint = bands[t, s][m]
                flag = (
                    "*"
                    if joint[0] * joint[1] > 0
                    else ("·" if point[m + "_ci_low"] * point[m + "_ci_high"] > 0 else "")
                )
                label = format(val, formats[j])
                if float(label) == 0:
                    label = label.lstrip("+-")
                ax.text(
                    k,
                    i,
                    label + flag,
                    ha="center",
                    va="center",
                    fontsize=8.3,
                    color="white" if abs(val) / limit > 0.80 else INK,
                )
        ax.set_yticks(range(n), [NAMES[t][0] for t in teams] if j == 0 else [], fontsize=9)
        ax.set_xticks(range(3), STYLES, fontsize=9)
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=5)
        for x in np.arange(0.5, 3):
            ax.axvline(x, color="white", lw=1.7)
        for y in np.arange(0.5, n):
            ax.axhline(y, color="white", lw=1.2)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(heading, fontsize=11, color=INK, loc="left", pad=12, weight="bold")
    ax = fig.add_subplot(gs[0, 3])
    ax.set_xlim(0, 1)
    ax.set_ylim(n - 0.5, -0.5)
    ax.axis("off")
    ax.set_title("D  Coverage", fontsize=11, color=INK, loc="left", pad=12, weight="bold")
    for i, t in enumerate(teams):
        valid = sum(primary[t, s]["matched_arrivals"] for s in STYLES)
        all_ = int(coverage[t]["all_arrivals"])
        frac = valid / all_
        ax.barh(i, frac, height=0.42, color="#87a8b1", zorder=1)
        ax.text(
            0.99,
            i,
            f"{valid:.0f}/{all_}",
            ha="right",
            va="center",
            fontsize=8,
            color=INK,
            bbox={"fc": "white", "ec": "none", "pad": 0.4, "alpha": 0.85},
        )
    fig.text(
        0.035,
        0.98,
        "Where does each club gain or lose first-shot value?",
        va="top",
        weight="bold",
        color=INK,
        fontsize=19,
    )
    fig.text(
        0.035,
        0.935,
        "All 18 clubs  |  Own observation minus the other 17 clubs in matched contexts  |  Alphabetical order",
        color="#47606b",
        fontsize=10,
    )
    fig.text(
        0.035,
        0.076,
        "C0 recycle and re-enter    •    C1 local ground connection    •    C2 wide delivery inward",
        fontsize=9,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.035,
        0.04,
        f"Rust = below reference, teal = above. Each panel uses its own scale. A dot (·) marks a pointwise interval excluding 0.\n"
        f"Shared 95% simultaneous bands across all 162 contrasts exclude 0 in {len(mark['joint_excludes_zero'])} of 162 comparisons (*). D = matched / all main entries, including unassigned.",
        fontsize=8.5,
        color="#465e66",
    )
    save_figure(fig, "upgrade_league_matrix")


def outcomes_figure(league, mechs):
    routeids = [m["pattern_id"] for m in mechs]
    columns = STYLES
    labels = [
        "Lateral pass,\nthen forward carry",
        "Lateral carry,\nthen forward pass",
        "Forward carry,\nthen box-directed cross",
    ]
    metrics = [
        "present_first_shots_per100",
        "present_npxg_per_first_shot",
        "present_first_npxg_per100",
    ]
    scales = [(0, 40), (0, 0.2), (0, 5)]
    names = [
        "First shots per 100 entries",
        "NPxG per first shot",
        "First-shot NPxG per 100 entries",
    ]
    fig, axs = plt.subplots(1, 3, figsize=(12, 6))
    y = [8, 7, 6, 4.5, 3.5, 2.5, 1, 0, -1]
    for j, ax in enumerate(axs):
        for g, s in enumerate(columns):
            for k, p in enumerate(routeids):
                r = league[s, p]
                val = float(r[metrics[j]])
                loc = y[g * 3 + k]
                ax.barh(loc, val, height=0.52, color=COLOURS[k], alpha=0.9)
                v = f"{val:.1f}%" if j == 0 else f"{val:.3f}" if j == 1 else f"{val:.2f}"
                ax.text(val + scales[j][1] * 0.018, loc, v, color=INK, va="center", fontsize=8.5)
            if g < 2:
                ax.axhline((y[g * 3 + 2] + y[g * 3 + 3]) / 2, color="#ccdadd", lw=0.8)
        ax.set_xlim(*scales[j])
        ax.set_ylim(-1.7, 8.7)
        ax.set_yticks(y)
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#e6edeb", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#acbec2")
        ax.tick_params(axis="x", labelsize=8, colors="#4d6268")
        ax.set_title(names[j], fontsize=10.5, weight="bold", loc="left", color=INK, pad=12)
    groups = {"C0": "C0  Recycle", "C1": "C1  Ground", "C2": "C2  Wide"}
    for g, s in enumerate(columns):
        for k, p in enumerate(routeids):
            r = league[s, p]
            loc = y[g * 3 + k]
            n = int(r["present_arrivals"])
            hits = int(r["present_first_shots"])
            axs[0].text(
                -0.025,
                loc,
                f"{groups[s]}   " if k == 1 else "",
                transform=axs[0].get_yaxis_transform(),
                va="center",
                ha="right",
                fontsize=9.3,
                color=INK,
                weight="bold",
            )
            axs[2].text(
                1.04,
                loc,
                f"{hits} / {n:,}",
                transform=axs[2].get_yaxis_transform(),
                va="center",
                ha="left",
                fontsize=8,
                color="#465e66",
            )
    axs[2].text(
        1.055,
        1.02,
        "Shots /\nentries",
        transform=axs[2].transAxes,
        fontsize=8,
        weight="bold",
        color=INK,
        va="bottom",
    )
    fig.subplots_adjust(left=0.135, right=0.89, bottom=0.23, top=0.81, wspace=0.28)
    fig.text(
        0.025,
        0.975,
        "What follows the same ordered connection?",
        fontsize=18,
        color=INK,
        weight="bold",
        va="top",
    )
    fig.text(
        0.025,
        0.908,
        "Three prespecified mechanisms in all three styles  |  First completion before first shot  |  League season",
        fontsize=10,
        color="#47606b",
    )
    handles = [Rectangle((0, 0), 1, 1, fc=COLOURS[k]) for k in range(3)]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.07),
        ncols=3,
        frameon=False,
        fontsize=9,
    )
    fig.text(
        0.025,
        0.029,
        "A process may contain more than one path. Totals cannot be added. Full-season observed rates depend on the starting state. The ledger separates observed presence, verified absence and unknown.",
        fontsize=8,
        color="#50646b",
    )
    save_figure(fig, "upgrade_paths_outcomes")


def paired_case_line(case):
    a = case["anchor"]
    seq = case["pre_shot_actions"]
    last = seq[-1]
    event = last["event"]
    link = last["verified_contact_event"]
    boundary = case["boundary"]
    shot = case["first_shot"]
    contact = link["id"] if link else (last["contact_status"] or "不适用")
    end = (
        f"首射 {shot['id']} 于 {shot['gameTime']['gameTime']}，{(shot['start'] or {}).get('pitchPosition')} / {(shot['start'] or {}).get('lane')}，xG {case['first_shot_npxg']:.3f}"
        if shot
        else f"完整观察无射门；结束于 {case['window_end_reason']}，边界事件 {boundary['id']} {boundary['actionType']}"
        if boundary
        else f"完整观察无射门；结束于 {case['window_end_reason']}"
    )
    return f"{case['episode_id']}，对 {case['opponent']}，第{case['period']}半场，记录时钟 {a['gameTime']['gameTime']}；{len(seq)} 次传/带，末动作 {event['action']} ({event['id']})，其接收证据 {contact}；{end}。"


def build_cards(focus, primary, bands, patterns, coverage, pairs, cases, phases, geometry):
    cards = []
    txt = [
        "2023/24 德甲｜18队前场进攻复核手册",
        "阅读口径：每队先按相对其余17队的使用比例差选择一类打法，再在该类中选覆盖最多的稳健粗空间有序接续。两项选择均不使用进球、xG或排名。其余打法及48项模式全部收录在附表。",
        "训练提示是待检验的机制。首射率以入口为分母，单脚质量以首射为分母。场地位置与队友接收按不同事件处理。所有单项区间均来自按场抽样，另有全162项同时区间。",
    ]
    instructions = {
        "C0": "在退回后区的一脚上停帧，逐次标注是否由队友再带进前场、是否再建立禁区前连接，并比较到首射的下一次纵向处理。",
        "C1": "在首次横向处理后停帧，分清接球队员直接带入纵深、持球者再向前地传及回收三种后续，比较下一处理点与起脚点。",
        "C2": "在边路最后一次内送前停帧，分别编码供球起点、已确认的中央处理点和首射位置，同时登记封堵、对手处理和接收未知。",
    }
    refuters = {
        "C0": "若回做后再次推进的比例、接球位置及首射质量均与参照相近，只是为了保住球权而主动放弃低价值机会，撤回“回做后推进不畅”的解释。",
        "C1": "若相同起点下的下一处理位置、每脚质量和丢球后风险足以解释起脚差异，保留原有选择，撤回简单加速或更早起脚的建议。",
        "C2": "若按供球起点、实际接收与起脚位置核对后差距消失，或提高低球比重损失既有高球机会，撤回改供球方式的建议。",
    }
    for team in sorted(NAMES, key=lambda t: NAMES[t][0]):
        f = focus[team]
        s = f["style"]
        r = primary[team, s]
        route = patterns[team, s, f["route_id"]]
        pos = cases[pairs[team]["shot_id"]]
        neg = cases[pairs[team]["no_shot_id"]]
        phase = min(
            (v for v in phases if v["squad_id"] == team and v["style"] == s),
            key=lambda v: (-v["matched_arrivals"], v["phase"]),
        )
        summary = f"{NAMES[team][1]}在已赋类进攻中{STYLE_ZH[s]}占 {f['own_style_share']:.1%}，其余17队合并为 {f['other17_style_share']:.1%}。"
        core = f"同类且情境可比的 {r['matched_arrivals']:.0f}/{r['all_style_arrivals']} 次入口，首射/100为 {100 * r['observed_first_shot_rate']:.2f} 对 {100 * r['benchmark_first_shot_rate']:.2f}，单脚NPxG为 {r['observed_mean_npxg_per_shot']:.3f} 对 {r['benchmark_mean_npxg_per_shot']:.3f}，首射NPxG/100为 {r['observed_first_npxg_per100']:.2f} 对 {r['benchmark_first_npxg_per100']:.2f}。"
        frequency = r["shot_frequency_component_per100"]
        quality = r["shot_quality_component_per100"]
        driver = "首射数量" if abs(frequency) >= abs(quality) else "每脚质量"
        driver_dir = (frequency if driver == "首射数量" else quality) > 0
        aim = (
            (
                "保留产生数量优势的接续，同时检查追加射门是否稀释单脚质量。"
                if driver_dir
                else "核验是否在第一脚射门前失去连接，优先观察可继续推进但未形成首射的过程。"
            )
            if driver == "首射数量"
            else (
                "核验较高每脚质量是否对应更近起脚、明确接球或不同身体部位，并保留能复现的接续。"
                if driver_dir
                else "核验是否起脚偏远或供球后只能仓促终结，并在可形成射门的片段中复核落点与接球动作。"
            )
        )
        metric_ci = bands[team, s]["first_npxg_per100_delta"]
        freq_ci = bands[team, s]["shot_rate_delta_pp"]
        qual_ci = bands[team, s]["quality_delta"]
        scope = coverage[team]
        all_ = int(scope["all_arrivals"])
        assigned = int(scope["all_k3_arrivals"])
        match = sum(int(primary[team, ss]["matched_arrivals"]) for ss in STYLES)
        obs = f"最常见稳健粗路径为{f['route_name_zh']}，出现于该类 {route['present_arrivals']}/{route['assigned_arrivals']} 次，分布在 {route['present_matches']} 场。路径出现后的首射为 {route['present_first_shots']}/{route['present_arrivals']}，在充分观察且未见路径的入口中为 {route['absent_first_shots']}/{route['absent_arrivals']}。另有 {route['unknown_arrivals']} 次路径状态未知，其中 {route['unknown_first_shots']} 次有首射。各组的起始情境和可接续时间可能不同。"
        phase_note = f"该类覆盖最大阶段为{PHASE_ZH[phase['phase']]}，{phase['matched_arrivals']:.0f}次可比入口，首射率 {phase['observed_first_shot_rate']:.1%} 对 {phase['benchmark_first_shot_rate']:.1%}。"
        method = f"以首射NPxG/100计，数量贡献 {frequency:+.2f}，质量贡献 {quality:+.2f}。两项绝对贡献以{driver}较大。"
        ci = f"数量差95%同时区间 [{freq_ci[0]:+.2f}, {freq_ci[1]:+.2f}] 个百分点，单脚质量 [{qual_ci[0]:+.3f}, {qual_ci[1]:+.3f}]，总产出 [{metric_ci[0]:+.2f}, {metric_ci[1]:+.2f}]。"
        why = f"先复核{PHASE_ZH[phase['phase']]}样本的这条接续。{instructions[s]}{aim}"
        tie = "、".join(f["near_tied_style_1pp"]) or "无"
        near = f"按相对使用率差选组，相差不足1个百分点的其他组：{tie}。"
        pair_expl = (
            "两例均包含所选路径且六项情境完全相同。"
            if pairs[team]["tier"] == 0
            else "详见案例表的情境和路径匹配等级。"
        )
        geometry_note = ""
        refutation = refuters[s]
        if team == geometry["squad_id"] and s == geometry["style"]:
            team_shots = geometry["target"]
            peer_shots = geometry["other17_same_context_mix"]
            close = team_shots["distance_classes"]["0_to_12"]
            peer_close = peer_shots["distance_classes"]["0_to_12"]
            far = team_shots["distance_classes"]["20_to_100"]
            peer_far = peer_shots["distance_classes"]["20_to_100"]
            geometry_note = (
                f"逐脚核对了{team_shots['raw_matches']}场的{team_shots['raw_shots']}次首射，平均距门{team_shots['mean_distance_m']:.1f}米，同情境参照为{peer_shots['mean_distance_m']:.1f}米。"
                f"距门不足12米的首射仅{close['raw_shots']}/{team_shots['raw_shots']}（{close['weighted_share']:.1%}，参照{peer_close['weighted_share']:.1%}）。"
                f"禁区内首射{team_shots['box_raw_count']}/{team_shots['raw_shots']}（参照{peer_shots['box_weighted_share']:.1%}）。"
                f"已有的{far['raw_shots']}脚20米及以外首射，平均NPxG为{far['conditional_npxg']:.3f}，参照{peer_far['conditional_npxg']:.3f}。"
                f"身体部位字段有{team_shots['body_conflict_raw_count']}脚相互冲突，独立列出。"
            )
            why = "训练复盘从回收后第一次重新进入前场的处理点开始。暂停在远射前一拍，记录是否存在能在禁区内继续处理球的队友、向其供球的线路和丢球风险。跟踪每100次可比回收进攻形成的12米内首射和全部首射，连同退防风险一起评估。"
            refutation = "若近门接应和供球线路在录像中并未出现，或试行延后一拍带来更多能够让对手起脚的失球权且未增加近门首射，撤回要求球员继续向内寻找机会的建议。"
        cards.append(
            {
                "squad_id": team,
                "club": NAMES[team][0],
                "球队": NAMES[team][1],
                "focus_style": s,
                "near_ties_1pp": tie,
                "scope": f"全入口 {all_}，已赋类 {assigned}，三类合计匹配 {match}。",
                "使用比例": summary,
                "同情境产出": core,
                "差异组成": method,
                "全家族同时区间": ci,
                "高覆盖接续和结局": obs,
                "阶段": phase_note,
                "已逐脚核实的位置证据": geometry_note,
                "复核与训练": why,
                "反证条件": refutation,
                "有首射案例": paired_case_line(pos),
                "无首射案例": paired_case_line(neg),
                "case_pair_tier": pairs[team]["tier"],
                "same_context_and_route": pairs[team]["tier"] == 0,
            }
        )
        txt.extend(
            [
                "",
                f"{NAMES[team][1]}  |  {NAMES[team][0]}  |  {s}",
                summary + near,
                cards[-1]["scope"] + core,
                method + ci,
                obs,
                phase_note,
                *([geometry_note] if geometry_note else []),
                "训练复核：" + why,
                "反证：" + refutation,
                "配对：" + pair_expl,
                "形成首射：" + paired_case_line(pos),
                "未形成首射：" + paired_case_line(neg),
            ]
        )
    save_csv("club_scorecards_18.csv", cards)
    (OUT / "18队技术复核手册.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")
    return cards


def matched_shot_geometry(team, style, context, support, metadata, primary):
    """Inspect where the team shot, holding the original entry-context mix fixed."""
    by_cell = Counter()
    reference_n = Counter()
    for eid, row in context.items():
        if row["style"] != style:
            continue
        cell = tuple(row[field] for field in FIELD)
        if row["squad_id"] != team:
            reference_n[cell] += 1
        elif support[eid]["supported"]:
            by_cell[cell] += 1
    shots = {r["shot_id"]: r for r in read_jsonl(DATA / "analysis_join_v0_1/shot_outcome.jsonl.gz")}
    rows = []
    for eid, row in context.items():
        if row["style"] != style or not row["shot"]:
            continue
        cell = tuple(row[field] for field in FIELD)
        if cell not in by_cell:
            continue
        is_target = row["squad_id"] == team
        shot = shots[metadata[eid]["first_shot_id"]]
        start = shot["start_raw_and_adjusted"]
        pt = start["adjCoordinates"]
        x, y = pt["x"], pt["y"]
        dist = shot["shot_raw"]["distance"]
        delta = abs(float(dist) - np.hypot(52.5 - x, y))
        # Recorded coordinates are standardized to the team's attacking goal at +52.5m.
        assert delta < 0.21 and shot["squad_id"] == row["squad_id"] and not shot["is_penalty"]
        body, extended = shot["body_part_raw"], shot["body_part_extended_raw"]
        coarse = "FOOT" if body and body.startswith("FOOT") else body
        conflict = bool(coarse and extended and coarse != extended)
        assert conflict == shot["body_coarse_conflict"]
        body_class = (
            "conflict"
            if conflict
            else {"HEAD": "head", "FOOT": "foot"}.get(coarse or extended, "other_or_unknown")
        )
        foot, head = body_class == "foot", body_class == "head"
        rows.append(
            {
                "sample": "Darmstadt" if is_target else "other17",
                "episode_id": eid,
                "team": NAMES[row["squad_id"]][0],
                "match_id": row["match_id"],
                "shot_id": shot["shot_id"],
                "squad_id": row["squad_id"],
                "match_index": shot["index"],
                "period": shot["period_id"],
                "weight": 1.0 if is_target else by_cell[cell] / reference_n[cell],
                **dict(zip(FIELD, cell)),
                "target_cell_n": by_cell[cell],
                "reference_cell_n": reference_n[cell],
                "x": x,
                "y": y,
                "shot_distance": dist,
                "geometric_distance_discrepancy": float(delta),
                "shot_depth": start["pitchPosition"],
                "shot_lane": start["lane"],
                "body": shot["body_part_raw"],
                "body_extended": extended,
                "body_class": body_class,
                "body_conflict": int(conflict),
                "box": int(start["pitchPosition"] == "OPPONENT_BOX"),
                "foot": int(foot),
                "head": int(head),
                "box_foot": int(foot and start["pitchPosition"] == "OPPONENT_BOX"),
                "center": int(start["lane"] == "CENTER"),
                "npxg": shot["xg_pre_shot"],
                "local_chain": shot["representation_links"]["primary"]["chain_id"],
            }
        )
    shot_rows = {r["episode_id"]: r for r in rows}
    previous = {}
    for act in read_jsonl(DATA / "preprocessing_v1/behavior_action_ledger.jsonl.gz"):
        r = shot_rows.get(act["episode_id"])
        if r is None or not r["local_chain"] or act["chain_id"] != r["local_chain"]:
            continue
        if act["action_type"] == "PASS" and act["index"] < r["match_index"]:
            if r["episode_id"] not in previous or previous[r["episode_id"]]["index"] < act["index"]:
                previous[r["episode_id"]] = act
    for r in rows:
        act = previous.get(r["episode_id"])
        contact = (act or {}).get("pass_contact_link") or {}
        r["last_same_chain_pass"] = act["event_id"] if act else None
        r["last_same_chain_supply_form"] = act["form"] if act else "NO_SAME_CHAIN_PASS"
        r["last_pass_contact_status"] = contact.get("status") if act else "NO_SAME_CHAIN_PASS"
        r["last_pass_recorded_contact"] = contact.get("linked_contact_event_id")
    own = [r for r in rows if r["sample"] == "Darmstadt"]
    other = [r for r in rows if r["sample"] == "other17"]
    # Geometry and identity of every target shot are checked by index against raw events.
    source_paths = []
    for mid in sorted({r["match_id"] for r in own}):
        src = RAW / f"events_{mid}.json"
        source_paths.append(src)
        raw = {e["id"]: e for e in read_json(src)}
        for r in own:
            if r["match_id"] != mid:
                continue
            e = raw[r["shot_id"]]
            assert (
                e["actionType"] == "SHOT"
                and e["squadId"] == team
                and e["index"] == r["match_index"]
            )
            assert e["start"]["adjCoordinates"] == {"x": r["x"], "y": r["y"]}
            r["raw_time"] = e["gameTime"]["gameTime"]
    for r in other:
        r["raw_time"] = None

    def summarize(values):
        weights = np.array([r["weight"] for r in values])
        total = float(weights.sum())

        def avg(field):
            return float(np.average([r[field] for r in values], weights=weights))

        s = {
            "raw_shots": len(values),
            "sum_shot_weights": total,
            "raw_matches": len({r["match_id"] for r in values}),
            "mean_distance_m": avg("shot_distance"),
            "mean_npxg": avg("npxg"),
            "distance_unknown": 0,
            "body_other_or_unknown": sum(r["body_class"] == "other_or_unknown" for r in values),
            "provider_geometry_unknown": sum(
                r["shot_depth"] is None or r["shot_lane"] is None for r in values
            ),
        }
        for field in ("box", "box_foot", "head", "center", "body_conflict"):
            s[field + "_raw_count"] = sum(r[field] for r in values)
            s[field + "_weighted_share"] = avg(field)
        s["distance_classes"] = {}
        for lo, hi in [(0, 12), (12, 20), (20, 100)]:
            mask = np.array([lo <= r["shot_distance"] < hi for r in values])
            ww = weights[mask]
            s["distance_classes"][str(lo) + "_to_" + str(hi)] = {
                "raw_shots": int(mask.sum()),
                "weighted_share": float(ww.sum() / total),
                "conditional_npxg": float(
                    np.average([r["npxg"] for i, r in enumerate(values) if mask[i]], weights=ww)
                )
                if mask.any()
                else None,
            }
        s["last_same_chain_supply"] = {
            key: float(
                sum(r["weight"] for r in values if r["last_same_chain_supply_form"] == key) / total
            )
            for key in sorted({r["last_same_chain_supply_form"] for r in values})
        }
        return s

    own_stats = summarize(own)
    other_stats = summarize(other)
    r = primary[team, style]
    np.testing.assert_allclose(
        [own_stats["mean_npxg"], other_stats["mean_npxg"]],
        [r["observed_mean_npxg_per_shot"], r["benchmark_mean_npxg_per_shot"]],
        rtol=1e-11,
    )
    assert len(own) == int(r["observed_first_shots"])
    np.testing.assert_allclose(
        other_stats["sum_shot_weights"],
        sum(by_cell.values()) * r["benchmark_first_shot_rate"],
        rtol=1e-11,
    )
    summary = {
        "selected_by": "Only team/style with single-shot quality joint interval excluding zero in the 162-contrast family. Secondary indicators are descriptive.",
        "squad_id": team,
        "style": style,
        "matched_target_arrivals": sum(by_cell.values()),
        "reference_arrivals_in_used_cells": sum(reference_n[c] for c in by_cell),
        "used_cells": len(by_cell),
        "all_assigned_style_arrivals": r["all_style_arrivals"],
        "target": own_stats,
        "other17_same_context_mix": other_stats,
        "body_rule": "Disagreement between raw and extended coarse body class is reported separately. A disputed body class contributes neither a confirmed header nor a confirmed foot shot; it stays in all-shot denominators.",
        "reference_weights": "target cell arrivals / all other-team arrivals in cell, applied to every such reference first shot; conditional metrics normalized by sum of shot weights",
        "orientation": "Adjusted identical attacking goal centre (+52.5,0) m; compare provider shot distance with Euclidean distance. All target shot IDs, times and coordinates independently checked against raw match events.",
        "maximum_provider_minus_geometry_abs_m": max(
            r["geometric_distance_discrepancy"] for r in rows
        ),
    }
    save_csv("darmstadt_all_target_and_weighted_reference_shots.csv", rows)
    save_json("darmstadt_supported_shot_geometry.json", summary)
    geometry_figure(own, other, summary)
    return summary, source_paths


def geometry_figure(own, other, summary):
    fig = plt.figure(figsize=(10.8, 5.3))
    grid = fig.add_gridspec(
        1, 2, width_ratios=(1.05, 1), left=0.065, right=0.955, bottom=0.20, top=0.76, wspace=0.26
    )
    ax = fig.add_subplot(grid[0, 0])
    right = fig.add_subplot(grid[0, 1])
    ax.set_facecolor("#eff5f1")
    for x, y, w, h in [
        (0, -34, 52.5, 68),
        (36, -20.16, 16.5, 40.32),
        (47, -9.16, 5.5, 18.32),
        (52.5, -3.66, 1.5, 7.32),
    ]:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, lw=1, ec="#849a90"))
    ax.scatter([41.5], [0], s=6, color="#849a90")
    for cls, m, c in [
        ("foot", "o", "#a85b32"),
        ("head", "^", "#128476"),
        ("other_or_unknown", "s", "#738496"),
        ("conflict", "X", "#54485b"),
    ]:
        vals = [r for r in own if r["body_class"] == cls]
        if vals:
            ax.scatter(
                [r["x"] for r in vals],
                [r["y"] for r in vals],
                s=41,
                marker=m,
                c=c,
                edgecolor="white",
                linewidth=0.7,
                label=f"{cls.title()} ({len(vals)})",
                zorder=4,
            )
    ax.set(xlim=(-1, 55), ylim=(-35, 35), aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.set_title("A  Every Darmstadt first shot", loc="left", color=INK, weight="bold", fontsize=11)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.50, -0.045), ncol=2, frameon=False, fontsize=7.7
    )
    for arr, label, col in [
        (other, "Other 17, same entry mix", "#6c8187"),
        (own, "Darmstadt", "#aa5834"),
    ]:
        vals = sorted(arr, key=lambda r: r["shot_distance"])
        ww = np.array([v["weight"] for v in vals])
        xx = np.array([v["shot_distance"] for v in vals])
        right.step(
            np.r_[0, xx],
            np.r_[0, np.cumsum(ww) / ww.sum()],
            where="post",
            color=col,
            lw=2,
            label=label,
        )
    right.set_xlim(0, max(39, max(r["shot_distance"] for r in own) + 1))
    right.set_ylim(0, 1.04)
    right.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
    right.set_xlabel("Distance from goal (m)", fontsize=9)
    right.set_ylabel("Cumulative share of first shots (%)", fontsize=9)
    right.set_title("B  From what distance?", loc="left", color=INK, weight="bold", fontsize=11)
    right.grid(color="#e3e9e8", lw=0.7)
    right.spines[["top", "right"]].set_visible(False)
    right.legend(loc="lower right", frameon=False, fontsize=8)
    fig.text(
        0.042,
        0.962,
        "Where did Darmstadt shoot after recycling the ball?",
        va="top",
        color=INK,
        weight="bold",
        fontsize=16,
    )
    fig.text(
        0.042,
        0.866,
        f"C0  |  {summary['matched_target_arrivals']} matched entries  |  {len(own)} first shots  |  Same initial context weights as the 18-team comparison",
        fontsize=9.2,
        color="#4c636c",
    )
    fig.text(
        0.042,
        0.044,
        "Shot positions are directly observed. Shot quality is provider pre-shot xG. Reference shots are weighted by the Darmstadt entry mix.\nThis secondary breakdown describes the measured shortage and supplies cases for staff review.",
        fontsize=8.2,
        color="#4c636c",
    )
    save_figure(fig, "upgrade_league_darmstadt")


def context_contrasts(primary, sensitivity, bands, *, focus=None):
    """Assemble the numeric contrasts; a route-dependent card focus is optional."""
    compare = []
    for (team, s), r in sorted(primary.items(), key=lambda kv: (NAMES[kv[0][0]][0], kv[0][1])):
        display = {"card_focus_outcome_blind": s == focus[team]["style"]} if focus is not None else {}
        item = {
            "squad_id": team,
            "club": NAMES[team][0],
            "style": s,
            **display,
            "all_assigned_style": r["all_style_arrivals"],
            "supported_style": int(r["matched_arrivals"]),
            "support_fraction": r["supported_fraction"],
            "observed_first_shots": int(r["observed_first_shots"]),
            "observed_first_shots_per100": 100 * r["observed_first_shot_rate"],
            "reference_first_shots_per100": 100 * r["benchmark_first_shot_rate"],
            "observed_npxg_per_shot": r["observed_mean_npxg_per_shot"],
            "reference_npxg_per_shot": r["benchmark_mean_npxg_per_shot"],
            "observed_npxg_per100": r["observed_first_npxg_per100"],
            "reference_npxg_per100": r["benchmark_first_npxg_per100"],
            "frequency_component_per100": r["shot_frequency_component_per100"],
            "quality_component_per100": r["shot_quality_component_per100"],
        }
        for met in METRICS:
            item[met] = r[met]
            item[met + "_pointwise_lo"] = r[met + "_ci_low"]
            item[met + "_pointwise_hi"] = r[met + "_ci_high"]
            item[met + "_simultaneous_lo"], item[met + "_simultaneous_hi"] = bands[team, s][met]
            vals = [r[met]]
            for b in ["without_pressure", "strict_reference50"]:
                val = sensitivity[team, s, b][met]
                item[met + "_" + b] = val
                vals.append(val)
            item[met + "_same_sign_all_branches"] = bool(np.sign(min(vals)) == np.sign(max(vals)))
        compare.append(item)
    return compare


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    json_protocol = OUT / "protocol.json"
    read_json(json_protocol)
    files = {
        "benchmark": BENCH / "all18_style_context_benchmarks.json",
        "support": BENCH / "primary_support_ledger.jsonl.gz",
        "contexts": BENCH / "context_outcome_ledger.jsonl.gz",
        "weights": BENCH / "bootstrap_match_counts.npz",
        "phases": BENCH / "all18_style_phase_benchmarks.json",
        "coverage": BENCH / "overall_denominator_coverage.csv",
        "links": MECH / "all48_episode_preshot_link_ledger.jsonl.gz",
        "legacy_aggregates": MECH / "all48_pattern_by_style_first_shot.csv",
        "registry": DATA / "joint_pattern_freeze_v2/evidence/display_pattern_registry.json",
        "mechanisms": MECH / "protocol_before_analysis.json",
        "transactions": DATA / "preprocessing_v1/token_transactions.jsonl.gz",
        "tokens": DATA / "preprocessing_v1/token_ledger.jsonl.gz",
        "projection": DATA / "paired_mining_inputs_v1/fine_to_coarse_map.json",
        "later_known_runs": DATA
        / "temporal_recheck_v1/patterns/excluded_known_run_positive_lower_bounds.jsonl.gz",
        "episodes": DATA / "preprocessing_v1/episode_first_ft.jsonl.gz",
        "behaviors": DATA / "preprocessing_v1/behavior_action_ledger.jsonl.gz",
        "shots": DATA / "analysis_join_v0_1/shot_outcome.jsonl.gz",
        "outcomes": SHOT / "style_outcome_episode_ledger.jsonl.gz",
        "protocol": json_protocol,
    }
    refs = read_json(files["benchmark"])
    primary = {(r["squad_id"], r["style"]): r for r in refs if r["branch"] == "primary"}
    sensitivity = {(r["squad_id"], r["style"], r["branch"]): r for r in refs}
    context = {r["episode_id"]: r for r in read_jsonl(files["contexts"])}
    support = {r["episode_id"]: r for r in read_jsonl(files["support"])}
    assert len(primary) == 54 and len(context) == 14112 and set(support) == set(context)
    supported = Counter((v["squad_id"], v["style"]) for v in support.values() if v["supported"])
    assert sum(supported.values()) == 12650 and all(
        supported[key] == row["matched_arrivals"] for key, row in primary.items()
    )
    bands, multiple = joint_bands(context, support, primary)
    registry = {r["pattern_id"]: r for r in read_json(files["registry"])["patterns"]}
    metadata = {
        r["episode_id"]: r for r in read_jsonl(files["outcomes"]) if r["episode_id"] in context
    }
    assert set(metadata) == set(context)
    present, fully_known, statuses = path_states(dict(files, raw_dir=RAW), registry, metadata, OUT)
    save_json("route_observability_audit.json", statuses)
    patterns, league, total = pattern_table(context, metadata, registry, present, fully_known)
    focus = freeze_focus(registry, patterns, total)
    coverage = {int(r["squad_id"]): r for r in read_csv(files["coverage"])}
    ph = read_json(files["phases"])
    for eid, r in context.items():
        orig = metadata[eid]
        assert orig["first_shot_assessable"] and orig["style_group"] == r["style"]
        assert int(orig["first_shot_np"]) == r["shot"]
        assert abs(orig["first_shot_npxg"] - r["npxg"]) < 1e-10
    pairs = {t: choose_pair(t, focus[t], context, support, metadata, present) for t in NAMES}
    case = get_cases(pairs, context, metadata, focus, present, fully_known)
    compare = context_contrasts(primary, sensitivity, bands, focus=focus)
    save_csv("all54_context_contrasts.csv", compare)
    coverage_total = sum(int(r["all_arrivals"]) for r in coverage.values())
    assert coverage_total == 23102
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.unicode_minus": True}
    )
    heatmap(primary, bands, coverage, multiple)
    outcomes_figure(league, read_json(files["mechanisms"])["mechanisms_selected_without_xg"])
    geometry_targets = [
        (team, style)
        for team, style, metric in multiple["joint_excludes_zero"]
        if metric == "quality_delta"
    ]
    assert geometry_targets == [(36, "C0")]
    geom, geom_raw = matched_shot_geometry(
        *geometry_targets[0], context, support, metadata, primary
    )
    cards = build_cards(focus, primary, bands, patterns, coverage, pairs, case, ph, geom)
    rawfiles = {v["raw_file"] for v in case.values()} | {
        str(p.relative_to(GROUP)) for p in geom_raw
    }
    audit = {
        "status": "PASS",
        "clubs": len(NAMES),
        "style_outputs": len(compare),
        "pattern_style_club_outputs": len(patterns),
        "route_states": statuses,
        "first_shot_population": len(context),
        "matched": sum(supported.values()),
        "all_arrivals": coverage_total,
        "all54_point_estimates_and_162_pointwise_intervals_independently_reconciled": True,
        "multiplicity": multiple,
        "focus": focus,
        "cases": len(case),
        "clubs_with_shot_and_complete_no_shot": len(cards),
        "pair_tiers": dict(Counter(r["tier"] for r in pairs.values())),
        "equal_length_pairs": sum(p["length_diff"] == 0 for p in pairs.values()),
        "case_details": pairs,
        "raw_match_files_rechecked": len(rawfiles),
        "darmstadt_trace": geom,
        "stable_direction_all_3_branches": {
            m: sum(r[m + "_same_sign_all_branches"] for r in compare) for m in METRICS
        },
        "source_hashes": {
            str(path.relative_to(GROUP)): digest(path)
            for path in [*files.values(), *(GROUP / x for x in sorted(rawfiles))]
        },
        "meaning": "Athlete/coaching hypotheses are prospective. The examples deliberately span shot/no-shot outcomes at the same initial context where feasible. Outcome magnitudes do not select routes, styles or examples.",
    }
    save_json("acceptance_and_sources.json", audit)
    print(
        json.dumps(
            {
                k: audit[k]
                for k in (
                    "status",
                    "clubs",
                    "style_outputs",
                    "pattern_style_club_outputs",
                    "matched",
                    "pair_tiers",
                    "equal_length_pairs",
                    "stable_direction_all_3_branches",
                )
            },
            ensure_ascii=False,
        )
    )
    print(
        "Joint multiplier",
        multiple["critical_value"],
        "pointwise exclusions",
        len(multiple["pointwise_excludes_zero"]),
        "simultaneous exclusions",
        multiple["joint_excludes_zero"],
    )


if __name__ == "__main__":
    main()
