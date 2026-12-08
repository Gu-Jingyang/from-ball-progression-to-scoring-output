"""Which clubs occupy similar areas before their first shot? Balanced Sinkhorn retrieval.

Run from any directory. Outputs under results/final_upgrade/transport. The grid,
regularisation, references and comparisons are set below before evaluating the
existing temporal split. Implements equations (1)-(2) of Spelta et al., with
normalised metres, different input scope, references and evaluation target.
"""

from collections import Counter, defaultdict
from pathlib import Path
import csv
import gzip
import json

import numpy as np
from scipy.special import xlogy
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "code/runtime"
STYLE = RUNTIME / "output/football_value_redesign_2026-11-26/style_preshot_v2"
PREP = RUNTIME / "Group/IMPECT_Project_实施/outputs/preprocessing_v1"
OUT = ROOT / "results/final_upgrade/transport"
NX, NY = 6, 4
EPSILON = 0.04
SEED = 2720


def load_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ground_cost():
    centres = np.array(
        [[(i + 0.5) * 105 / NX, (j + 0.5) * 68 / NY] for i in range(NX) for j in range(NY)]
    )
    return cdist(centres, centres, "sqeuclidean") / (105**2 + 68**2)


def tile(x, y):
    # Only the maximum boundary point falls into the last (closed) bin.
    if not np.isfinite([x, y]).all() or not (-52.5 <= x <= 52.5 and -34 <= y <= 34):
        return None
    return min(NX - 1, int((x + 52.5) * NX / 105)) * NY + min(NY - 1, int((y + 34) * NY / 68))


def distributions():
    episodes = {
        r["episode_id"]: r
        for r in load_rows(STYLE / "episode_assignments.jsonl.gz")
        if r["cluster_label"] is not None
    }
    per_episode = defaultdict(lambda: np.zeros(NX * NY))
    counts = Counter()
    for row in load_rows(PREP / "behavior_action_ledger.jsonl.gz"):
        episode = episodes.get(row["episode_id"])
        if episode is None or row["action_type"] not in {"PASS", "DRIBBLE"}:
            continue
        cutoff = episode["first_shot_index"]
        if cutoff is not None and row["index"] >= cutoff:
            continue
        point = row["start"]["adjCoordinates"]
        index = tile(point["x"], point["y"])
        if index is None:
            counts["out_of_pitch_or_unknown"] += 1
        else:
            per_episode[row["episode_id"]][index] += 1
            counts["in_pitch_starts"] += 1
    grouped = defaultdict(list)
    for eid, values in per_episode.items():
        episode = episodes[eid]
        grouped[(episode["split"], episode["match_id"], episode["squad_id"])].append(
            values / values.sum()
        )
    counts["eligible_episodes"] = len(episodes)
    counts["episodes_with_positions"] = len(per_episode)
    assert counts["in_pitch_starts"] + counts["out_of_pitch_or_unknown"] == sum(
        r["action_count"] for r in episodes.values()
    )
    return {key: np.mean(rows, axis=0) for key, rows in grouped.items()}, counts


def regularized_cost(a, b, cost, epsilon):
    """One balanced entropic OT cost per pair of rows, including the entropy term.

    Scaling a sparse marginal leaves its true zeroes at zero. The separable
    dual expression avoids materialising a [batch, 24, 24] array of plans.
    """
    kernel = np.exp(-cost / epsilon)
    v = np.ones_like(b)
    for it in range(1200):
        u = a / (v @ kernel.T)
        v = b / (u @ kernel)
        if it % 10 == 9:
            residual = np.max(np.sum(np.abs(u * (v @ kernel.T) - a), axis=1))
            if residual <= 2e-10:
                break
    else:
        raise ArithmeticError(f"Sinkhorn marginal error {residual}")
    return epsilon * (xlogy(a, u).sum(axis=1) + xlogy(b, v).sum(axis=1)), residual


def distances(query, refs, epsilon=EPSILON):
    cost = ground_cost()
    with threadpool_limits(limits=1):
        self_q, r1 = regularized_cost(query, query, cost, epsilon)
        self_r, r2 = regularized_cost(refs, refs, cost, epsilon)
        both, r3 = regularized_cost(
            np.repeat(query, len(refs), axis=0), np.tile(refs, (len(query), 1)), cost, epsilon
        )
    divergence = both.reshape((len(query), len(refs))) - (self_q[:, None] + self_r[None, :]) / 2
    if divergence.min() < -1e-8:
        raise ArithmeticError("Negative debiased divergence beyond numerical precision")
    return np.maximum(divergence, 0), float(max(r1, r2, r3))


def oracle():
    # Dirac measures give the known ground cost and zero self-divergence.
    eye = np.eye(NX * NY)[[0, 5, 23]]
    actual, _ = distances(eye, eye)
    assert np.allclose(actual, ground_cost()[np.ix_([0, 5, 23], [0, 5, 23])], atol=1e-10)
    # For a 50/50 two-cell marginal the optimal local 2x2 plan also has a closed form.
    a = np.zeros((1, NX * NY))
    a[0, [0, 1]] = 0.5
    c = ground_cost()[0, 1]
    b = 0.5 * np.exp(-c / EPSILON) / (1 + np.exp(-c / EPSILON))
    d = 0.5 - b
    expected = 2 * b * c + 2 * EPSILON * (b * np.log(b) + d * np.log(d))
    value, _ = regularized_cost(a, a, ground_cost(), EPSILON)
    assert abs(value[0] - expected) < 1e-10


def make_maps(team_ids, refs, later_means, names):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt, colors
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(3, 6, figsize=(13, 7.1))
    field = (later_means - refs) * 100
    bound = max(abs(field.min()), abs(field.max()))
    for i, (team, ax) in enumerate(zip(team_ids, axes.ravel())):
        im = ax.imshow(
            field[i].reshape(NX, NY).T,
            origin="lower",
            extent=(0, 105, 0, 68),
            cmap="BrBG",
            norm=colors.TwoSlopeNorm(vcenter=0, vmin=-bound, vmax=bound),
            interpolation="nearest",
        )
        for x, y, w, h in [(0, 0, 105, 68), (0, 14, 16.5, 40), (88.5, 14, 16.5, 40)]:
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#526065", lw=0.6))
        ax.axvline(52.5, c="#526065", lw=0.5)
        ax.set_axis_off()
        ax.set_title(names[team], fontsize=8)
    fig.subplots_adjust(left=0.025, right=0.985, bottom=0.16, top=0.87, hspace=0.38, wspace=0.14)
    fig.text(
        0.035,
        0.955,
        "Where clubs moved their pre-shot actions later in the season",
        fontsize=17,
        weight="bold",
        color="#17324d",
    )
    fig.text(
        0.035,
        0.909,
        "One pitch per club  ·  direction of attack →  ·  later 90 minus development 216 matches  ·  equal weight per process, then per team-match",
        fontsize=9,
    )
    bar = fig.colorbar(im, cax=fig.add_axes((0.32, 0.075, 0.36, 0.017)), orientation="horizontal")
    bar.ax.tick_params(labelsize=7)
    bar.set_label("Change in share of pass/carry starts (percentage points)", fontsize=8)
    output = ROOT / "results/figures/upgrade_transport_pitches"
    for ext in ["pdf", "png"]:
        fig.savefig(output.with_suffix("." + ext), dpi=170, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def main():
    oracle()
    OUT.mkdir(exist_ok=True, parents=True)
    grouped, counts = distributions()
    with (
        ROOT
        / "code/runtime/output/outcome_causal_audit_2026-11-26/team_season_decomposition_nonpenalty_arrival.csv"
    ).open(encoding="utf-8-sig") as f:
        names = {int(row["squad_id"]): row["team_name"] for row in csv.DictReader(f)}
    teams = sorted(names)
    keys = sorted(key for key in grouped if key[0] == "validation")
    refs = np.vstack(
        [
            np.mean(
                [v for (s, _, t), v in grouped.items() if s == "development" and t == team], axis=0
            )
            for team in teams
        ]
    )
    query = np.stack([grouped[key] for key in keys])
    target = np.array([teams.index(t) for _, _, t in keys])
    matches = np.array([m for _, m, _ in keys])
    mids = np.unique(matches)
    assert len(teams) == 18 and len(keys) == 180 and len(mids) == 90 and len(grouped) == 612
    assert len({m for s, m, _ in grouped if s == "development"} & set(mids)) == 0
    mats = {"L1": cdist(query, refs, "cityblock"), "Euclidean": cdist(query, refs)}
    mats["Sinkhorn"], err = distances(query, refs)
    test_mean = np.vstack([query[target == i].mean(axis=0) for i in range(len(teams))])
    aggregate, _ = distances(test_mean, refs)
    order = {k: np.argsort(dist, axis=1, kind="stable") for k, dist in mats.items()}
    assert all(np.all(np.diff(np.sort(m, axis=1), axis=1) > 1e-12) for m in mats.values()), (
        "explicit tie policy required"
    )
    rank = {k: 1 + np.argmax(ordr == target[:, None], axis=1) for k, ordr in order.items()}
    summary = {
        k: {
            "top1_count": int((r == 1).sum()),
            "top3_count": int((r <= 3).sum()),
            "mean_reciprocal_rank": float((1 / r).mean()),
            "mean_rank": float(r.mean()),
        }
        for k, r in rank.items()
    }
    match_rows = np.array([np.flatnonzero(matches == m) for m in mids])
    draws = np.random.default_rng(SEED).integers(0, len(mids), (2000, len(mids)))
    for baseline in ["L1", "Euclidean"]:
        delta = (rank["Sinkhorn"] == 1).astype(float) - (rank[baseline] == 1)
        ci = np.quantile(delta[match_rows].mean(axis=1)[draws].mean(axis=1), [0.025, 0.975])
        summary["Sinkhorn"]["top1_minus_" + baseline] = [float(delta.mean()), *ci.tolist()]
    retrieval = []
    for i, (_, mid, t) in enumerate(keys):
        for key, ranks in rank.items():
            retrieval.append(
                {
                    "match_id": mid,
                    "team": names[t],
                    "method": key,
                    "own_club_rank": int(ranks[i]),
                    "closest_club": names[teams[order[key][i, 0]]],
                }
            )
    peers = []
    for i, t in enumerate(teams):
        ranked = np.argsort(aggregate[i])
        others = [j for j in ranked if j != i]
        j = others[0]
        diff = (test_mean[i] - refs[j]) * 100
        pos = int(np.argmax(diff))
        neg = int(np.argmin(diff))
        peers.append(
            {
                "team": names[t],
                "later_matches": int((target == i).sum()),
                "own_development_rank": 1 + ranked.tolist().index(i),
                "nearest_other_club": names[teams[j]],
                "second_other_club": names[teams[others[1]]],
                "distance_to_nearest_other": float(aggregate[i, j]),
                "later_top1_single_matches": int((rank["Sinkhorn"][target == i] == 1).sum()),
                "largest_excess_tile_x_y": f"{pos // NY + 1},{pos % NY + 1}",
                "excess_share_pp": float(diff[pos]),
                "largest_deficit_tile_x_y": f"{neg // NY + 1},{neg % NY + 1}",
                "deficit_share_pp": float(diff[neg]),
            }
        )
    save_csv(OUT / "retrieval_per_match.csv", retrieval)
    save_csv(OUT / "club_spatial_peers.csv", peers)
    save_csv(
        OUT / "zone_weights.csv",
        [
            {
                "team": names[t],
                "period": s,
                "x_band_from_own_goal": i // NY + 1,
                "y_band_from_minus_touchline": i % NY + 1,
                "share": float(mat[j, i]),
            }
            for j, t in enumerate(teams)
            for s, mat in [("development", refs), ("later", test_mean)]
            for i in range(NX * NY)
        ],
    )
    report = {
        "source_football": "Spelta, Pagnottoni & Pecora; doi:10.1093/jrsssc/qlaf060, 2025 online / 2026 issue",
        "source_solver": "Feydy et al., AISTATS 2019",
        "paper_component": "balanced, entropy-regularised OT and self-cost debiasing on a 6 x 4 football grid",
        "adaptation": "centres in metres, squared cost divided by squared pitch diagonal, epsilon .04, arithmetic references, pre-first-shot pass/carry starts in assigned arrivals, nearest reference for style retrieval; other paper components outside scope",
        "sampling": "equal mass per observable assigned episode; equal weight per match within each club reference; all 18 references have 24 dev matches, each club supplies 10 later appearances",
        "outcomes_or_action_ends_used": False,
        "counts": dict(counts),
        "dev_matches": len({m for s, m, _ in grouped if s == "development"}),
        "later_matches": len(mids),
        "later_team_matches": len(keys),
        "chance_top1": 1 / 18,
        "chance_top3": 3 / 18,
        "marginal_max_l1_error": err,
        "solver_checks": [
            "Dirac exact ground-cost and zero diagonal",
            "two-cell closed-form entropy cost",
            "both marginal sums",
        ],
        "scores": summary,
        "aggregate_10_match_own_top1": sum(p["own_development_rank"] == 1 for p in peers),
        "aggregate_10_match_own_top3": sum(p["own_development_rank"] <= 3 for p in peers),
        "scope": "fixed 18-club reference, reused in-season period, nearest reference probes club-specific persistence; excludes volume, action order, team shape and opposition adjustment",
        "uncertainty": "paired percentile bootstrap of 90 whole matches, 2000 draws; fixed references",
    }
    assert all(
        sum(s == splt and t == team for splt, _, t in grouped) == n
        for s, n in [("development", 24), ("validation", 10)]
        for team in teams
    )
    (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    make_maps(teams, refs, test_mean, names)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
