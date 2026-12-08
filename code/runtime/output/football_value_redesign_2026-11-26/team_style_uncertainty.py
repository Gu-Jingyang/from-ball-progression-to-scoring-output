"""Fixed-label whole-match uncertainty for the two-team descriptive comparison."""

from pathlib import Path
import gzip
import json
import numpy as np

BASE = Path(__file__).resolve().parent
SOURCE = (
    BASE.parent
    / "outcome_causal_audit_2026-11-26/style_preshot_v2_outcomes/style_outcome_episode_ledger.jsonl.gz"
)
with gzip.open(SOURCE, "rt") as f:
    rows = [json.loads(line) for line in f]
matches = sorted({r["match_id"] for r in rows})
mi = {m: i for i, m in enumerate(matches)}
names = ["C0", "C1", "C2", "SINGLE", "NO_PAIR", "ARRIVAL_SHOT", "OTHER_UNASSIGNED"]
tensor = np.zeros((len(matches), 2, len(names), 4))
for r in rows:
    if r["squad_id"] not in (41, 432) or r["penalty_anchor"] or not r["first_shot_assessable"]:
        continue
    t = 0 if r["squad_id"] == 41 else 1
    tensor[mi[r["match_id"]], t, names.index(r["style_group"])] += [
        1,
        int(r["first_shot_np"]),
        r["first_shot_npxg"],
        int(r["first_shot_np_goal"]),
    ]


def measures(x):
    n = x[:, :, 0]
    shot_rate = np.divide(x[:, :, 1], n, out=np.full_like(n, np.nan), where=n > 0)
    quality = np.divide(x[:, :, 2], x[:, :, 1], out=np.full_like(n, np.nan), where=x[:, :, 1] > 0)
    yield100 = np.divide(100 * x[:, :, 2], n, out=np.full_like(n, np.nan), where=n > 0)
    delta = {
        names[k]: {
            "first_shot_probability_delta_pp": float(100 * (shot_rate[0, k] - shot_rate[1, k])),
            "first_shot_mean_xg_delta": float(quality[0, k] - quality[1, k]),
            "first_shot_npxg_per100_delta": float(yield100[0, k] - yield100[1, k]),
        }
        for k in range(3)
    }
    weights = n / n.sum(axis=1, keepdims=True)
    composition = float(((weights[0] - weights[1]) * (yield100[0] + yield100[1]) / 2).sum())
    within = float(((weights[0] + weights[1]) * (yield100[0] - yield100[1]) / 2).sum())
    return {
        "styles": delta,
        "composition_term": composition,
        "within_group_term": within,
        "total_difference": composition + within,
    }


point = measures(tensor.sum(axis=0))
rng = np.random.default_rng(2026112611)
draws = []
for i in range(500):
    count = np.bincount(rng.integers(0, len(matches), len(matches)), minlength=len(matches))
    x = np.einsum("m,mtkf->tkf", count, tensor)
    if np.any(x[:, :3, 0] == 0) or np.any(x[:, :3, 1] == 0):
        continue
    draws.append(measures(x))
ci = {"styles": {}}
for group in names[:3]:
    ci["styles"][group] = {
        k: np.nanquantile([d["styles"][group][k] for d in draws], [0.025, 0.975]).tolist()
        for k in point["styles"][group]
    }
decomposition_valid = sum(np.isfinite(d["total_difference"]) for d in draws)
for key in ("composition_term", "within_group_term", "total_difference"):
    ci[key] = np.nanquantile([d[key] for d in draws], [0.025, 0.975]).tolist()
result = {
    "direction": "Leverkusen minus Heidenheim",
    "scope": "Descriptive, fixed learned classes; no state/opponent adjustment or causal identification",
    "resampling": "500 full-season whole-match draws, repeated games use multiplicity weights; retain two-team match correlation",
    "seed": 2026112611,
    "attempted": 500,
    "valid_three_main_style_contrasts": len(draws),
    "valid_seven_group_decomposition": int(decomposition_valid),
    "decomposition_nonidentifiable_draws": int(len(draws) - decomposition_valid),
    "rare_stratum_policy": "If any of seven group denominators is zero, decomposition unavailable for that replicate; no zero filling. Report valid count.",
    "denominator": "Known first-shot nonpenalty-anchor arrivals",
    "source_denominators_Bayer_Heidenheim": tensor.sum(axis=(0, 2))[:, 0].astype(int).tolist(),
    "point_estimates": point,
    "percentile_95_intervals": ci,
    "not_included": "Uncertainty from choosing/refitting representation and k; unmeasured confounding; estimates are exploratory",
}
(BASE / "team_style_fixed_label_uncertainty.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2) + "\n"
)
print(json.dumps(result, ensure_ascii=False, indent=2))
