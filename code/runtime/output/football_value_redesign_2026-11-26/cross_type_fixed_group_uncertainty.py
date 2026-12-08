"""Whole-match uncertainty for the appended descriptive C2 cross-form audit."""

from pathlib import Path
import gzip
import json
import numpy as np

BASE = Path(__file__).resolve().parent
with gzip.open(BASE / "football_mechanisms_v3/C2_cross_type_all_entry_ledger.jsonl.gz", "rt") as f:
    rows = [json.loads(line) for line in f]
matches = sorted({r["match_id"] for r in rows})
index = {m: i for i, m in enumerate(matches)}
rng = np.random.default_rng(2026112621)
weights = np.stack(
    [
        np.bincount(rng.integers(0, len(matches), len(matches)), minlength=len(matches))
        for _ in range(1000)
    ]
)
groups = ("LOW_ONLY", "HIGH_ONLY", "BOTH", "NEITHER_RECORDED")
metrics = ("first_np_shots_per100", "first_npxg_per100", "box_foot_first_shots_per100")
arrays = {}
summary = []
for team in ("league", "41", "432"):
    for group in groups:
        matrix = np.zeros((len(matches), 4))
        for r in rows:
            if (team == "league" or str(r["squad_id"]) == team) and r[
                "observed_preshot_cross_group"
            ] == group:
                assert r["first_shot_assessable"]
                matrix[index[r["match_id"]]] += [
                    1,
                    r["first_shot_np"],
                    r["first_shot_npxg"],
                    r["first_np_box_foot_shot"],
                ]
        point = matrix.sum(0)
        bt = weights @ matrix
        rates = np.divide(
            100 * bt[:, 1:], bt[:, 0:1], out=np.full((1000, 3), np.nan), where=bt[:, 0:1] > 0
        )
        arrays[team, group] = rates
        rec = {
            "squad_id": team,
            "group": group,
            "entries": int(point[0]),
            "matches_with_entries": int((matrix[:, 0] > 0).sum()),
            "metrics": {},
        }
        for j, key in enumerate(metrics):
            valid = rates[:, j][np.isfinite(rates[:, j])]
            rec["metrics"][key] = {
                "point": float(100 * point[j + 1] / point[0]) if point[0] > 0 else None,
                "CI95": np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None,
                "valid_draws": len(valid),
            }
        summary.append(rec)
contrasts = []
for group in groups:
    d = arrays["41", group] - arrays["432", group]
    rec = {
        "comparison": "Bayer minus Heidenheim, same recorded C2 cross-form group",
        "group": group,
        "metrics": {},
    }
    for j, key in enumerate(metrics):
        good = d[:, j][np.isfinite(d[:, j])]
        points = [
            r["metrics"][key]["point"]
            for r in summary
            if r["group"] == group and r["squad_id"] in ("41", "432")
        ]
        rec["metrics"][key] = {
            "point": points[0] - points[1] if None not in points else None,
            "CI95": np.quantile(good, [0.025, 0.975]).tolist() if len(good) else None,
            "valid_draws": len(good),
        }
    contrasts.append(rec)
result = {
    "design": "appended exploratory mechanism audit; fixed retrospective C2/cross-form groups; no treatment inference",
    "bootstrap": {
        "whole_match_draws": 1000,
        "matches": len(matches),
        "seed": 2026112621,
        "shared_draws": True,
        "nuisance_refit": False,
        "representation_refit": False,
    },
    "unknown_first_shots": sum(not r["first_shot_assessable"] for r in rows),
    "groups": summary,
    "between_team_contrasts": contrasts,
    "interpretation": "descriptive fixed-label match-resampling intervals; unadjusted for game context, opportunity to attempt crosses, and player/team ability; not an intervention effect; multiple comparisons not corrected",
}
(BASE / "cross_type_fixed_group_uncertainty.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
)
print(
    json.dumps(
        [r for r in contrasts if r["group"] in ("LOW_ONLY", "HIGH_ONLY")],
        ensure_ascii=False,
        indent=2,
    )
)
