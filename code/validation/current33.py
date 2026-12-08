"""Recalculate current 33-feature inputs and refit K=3 in a new output folder.

Uses the original production feature definitions directly,
without running the original candidate search or changing frozen results.
This is a reproducibility check, not an independent scientific validation.
"""

from pathlib import Path
import argparse
import gzip
import json
import sys
import numpy as np
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    group = Path(__file__).resolve().parents[2]
    if out.is_relative_to(group) or group.is_relative_to(out):
        parser.error("--out must be outside the protected Group directory")
    out.mkdir(parents=True, exist_ok=False)
    original = (
        group
        / "code/runtime/output/football_value_redesign_2026-11-26/prototype_tactical_style_preshot_v2.py"
    )
    sys.path.insert(0, str(original.parent))
    from prototype_tactical_style_preshot_v2 import fit_transform, new_kmeans, prepare_features

    data = prepare_features()
    saved = original.parent / "style_preshot_v2"
    expected = {}
    with gzip.open(saved / "all_geometry_features.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            expected[row["episode_id"]] = row["features"]
    actual = data.features
    assert actual.keys() == expected.keys(), "Feature cohort differs"
    max_error = max(abs(actual[e][c] - expected[e][c]) for e in actual for c in actual[e])
    assert max_error < 1e-12, "Feature values differ"
    transform = json.loads((saved / "fitted_transform.json").read_text())
    z, recalculated = fit_transform(data)
    for name in ("mean", "std", "factors"):
        assert np.allclose(recalculated[name], transform[name], atol=1e-12, rtol=1e-12), name
    with threadpool_limits(limits=1):
        model = new_kmeans(3).fit(z["development"])
    with np.load(saved / "all_candidate_predictions.npz") as frozen:
        ari = {s: float(adjusted_rand_score(frozen[s + "_k3"], model.predict(z[s]))) for s in z}
    assert all(v == 1 for v in ari.values()), "Cluster assignments differ"
    result = {
        "status": "PASS",
        "scope": "all current 33-feature rows, fitted scaling, and K3 refit; not full pipeline or neural retraining",
        "rows": {s: len(v) for s, v in data.ids.items()},
        "features": 33,
        "max_feature_error": max_error,
        "ARI_vs_saved": ari,
    }
    (out / "acceptance.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
