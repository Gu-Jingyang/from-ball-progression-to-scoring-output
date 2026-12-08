"""Recalculate current 33-feature inputs and refit K=3 in a new output folder.

Uses the original production feature definitions verbatim through its AST,
without running the original candidate search or changing frozen results.
This is a reproducibility check, not an independent scientific validation.
"""

from pathlib import Path
import argparse
import ast
import gzip
import json
import numpy as np
from sklearn.cluster import KMeans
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
    tree = ast.parse(original.read_text(encoding="utf-8"))
    # Stop immediately before transform fitting, at the source's mu assignment.
    body = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "mu" for t in node.targets
        ):
            break
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "OUT" for t in node.targets
        ):
            node.value = ast.Call(
                func=ast.Name(id="Path", ctx=ast.Load()), args=[ast.Constant(str(out))], keywords=[]
            )
        body.append(node)
    namespace = {"__file__": str(original), "__name__": "_feature_reproduction_"}
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(original), "exec"
        ),
        namespace,
    )
    saved = original.parent / "style_preshot_v2"
    expected = {}
    with gzip.open(saved / "all_geometry_features.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            expected[row["episode_id"]] = row["features"]
    actual = namespace["features"]
    assert actual.keys() == expected.keys(), "Feature cohort differs"
    max_error = max(abs(actual[e][c] - expected[e][c]) for e in actual for c in actual[e])
    assert max_error < 1e-12, "Feature values differ"
    transform = json.loads((saved / "fitted_transform.json").read_text())
    x, ids = namespace["x"], namespace["ids"]
    mu, sd = x["development"].mean(0), x["development"].std(0)
    active = sd > 1e-12
    sd[~active] = 1
    factors = np.zeros(33)
    columns = namespace["COLS"]
    for cs in namespace["GROUPS"].values():
        indices = [columns.index(c) for c in cs if active[columns.index(c)]]
        factors[indices] = np.sqrt(1 / (6 * len(indices)))
    for name, value in [("mean", mu), ("std", sd), ("factors", factors)]:
        assert np.allclose(value, transform[name], atol=1e-12, rtol=1e-12), name
    z = {s: np.clip((v - mu) / sd, -4, 4) * factors for s, v in x.items()}
    with threadpool_limits(limits=1):
        model = KMeans(
            n_clusters=3, random_state=23, n_init=20, algorithm="lloyd", max_iter=300, tol=1e-4
        ).fit(z["development"])
    with np.load(saved / "all_candidate_predictions.npz") as frozen:
        ari = {s: float(adjusted_rand_score(frozen[s + "_k3"], model.predict(z[s]))) for s in z}
    assert all(v == 1 for v in ari.values()), "Cluster assignments differ"
    result = {
        "status": "PASS",
        "scope": "all current 33-feature rows, fitted scaling, and K3 refit; not full pipeline or neural retraining",
        "rows": {s: len(v) for s, v in ids.items()},
        "features": 33,
        "max_feature_error": max_error,
        "ARI_vs_saved": ari,
    }
    (out / "acceptance.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
