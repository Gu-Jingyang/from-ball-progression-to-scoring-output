"""Predict 20-second net NPxG for an observed pass using the official TabM implementation.

Run from any working directory. See modern_requirements.txt for the optional CPU dependencies.
`--audit` independently checks the result ledger using only the core dependencies.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "code/runtime/output/football_value_redesign_2026-11-26/decision_pilot"
SOURCE = BASE / "fixed_all_initial_anchors"
SPLIT = ROOT / "code/runtime/Group/IMPECT_Project_实施/configs/match_split_v1.json"
OUT = ROOT / "results/final_upgrade/modern"
FIG = OUT / "constant_baseline_comparison"
METHODS = ("mean", "median", "ridge", "hgb", "tabm")
NAMES = ("Training mean", "Training median", "Ridge", "Hist. gradient boosting", "TabM")
LEGACY_COLUMNS = (
    "episode_id",
    "match_id",
    "forward",
    "net_npxg_20s",
    "mean",
    "ridge",
    "hgb",
    "tabm",
)
PROTOCOL = {
    "design": "Post hoc temporal comparison on the previously exposed league season. No one uses the later matches for fitting, hyperparameters, or stopping.",
    "question": "Given the recorded choice (forward or lateral) and initial context, how well can we predict own minus opponent non-penalty xG in the next 20 seconds?",
    "unit": "Initial 11v11 final-third ground-pass decision. Include every complete 20-second outcome regardless of receipt, eventual shot or propensity. The causal analysis separately applies a treatment support rule.",
    "feature_source": "Original allowlisted baseline variables in decision_pilot/protocol.json plus actual action direction. Pressure and proximity are recorded at the event. Outcomes, reception, endpoint, ensuing actions and fitted styles are excluded.",
    "split": "Frozen schedule: first 216 fixtures for training, final 90 fixtures for temporal evaluation. A fixture stays wholly on one side. Includes all eligible actions from each side.",
    "metric": "Primary MSE uses the training-target mean as its constant comparator. Secondary MAE uses the training-target median. Negative paired differences favour the evaluated model. Retain the original Ridge MSE contrasts, R2 and decision weighting.",
    "amendment": "2026-11-27 post hoc assessment after seeing the later period. Added the training median, metric-aligned paired intervals and subgroup errors over zero and nonzero realised outcomes on saved predictions. All fitted models, budgets, decision IDs and target values use the original specification.",
    "bootstrap": {
        "method": "2000 shared whole-test-match draws with replacement. Paired differences of fixed-prediction mean squared or absolute errors, weighted by decision count. Conditional on fitted models.",
        "seed": 20261126,
    },
    "training": {
        "mean": "Training-target mean.",
        "median": "Training-target median, recomputed exclusively from the development targets.",
        "ridge": "Ridge alpha=10 on context and action. Training-only median imputation with missing indicators, scaling and one-hot encoding.",
        "hgb": "Existing separate-by-direction HGB budget: 120 iterations, learning rate .05, 8 leaves, depth 3, leaf minimum 50, L2=10, no early stopping, seed 23.",
        "tabm": "Official tabm.TabM.make, full parameter-sharing architecture; 16 implicit networks, 2 blocks of width 128, dropout .1. Shared input context and recorded action as with Ridge. Train-target standardisation. Independent squared loss per subprediction, arithmetic mean for inference. AdamW lr=.001, decay=.01, batch=128, exactly 24 epochs, seed 23, single CPU thread, no pretrained weights or tuning. Compact fixed budget for this dataset.",
    },
    "interpretation": "The experiment estimates predictive transfer on a sparse outcome. It does not estimate a directional treatment effect or identify causal effects of a playing style.",
    "paper": {
        "authors": "Yury Gorishniy, Akim Kotelnikov, Artem Babenko",
        "title": "TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling",
        "venue": "ICLR 2025",
        "paper": "https://arxiv.org/abs/2410.24210",
        "implementation": "https://github.com/yandex-research/tabm",
        "release": "https://pypi.org/project/tabm/0.0.3/",
        "licence": "Apache-2.0",
        "scope": "Authors reported best performance among the tabular DL architectures in their benchmark. This does not establish a contemporary overall football or tabular leaderboard ranking.",
    },
}


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def json_lines(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data():
    config = json.loads((BASE / "protocol.json").read_text())
    split = json.loads(SPLIT.read_text())
    dev_matches, later_matches = [
        set(split[key]["match_ids"]) for key in ("development", "validation")
    ]
    assert (
        len(dev_matches) == 216 and len(later_matches) == 90 and not (dev_matches & later_matches)
    )
    anchors = json_lines(SOURCE / "initial_anchor_ledger.jsonl.gz")
    windows = {
        row["episode_id"]: row
        for row in json_lines(SOURCE / "fixed_horizon_ledger.jsonl.gz")
        if row["horizon_seconds"] == 20
    }
    assert len(anchors) == len(windows) == 3531 and len(
        {row["episode_id"] for row in anchors}
    ) == len(anchors)
    for i, a in enumerate(anchors):
        w = windows[a["episode_id"]]
        assert (w["row_index"], w["match_id"], w["direction"]) == (i, a["match_id"], a["direction"])
        assert (a["split"] == "development") == (a["match_id"] in dev_matches)
        assert (a["split"] == "validation") == (a["match_id"] in later_matches)
    eligible = [a for a in anchors if windows[a["episode_id"]]["observation_complete"]]
    outcome = np.array([windows[a["episode_id"]]["net_nonpenalty_xg"] for a in eligible])
    assert len(eligible) == 3354 and np.isfinite(outcome).all()
    for a in eligible:
        w = windows[a["episode_id"]]
        assert np.isclose(
            w["net_nonpenalty_xg"], w["own_nonpenalty_xg"] - w["opponent_nonpenalty_xg"]
        )
    numeric, categorical = config["numeric_covariates"], config["categorical_covariates"]
    # A strict allowlist prevents new endpoint or result fields from entering a future run.
    assert numeric == [
        "x",
        "y",
        "abs_y",
        "x2",
        "y2",
        "pressure",
        "minute",
        "score_difference",
        "player_difference",
    ]
    assert categorical == [
        "team",
        "opponent",
        "is_home",
        "score_state",
        "distance_to_opponent",
        "source",
        "observation_relation",
        "phase",
        "period",
        "restart_origin",
        "player_position",
        "start_lane",
    ]
    xraw = np.array([[a[k] for k in numeric + categorical] for a in eligible], dtype=object)
    decision = np.array([a["treatment"] for a in eligible])
    training = np.array([a["split"] == "development" for a in eligible])
    test = ~training
    pre = ColumnTransformer(
        [
            (
                "num",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
                ),
                list(range(len(numeric))),
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(range(len(numeric), len(numeric) + len(categorical))),
            ),
        ],
        sparse_threshold=0,
    )
    xtr = pre.fit_transform(xraw[training])
    xte = pre.transform(xraw[test])
    rows = [a for a, flag in zip(eligible, test) if flag]
    counts = {}
    for label, mask in [("development", training), ("later", test)]:
        eligible_rows = [a for a, flag in zip(eligible, mask) if flag]
        local_y = outcome[mask]
        counts[label] = {
            "anchors": sum(
                (a["match_id"] in dev_matches) == (label == "development") for a in anchors
            ),
            "decisions": int(mask.sum()),
            "represented_matches": len({a["match_id"] for a in eligible_rows}),
            "positive_net": int((local_y > 0).sum()),
            "negative_net": int((local_y < 0).sum()),
            "zero_net": int((local_y == 0).sum()),
            "forward": int(decision[mask].sum()),
        }
    return (
        xtr,
        xte,
        decision[training],
        decision[test],
        outcome[training],
        outcome[test],
        rows,
        counts,
    )


def fit_tabm(xtr, xte, ytr):
    try:
        import torch
        from tabm import TabM
    except ImportError as error:
        raise SystemExit(
            "Training requires the optional dependencies listed in code/final_upgrade/modern_requirements.txt. Use --audit to check the bundled predictions with core dependencies."
        ) from error
    torch.set_num_threads(1)
    torch.manual_seed(23)
    torch.use_deterministic_algorithms(True)
    generator = torch.Generator().manual_seed(23)
    model = TabM.make(
        n_num_features=xtr.shape[1], d_out=1, k=16, n_blocks=2, d_block=128, dropout=0.1
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    x = torch.as_tensor(xtr, dtype=torch.float32)
    target = torch.as_tensor((ytr - ytr.mean()) / ytr.std(), dtype=torch.float32)
    for _epoch in range(24):
        model.train()
        for indices in torch.randperm(len(x), generator=generator).split(128):
            prediction = model(x[indices]).squeeze(-1)
            loss = (prediction - target[indices, None]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        xt = torch.as_tensor(xte, dtype=torch.float32)
        pred = torch.cat([model(part).squeeze(-1).mean(1) for part in xt.split(256)]).numpy()
    return pred.astype(float) * ytr.std() + ytr.mean()


def eval_metrics(y, predictions, match_ids):
    unique, group = np.unique(match_ids, return_inverse=True)
    n = np.bincount(group)
    rng = np.random.default_rng(PROTOCOL["bootstrap"]["seed"])
    draws = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=2000)
    n_draw = draws @ n
    reference_mse = (predictions["mean"] - y) ** 2
    reference_mae = np.abs(predictions["median"] - y)
    ridge_loss = (predictions["ridge"] - y) ** 2

    def contrast(loss_difference):
        total_by_match = np.bincount(group, weights=loss_difference)
        lower, upper = np.quantile((draws @ total_by_match) / n_draw, [0.025, 0.975])
        return float(loss_difference.mean()), float(lower), float(upper)

    rows = []
    for name in METHODS:
        pred = predictions[name]
        assert pred.shape == y.shape and np.isfinite(pred).all()
        squared_error = (pred - y) ** 2
        absolute_error = np.abs(pred - y)
        ridge = contrast(squared_error - ridge_loss)
        mse = contrast(squared_error - reference_mse)
        mae = contrast(absolute_error - reference_mae)
        rows.append(
            {
                "model": name,
                "decisions": len(y),
                "matches": len(unique),
                "mse": float(mean_squared_error(y, pred)),
                "mae": float(mean_absolute_error(y, pred)),
                "r2": float(r2_score(y, pred)),
                "mse_minus_ridge": ridge[0],
                "paired_95_low": ridge[1],
                "paired_95_high": ridge[2],
                "mse_minus_mean": mse[0],
                "mse_minus_mean_95_low": mse[1],
                "mse_minus_mean_95_high": mse[2],
                "mae_minus_median": mae[0],
                "mae_minus_median_95_low": mae[1],
                "mae_minus_median_95_high": mae[2],
                "mean_prediction": float(pred.mean()),
                "mean_observed": float(y.mean()),
            }
        )
    return rows


def figure(metrics):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5), sharey=True)
    ypos = np.arange(len(METHODS))[::-1]
    for ax, column, scale, label in zip(
        axes,
        ("mse_minus_mean", "mae_minus_median"),
        (1e4, 1e3),
        (
            "MSE relative to the training mean (×10⁻⁴)",
            "MAE relative to the training median (×10⁻³)",
        ),
    ):
        ax.axvline(0, color="#9A9FA5", linestyle="--", lw=1)
        for pos, met in zip(ypos, metrics):
            color = "#217A87" if met["model"] == "tabm" else "#34495C"
            point, lo, hi = [
                scale * met[k] for k in (column, column + "_95_low", column + "_95_high")
            ]
            ax.hlines(pos, lo, hi, color=color, lw=2)
            ax.plot(point, pos, "o", color=color, ms=5.5)
        ax.set_xlabel(label, fontsize=9)
        ax.set_ylim(-0.6, len(METHODS) - 0.4)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.grid(axis="x", alpha=0.17)
        ax.set_axisbelow(True)
    axes[0].set_yticks(ypos, NAMES)
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.25, top=0.80, wspace=0.07)
    fig.text(
        0.035,
        0.93,
        "Forecasting net chance value after the observed pass",
        weight="bold",
        size=13,
        color="#34495C",
    )
    fig.text(
        0.035,
        0.05,
        f"{metrics[0]['decisions']:,} decisions in {metrics[0]['matches']} later matches. Lower is better. Paired whole-match 95% intervals condition on fixed predictions.",
        size=8,
    )
    for extension in ("pdf", "png"):
        fig.savefig(
            FIG.with_suffix("." + extension),
            dpi=180,
            metadata={"CreationDate": None} if extension == "pdf" else None,
        )
    plt.close(fig)


def load_fixed(rows, y, methods):
    with (OUT / "later_predictions.csv").open(newline="", encoding="utf-8") as stream:
        saved = list(csv.DictReader(stream))
    assert len(saved) == len(rows)
    for record, anchor, outcome in zip(saved, rows, y):
        assert record["episode_id"] == anchor["episode_id"]
        assert (
            int(record["match_id"]) == anchor["match_id"]
            and int(record["forward"]) == anchor["treatment"]
        )
        assert float(record["net_npxg_20s"]) == outcome
    return {name: np.array([float(r[name]) for r in saved]) for name in methods}


def legacy_hash(ledger):
    # String serialization uses the published CSV order and IEEE double round trips.
    values = [[str(r[c]) for c in LEGACY_COLUMNS] for r in ledger]
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def audit():
    _, _, _, _, ytr, y, rows, counts = data()
    predictions = load_fixed(rows, y, METHODS)
    assert np.all(predictions["median"] == np.median(ytr)) and np.allclose(
        predictions["mean"], ytr.mean(), atol=1e-15, rtol=0
    )
    reconstructed = eval_metrics(y, predictions, np.array([r["match_id"] for r in rows]))
    recorded = json.loads((OUT / "summary.json").read_text())
    assert recorded["population"] == counts and len(recorded["metrics"]) == len(reconstructed)
    with (OUT / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        table = list(csv.DictReader(stream))
    with (OUT / "later_predictions.csv").open(newline="", encoding="utf-8") as stream:
        assert legacy_hash(csv.DictReader(stream)) == recorded["original_model_columns_sha256"]
    for actual, expected, saved in zip(reconstructed, recorded["metrics"], table):
        assert actual["model"] == expected["model"] == saved["model"]
        for key in set(actual) - {"model"}:
            assert np.allclose(
                actual[key], [expected[key], float(saved[key])], atol=1e-12, rtol=1e-11
            ), (actual["model"], key)
    hashes = recorded["input_sha256"]
    assert all(digest(ROOT / path) == expected for path, expected in hashes.items())
    return {
        "status": "PASS",
        "matches": reconstructed[0]["matches"],
        "later_decisions": len(y),
        "models": list(METHODS),
        "source_hashes_rechecked": len(hashes),
        "training_median": float(np.median(ytr)),
        "original_model_columns_sha256": recorded["original_model_columns_sha256"],
        "validation": "Original outcomes, decision identifiers, training-only constants, metric tables, paired intervals and input hashes checked.",
    }


def fit_predictors(xtr, xte, ztr, zte, ytr):
    train = np.column_stack([xtr, ztr])
    test = np.column_stack([xte, zte])
    predictions = {"ridge": Ridge(alpha=10).fit(train, ytr).predict(test)}
    boosts = []
    for treatment in (0, 1):
        selected = ztr == treatment
        boost = HistGradientBoostingRegressor(
            max_iter=120,
            learning_rate=0.05,
            max_leaf_nodes=8,
            max_depth=3,
            min_samples_leaf=50,
            l2_regularization=10,
            early_stopping=False,
            random_state=23,
        )
        boosts.append(boost.fit(xtr[selected], ytr[selected]).predict(xte))
    predictions["hgb"] = np.where(zte == 1, boosts[1], boosts[0])
    predictions["tabm"] = fit_tabm(train, test, ytr)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--audit", action="store_true")
    options.add_argument(
        "--rescore-fixed",
        action="store_true",
        help="Use the existing prediction ledger and add the development-only constants.",
    )
    args = parser.parse_args()
    if args.audit:
        print(json.dumps(audit()))
        return
    OUT.mkdir(exist_ok=True, parents=True)
    inputs = [
        SOURCE / "initial_anchor_ledger.jsonl.gz",
        SOURCE / "fixed_horizon_ledger.jsonl.gz",
        BASE / "protocol.json",
        SPLIT,
    ]
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in inputs}
    xtr, xte, ztr, zte, ytr, yte, rows, counts = data()
    if args.rescore_fixed:
        old = json.loads((OUT / "summary.json").read_text())
        assert hashes == old["input_sha256"]
        with (OUT / "later_predictions.csv").open(newline="", encoding="utf-8") as stream:
            original_hash = legacy_hash(csv.DictReader(stream))
        predictions = load_fixed(rows, yte, ("mean", "ridge", "hgb", "tabm"))
        assert np.allclose(predictions["mean"], ytr.mean(), atol=1e-15, rtol=0)
        versions = old["versions"]
    else:
        with threadpool_limits(limits=1):
            predictions = fit_predictors(xtr, xte, ztr, zte, ytr)
        predictions["mean"] = np.full(len(yte), ytr.mean())
        versions = {
            n: importlib.metadata.version(n)
            for n in ["torch", "tabm", "rtdl-num-embeddings", "scikit-learn", "numpy"]
        }
    predictions["median"] = np.full(len(yte), np.median(ytr))
    ids = np.array([r["match_id"] for r in rows])
    metrics = eval_metrics(yte, predictions, ids)
    ledger = [
        dict(
            episode_id=r["episode_id"],
            match_id=r["match_id"],
            forward=r["treatment"],
            net_npxg_20s=float(yte[j]),
            **{m: float(predictions[m][j]) for m in METHODS},
        )
        for j, r in enumerate(rows)
    ]
    model_hash = legacy_hash(ledger)
    if args.rescore_fixed:
        assert model_hash == original_hash
    write_json(OUT / "protocol.json", dict(PROTOCOL, input_sha256=hashes))
    write_csv(OUT / "later_predictions.csv", ledger)
    write_csv(OUT / "metrics.csv", metrics)
    for label, score in [("mse", mean_squared_error), ("mae", mean_absolute_error)]:
        fixture_results = []
        for mid in sorted(set(ids)):
            tag = ids == mid
            fixture_results.append(
                dict(
                    match_id=int(mid),
                    decisions=int(tag.sum()),
                    **{m: float(score(yte[tag], predictions[m][tag])) for m in METHODS},
                )
            )
        write_csv(OUT / f"match_{label}.csv", fixture_results)
    strata = []
    for label, tag in [
        ("zero", yte == 0),
        ("nonzero", yte != 0),
        ("negative", yte < 0),
        ("positive", yte > 0),
    ]:
        for m in METHODS:
            strata.append(
                dict(
                    outcome=label,
                    model=m,
                    decisions=int(tag.sum()),
                    mae=float(mean_absolute_error(yte[tag], predictions[m][tag])),
                )
            )
    write_csv(OUT / "mae_by_observed_outcome.csv", strata)
    summary = {
        "population": counts,
        "features": {
            "numeric_categorical_after_encoding": xtr.shape[1],
            "plus_recorded_pass_direction": 1,
        },
        "metric_references": {"mse": "mean", "mae": "median"},
        "development_constants": {"mean": float(ytr.mean()), "median": float(np.median(ytr))},
        "published_scores": "The development-target mean has the lowest MSE and the development-target median has the lowest MAE among the five on this later period.",
        "original_model_columns_sha256": model_hash,
        "metrics": metrics,
        "versions": versions,
        "input_sha256": hashes,
    }
    write_json(OUT / "summary.json", summary)
    figure(metrics)
    write_json(OUT / "acceptance.json", audit())
    print(
        json.dumps(
            {
                "output": str(OUT.relative_to(ROOT)),
                "original_model_columns_sha256": model_hash,
                "models": list(METHODS),
                "decisions": len(yte),
            }
        )
    )


if __name__ == "__main__":
    main()
