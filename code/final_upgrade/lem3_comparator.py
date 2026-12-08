# Resolve portable paths before importing local analysis modules.
# ruff: noqa: E402
#!/usr/bin/env python3
"""Three-history LEM comparison for the next observed football action.

Run with torch to train. --audit scores saved parameters with NumPy and checks
against published probabilities and underlying events without importing torch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

import neural_event_comparator as common

OUT = common.BASE / "lem3_comparator"
SEEDS = common.SEEDS
HEADS = ("action", "time", "length", "side")
SIZES = (4, 5, 5, 4)
TIME_EDGES = np.array([0.5, 1.0, 2.0, 4.0])
METRICS = (
    "action_macro_f1",
    "action_accuracy",
    "mark_cross_entropy",
    "time_rmse_s",
    "zone_cross_entropy",
    "time_mae_s",
)


def onehot(indices, n):
    return np.eye(n, dtype=np.float32)[indices]


def history_inputs(marks, times, xy):
    observed, zone, movements = common.features(marks, times, xy)
    dt = np.diff(times, axis=1, prepend=times[:, :1])
    time_bins = np.searchsorted(TIME_EDGES, dt, side="right")
    time_bins[:, 0] = len(TIME_EDGES) + 1
    e = np.concatenate(
        (onehot(observed, 4), onehot(zone, 20), onehot(time_bins, 6), movements), axis=2
    )
    return e.reshape(len(e), -1)


def setup(process_dir=common.process.OUT, *, cohort=None):
    ids, mid, tr, m, t, xy, z, coverage = common.table_data(process_dir, cohort=cohort)
    u = history_inputs(m[:, :3], t[:, :3], xy[:, :3])
    dt = t[:, 3] - t[:, 2]
    bin_ = np.searchsorted(TIME_EDGES, dt, side="right")
    targets = (m[:, 3], bin_, z[:, 3] // 4, z[:, 3] % 4)
    means = np.array([np.mean(dt[tr & (bin_ == j)]) for j in range(5)])
    assert np.all(np.isfinite(means))
    return ids, mid, tr, u, targets, dt, z[:, 3], means, coverage


def fit_all(out, *, process_dir=common.process.OUT, cohort=None):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, _, train, x, targets, _, _, reps, _ = setup(process_dir, cohort=cohort)
    data = torch.from_numpy(x[train])
    y = [torch.from_numpy(a[train]) for a in targets]
    arrays = {"time_representatives": reps}
    for seed in SEEDS:
        torch.manual_seed(seed)
        order = torch.Generator().manual_seed(seed)
        context = data
        for idx, (name, size) in enumerate(zip(HEADS, SIZES)):
            net = nn.Sequential(
                nn.Linear(context.shape[1], 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Linear(64, size),
            )
            for layer in (net[0], net[2], net[4]):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
            opt = torch.optim.Adam(net.parameters(), lr=0.001)
            for epoch in range(36):
                for ix in torch.randperm(len(data), generator=order).split(128):
                    opt.zero_grad()
                    F.cross_entropy(net(context[ix]), y[idx][ix]).backward()
                    opt.step()
            params = {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}
            arrays.update({f"{seed}_{name}_{k}": v for k, v in params.items()})
            with torch.no_grad():
                np.testing.assert_allclose(
                    softmax_head(context[:60].numpy(), params),
                    torch.softmax(net(context[:60]), 1).numpy(),
                    rtol=2e-5,
                    atol=2e-6,
                )
            context = torch.cat((context, F.one_hot(y[idx], num_classes=size).float()), dim=1)
    np.savez_compressed(out / "fitted_parameters.npz", **arrays)


def softmax_head(features, weights):
    x = features
    for layer in ("0", "2", "4"):
        x = x @ weights[f"{layer}.weight"].T + weights[f"{layer}.bias"]
        if layer != "4":
            x = np.maximum(x, 0)
    return softmax(x, axis=1).astype(float)


def extend_history(features, vocab):
    n = len(features)
    return np.column_stack(
        (np.repeat(features, vocab, axis=0), np.tile(np.eye(vocab, dtype=np.float32), (n, 1)))
    )


def predict(history, params, representatives):
    """Compute all 4x5x5x4 token paths using only the first three event records."""
    mark, times, zones = [], [], []
    for start in range(0, len(history), 32):
        x = history[start : start + 32]
        n = len(x)
        pm = softmax_head(x, params["action"])
        xm = extend_history(x, 4)
        pt = softmax_head(xm, params["time"]).reshape(n, 4, 5)
        xmt = extend_history(xm, 5)
        px = softmax_head(xmt, params["length"]).reshape(n, 4, 5, 5)
        xmtd = extend_history(xmt, 5)
        py = softmax_head(xmtd, params["side"]).reshape(n, 4, 5, 5, 4)
        # Average the spatial forecast over all possible fourth actions and time bins.
        # Those values are still unknown when the forecast is made.
        joint = pm[:, :, None, None, None] * pt[:, :, :, None, None] * px[:, :, :, :, None] * py
        mass = joint.sum((1, 2)).reshape(n, 20)
        np.testing.assert_allclose(mass.sum(1), 1, atol=2e-6)
        mark.append(pm)
        times.append((pm[:, :, None] * pt).sum(1) @ representatives)
        zones.append(mass)
    return np.concatenate(mark), np.concatenate(times), np.concatenate(zones)


def fit_benchmark(out, *, process_dir=common.process.OUT, cohort=None):
    """Frozen sigmoid action block plus multivariate sigmoid/BCE event block, as in OpenSTARLab."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, _, train, x, targets, _, _, _, _ = setup(process_dir, cohort=cohort)
    X = torch.from_numpy(x[train])
    Y = [F.one_hot(torch.from_numpy(a[train]), size).float() for a, size in zip(targets, SIZES)]
    states = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        random = torch.Generator().manual_seed(seed)

        def fit(features, labels):
            model = nn.Sequential(
                nn.Linear(features.shape[1], 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Linear(64, labels.shape[1]),
            )
            for layer in (model[0], model[2], model[4]):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            for _ in range(36):
                for ix in torch.randperm(len(features), generator=random).split(128):
                    # Logit-space BCE is numerically equivalent to sigmoid then BCELoss.
                    optimizer.zero_grad()
                    F.binary_cross_entropy_with_logits(model(features[ix]), labels[ix]).backward()
                    optimizer.step()
            return model.eval()

        action = fit(X, Y[0])
        with torch.no_grad():
            joint_input = torch.cat((X, torch.sigmoid(action(X))), 1)
        event = fit(joint_input, torch.cat(Y[1:], 1))
        for name, net, inp in (("action", action, X), ("event", event, joint_input)):
            state = {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}
            states.update({f"{seed}_{name}_{key}": value for key, value in state.items()})
            with torch.no_grad():
                np.testing.assert_allclose(
                    sigmoid_head(inp[:50].numpy(), state),
                    torch.sigmoid(net(inp[:50])).numpy(),
                    rtol=2e-5,
                    atol=2e-6,
                )
    np.savez_compressed(out / "benchmark_parameters.npz", **states)


def sigmoid_head(x, weights):
    from scipy.special import expit

    for layer in ("0", "2", "4"):
        x = x @ weights[f"{layer}.weight"].T + weights[f"{layer}.bias"]
        if layer != "4":
            x = np.maximum(x, 0)
    return expit(x)


def predict_benchmark(x, weights, representatives):
    action = sigmoid_head(x, weights["action"])
    second = sigmoid_head(np.concatenate([x, action], axis=1), weights["event"])
    time, xb, yb = np.split(second, [5, 10], axis=1)

    def normalize(p):
        p = p.astype(float)
        return p / p.sum(1, keepdims=True)

    return (
        normalize(action),
        normalize(time) @ representatives,
        (normalize(xb)[:, :, None] * normalize(yb)[:, None, :]).reshape(-1, 20),
    )


def read_common_forecasts(ids, mids, mark, wait, zone, common_dir=common.OUT):
    groups = {name: {} for name in common.NAMES}
    records = common.read_csv(common_dir / "assessment_predictions.csv.gz")
    for r in records:
        name, eid = r["model"], r["episode_id"]
        assert eid not in groups[name]
        groups[name][eid] = r
    forecasts = {}
    for name, group in groups.items():
        assert set(group) == set(ids)
        table = [group[eid] for eid in ids]
        assert np.array_equal([int(r["true_mark"]) for r in table], mark)
        assert np.array_equal([int(r["true_zone"]) for r in table], zone)
        assert np.array_equal([int(r["match_id"]) for r in table], mids)
        np.testing.assert_allclose([float(r["true_wait_s"]) for r in table], wait, atol=1e-10)
        forecasts[name] = (
            np.array([[float(r[f"p_mark_{j}"]) for j in range(4)] for r in table]),
            np.array([float(r["predicted_wait_s"]) for r in table]),
            np.array([[float(r[f"p_zone_{j}"]) for j in range(20)] for r in table]),
        )
    return forecasts


def raw_check(ids, mids, history, mark, wait, true_zone, process_dir=common.process.OUT):
    from collections import defaultdict

    by_match = defaultdict(list)
    selected = {
        r["episode_id"]: r
        for r in common.read_csv(process_dir / "episode_assignments.csv.gz")
        if r["split"] == "assessment" and r["status"] == "included"
    }
    assert set(selected) == set(ids)
    for i, mid in enumerate(mids):
        by_match[int(mid)].append(i)
    root = common.process.RUN / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"
    checked = 0
    for mid, ix in by_match.items():
        source = {a["id"]: a for a in json.loads((root / f"events_{mid}.json").read_bytes())}
        marks = []
        times = []
        coords = []
        for i in ix:
            r = selected[ids[i]]
            a = [source[int(key)] for key in r["action_ids"].split("|")]
            assert len(a) == 4
            assert all(
                e["periodId"] == int(r["period_id"]) and e["squadId"] == int(r["squad_id"])
                for e in a
            )
            marks.append(
                [
                    common.process.mark({"action_type": e["actionType"], "raw_action": e["action"]})
                    for e in a
                ]
            )
            times.append([e["gameTime"]["gameTimeInSec"] for e in a])
            coords.append([[e["start"]["adjCoordinates"][dim] for dim in ("x", "y")] for e in a])
            checked += len(a)
        m, t, xy = np.array(marks), np.array(times), np.array(coords)
        np.testing.assert_array_equal(history[ix], history_inputs(m[:, :3], t[:, :3], xy[:, :3]))
        np.testing.assert_array_equal(mark[ix], m[:, 3])
        np.testing.assert_allclose(wait[ix], t[:, 3] - t[:, 2])
        np.testing.assert_array_equal(true_zone[ix], common.zone(xy[:, 3]))
    return checked


def all_scores(forecasts, mids, target_mark, wait, zone):
    fixtures, ix = np.unique(mids, return_inverse=True)
    nf = len(fixtures)
    counts = np.bincount(ix)
    selections = np.random.default_rng(641733).integers(0, nf, size=(2000, nf))
    weights = np.vstack([np.ones(nf), np.stack([np.bincount(s, minlength=nf) for s in selections])])
    draw_n = weights @ counts
    rows = []
    perclass = []
    distributions = {}
    for name, pred in forecasts.items():
        pm, pt, pz = pred
        pred_class = np.argmax(pm, 1)
        losses = common.row_losses(pred, target_mark, wait, zone)
        extra = np.abs(wait - pt)
        arr = np.column_stack((losses, extra))
        sums = np.stack([np.bincount(ix, weights=value, minlength=nf) for value in arr.T], axis=1)
        avg = (weights @ sums) / draw_n[:, None]
        confusion = np.bincount(16 * ix + 4 * target_mark + pred_class, minlength=16 * nf).reshape(
            nf, 16
        )
        matrices = (weights @ confusion).reshape(-1, 4, 4)
        hits = matrices.diagonal(axis1=1, axis2=2)
        ref = matrices.sum(2)
        pred_n = matrices.sum(1)
        f1class = np.divide(2 * hits, ref + pred_n, out=np.zeros_like(hits), where=ref + pred_n > 0)
        combined = np.column_stack(
            (
                f1class.mean(1),
                hits.sum(1) / draw_n,
                avg[:, 0],
                np.sqrt(avg[:, 1]),
                avg[:, 2],
                avg[:, 3],
            )
        )
        distributions[name] = combined
        rows.append(
            {
                "model": name,
                "entries": len(mids),
                "fixtures": nf,
                **{k: float(v) for k, v in zip(METRICS, combined[0])},
            }
        )
        for j, label in enumerate(common.process.MARKS):
            perclass.append(
                dict(
                    model=name,
                    mark=label,
                    observed_count=int(ref[0, j]),
                    predicted_count=int(pred_n[0, j]),
                    correct_count=int(hits[0, j]),
                    class_f1=float(f1class[0, j]),
                )
            )
    pairs = []
    for s in SEEDS:
        for variant in ("lem3", "lem3_tokens"):
            pairs.extend(
                [
                    (f"{variant}_{s}", comp)
                    for comp in ("empirical", "single_process", "ordered_mixture", f"nmstpp_{s}")
                ]
            )
        pairs.append((f"lem3_{s}", f"lem3_tokens_{s}"))
    contrasts = []
    for a, b in pairs:
        difference = distributions[a] - distributions[b]
        intervals = np.quantile(difference[1:], [0.025, 0.975], axis=0)
        for j, key in enumerate(METRICS):
            contrasts.append(
                {
                    "first": a,
                    "second": b,
                    "metric": key,
                    "first_minus_second": float(difference[0, j]),
                    "low95": float(intervals[0, j]),
                    "high95": float(intervals[1, j]),
                    "paired_fixtures": nf,
                    "resamples": len(selections),
                }
            )
    return rows, perclass, contrasts


def run(
    out,
    train=False,
    audit=False,
    *,
    process_dir=common.process.OUT,
    common_dir=common.OUT,
    cohort=None,
    weights_dir=None,
):
    if out.resolve() != OUT.resolve() and not audit:
        out.mkdir(parents=True, exist_ok=True)
        (out / "protocol.json").write_bytes((OUT / "protocol.json").read_bytes())
    if train:
        fit_all(out, process_dir=process_dir, cohort=cohort)
        fit_benchmark(out, process_dir=process_dir, cohort=cohort)
    ids, mid, tr, x, targets, dt, z, means, cov = setup(process_dir, cohort=cohort)
    test = ~tr
    eid = ids[test]
    fixture = mid[test]
    m, wait, zone = targets[0][test], dt[test], z[test]
    raw_actions = raw_check(eid, fixture, x[test], m, wait, zone, process_dir)
    forecasts = read_common_forecasts(eid, fixture, m, wait, zone, common_dir)
    new_names = []
    for variant, file, head_names, method in [
        ("lem3", "benchmark_parameters.npz", ("action", "event"), predict_benchmark),
        ("lem3_tokens", "fitted_parameters.npz", HEADS, predict),
    ]:
        with np.load((weights_dir or out) / file, allow_pickle=False) as archive:
            if "time_representatives" in archive:
                np.testing.assert_allclose(archive["time_representatives"], means)
            for seed in SEEDS:
                params = {}
                for head in head_names:
                    tag = f"{seed}_{head}_"
                    params[head] = {
                        k[len(tag) :]: archive[k] for k in archive.files if k.startswith(tag)
                    }
                name = f"{variant}_{seed}"
                new_names.append(name)
                forecasts[name] = method(x[test], params, means)
    rows, perclass, contrasts = all_scores(forecasts, fixture, m, wait, zone)
    # The common models must retain previously published marginal scores exactly.
    by_name = {r["model"]: r for r in rows}
    for r in common.read_csv(common_dir / "model_metrics.csv"):
        np.testing.assert_allclose(
            [by_name[r["model"]][k] for k in common.METRICS],
            [float(r[k]) for k in common.METRICS],
            atol=1e-10,
            rtol=1e-10,
        )
    predictions = []
    for name in new_names:
        pm, pt, pz = forecasts[name]
        for i, key in enumerate(eid):
            predictions.append(
                dict(
                    model=name,
                    episode_id=key,
                    match_id=int(fixture[i]),
                    true_mark=int(m[i]),
                    true_wait_s=float(wait[i]),
                    true_zone=int(zone[i]),
                    predicted_wait_s=float(pt[i]),
                    **{f"p_mark_{j}": float(v) for j, v in enumerate(pm[i])},
                    **{f"p_zone_{j}": float(v) for j, v in enumerate(pz[i])},
                )
            )
    # Preserve the outcome-blind witnesses used by the previous model comparisons.
    prev = json.loads((common_dir / "examples.json").read_text())
    lookup = {e: i for i, e in enumerate(eid)}
    examples = []
    for c in prev:
        i = lookup[c["episode_id"]]
        ex = []
        for name in ("single_process", "ordered_mixture", "nmstpp_17", "lem3_17", "lem3_tokens_17"):
            pm, pt, pz = forecasts[name]
            ex.append(
                {
                    "model": name,
                    "p_observed_mark": float(pm[i, m[i]]),
                    "top_mark": common.process.MARKS[pm[i].argmax()],
                    "p_observed_zone": float(pz[i, zone[i]]),
                    "top_zone": int(pz[i].argmax()),
                    "expected_wait_s": float(pt[i]),
                }
            )
        examples.append(
            {
                "episode_id": c["episode_id"],
                "match_id": c["match_id"],
                "squad_id": c["squad_id"],
                "observed_mark": common.process.MARKS[m[i]],
                "observed_zone": int(zone[i]),
                "observed_wait_s": float(wait[i]),
                "forecasts": ex,
            }
        )
    counts = {
        seg: {s: n for (group, s), n in sorted(cov.items()) if group == seg}
        for seg in ("fit", "assessment")
    }
    summary = {
        "status": "PASS",
        "fit_episodes": int(tr.sum()),
        "assessment_episodes": len(eid),
        "fit_fixtures": len(np.unique(mid[tr])),
        "assessment_fixtures": len(np.unique(fixture)),
        "original_later_90_contributors": 0,
        "all_entry_eligibility": counts,
        "raw_assessment_actions_checked": raw_actions,
        "observed_time_representatives_s": means.tolist(),
        "methods_including_seeds": len(forecasts),
        "new_forecasts": len(predictions),
        "paired_fixture_intervals": len(contrasts),
        "fixed_display_seed": 17,
        "metrics_at_seed_17": [
            r
            for r in rows
            if r["model"]
            in (
                "empirical",
                "single_process",
                "ordered_mixture",
                "nmstpp_17",
                "lem3_17",
                "lem3_tokens_17",
            )
        ],
        "prior_forecasts_sha256": common.sha(common_dir / "assessment_predictions.csv.gz"),
    }
    tables = {
        "model_metrics.csv": rows,
        "per_class_metrics.csv": perclass,
        "paired_differences.csv": contrasts,
        "assessment_predictions.csv.gz": predictions,
    }
    if audit:
        for file, expected in tables.items():
            common.check_table(out / file, expected)
        common.compare_json(json.loads((out / "summary.json").read_text()), summary)
        common.compare_json(json.loads((out / "examples.json").read_text()), examples)
        return {
            "status": "PASS",
            "raw_event_replays": raw_actions,
            "all_methods_rescored": len(forecasts),
            "predictions_replayed": len(predictions),
            "class_f1_rows": len(perclass),
            "whole_match_intervals_recomputed": len(contrasts),
            "torch_required": False,
            "models_retrained": 0,
        }
    for name, table in tables.items():
        common.process.write_table(out / name, table)
    common.process.dump_json(out / "summary.json", summary)
    common.process.dump_json(out / "examples.json", examples)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--rescore", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to enable audit assertions.")
    with threadpool_limits(limits=1):
        print(
            json.dumps(
                run(args.out, train=not (args.audit or args.rescore), audit=args.audit), indent=2
            )
        )


if __name__ == "__main__":
    main()
