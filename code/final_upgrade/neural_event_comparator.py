# Resolve portable paths before importing local analysis modules.
# ruff: noqa: E402
#!/usr/bin/env python3
"""Fit or verify three-event NMSTPP forecasts on the published four-action cohort.

Training uses PyTorch. The read-only --audit path replays saved neural parameters
in NumPy and reconstructs all process forecasts and intervals with SciPy.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
from scipy.special import logsumexp, ndtr, roots_genlaguerre, softmax
from scipy.stats import gamma, truncnorm
from threadpoolctl import threadpool_limits

import sequence_process as process

BASE = process.OUT.parent
OUT = BASE / "neural_comparator"
SEEDS = (17, 37, 73)
NAMES = ("empirical", "single_process", "ordered_mixture", *(f"nmstpp_{s}" for s in SEEDS))
METRICS = ("mark_cross_entropy", "time_rmse_s", "zone_cross_entropy")
X_EDGES = np.linspace(-52.5, 52.5, 6)
Y_EDGES = np.linspace(-34.0, 34.0, 5)
FLOOR = 1e-15


def read_csv(path):
    with (gzip.open if path.suffix == ".gz" else open)(
        path, "rt", newline="", encoding="utf-8-sig"
    ) as f:
        return list(csv.DictReader(f))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def zone(xy):
    assert np.all((xy >= [-52.5, -34.0]) & (xy <= [52.5, 34.0]))
    return 4 * np.searchsorted(X_EDGES[1:-1], xy[..., 0], side="right") + np.searchsorted(
        Y_EDGES[1:-1], xy[..., 1], side="right"
    )


def table_data(process_dir=process.OUT, *, cohort=None):
    all_entries, kept = process.load_data() if cohort is None else cohort
    source = {r["episode_id"]: r for r in read_csv(process_dir / "episode_assignments.csv.gz")}
    assert {r["episode_id"] for r in all_entries} == set(source)
    assert all(source[r["episode_id"]]["status"] == r["status"] for r in all_entries)
    assert {r[0]["episode_id"] for r in kept} == {
        eid for eid, r in source.items() if r["status"] == "included"
    }
    ids = np.array([r["episode_id"] for r, *_ in kept])
    mids = np.array([r["match_id"] for r, *_ in kept])
    train = np.array([r["split"] == "fit" for r, *_ in kept])
    marks = np.stack([r[1] for r in kept])
    t = np.stack([r[2] for r in kept])
    xy = np.stack([r[3] for r in kept])
    zones = zone(xy)
    assert (
        len(all_entries),
        int(train.sum()),
        int((~train).sum()),
        len(np.unique(mids[train])),
        len(np.unique(mids[~train])),
    ) == (16266, 4008, 1312, 162, 54)
    assert not set(mids[train]) & set(mids[~train])
    assert np.all(np.diff(t, axis=1) > 0)
    coverage = Counter((r["split"], r["status"]) for r in all_entries)
    return ids, mids, train, marks, t, xy, zones, coverage


def features(marks, times, xy):
    """Only accept the observed history. No target is present in these arrays."""
    assert marks.shape[1] == times.shape[1] == xy.shape[1] == 3
    dt = np.diff(times, axis=1, prepend=times[:, :1])
    dif = np.diff(xy, axis=1, prepend=xy[:, :1])
    goal = np.array([52.5, 0]) - xy
    channels = np.dstack(
        (
            xy[..., 0] / 52.5,
            xy[..., 1] / 34.0,
            dif[..., 0] / 105,
            dif[..., 1] / 68,
            np.linalg.norm(dif, axis=2) / 105,
            np.log1p(dt),
            np.linalg.norm(goal, axis=2) / 105,
            np.arctan2(goal[..., 1], goal[..., 0]) / np.pi,
        )
    )
    return marks, zone(xy), channels.astype(np.float32)


def positions():
    loc = np.arange(3)[:, None] / (10000.0 ** (np.arange(0, 32, 2) / 32))
    p = np.empty((3, 32), dtype=np.float32)
    p[:, 0::2] = np.sin(loc)
    p[:, 1::2] = np.cos(loc)
    return p


def fit_neural(x, targets, seed, time_mean, time_sd):
    import torch
    from torch import nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    class Forecaster(nn.Module):
        def __init__(self):
            super().__init__()
            self.mark = nn.Embedding(4, 8)
            self.zone = nn.Embedding(20, 8)
            self.cont = nn.Linear(8, 16)
            self.qkv = nn.Linear(32, 96)
            self.proj = nn.Linear(32, 32)
            self.n1 = nn.LayerNorm(32)
            self.n2 = nn.LayerNorm(32)
            self.f1 = nn.Linear(32, 64)
            self.f2 = nn.Linear(64, 32)
            self.hist = nn.Linear(32, 32)
            self.ht = nn.Linear(32, 1)
            self.hz1 = nn.Linear(33, 32)
            self.hz2 = nn.Linear(32, 20)
            self.hm1 = nn.Linear(53, 32)
            self.hm2 = nn.Linear(32, 4)
            self.register_buffer("position", torch.tensor(positions()), persistent=False)
            self.register_buffer(
                "mask", torch.ones((3, 3), dtype=torch.bool).triu(1), persistent=False
            )

        def forward(self, m, z, c):
            e = torch.cat((self.mark(m), self.zone(z), self.cont(c)), dim=-1) + self.position
            q, k, v = [a.reshape(-1, 3, 4, 8).transpose(1, 2) for a in self.qkv(e).chunk(3, dim=-1)]
            att = torch.softmax(
                (q @ k.transpose(-2, -1) / np.sqrt(8)).masked_fill(self.mask, -torch.inf), dim=-1
            )
            a = (att @ v).transpose(1, 2).contiguous().reshape(-1, 3, 32)
            h = self.n1(e + self.proj(a))
            h = self.n2(h + self.f2(F.relu(self.f1(h))))
            h = F.relu(self.hist(h[:, -1]))
            t = F.softplus(self.ht(h))
            hz = torch.cat((h, t), dim=1)
            logits_z = self.hz2(F.relu(self.hz1(hz)))
            logits_m = self.hm2(F.relu(self.hm1(torch.cat((hz, logits_z), dim=1))))
            return t.squeeze(-1) * time_mean, logits_z, logits_m

    model = Forecaster()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(seed)
    xx = [torch.from_numpy(a) for a in x]
    ym, yt, yz = [torch.from_numpy(a) for a in targets]
    for epoch in range(36):
        for b in torch.randperm(len(ym), generator=generator).split(128):
            pred_t, pred_z, pred_m = model(*(a[b] for a in xx))
            loss = (
                (torch.mean((pred_t - yt[b]) ** 2) + 1e-12).sqrt() / time_sd
                + F.cross_entropy(pred_z, yz[b])
                + F.cross_entropy(pred_m, ym[b])
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pt, pz, pm = model(*(a[:50] for a in xx))
    params = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    fitted = numpy_predict(tuple(a[:50] for a in x), params, time_mean)
    for a, b in zip(fitted, (torch.softmax(pm, 1), pt, torch.softmax(pz, 1))):
        np.testing.assert_allclose(a, b.numpy(), rtol=2e-5, atol=2e-6)
    return params


def numpy_predict(x, params, mean_time):
    m, z, c = x

    def affine(name, values):
        return values @ params[name + ".weight"].T + params[name + ".bias"]

    def norm(name, values):
        return (values - values.mean(-1, keepdims=True)) / np.sqrt(
            values.var(-1, keepdims=True) + 1e-5
        ) * params[name + ".weight"] + params[name + ".bias"]

    def relu(values):
        return np.maximum(values, 0.0)

    e = (
        np.concatenate(
            [params["mark.weight"][m], params["zone.weight"][z], affine("cont", c)], axis=-1
        )
        + positions()
    )
    q, k, v = [
        p.reshape(-1, 3, 4, 8).transpose(0, 2, 1, 3) for p in np.split(affine("qkv", e), 3, axis=-1)
    ]
    att = q @ k.swapaxes(2, 3) / np.float32(np.sqrt(8))
    att = np.where(np.triu(np.ones((3, 3), dtype=bool), 1), -np.inf, att)
    out = (softmax(att, axis=-1) @ v).transpose(0, 2, 1, 3).reshape(-1, 3, 32)
    h = norm("n1", e + affine("proj", out))
    h = norm("n2", h + affine("f2", relu(affine("f1", h))))
    h = relu(affine("hist", h[:, -1]))
    t = np.logaddexp(0.0, affine("ht", h))
    hz = np.concatenate((h, t), axis=1)
    pz = affine("hz2", relu(affine("hz1", hz)))
    pm = affine("hm2", relu(affine("hm1", np.concatenate((hz, pz), axis=1))))
    return (
        softmax(pm, axis=1).astype(float),
        t[:, 0].astype(float) * mean_time,
        softmax(pz, axis=1).astype(float),
    )


def train_models(out, *, process_dir=process.OUT, cohort=None):
    _, _, tr, m, t, xy, z, _ = table_data(process_dir, cohort=cohort)
    inp = features(m[tr, :3], t[tr, :3], xy[tr, :3])
    wait = t[tr, 3] - t[tr, 2]
    y = (m[tr, 3], wait.astype(np.float32), z[tr, 3])
    result = {}
    for seed in SEEDS:
        learned = fit_neural(inp, y, seed, float(wait.mean()), float(wait.std()))
        result.update({f"{seed}__{key}": value for key, value in learned.items()})
    np.savez_compressed(out / "fitted_parameters.npz", **result)


def interval_masses(location, sigma, edges):
    # Origin is on the pitch. Its enclosing Gaussian normalizer is well separated from zero.
    cdf = ndtr((edges[None, None, :] - location[:, None, None]) / sigma[None, :, None])
    part = np.diff(cdf, axis=2)
    return part / (cdf[:, :, -1] - cdf[:, :, 0])[:, :, None]


def zones_given_time(origin, shape, scale, diffusion, order):
    nodes, weights = roots_genlaguerre(order, float(shape) - 1)
    weights = weights / weights.sum()
    root_t = np.sqrt(scale * nodes)
    xp = interval_masses(origin[:, 0], diffusion[0] * root_t, X_EDGES)
    yp = interval_masses(origin[:, 1], diffusion[1] * root_t, Y_EDGES)
    result = np.einsum("q,nqi,nqj->nij", weights, xp, yp, optimize=True).reshape(-1, 20)
    assert np.all(result >= 0)
    np.testing.assert_allclose(result.sum(1), 1.0, atol=2e-12)
    return result


def process_predict(prm, marks, times, xy, order):
    """Return the three marginal forecasts, conditioning only on the first three events."""
    assert marks.shape[1] == times.shape[1] == xy.shape[1] == 3
    prm = {k: np.array(v) for k, v in prm.items()}
    dt = np.diff(times, axis=1)
    old, new = marks[:, :-1], marks[:, 1:]
    component_logs = []
    for i, prior_mass in enumerate(prm["pi"]):
        logs = np.log(prm["transition"][i][old, new]) + gamma.logpdf(
            dt, a=prm["gamma_shape"][i, new], scale=prm["gamma_scale"][i, new]
        )
        sd = prm["diffusion"][i, new] * np.sqrt(dt[..., None])
        loc = xy[:, :-1]
        logs += truncnorm.logpdf(
            xy[:, 1:], ([-52.5, -34.0] - loc) / sd, ([52.5, 34.0] - loc) / sd, loc=loc, scale=sd
        ).sum(2)
        component_logs.append(np.log(prior_mass) + logs.sum(1))
    logs = np.stack(component_logs, axis=-1)
    posterior = np.exp(logs - logsumexp(logs, axis=1, keepdims=True))
    pm = np.zeros((len(dt), 4))
    pt = np.zeros(len(dt))
    pz = np.zeros((len(dt), 20))
    for i in range(len(prm["pi"])):
        w = posterior[:, [i]] * prm["transition"][i][marks[:, 2]]
        pm += w
        for mark in range(4):
            shape, scale = prm["gamma_shape"][i, mark], prm["gamma_scale"][i, mark]
            pt += w[:, mark] * shape * scale
            zone_mass = zones_given_time(xy[:, 2], shape, scale, prm["diffusion"][i, mark], order)
            pz += w[:, [mark]] * zone_mass
    return pm, pt, pz


def row_losses(pred, m, t, z):
    pm, pt, pz = pred
    for p, ncat in ((pm, 4), (pz, 20)):
        assert (
            p.shape == (len(m), ncat)
            and np.isfinite(p).all()
            and np.all(p >= 0)
            and np.all(p <= 1 + 2e-6)
        )
        np.testing.assert_allclose(p.sum(1), 1.0, atol=2e-6)
    assert np.all(np.isfinite(pt)) and np.all(pt > 0)
    return np.column_stack(
        (
            -np.log(np.maximum(FLOOR, pm[np.arange(len(m)), m])),
            (pt - t) ** 2,
            -np.log(np.maximum(FLOOR, pz[np.arange(len(z)), z])),
        )
    )


def compute(out, *, process_dir=process.OUT, cohort=None, weights_dir=None):
    ids, mids, tr, m, t, xy, z, coverage = table_data(process_dir, cohort=cohort)
    chk = ~tr
    target_m = m[chk, 3]
    target_t = t[chk, 3] - t[chk, 2]
    target_z = z[chk, 3]
    tfit = t[tr, 3] - t[tr, 2]
    mean_t = float(tfit.mean())
    xin = features(m[chk, :3], t[chk, :3], xy[chk, :3])
    n = len(target_t)

    def fixed_category(y, k):
        count = np.bincount(y, minlength=k) + 0.5
        return np.broadcast_to(count / count.sum(), (n, k))

    forecasts = {
        "empirical": (fixed_category(m[tr, 3], 4), np.full(n, mean_t), fixed_category(z[tr, 3], 20))
    }
    frozen = json.loads((process_dir / "parameters.json").read_text())
    quadrature = {}
    historical = {r["episode_id"]: r for r in read_csv(process_dir / "assessment_scores.csv.gz")}
    assert set(ids[chk]) == set(historical)
    for name in ("single_process", "ordered_mixture"):
        args = (frozen[name], m[chk, :3], t[chk, :3], xy[chk, :3])
        low = process_predict(*args, 64)
        high = process_predict(*args, 128)
        forecasts[name] = high
        low_ce = row_losses(low, target_m, target_t, target_z)[:, 2]
        high_ce = row_losses(high, target_m, target_t, target_z)[:, 2]
        quadrature[name] = {
            "orders": [64, 128],
            "max_probability_change": float(np.abs(low[2] - high[2]).max()),
            "mean_true_zone_log_loss_delta": float((high_ce - low_ce).mean()),
            "max_episode_log_loss_delta": float(np.abs(high_ce - low_ce).max()),
        }
        assert (
            quadrature[name]["max_probability_change"] < 5e-4
            and abs(quadrature[name]["mean_true_zone_log_loss_delta"]) < 5e-5
        )
        target_log = np.array([float(historical[e][name + "_mark4"]) for e in ids[chk]])
        np.testing.assert_allclose(np.log(high[0][np.arange(n), target_m]), target_log, atol=1e-10)
    with np.load((weights_dir or out) / "fitted_parameters.npz", allow_pickle=False) as archive:
        for seed in SEEDS:
            tag = f"{seed}__"
            params = {k[len(tag) :]: archive[k] for k in archive.files if k.startswith(tag)}
            forecasts[f"nmstpp_{seed}"] = numpy_predict(xin, params, mean_t)
    loss = {k: row_losses(v, target_m, target_t, target_z) for k, v in forecasts.items()}
    metrics = []
    saved = []
    test_ids = ids[chk]
    test_mids = mids[chk]
    for name in NAMES:
        scores = loss[name].mean(0)
        scores[1] = np.sqrt(scores[1])
        metrics.append(
            {
                "model": name,
                "entries": n,
                "matches": len(np.unique(test_mids)),
                **{metric: float(val) for metric, val in zip(METRICS, scores)},
            }
        )
        pm, pt, pz = forecasts[name]
        for i, eid in enumerate(test_ids):
            saved.append(
                {
                    "model": name,
                    "episode_id": eid,
                    "match_id": int(test_mids[i]),
                    "true_mark": int(target_m[i]),
                    "true_wait_s": float(target_t[i]),
                    "true_zone": int(target_z[i]),
                    "predicted_wait_s": float(pt[i]),
                    **{f"p_mark_{j}": float(v) for j, v in enumerate(pm[i])},
                    **{f"p_zone_{j}": float(v) for j, v in enumerate(pz[i])},
                }
            )
    contrasts = paired_intervals(loss, test_mids)
    summary = {
        "status": "PASS",
        "fit_matches": len(np.unique(mids[tr])),
        "assessment_matches": len(np.unique(test_mids)),
        "fit_entries": int(tr.sum()),
        "assessment_entries": n,
        "eligibility": {
            s: {k: v for (g, k), v in sorted(coverage.items()) if g == s}
            for s in ("fit", "assessment")
        },
        "last90_contributing_entries": 0,
        "registered_primary_seed": 17,
        "seeds": list(SEEDS),
        "training_mean_wait_s": mean_t,
        "training_sd_wait_s": float(tfit.std()),
        "quadrature_convergence": quadrature,
        "saved_forecasts": len(saved),
        "models": list(NAMES),
        "intervals": len(contrasts),
        "metrics": metrics,
        "source_sha256": {
            f.name: sha(f)
            for f in (
                process_dir / "parameters.json",
                process_dir / "episode_assignments.csv.gz",
                process_dir / "assessment_scores.csv.gz",
            )
        },
    }
    return saved, metrics, contrasts, summary


def raw_witnesses(saved, process_dir=process.OUT):
    """Check the full observed prefixes and future targets against provider event IDs."""
    assignments = [
        r
        for r in read_csv(process_dir / "episode_assignments.csv.gz")
        if r["split"] == "assessment" and r["status"] == "included"
    ]
    groups = defaultdict(list)
    for r in assignments:
        groups[int(r["match_id"])].append(r)
    selected = {
        r["episode_id"]: r["component"]
        for r in json.loads((process_dir / "examples.json").read_text())
    }
    forecasts = {(r["episode_id"], r["model"]): r for r in saved}
    data = process.RUN / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"
    checks = 0
    cases = []
    for mid, entries in sorted(groups.items()):
        events = {r["id"]: r for r in json.loads((data / f"events_{mid}.json").read_bytes())}
        for row in entries:
            eid = row["episode_id"]
            fixture = [events[int(key)] for key in row["action_ids"].split("|")]
            assert all(
                ev["squadId"] == int(row["squad_id"]) and ev["periodId"] == int(row["period_id"])
                for ev in fixture
            )
            details = []
            for event in fixture:
                mark = process.MARKS[
                    process.mark(
                        {"action_type": event["actionType"], "raw_action": event["action"]}
                    )
                ]
                raw_xy = event["start"]["adjCoordinates"]
                coord = [raw_xy["x"], raw_xy["y"]]
                details.append(
                    dict(
                        event_id=event["id"],
                        index=event["index"],
                        half_seconds=round(
                            event["gameTime"]["gameTimeInSec"] - 10000 * (event["periodId"] - 1), 4
                        ),
                        type=mark,
                        raw_action=event["action"],
                        start_xy_m=coord,
                        zone=int(zone(np.array(coord))),
                    )
                )
            assert [d["type"] for d in details] == row["observed_mark_path"].split("|")
            assert sorted(d["index"] for d in details) == [d["index"] for d in details]
            for model in NAMES:
                rec = forecasts[eid, model]
                assert (
                    int(rec["true_zone"]) == details[-1]["zone"]
                    and process.MARKS[int(rec["true_mark"])] == details[-1]["type"]
                )
                assert (
                    abs(
                        (details[-1]["half_seconds"] - details[-2]["half_seconds"])
                        - rec["true_wait_s"]
                    )
                    < 1e-8
                )
            checks += len(details)
            if eid in selected:
                comparisons = []
                for model in ("empirical", "single_process", "ordered_mixture", "nmstpp_17"):
                    r = forecasts[eid, model]
                    top_zone = max(range(20), key=lambda j: r[f"p_zone_{j}"])
                    comparisons.append(
                        dict(
                            model=model,
                            probability_of_observed_mark=r["p_mark_" + str(r["true_mark"])],
                            probability_of_observed_zone=r["p_zone_" + str(r["true_zone"])],
                            most_likely_zone=top_zone,
                            predicted_wait_s=r["predicted_wait_s"],
                            actual_wait_s=r["true_wait_s"],
                        )
                    )
                cases.append(
                    dict(
                        episode_id=eid,
                        original_process_component=selected[eid],
                        match_id=mid,
                        squad_id=int(row["squad_id"]),
                        half=int(row["period_id"]),
                        history=details[:3],
                        observed_fourth=details[3],
                        forecasts=comparisons,
                    )
                )
    assert (len(groups), len(assignments), checks, len(cases)) == (54, 1312, 5248, 3)
    return sorted(cases, key=lambda c: c["original_process_component"]), checks


def compare_json(actual, expected):
    if isinstance(expected, dict):
        assert set(actual) == set(expected)
        for key in expected:
            compare_json(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            compare_json(left, right)
    elif isinstance(expected, float):
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
    else:
        assert actual == expected


def paired_intervals(losses, mids):
    matches, idx = np.unique(mids, return_inverse=True)
    n = np.bincount(idx)
    draws = np.random.default_rng(251114).integers(0, len(matches), size=(2000, len(matches)))
    bs_n = n[draws].sum(1, keepdims=True)
    distributions = {}
    for name, loss in losses.items():
        sums = np.stack([np.bincount(idx, weights=values) for values in loss.T], axis=1)
        score = np.vstack([loss.mean(0), sums[draws].sum(1) / bs_n])
        score[:, 1] = np.sqrt(score[:, 1])
        distributions[name] = score
    pairs = [
        (f"nmstpp_{s}", base) for s in SEEDS for base in ("single_process", "ordered_mixture")
    ] + [
        ("nmstpp_17", "empirical"),
        ("ordered_mixture", "single_process"),
    ]
    rows = []
    for first, second in pairs:
        diff = distributions[first] - distributions[second]
        for j, metric in enumerate(METRICS):
            lo, hi = np.quantile(diff[1:, j], [0.025, 0.975])
            rows.append(
                {
                    "first": first,
                    "second": second,
                    "metric": metric,
                    "first_minus_second": float(diff[0, j]),
                    "low95": float(lo),
                    "high95": float(hi),
                    "fixtures": len(matches),
                    "resamples": len(draws),
                }
            )
    return rows


def check_table(path, expected):
    """Check IDs/counts exactly and float32-derived values within 1e-5.

    Numerical replay is backend dependent. Report the actual largest absolute
    discrepancy rather than silently treating tolerated differences as exact.
    """
    saved = read_csv(path)
    assert len(saved) == len(expected)
    max_error = 0.0
    for row, actual in zip(saved, expected):
        assert set(row) == set(actual)
        for key, value in actual.items():
            if isinstance(value, (int, np.integer)):
                assert int(row[key]) == value
            elif isinstance(value, (float, np.floating)):
                error = abs(float(row[key]) - value)
                max_error = max(max_error, float(error))
                assert np.isclose(float(row[key]), value, atol=1e-5, rtol=1e-5), (
                    key,
                    row[key],
                    value,
                )
            else:
                assert row[key] == value, (key, row[key], value)
    return {
        "file": path.name,
        "maximum_absolute_difference": max_error,
        "float_atol": 1e-5,
        "float_rtol": 1e-5,
        "identifiers_and_counts_exact": True,
    }


def run(out, train=False, audit=False, *, process_dir=process.OUT, cohort=None, weights_dir=None):
    if out.resolve() != OUT.resolve() and not audit:
        out.mkdir(parents=True, exist_ok=True)
        (out / "protocol.json").write_bytes((OUT / "protocol.json").read_bytes())
    if train:
        train_models(out, process_dir=process_dir, cohort=cohort)
    saved, metrics, contrasts, summary = compute(
        out, process_dir=process_dir, cohort=cohort, weights_dir=weights_dir
    )
    cases, checked = raw_witnesses(saved, process_dir)
    summary["raw_assessment_actions_checked"] = checked
    tables = {
        "assessment_predictions.csv.gz": saved,
        "model_metrics.csv": metrics,
        "paired_differences.csv": contrasts,
    }
    if audit:
        numerical_replay = [check_table(out / path, expected) for path, expected in tables.items()]
        precision_path = (
            Path(__file__).resolve().parents[2] / "checks/final_submission/neural_precision.json"
        )
        precision_path.parent.mkdir(parents=True, exist_ok=True)
        precision_path.write_text(json.dumps(numerical_replay, indent=2), encoding="utf-8")
        compare_json(json.loads((out / "summary.json").read_text()), summary)
        compare_json(json.loads((out / "examples.json").read_text()), cases)
        return {
            "status": "PASS",
            "assessment_episodes": summary["assessment_entries"],
            "original_provider_actions": checked,
            "representative_cases": len(cases),
            "assessment_forecasts_checked": len(saved),
            "fixture_intervals_replayed": len(contrasts),
            "torch_required": False,
            "retrained_models": 0,
        }
    for path, arr in tables.items():
        process.write_table(out / path, arr)
    process.dump_json(out / "examples.json", cases)
    process.dump_json(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--audit", action="store_true")
    group.add_argument("--rescore", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to enable audit assertions.")
    with threadpool_limits(limits=1):
        res = run(args.out, train=not (args.audit or args.rescore), audit=args.audit)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
