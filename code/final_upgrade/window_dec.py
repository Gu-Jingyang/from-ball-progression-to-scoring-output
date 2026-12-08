"""Fit and audit a Bundesliga attacking-window adaptation of Demir et al. (2026).

python code/final_upgrade/window_dec.py          # requires core + torch==2.9.1
python code/final_upgrade/window_dec.py --audit  # core only, rescores saved fits
"""

from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/final_upgrade"
INPUT = BASE / "team_windows/windows.csv.gz"
DEFAULT = BASE / "window_dec"
KEY = ["match_id", "squad_id", "period_id", "start_minute_in_half"]
NAMES = ("raw_kmeans", "ae_kmeans", "dec")
FIELDS = [
    "connectivity_axis",
    "conditional_recipient_entropy",
    "geography_axis",
    "middle_80pct_lateral_span_m",
    "mean_net_forward_m",
]
SEEDS = (17, 37, 73, 109, 151)
K, ZDIM = 4, 3
EPOCHS, REFINE, BATCH = 120, 75, 128


def write_json(p, x):
    p.write_text(
        json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def csv_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def key(row):
    return tuple(int(row[k]) for k in KEY)


def data(path):
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(set(map(key, rows)))
    ordered = sorted(set((r["scheduled_kickoff_utc"], int(r["match_id"])) for r in rows))
    assert len(ordered) == 216
    ids = {i for _, i in ordered[:162]}
    assert all((int(r["match_id"]) in ids) == (r["split"] == "calibration") for r in rows)
    usable = [r for r in rows if r["eligible"] == "1" and all(r[c] for c in FIELDS)]
    x = np.array([[float(r[c]) for c in FIELDS] for r in usable])
    tr = np.array([r["split"] == "calibration" for r in usable])
    scale = x[tr].std(0)
    mean = x[tr].mean(0)
    assert np.all(scale > 0) and np.isfinite(x).all()
    return rows, usable, (x - mean) / scale, tr, mean, scale


def nearest(x, c):
    return np.argmin(((x[:, None, :] - c[None, :, :]) ** 2).sum(2), axis=1)


def learned_centres(x, seed):
    return (
        KMeans(n_clusters=K, n_init=20, max_iter=300, random_state=seed, algorithm="lloyd")
        .fit(x)
        .cluster_centers_
    )


def numpy_forward(x, weights):
    h = x.astype(np.float32)
    for i in range(3):
        h = h @ weights[f"w{i}"].T + weights[f"b{i}"]
        if i < 2:
            h = np.maximum(0, h)
    return h


def fit(x, seed):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    enc = nn.Sequential(
        nn.Linear(x.shape[1], 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, ZDIM)
    )
    dec = nn.Sequential(
        nn.Linear(ZDIM, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, x.shape[1])
    )
    data = torch.tensor(x, dtype=torch.float32)
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=0.001)

    def get_encoder():
        d = {}
        for i, layer in enumerate((enc[0], enc[2], enc[4])):
            d[f"w{i}"] = layer.weight.detach().numpy().copy()
            d[f"b{i}"] = layer.bias.detach().numpy().copy()
        return d

    for epoch in range(EPOCHS):
        for batch in torch.randperm(len(data), generator=gen).split(BATCH):
            opt.zero_grad()
            loss = (dec(enc(data[batch])) - data[batch]).square().mean()
            loss.backward()
            opt.step()
    pre = get_encoder()
    with torch.no_grad():
        z = enc(data)
        first_mse = float((dec(z) - data).square().mean())
        centers = learned_centres(z.numpy(), seed)
        c = torch.as_tensor(centers)

    def prob(emb):
        inv = (1.0 + (emb[:, None, :] - c[None, :, :]).square().sum(2)).reciprocal()
        return inv / inv.sum(1, keepdim=True)

    opt = torch.optim.Adam(enc.parameters(), lr=0.001)
    for epoch in range(REFINE):
        with torch.no_grad():
            q = prob(enc(data))
            p = q.square() / q.sum(0, keepdim=True)
            p = p / p.sum(1, keepdim=True)
        for batch in torch.randperm(len(data), generator=gen).split(BATCH):
            opt.zero_grad()
            q = prob(enc(data[batch]))
            loss = nn.functional.kl_div(q.log(), p[batch], reduction="batchmean")
            loss.backward()
            opt.step()
    return {
        "raw": learned_centres(x, seed),
        "latent": centers,
        **{"ae_" + k: v for k, v in pre.items()},
        **{"dec_" + k: v for k, v in get_encoder().items()},
        "ae_train_reconstruction_mse": np.array(first_mse),
    }


def apply(x, model):
    y = {"raw_kmeans": nearest(x, model["raw"])}
    for prefix, name in [("ae", "ae_kmeans"), ("dec", "dec")]:
        w = {k[1 + len(prefix) :]: v for k, v in model.items() if k.startswith(prefix + "_")}
        y[name] = nearest(numpy_forward(x, w), model["latent"])
    return y


def retrieve(meta, tr, lab):
    squads = np.array([int(r["squad_id"]) for r in meta])
    mids = np.array([int(r["match_id"]) for r in meta])
    teams = np.unique(squads)

    def distribution(ix):
        counts = np.bincount(lab[ix], minlength=K)
        return np.sqrt(counts / counts.sum())

    templates = np.stack([distribution(tr & (squads == s)) for s in teams])
    rows = []
    for m, s in sorted(set(zip(mids[~tr], squads[~tr]))):
        mask = (mids == m) & (squads == s)
        if mask.sum() < 3:
            continue
        dist = np.linalg.norm(templates - distribution(mask), axis=1)
        j = np.where(teams == s)[0].item()
        tied = np.isclose(dist, dist[j], atol=1e-12, rtol=0)
        better = int((dist < dist[j] - 1e-12).sum())
        ties = int(tied.sum())
        rows.append(
            dict(
                match_id=int(m),
                squad_id=int(s),
                windows_used=int(mask.sum()),
                top1=float(1 / ties if better == 0 else 0),
                mrr=float(np.mean([1 / (better + q) for q in range(1, ties + 1)])),
            )
        )
    return rows


def evaluate(x, tr, meta, labels):
    allstats = []
    loss = {}
    ranks = {}
    by_method = {m: [] for m in NAMES}
    stability = []
    for sd, groups in labels.items():
        for name, lab in groups.items():
            assert len(set(lab[tr])) == K
            centers = np.array([x[tr & (lab == k)].mean(0) for k in range(K)])
            d = ((x - centers[lab]) ** 2).mean(1)
            loss[sd, name] = d
            ret = retrieve(meta, tr, lab)
            ranks[sd, name] = ret
            by_method[name].append(lab[~tr])
            for split, mask in [("calibration", tr), ("later_development", ~tr)]:
                g = lab[mask]
                sil = silhouette_score(x[mask], g) if len(np.unique(g)) > 1 else None
                allstats.append(
                    dict(
                        seed=sd,
                        model=name,
                        split=split,
                        windows=int(mask.sum()),
                        mse_original=float(d[mask].mean()),
                        silhouette_original=sil,
                        smallest_share=float(np.bincount(g, minlength=K).min() / len(g)),
                        team_queries=len(ret) if split != "calibration" else None,
                        club_top1=float(np.mean([t["top1"] for t in ret]))
                        if split != "calibration"
                        else None,
                        club_mrr=float(np.mean([t["mrr"] for t in ret]))
                        if split != "calibration"
                        else None,
                    )
                )
    for name, seqs in by_method.items():
        for (s, a), (t, b) in itertools.combinations(zip(SEEDS, seqs), 2):
            stability.append(
                dict(model=name, seed_a=s, seed_b=t, ari_later=float(adjusted_rand_score(a, b)))
            )
    return allstats, loss, ranks, stability


def paired(mid, values, seed=20261127):
    mid = np.array(mid)
    values = np.array(values)
    keys, inv = np.unique(mid, return_inverse=True)
    counts = np.bincount(inv)
    sums = np.bincount(inv, weights=values)
    picks = np.random.default_rng(seed).integers(0, len(keys), size=(2000, len(keys)))
    bs = sums[picks].sum(1) / counts[picks].sum(1)
    return {
        "n_matches": int(len(keys)),
        "n_units": len(values),
        "difference": float(values.mean()),
        "interval_95": np.quantile(bs, [0.025, 0.975]).tolist(),
    }


def results(rows, meta, x, tr, mu, scale, labels):
    stats, loss, ranks, stability = evaluate(x, tr, meta, labels)
    sd = SEEDS[0]
    mids = [int(row["match_id"]) for row in meta]
    comparisons = {}
    for name in ("raw_kmeans", "ae_kmeans"):
        delta = {
            "mse_original": paired(np.array(mids)[~tr], (loss[sd, "dec"] - loss[sd, name])[~tr])
        }
        a = ranks[sd, "dec"]
        b = ranks[sd, name]
        assert [(r["match_id"], r["squad_id"]) for r in a] == [
            (r["match_id"], r["squad_id"]) for r in b
        ]
        for metric in ("top1", "mrr"):
            delta[metric] = paired(
                [r["match_id"] for r in a], [i[metric] - j[metric] for i, j in zip(a, b)]
            )
        comparisons["dec_minus_" + name] = delta
    aris = {
        n: float(np.median([r["ari_later"] for r in stability if r["model"] == n])) for n in NAMES
    }
    summary = {
        "common_units": {
            "source_windows": len(rows),
            "first162": int(tr.sum()),
            "next54": int((~tr).sum()),
            "distinct_common_matches": len(set(mids)),
            "all_clubs": len(set(r["squad_id"] for r in meta)),
            "unavailable": len(rows) - len(meta),
            "rejected_before_entropy_check": sum(r["eligible"] != "1" for r in rows),
            "missing_entropy_among_otherwise_eligible": sum(
                r["eligible"] == "1" and not r["conditional_recipient_entropy"] for r in rows
            ),
        },
        "features": FIELDS,
        "registered_display_seed": sd,
        "all_run_count": len(NAMES) * len(SEEDS),
        "display_seed_later": [
            t for t in stats if t["seed"] == sd and t["split"] == "later_development"
        ],
        "cross_seed_median_ARI_later": aris,
        "paired_later_fixture_bootstrap": comparisons,
        "chance_top1": 1 / 18,
        "strict_observation": "Pass receipt, destination diversity and contact geography describe observed ball exchanges. Availability of off-ball teammates is outside these features.",
        "date_scope": "Within the first 216 development fixtures only. The final 90 matches of the season are excluded.",
    }
    y = labels[sd]["dec"]
    profiles = []
    examples = []
    for k in range(K):
        centre = x[tr & (y == k)].mean(0)
        profile = {
            "cluster": k,
            "calibration_n": int((tr & (y == k)).sum()),
            "later_n": int((~tr & (y == k)).sum()),
        }
        for n, mask in [("calibration", tr), ("later", ~tr)]:
            a = x[mask & (y == k)] * scale + mu
            for c, i in zip(FIELDS, range(len(FIELDS))):
                profile[n + "_" + c] = float(a[:, i].mean()) if len(a) else None
        profiles.append(profile)
        candidates = np.flatnonzero((~tr) & (y == k))
        if len(candidates):
            i = min(candidates, key=lambda j: (((x[j] - centre) ** 2).sum(), key(meta[j])))
            examples.append(
                {
                    "cluster": k,
                    **{
                        c: meta[i][c]
                        for c in [
                            *KEY,
                            "club",
                            "opponent_id",
                            "scheduled_kickoff_utc",
                            "score_state",
                            "strict_edges",
                            "first_confirmed_pass_id",
                            "last_confirmed_pass_id",
                            *FIELDS,
                        ]
                    },
                    "squared_distance_original_standardized": float(((x[i] - centre) ** 2).sum()),
                }
            )
    return summary, stats, stability, profiles, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    out = args.out
    with threadpool_limits(limits=1):
        rows, meta, x, tr, mu, scale = data(args.input)
        out.mkdir(exist_ok=True, parents=True)
        assert len({key(r) for r in rows}) == 2592
        if args.audit:
            with np.load(out / "fitted_parameters.npz", allow_pickle=False) as z:
                models = {
                    sd: {k.split("__", 1)[1]: z[k] for k in z.files if k.startswith(f"{sd}__")}
                    for sd in SEEDS
                }
                np.testing.assert_allclose(mu, z["mean"])
                np.testing.assert_allclose(scale, z["scale"])
        else:
            import torch
            import sklearn

            models = {sd: fit(x[tr], sd) for sd in SEEDS}
            arrays = {f"{sd}__{n}": a for sd, model in models.items() for n, a in model.items()}
            np.savez_compressed(out / "fitted_parameters.npz", mean=mu, scale=scale, **arrays)
        labels = {sd: apply(x, m) for sd, m in models.items()}
        summary, stats, stability, profiles, examples = results(
            rows, meta, x, tr, mu, scale, labels
        )
        with args.input.open("rb") as f:
            summary["input_sha256"] = hashlib.sha256(f.read()).hexdigest()
        if args.audit:
            saved = json.loads((out / "summary.json").read_text())
            assert all(saved[k] == v for k, v in summary.items())
            with gzip.open(out / "assignments.csv.gz", "rt", newline="") as f:
                a = list(csv.DictReader(f))
            lookup = {key(r): i for i, r in enumerate(meta)}
            assert len(a) == len(rows)
            for row, raw in zip(a, rows):
                assert key(row) == key(raw)
                for sd in SEEDS:
                    for n in NAMES:
                        wanted = str(labels[sd][n][lookup[key(row)]]) if key(row) in lookup else ""
                        assert row[f"{n}_{sd}"] == wanted
            assert (
                list(json.loads((out / "representative_later_windows.json").read_text()))
                == examples
            )
            print(
                json.dumps(
                    {
                        "status": "PASS",
                        "whole_windows": len(a),
                        "eligible": len(meta),
                        "assignments_replayed": len(meta) * len(NAMES) * len(SEEDS),
                        "metrics_recomputed": len(stats),
                        "comparisons": len(stability),
                        "representatives": len(examples),
                    }
                )
            )
            return
        summary["versions"] = {
            "torch": torch.__version__,
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
        }
        write_json(out / "summary.json", summary)
        csv_rows(out / "metrics_all_seeds.csv", stats)
        csv_rows(out / "cross_seed_stability.csv", stability)
        csv_rows(out / "cluster_profiles.csv", profiles)
        write_json(out / "representative_later_windows.json", examples)
        lookup = {key(r): i for i, r in enumerate(meta)}
        fields = [*KEY, "split", "exclusion_reason", *[f"{n}_{sd}" for sd in SEEDS for n in NAMES]]
        import io

        with (
            (out / "assignments.csv.gz").open("wb") as raw,
            gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz,
            io.TextIOWrapper(gz, encoding="utf-8", newline="") as file,
        ):
            w = csv.DictWriter(file, fields)
            w.writeheader()
            for r in rows:
                i = lookup.get(key(r))
                w.writerow(
                    {
                        **{k: r[k] for k in [*KEY, "split"]},
                        "exclusion_reason": r["exclusion_reasons"]
                        or ("insufficient_conditional_recipient_entropy" if i is None else ""),
                        **(
                            {
                                k: labels[sd][n][i]
                                for sd in SEEDS
                                for n in NAMES
                                for k in [f"{n}_{sd}"]
                            }
                            if i is not None
                            else {}
                        ),
                    }
                )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
