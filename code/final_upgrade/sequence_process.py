#!/usr/bin/env python3
"""Fit and score a four-action prefix adaptation of a marked space-time process mixture.

The Markov, Gamma and bounded diffusion terms follow equations (2)-(4) of
Amezouwui et al., arXiv:2511.14297v1. Our population conditions on four observed
same-chain actions, first action time/position/type given. There is no stopping
model. See protocol.json, coverage.csv and fit_summary.json for the exact scope.
"""

from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import digamma, erf, gammaln, logsumexp
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

GROUP = Path(__file__).resolve().parents[2]
RUN = GROUP / "code/runtime"
PIPE = RUN / "Group/IMPECT_Project_实施"
PRE = PIPE / "outputs/preprocessing_v1"
STYLE = RUN / "output/football_value_redesign_2026-11-26/style_preshot_v2"
SPLIT = PIPE / "configs/match_split_v1.json"
OUT = GROUP / "results/final_upgrade/sequence_process"
SOURCE = [
    SPLIT,
    STYLE / "episode_assignments.jsonl.gz",
    PRE / "behavior_action_ledger.jsonl.gz",
    PRE / "episode_first_ft.jsonl.gz",
]
MARKS = ["ground_pass", "carry", "cross", "other_pass"]
MARK_COUNT = len(MARKS)
LOW = np.array([-52.5, -34.0])
HIGH = -LOW
# Same bounds and smoothing on every fit; protect tiny components without assigning null observations.
MIN_DIFFUSION, MAX_DIFFUSION = 0.5, 60.0
SEEDS = [11, 29, 47]
SQRT_TWO = np.sqrt(2.0)
LOG_TWO_PI = np.log(2.0 * np.pi)
NORMAL_CONSTANT = 1.0 / np.sqrt(2.0 * np.pi)
PSEUDOCOUNT = 0.5


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        yield from map(json.loads, handle)


def dump_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_table(path, rows):
    if path.suffix == ".gz":
        with (
            path.open("wb") as out,
            gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as gz,
        ):
            with io.TextIOWrapper(gz, encoding="utf-8", newline="") as text:
                writer = csv.DictWriter(text, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    else:
        with path.open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def mark(row):
    if row["action_type"] == "DRIBBLE":
        return 1
    if row["action_type"] != "PASS":
        raise ValueError(row["action_type"])
    if row["raw_action"] == "LOW_PASS":
        return 0
    if row["raw_action"] in ("LOW_CROSS", "HIGH_CROSS"):
        return 2
    if row["raw_action"] in (
        "DIAGONAL_PASS",
        "CHIPPED_PASS",
        "SHORT_AERIAL_PASS",
        "HEADER",
    ):
        return 3
    raise ValueError("unclassified marking: " + row["raw_action"])


def load_data(sources=SOURCE):
    split_file, cutoff_file, action_file, entry_file = sources
    development = json.loads(split_file.read_bytes())["development"]["match_ids"]
    assert len(set(development)) == 216
    period = {m: "fit" if j < 162 else "assessment" for j, m in enumerate(development)}
    # Only receive the frozen cut-off: geometry labels, goals and shot values do not enter fitting or assessment.
    cutoffs = {
        r["episode_id"]: r["first_shot_index"]
        for r in read_rows(cutoff_file)
        if r["match_id"] in period
    }
    observed = defaultdict(list)
    for row in read_rows(action_file):
        key = row["episode_id"]
        if row["header_variant"] != "primary" or key not in cutoffs:
            continue
        if cutoffs[key] is not None and row["index"] >= cutoffs[key]:
            continue
        coord = row["start"]["adjCoordinates"] if row.get("start") else None
        position = (
            [coord["x"], coord["y"]]
            if coord and all(coord.get(q) is not None for q in ["x", "y"])
            else [np.nan, np.nan]
        )
        observed[key].append(
            (
                row["index"],
                row["event_id"],
                row["chain_id"],
                row["raw_time"],
                mark(row),
                position,
            )
        )
    ledger, inputs = [], []
    for ep in read_rows(entry_file):
        eid = ep["episode_id"]
        if eid not in cutoffs:
            continue
        acts = sorted(observed.get(eid, []))
        four = acts[:4]
        status = "included"
        if ep["left_censored"]:
            status = "left_censored_arrival"
        elif len(four) < 4:
            status = "fewer_than_four_actions_" + str(len(four))
        elif four[0][2] is None or len({a[2] for a in four}) != 1:
            status = "local_chain_break_in_first_four"
        elif not all(t[3] is not None and np.isfinite(t[3]) for t in four):
            status = "missing_clock"
        elif min(np.diff([a[3] for a in four])) <= 0:
            status = "nonpositive_recorded_gap"
        else:
            xyz = np.array([r[5] for r in four])
            if not (np.isfinite(xyz).all() and (xyz >= LOW).all() and (xyz <= HIGH).all()):
                status = "missing_or_invalid_pitch_locations"
        row = {
            "episode_id": eid,
            "match_id": ep["match_id"],
            "squad_id": ep["squad_id"],
            "split": period[ep["match_id"]],
            "period_id": ep["period_id"],
            "anchor_seconds_in_half": ep["first_ft_strict_period_elapsed_s"],
            "status": status,
            "observed_preshot_actions": len(acts),
            "modelled_actions": 4 if status == "included" else 0,
            "component": None,
            "posterior_max": None,
            "action_ids": None,
            "observed_mark_path": None,
        }
        if status == "included":
            row["action_ids"] = "|".join(str(a[1]) for a in four)
            row["observed_mark_path"] = "|".join(MARKS[a[4]] for a in four)
            inputs.append(
                (
                    row,
                    np.array([r[4] for r in four]),
                    np.array([r[3] for r in four]),
                    xyz,
                )
            )
        ledger.append(row)
    assert len(ledger) == len(cutoffs) == len({r["episode_id"] for r in ledger})
    inputs.sort(key=lambda q: q[0]["episode_id"])
    ledger.sort(key=lambda q: q["episode_id"])
    return ledger, inputs


class Transitions:
    def __init__(self, entries):
        self.rows = [v[0] for v in entries]
        self.marks = np.array([v[1] for v in entries], dtype=int)
        self.times = np.array([v[2] for v in entries])
        self.xy = np.array([v[3] for v in entries])
        self.n = len(entries)
        self.dt = np.diff(self.times, axis=1).reshape(-1)
        self.lndt = np.log(self.dt)
        self.previous = self.marks[:, :-1].ravel()
        self.next = self.marks[:, 1:].ravel()
        self.du = (np.diff(self.xy, axis=1) / np.sqrt(self.dt.reshape(self.n, 3, 1))).reshape(-1, 2)
        start = self.xy[:, :-1, :].reshape(-1, 2)
        sqrtdt = np.sqrt(self.dt[:, None])
        self.bound_lo = (start - LOW) / sqrtdt
        self.bound_hi = (HIGH - start) / sqrtdt
        self.index = [np.flatnonzero(self.next == m) for m in range(MARK_COUNT)]
        # Baseline receives the same fields in course-style summaries. Only the fitting subset standardizes centroids.
        fractions = np.eye(MARK_COUNT)[self.marks].mean(1)
        abs_steps = np.abs(np.diff(self.xy, axis=1)).mean(1)
        net_steps = self.xy[:, -1, :] - self.xy[:, 0, :]
        self.kmeans_features = np.column_stack(
            [fractions, abs_steps, net_steps, self.lndt.reshape(-1, 3).mean(1)]
        )


def gamma_params(weights, dt, log_dt):
    mean = np.average(dt, weights=weights)
    target = max(0.0, np.log(mean) - np.average(log_dt, weights=weights))

    def f(a):
        return np.log(a) - digamma(a) - target

    shape = (
        brentq(f, 0.20, 80.0) if f(0.20) > 0 and f(80.0) < 0 else (0.20 if f(0.20) <= 0 else 80.0)
    )
    return shape, mean / shape


def sigma_truncated(weights, delta, lo, hi):
    """Root of the exact weighted score in log diffusion for a bounded Gaussian step."""
    w = weights / weights.sum()
    moment = np.dot(w, delta**2)

    def derivative(sigma):
        lower, upper = lo / sigma, hi / sigma
        norm = 0.5 * (erf(lower / SQRT_TWO) + erf(upper / SQRT_TWO))
        shift = (
            NORMAL_CONSTANT
            * (lower * np.exp(-0.5 * lower**2) + upper * np.exp(-0.5 * upper**2))
            / norm
        )
        return -1 + moment / sigma**2 + np.dot(w, shift)

    if derivative(MIN_DIFFUSION) <= 0:
        return MIN_DIFFUSION
    if derivative(MAX_DIFFUSION) >= 0:
        return MAX_DIFFUSION
    return brentq(derivative, MIN_DIFFUSION, MAX_DIFFUSION, xtol=1.0e-5)


def mstep(data, resp, ordered):
    k = resp.shape[1]
    weights = resp.sum(0) / len(resp)
    transition = np.empty((k, MARK_COUNT, MARK_COUNT))
    shape = np.empty((k, MARK_COUNT))
    scale = shape.copy()
    sigma = np.empty((k, MARK_COUNT, 2))
    for j in range(k):
        w = np.repeat(resp[:, j], 3)
        counts = np.bincount(
            data.previous * MARK_COUNT + data.next, weights=w, minlength=MARK_COUNT**2
        ).reshape(MARK_COUNT, MARK_COUNT)
        if ordered:
            counts += PSEUDOCOUNT
            transition[j] = counts / counts.sum(1, keepdims=True)
        else:
            lump = counts.sum(0) + PSEUDOCOUNT
            transition[j] = lump / lump.sum()
        for mark_id, ix in enumerate(data.index):
            sw = w[ix]
            if sw.sum() < 1.0e-8:
                sw = np.ones(len(ix))
            shape[j, mark_id], scale[j, mark_id] = gamma_params(sw, data.dt[ix], data.lndt[ix])
            for h in range(2):
                sigma[j, mark_id, h] = sigma_truncated(
                    sw, data.du[ix, h], data.bound_lo[ix, h], data.bound_hi[ix, h]
                )
    return dict(
        pi=weights,
        transition=transition,
        gamma_shape=shape,
        gamma_scale=scale,
        diffusion=sigma,
    )


def score(data, p):
    terms = []
    for k in range(len(p["pi"])):
        shape = p["gamma_shape"][k, data.next]
        scale = p["gamma_scale"][k, data.next]
        sig = p["diffusion"][k, data.next, :]
        times = (shape - 1) * data.lndt - data.dt / scale - gammaln(shape) - shape * np.log(scale)
        norm = 0.5 * (erf(data.bound_lo / (sig * SQRT_TWO)) + erf(data.bound_hi / (sig * SQRT_TWO)))
        coords = (
            -0.5 * LOG_TWO_PI
            - 0.5 * data.lndt[:, None]
            - np.log(sig)
            - 0.5 * (data.du / sig) ** 2
            - np.log(norm)
        ).sum(1)
        marks = np.log(p["transition"][k, data.previous, data.next])
        terms.append((times + coords + marks).reshape(data.n, 3))
    log_terms = np.stack(terms, axis=2)
    lnprior = np.log(p["pi"])
    # Three observed actions give two known transitions for the fourth-action forecast.
    # The full score adds the last transition for evaluation and retrospective profiling.
    full = log_terms.sum(1) + lnprior
    prefix = log_terms[:, :2, :].sum(1) + lnprior
    total = logsumexp(full, axis=1)
    before = logsumexp(prefix, axis=1)
    prob = np.exp(prefix - before[:, None])
    ppMark = np.einsum("nk,knm->nm", prob, p["transition"][:, data.marks[:, 2], :])
    assert np.allclose(ppMark.sum(1), 1.0) and np.all(np.isfinite(total))
    return {
        "joint4": total - before,
        "mark4": np.log(ppMark[np.arange(data.n), data.marks[:, 3]]),
        "mark_accuracy": (ppMark.argmax(1) == data.marks[:, 3]).astype(float),
        "full": total,
        "post": np.exp(full - total[:, None]),
    }


def penalized_obj(p, metrics, ordered):
    trans = p["transition"] if ordered else p["transition"][:, :1, :]
    return metrics["full"].sum() + PSEUDOCOUNT * np.log(trans).sum()


def fit_one(data, k, seed, ordered, hard=False):
    if k == 1:
        p = mstep(data, np.ones((data.n, 1)), ordered)
        sc = score(data, p)
        return p, sc, [float(penalized_obj(p, sc, ordered))]
    x = StandardScaler().fit_transform(data.kmeans_features)
    # Contrast course K-means' hard classes with likelihood-fitted soft memberships.
    km = KMeans(n_clusters=k, n_init=10 if hard else 1, random_state=seed).fit(x)
    weights = np.eye(k)[km.labels_]
    if not hard:
        weights = 0.85 * weights + 0.15 / k
    trace = []
    for step in range(1 if hard else 250):
        p = mstep(data, weights, ordered)
        sc = score(data, p)
        objective = penalized_obj(p, sc, ordered)
        trace.append(float(objective))
        if len(trace) > 1:
            if trace[-1] + 0.002 < trace[-2]:
                raise ValueError(f"EM objective decreased {trace[-2:]}")
            if (trace[-1] - trace[-2]) / data.n < 1e-5:
                break
        weights = sc["post"]
    return p, sc, trace


def order_model(p):
    # Use mean axis diffusion for ordinary ground passes to give deterministic ascending component identifiers.
    ix = np.argsort(p["diffusion"][:, 0, :].mean(1))
    return {k: v[ix] for k, v in p.items()}


def fit_models(train):
    specs = [
        ("single_process", 1, True, False),
        ("iid_mark_mixture", 3, False, False),
        ("kmeans_density", 3, True, True),
        ("ordered_mixture", 3, True, False),
    ]
    fits = {}
    trials = []
    convergence = {}
    for name, k, ordered, hard in specs:
        seeds = [SEEDS[0]] if k == 1 or hard else SEEDS
        runs = []
        for seed in seeds:
            p, sc, trace = fit_one(train, k, seed, ordered, hard)
            runs.append((p, sc, trace, seed))
            trials.append(
                {
                    "model": name,
                    "seed": seed,
                    "steps": len(trace),
                    "last_gain_per_prefix": (trace[-1] - trace[-2]) / train.n
                    if len(trace) > 1
                    else None,
                    "fit_penalized_objective": trace[-1],
                    "fit_joint_log_density_per_prefix": float(np.mean(sc["full"])),
                }
            )
        best = max(runs, key=lambda z: z[2][-1])
        fits[name] = order_model(best[0])
        labels = best[1]["post"].argmax(1)
        convergence[name] = {
            "selected_seed_by_fit_objective": best[-1],
            "training_ARI_to_other_starts": [
                float(adjusted_rand_score(labels, r[1]["post"].argmax(1))) for r in runs
            ],
            "selected_steps": len(best[2]),
            "improvement_last_step_per_prefix": (best[2][-1] - best[2][-2]) / train.n
            if len(best[2]) > 1
            else None,
        }
    return fits, trials, convergence


def paired(advanced, base, mids):
    ids, bin_id = np.unique(mids, return_inverse=True)
    sizes = np.bincount(bin_id)
    delta = advanced - base
    sums = np.bincount(bin_id, weights=delta)
    rng = np.random.default_rng(270619)
    picks = rng.integers(0, len(ids), (2000, len(ids)))
    draws = sums[picks].sum(1) / sizes[picks].sum(1)
    return {
        "delta": float(np.mean(delta)),
        "low": float(np.quantile(draws, 0.025)),
        "high": float(np.quantile(draws, 0.975)),
    }


def summary(data, sc):
    label = sc["post"].argmax(1)
    results = []
    dx = np.diff(data.xy[:, :, 0], axis=1)
    dy = np.diff(data.xy[:, :, 1], axis=1)
    for j in range(sc["post"].shape[1]):
        keep = label == j
        if not keep.any():
            continue
        nets = data.xy[keep, -1, 0] - data.xy[keep, 0, 0]
        gaps = data.dt.reshape(-1, 3)[keep]
        results.append(
            {
                "component": int(j),
                "prefixes": int(keep.sum()),
                "share": float(keep.mean()),
                "mean_MAP_probability": float(np.max(sc["post"][keep], axis=1).mean()),
                "median_seconds_first_to_fourth": float(np.median(gaps.sum(1))),
                "mean_net_advance_first_to_fourth_onset_m": float(nets.mean()),
                "median_net_advance_m": float(np.median(nets)),
                "mean_absolute_longitudinal_step_m": float(np.abs(dx[keep]).mean()),
                "mean_absolute_lateral_step_m": float(np.abs(dy[keep]).mean()),
                "pct_cross_in_first_four": 100 * float((data.marks[keep] == 2).any(1).mean()),
                "pct_fourth_mark_carry": 100 * float((data.marks[keep, -1] == 1).mean()),
                "median_ground_mark_count": float(np.median((data.marks[keep] == 0).sum(1))),
                "pct_deeper_than_start_by_10m": 100 * float((nets >= 10).mean()),
                "pct_retreat_from_start_by_10m": 100 * float((nets <= -10).mean()),
                "pct_frozen_four_action_attack": 100
                * float(
                    np.mean(
                        [
                            data.rows[i]["observed_preshot_actions"] == 4
                            for i in np.flatnonzero(keep)
                        ]
                    )
                ),
            }
        )
    return results


def json_params(fits):
    return {m: {k: v.tolist() for k, v in d.items()} for m, d in fits.items()}


def run(out, *, sources=SOURCE, cohort=None):
    out.mkdir(exist_ok=True, parents=True)
    # The frozen scope accompanies a fresh-directory replication too.
    if (out / "protocol.json").resolve() != (OUT / "protocol.json").resolve():
        (out / "protocol.json").write_bytes((OUT / "protocol.json").read_bytes())
    ledger, entries = load_data(sources) if cohort is None else cohort
    split = {
        s: Transitions([e for e in entries if e[0]["split"] == s]) for s in ["fit", "assessment"]
    }
    fits, trials, convergence = fit_models(split["fit"])
    coverage = Counter((r["split"], r["status"]) for r in ledger)
    counts = [
        {"split": s, "eligibility": st, "count": v} for (s, st), v in sorted(coverage.items())
    ]
    metrics = []
    differences = []
    profiles = []
    markscores = []
    eval_examples = []
    subsets = []
    for phase, data in split.items():
        all_scores = {m: score(data, p) for m, p in fits.items()}
        advanced = all_scores["ordered_mixture"]
        label = advanced["post"].argmax(1)
        mids = np.array([r["match_id"] for r in data.rows])
        maxpost = advanced["post"].max(1)
        for row, cl, confidence in zip(data.rows, label, maxpost):
            row["component"] = int(cl)
            row["posterior_max"] = float(confidence)
        for m, sc in all_scores.items():
            metrics.append(
                {
                    "split": phase,
                    "model": m,
                    "prefixes": data.n,
                    "represented_matches": len(set(mids.tolist())),
                    "fourth_joint_log_density_mean": float(sc["joint4"].mean()),
                    "fourth_mark_log_loss": float(-sc["mark4"].mean()),
                    "fourth_mark_accuracy": float(sc["mark_accuracy"].mean()),
                    "four_event_log_density_mean": float(sc["full"].mean()),
                }
            )
            if phase == "assessment" and m != "ordered_mixture":
                # All differences are on the named scale: larger joint and accuracy are better; lower mark loss is better.
                for key, title, sign in [
                    ("joint4", "fourth_joint_log_density", 1.0),
                    ("mark4", "fourth_mark_log_loss", -1.0),
                    ("mark_accuracy", "fourth_mark_accuracy", 1.0),
                ]:
                    differences.append(
                        {
                            "advanced": "ordered_mixture",
                            "baseline": m,
                            "metric": title,
                            **paired(sign * advanced[key], sign * sc[key], mids),
                        }
                    )
        profiles.extend(dict(split=phase, **r) for r in summary(data, advanced))
        if phase == "assessment":
            for name, group in [
                (
                    "entire_attack_has_four_actions",
                    [r["observed_preshot_actions"] == 4 for r in data.rows],
                ),
                (
                    "entire_attack_has_five_or_more",
                    [r["observed_preshot_actions"] >= 5 for r in data.rows],
                ),
            ]:
                use = np.asarray(group)
                for m, sc in all_scores.items():
                    subsets.append(
                        {
                            "subset": name,
                            "model": m,
                            "prefixes": int(use.sum()),
                            "matches": int(len(np.unique(mids[use]))),
                            "joint4": float(sc["joint4"][use].mean()),
                            "mark4_log_loss": float(-sc["mark4"][use].mean()),
                        }
                    )
            for i, row in enumerate(data.rows):
                markscores.append(
                    {
                        "episode_id": row["episode_id"],
                        "match_id": row["match_id"],
                        **{
                            m + "_" + k: float(sc[k][i])
                            for m, sc in all_scores.items()
                            for k in ["joint4", "mark4", "mark_accuracy"]
                        },
                    }
                )
            for j in range(3):
                # Nearest-to-median-confidence case by component, tie by episode ID; no outcomes used.
                loc = np.flatnonzero(label == j)
                median = np.median(maxpost[loc])
                i = loc[np.argmin(np.abs(maxpost[loc] - median))]
                row = data.rows[i]
                eval_examples.append(
                    {
                        "component": j,
                        **row,
                        "pitch_starts_xy_m": data.xy[i].tolist(),
                        "raw_clocks": data.times[i].tolist(),
                    }
                )
    dump_json(out / "parameters.json", json_params(fits))
    write_table(out / "episode_assignments.csv.gz", ledger)
    write_table(out / "coverage.csv", counts)
    write_table(out / "model_comparison.csv", metrics)
    write_table(out / "paired_differences.csv", differences)
    write_table(out / "component_profiles.csv", profiles)
    write_table(out / "fit_restarts.csv", trials)
    write_table(out / "assessment_scores.csv.gz", markscores)
    write_table(out / "duration_sensitivity.csv", subsets)
    dump_json(out / "examples.json", eval_examples)
    summ = {
        "status": "FITTED",
        "protocol": "protocol.json",
        "paper": "Amezouwui, Gelein, Marbac, Sorel (2025). arXiv:2511.14297v1, equations (1)-(4).",
        "method_scope": "Conditional mixture for action-to-action transitions in recorded four-action prefixes. Markov conditional on first mark, mark-specific Gamma waits and pitch-normalized Gaussian increments with diagonal diffusion times dt. Component prior is shared at the first event. EM uses a 0.5 transition pseudocount per cell; Gamma shapes [0.20,80]; spatial diffusion [0.5,60] m/sqrt(s).",
        "paper_differences": "The original model fits whole possessions with absorbing endpoints and uses BIC. This fit conditions on reaching four in-chain on-ball actions with no shot yet. It models three transitions from the first observed action and fixes K=3 to keep the comparison and four-action football question constant. Its labels describe a selected four-action continuation. It cannot estimate whether a process will reach the fourth action, when it will stop, or full-attacking-style prevalence.",
        "inputs_excluded": "No shot quality, goals, team ID, K3 labels or subsequent actions in any fit/score. Recorded shot index solely delimits pre-shot events. Subsequent length is solely a sensitivity stratum.",
        "data": {
            "all": len(ledger),
            "all_fit": sum(r["split"] == "fit" for r in ledger),
            "all_assessment": sum(r["split"] == "assessment" for r in ledger),
            "eligible_fit": split["fit"].n,
            "eligible_assessment": split["assessment"].n,
            "official_last90_used": False,
        },
        "validation_use": "Internal retrospective temporal comparison. No new outside-season verification. Probabilities condition on an observed fourth action. Fourth-mark forecasts use only first three observed action marks, times and coordinates at inference.",
        "starts_and_convergence": convergence,
        "metrics": metrics,
        "paired": differences,
        "assessment_profiles": [r for r in profiles if r["split"] == "assessment"],
        "source_sha256": {
            str(f.relative_to(GROUP) if f.is_relative_to(GROUP) else f.name): hashlib.sha256(
                f.read_bytes()
            ).hexdigest()
            for f in sources
        },
    }
    dump_json(out / "fit_summary.json", summ)
    return summ


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=OUT)
    args = p.parse_args()
    with threadpool_limits(limits=1):
        result = run(args.output_dir)
    print(
        json.dumps(
            {
                "status": result["status"],
                "data": result["data"],
                "assessment_joint": {
                    r["model"]: r["fourth_joint_log_density_mean"]
                    for r in result["metrics"]
                    if r["split"] == "assessment"
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
