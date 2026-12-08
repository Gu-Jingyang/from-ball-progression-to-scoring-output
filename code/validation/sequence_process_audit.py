#!/usr/bin/env python3
"""Verify saved four-action memberships and scores against original match events.

A separate implementation uses SciPy's standard gamma and truncated-normal
log densities. It checks every projected transition and every later inner score
without importing or fitting the research model.
"""

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.stats import gamma, truncnorm

GROUP = Path(__file__).resolve().parents[2]
BASE = GROUP / "code/runtime/Group/IMPECT_Project_实施"
STYLE = GROUP / "code/runtime/output/football_value_redesign_2026-11-26/style_preshot_v2"
RAW = GROUP / "code/runtime/Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data"
OUT = GROUP / "results/final_upgrade/sequence_process"
MODELS = ["single_process", "iid_mark_mixture", "kmeans_density", "ordered_mixture"]


def table(file):
    opener = gzip.open if file.suffix == ".gz" else open
    with opener(file, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-8, rtol=1e-8)


def audit(folder=OUT):
    development = json.loads((BASE / "configs/match_split_v1.json").read_text())["development"][
        "match_ids"
    ]
    first, last = set(development[:162]), set(development[162:])
    assert first.isdisjoint(last)
    scores = {r["episode_id"]: r for r in table(folder / "assessment_scores.csv.gz")}
    ledger = table(folder / "episode_assignments.csv.gz")
    by_match = defaultdict(list)
    grouped = Counter()
    with gzip.open(STYLE / "episode_assignments.jsonl.gz", "rt") as f:
        cut = {
            r["episode_id"]: r["first_shot_index"]
            for r in map(json.loads, f)
            if r["match_id"] in first | last
        }
    assert len(cut) == len(ledger) == len({v["episode_id"] for v in ledger}) and set(cut) == {
        v["episode_id"] for v in ledger
    }
    for row in ledger:
        mid = int(row["match_id"])
        assert row["split"] == ("fit" if mid in first else "assessment")
        grouped[row["split"], row["status"]] += 1
        if row["status"] == "included":
            assert (
                row["component"] in ("0", "1", "2")
                and float(row["posterior_max"]) >= 1 / 3
                and int(row["modelled_actions"]) == 4
            )
            by_match[mid].append(row)
        else:
            assert (
                not row["component"]
                and not row["posterior_max"]
                and not row["action_ids"]
                and int(row["modelled_actions"]) == 0
            )
    assert set(by_match) == first | last
    reported = {
        (r["split"], r["eligibility"]): int(r["count"]) for r in table(folder / "coverage.csv")
    }
    assert reported == dict(grouped)
    data = []
    for mid in sorted(by_match):
        events = {e["id"]: e for e in json.loads((RAW / f"events/events_{mid}.json").read_text())}
        for row in by_match[mid]:
            actions = [events[int(i)] for i in row["action_ids"].split("|")]
            assert len(actions) == 4
            assert all(
                a["periodId"] == int(row["period_id"]) and a["squadId"] == int(row["squad_id"])
                for a in actions
            )
            assert all(
                cut[row["episode_id"]] is None or a["index"] < cut[row["episode_id"]]
                for a in actions
            ) and [a["index"] for a in actions] == sorted({a["index"] for a in actions})
            mark = np.array(
                [
                    1
                    if a["action"] == "DRIBBLE"
                    else 0
                    if a["action"] == "LOW_PASS"
                    else 2
                    if a["action"] in ("HIGH_CROSS", "LOW_CROSS")
                    else 3
                    for a in actions
                ]
            )
            assert all(a["actionType"] in ("PASS", "DRIBBLE") for a in actions)
            t = np.array([a["gameTime"]["gameTimeInSec"] for a in actions])
            xy = np.array([[a["start"]["adjCoordinates"][h] for h in ("x", "y")] for a in actions])
            assert np.all(np.diff(t) > 0)
            data.append((row, mark, t, xy))
    refs = json.loads((folder / "parameters.json").read_text())
    example_ids = {r["episode_id"] for r in json.loads((folder / "examples.json").read_text())}
    marks = np.array([d[1] for d in data])
    time = np.diff(np.array([d[2] for d in data]), axis=1)
    xy = np.array([d[3] for d in data])
    prior = xy[:, :-1, :]
    next_xy = xy[:, 1:, :]
    lo = np.array([-52.5, -34.0])
    hi = -lo
    test = np.array([d[0]["split"] == "assessment" for d in data])
    assessment_ids = [d[0]["episode_id"] for d in data if d[0]["split"] == "assessment"]
    assert set(assessment_ids) == set(scores) and example_ids <= set(assessment_ids)
    check_tables = {}
    forecast_delta = {}
    for model in MODELS:
        prm = {k: np.asarray(v) for k, v in refs[model].items()}
        logs = []
        mark_before4 = []
        for k, pi in enumerate(prm["pi"]):
            nxt = marks[:, 1:]
            transitions = prm["transition"][k]
            density = np.log(transitions[marks[:, :-1], nxt])
            density += gamma.logpdf(
                time, a=prm["gamma_shape"][k, nxt], scale=prm["gamma_scale"][k, nxt]
            )
            sd = prm["diffusion"][k, nxt, :] * np.sqrt(time[..., None])
            density += truncnorm.logpdf(
                next_xy, (lo - prior) / sd, (hi - prior) / sd, loc=prior, scale=sd
            ).sum(2)
            logs.append(density)
            mark_before4.append(transitions[marks[:, 2]])
        layers = np.stack(logs, 2)
        logp = np.log(prm["pi"])
        prefix = layers[:, :2, :].sum(1) + logp
        full = layers.sum(1) + logp
        zfull = logsumexp(full, axis=1)
        zpre = logsumexp(prefix, axis=1)
        fourth = zfull - zpre
        probs = np.sum(
            np.exp(prefix - zpre[:, None])[:, :, None] * np.stack(mark_before4, axis=1),
            axis=1,
        )
        actlog = np.log(probs[np.arange(len(data)), marks[:, -1]])
        acc = (probs.argmax(1) == marks[:, -1]).astype(float)
        for key, stat in [
            ("joint4", fourth),
            ("mark4", actlog),
            ("mark_accuracy", acc),
        ]:
            check_close(
                [float(scores[e][model + "_" + key]) for e in assessment_ids],
                stat[test],
            )
            forecast_delta[model, key] = stat[test]
        if model == "ordered_mixture":
            post = np.exp(full - zfull[:, None])
            assert np.array_equal(post.argmax(1), np.array([int(d[0]["component"]) for d in data]))
            check_close(post.max(1), [float(d[0]["posterior_max"]) for d in data])
        for split, mask in [("fit", ~test), ("assessment", test)]:
            check_tables[model, split] = [
                np.mean(fourth[mask]),
                -np.mean(actlog[mask]),
                np.mean(acc[mask]),
                np.mean(zfull[mask]),
            ]
    rr = table(folder / "model_comparison.csv")
    assert len(rr) == 8
    for r in rr:
        check_close(
            [
                float(r[s])
                for s in [
                    "fourth_joint_log_density_mean",
                    "fourth_mark_log_loss",
                    "fourth_mark_accuracy",
                    "four_event_log_density_mean",
                ]
            ],
            check_tables[r["model"], r["split"]],
        )
    mids = np.array([int(d[0]["match_id"]) for d in data if d[0]["split"] == "assessment"])
    match_ids = np.unique(mids)
    draw = np.random.default_rng(270619).integers(0, len(match_ids), (2000, len(match_ids)))
    n = np.array([(mids == m).sum() for m in match_ids])
    intervals = table(folder / "paired_differences.csv")
    assert len(intervals) == 9
    for r in intervals:
        key, sign = {
            "fourth_joint_log_density": ("joint4", 1),
            "fourth_mark_log_loss": ("mark4", -1),
            "fourth_mark_accuracy": ("mark_accuracy", 1),
        }[r["metric"]]
        diff = sign * (forecast_delta["ordered_mixture", key] - forecast_delta[r["baseline"], key])
        v = np.array([diff[mids == m].sum() for m in match_ids])
        q = np.quantile(v[draw].sum(1) / n[draw].sum(1), [0.025, 0.975])
        check_close([diff.mean(), *q], [float(r[k]) for k in ("delta", "low", "high")])
    report = {
        "status": "PASS",
        "raw_matches": len(by_match),
        "all_projected_transitions": len(data) * 3,
        "raw_projected_actions": len(data) * 4,
        "fitted_memberships_recomputed": len(data),
        "all_arrival_rows": len(ledger),
        "assessment_prefixes": len(scores),
        "independently_scored_assessment_models": 4,
        "paired_intervals_recomputed": len(intervals),
        "joint_and_marginal_scores_recomputed_with": "scipy.stats.gamma / truncnorm with original IMPECT event timestamps and coordinates",
        "no_model_training": True,
    }
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=OUT)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    res = audit(a.results)
    text = json.dumps(res, indent=2) + "\n"
    print(text, end="")
    if a.write:
        (a.results / "acceptance.json").write_text(text)
