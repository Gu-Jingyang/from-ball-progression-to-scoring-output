#!/usr/bin/env python3
"""Independent local audit; does not import any production mining/matching code."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import gzip
import hashlib
import json
import math
import struct
import time
import numpy as np

BASE = Path(__file__).resolve().parents[3]
IN = BASE / "outputs/paired_mining_inputs_v1"
RUN = BASE / "outputs/sequence_development_v1"
OUT = RUN / "order_evaluation_audit"
checks = 0
errors = []


def verify(condition, message):
    global checks
    checks += 1
    if not condition:
        errors.append(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def close(a, b):
    return a == b or (
        a is not None and b is not None and math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-12)
    )


def matched(sequence, pattern, ordinals, times, gap, span):
    """Depth-first explicit matching, with no greedy/frontier production import."""
    n = len(sequence)

    def walk(step, previous, first):
        if step == len(pattern):
            return True
        for i in range(previous + 1, n):
            if sequence[i] != pattern[step]:
                continue
            if step and ordinals[i] - ordinals[previous] > gap + 1:
                continue
            if step and times[i] - times[first] > span:
                continue
            if walk(step + 1, i, i if step == 0 else first):
                return True
        return False

    return walk(0, -1, -1)


def adjusted(pvalues):
    # Formula written directly over ranks, independently of the backwards pass.
    order = sorted(range(len(pvalues)), key=lambda i: (pvalues[i], i))
    result = [None] * len(order)
    for rank, index in enumerate(order):
        result[index] = min(
            1.0, min(pvalues[order[j]] * len(order) / (j + 1) for j in range(rank, len(order)))
        )
    return result


def quantile_sorted(values, q):
    data = sorted(values)
    f = (len(data) - 1) * q
    i = math.floor(f)
    return data[i] + (data[min(i + 1, len(data) - 1)] - data[i]) * (f - i)


def make_permutation(replicate, tid, length):
    value = json.dumps([20261125, replicate, tid], ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return (
        np.random.Generator(np.random.PCG64(int.from_bytes(digest[:16], byteorder="big")))
        .permutation(length)
        .tolist()
    )


def main():
    started = time.perf_counter()
    cfg = load(BASE / "configs/paired_mining_comparison_v1.json")
    result = load(RUN / "order_evaluation/displayed_pattern_order_tests.json")["patterns"]
    summary = load(RUN / "order_evaluation/order_evaluation_summary.json")
    recon = load(RUN / "order_evaluation/permutation_reconstruction.json")
    selected = [
        r
        for r in load(RUN / "comparison/selected_patterns.json")["patterns"]
        if r["method"] == "prefixspan"
    ]
    candidates = {}
    for r in selected:
        key = r["representation"], tuple(r["items"])
        candidates.setdefault(key, {"row": r, "views": []})["views"].append(r["view"])
    verify(
        set(candidates) == {(r["representation"], tuple(r["items"])) for r in result},
        "frozen candidate set differs",
    )
    verify(len(candidates) == len(result) == 24, "expected 24 unique candidates")
    verify(
        np.__version__ == load(IN / "runtime_snapshot.json")["shuffle_numpy_version_required"],
        "numpy pin differs",
    )
    verify(
        cfg["shuffle_reference"]["replicates"]
        == summary["replicates"]
        == len(recon["replicate_sha256"])
        == 199,
        "replicate count differs",
    )
    primary = cfg["candidate_grid"]["prefixspan"]["primary"]
    sens = cfg["candidate_grid"]["prefixspan"]["sensitivities"]
    cons = {
        "primary": (
            primary["max_intervening_progression_actions"],
            primary["max_span_seconds"] * 10000,
        )
    }
    for r in sens:
        cons[f"gap{r['max_intervening_progression_actions']}_span{r['max_span_seconds']}"] = (
            r["max_intervening_progression_actions"],
            r["max_span_seconds"] * 10000,
        )
    verify(
        {k: list(v) for k, v in cons.items()} == summary["constraints"],
        "constraints differ from contract",
    )
    seqs = {r: rows(IN / r / "prefixspan_sequences.jsonl.gz") for r in ("fine6", "coarse4")}
    slots, contexts = (
        rows(IN / "common_action_slots.jsonl.gz"),
        rows(IN / "common_context.jsonl.gz"),
    )
    projection = {
        r["fine_token_id"]: r["coarse_token_id"]
        for r in load(IN / "fine_to_coarse_map.json")["rows"]
    }
    n = len(slots)
    verify(n == 16759 == summary["chain_denominator"], "denominator differs")
    eligible = {rep: [] for rep in seqs}
    pattern_counts = [Counter(r["items"]) for r in result]
    observed = [[0] * 3 for _ in result]
    blocks = [[[0] * 4 for _ in cons] for r in result]
    all_groups = {rep: defaultdict(list) for rep in seqs}
    for i in range(n):
        tid = slots[i]["transaction_id"]
        verify(
            tid
            == contexts[i]["transaction_id"]
            == seqs["fine6"][i]["transaction_id"]
            == seqs["coarse4"][i]["transaction_id"],
            f"ID alignment {i}",
        )
        verify(
            [projection[t] for t in seqs["fine6"][i]["sequence"]] == seqs["coarse4"][i]["sequence"],
            f"projection {i}",
        )
        verify(
            len(slots[i]["period_elapsed_ticks"])
            == len(seqs["fine6"][i]["sequence"])
            == len(seqs["coarse4"][i]["sequence"]),
            f"fixed-slot length {i}",
        )
        for rep in seqs:
            sequence = seqs[rep][i]["sequence"]
            all_groups[rep][tuple(sorted(sequence))].append(i)
            actual_counts = Counter(sequence)
            possible = [
                k
                for k, r in enumerate(result)
                if r["representation"] == rep
                and all(actual_counts[t] >= count for t, count in pattern_counts[k].items())
            ]
            eligible[rep].append(possible)
            for k in possible:
                for c, (name, (gap, span)) in enumerate(cons.items()):
                    if matched(
                        sequence,
                        result[k]["items"],
                        slots[i]["original_chain_action_ordinals"],
                        slots[i]["period_elapsed_ticks"],
                        gap,
                        span,
                    ):
                        observed[k][c] += 1
                        blocks[k][c][contexts[i]["time_block"] - 1] += 1
    for rep in seqs:
        verify(
            sum(map(len, eligible[rep]))
            == summary["eligible_pattern_chain_pairs_before_order"][rep],
            f"Counter eligibility {rep}",
        )
    for k, r in enumerate(result):
        key = r["representation"], tuple(r["items"])
        verify(r["report_views"] == candidates[key]["views"], f"views {key}")
        for c, name in enumerate(cons):
            a = r["constraints"][name]
            verify(
                observed[k][c]
                == a["observed_chain_count"]
                == candidates[key]["row"]["bounded"][name]["chain_count"],
                f"observed support {key} {name}",
            )
            verify(blocks[k][c] == a["observed_block_counts"], f"blocks {key} {name}")
            verify(
                a["chain_denominator"] == n and close(a["observed_support"], observed[k][c] / n),
                f"support denominator {key} {name}",
            )
    audited_replicates = [1, 2, 73, 128, 198, 199]
    fingerprints = []
    for rep_id in audited_replicates:
        null_counts = [[0] * 3 for _ in result]
        digest = hashlib.sha256()
        for i, slot in enumerate(slots):
            tid = slot["transaction_id"]
            size = len(slot["period_elapsed_ticks"])
            perm = make_permutation(rep_id, tid, size)
            verify(sorted(perm) == list(range(size)), f"permutation range {rep_id} {i}")
            digest.update(tid.encode("utf-8") + b"\0" + struct.pack(">I", size))
            for j in perm:
                digest.update(struct.pack(">I", j))
            fine = [seqs["fine6"][i]["sequence"][j] for j in perm]
            coarse = [seqs["coarse4"][i]["sequence"][j] for j in perm]
            verify([projection[t] for t in fine] == coarse, f"shared projection {rep_id} {i}")
            for rep, shuffled in [("fine6", fine), ("coarse4", coarse)]:
                verify(
                    Counter(shuffled) == Counter(seqs[rep][i]["sequence"]),
                    f"multiset invariant {rep_id} {rep} {i}",
                )
                for k in eligible[rep][i]:
                    for c, (name, (gap, span)) in enumerate(cons.items()):
                        if matched(
                            shuffled,
                            result[k]["items"],
                            slot["original_chain_action_ordinals"],
                            slot["period_elapsed_ticks"],
                            gap,
                            span,
                        ):
                            null_counts[k][c] += 1
        fingerprints.append(
            {
                "replicate": rep_id,
                "independent_sha256": digest.hexdigest(),
                "expected_sha256": recon["replicate_sha256"][rep_id - 1],
            }
        )
        verify(
            digest.hexdigest() == recon["replicate_sha256"][rep_id - 1],
            f"full permutation fingerprint {rep_id}",
        )
        for k, r in enumerate(result):
            for c, name in enumerate(cons):
                verify(
                    null_counts[k][c] == r["constraints"][name]["null_counts_199"][rep_id - 1],
                    f"full null replicate {rep_id} {k} {name}",
                )
        print(
            json.dumps(
                {
                    "audit_replicate": rep_id,
                    "elapsed_seconds": round(time.perf_counter() - started, 2),
                }
            ),
            flush=True,
        )
    pvalues = {name: [] for name in cons}
    for r in result:
        for name in cons:
            a = r["constraints"][name]
            values, obs = a["null_counts_199"], a["observed_chain_count"]
            verify(
                len(values) == 199 and all(isinstance(v, int) and 0 <= v <= n for v in values),
                f"null array {r['pattern_id']} {name}",
            )
            p = (1 + sum(v >= obs for v in values)) / 200
            mean = sum(values) / 199
            pvalues[name].append(p)
            targets = {
                "monte_carlo_upper_p": p,
                "null_mean_count": mean,
                "null_q025_count": quantile_sorted(values, 0.025),
                "null_q975_count": quantile_sorted(values, 0.975),
                "null_min_count": min(values),
                "null_max_count": max(values),
                "observed_minus_null_mean_count": obs - mean,
                "observed_minus_null_mean_support": (obs - mean) / n,
                "observed_over_null_mean": obs / mean if mean else None,
            }
            for field, value in targets.items():
                verify(close(a[field], value), f"{field} {r['pattern_id']} {name}")
    fine = [
        k
        for k, r in enumerate(result)
        if r["representation"] == "fine6" and "fine_primary" in r["report_views"]
    ]
    fineq = dict(zip(fine, adjusted([pvalues["primary"][k] for k in fine])))
    verify(
        len(fine) == summary["fine_primary_family_size"] == 12
        and len(result) == summary["joint_primary_family_size"] == 24,
        "BH family sizes",
    )
    for name in cons:
        joint = adjusted(pvalues[name])
        for k, r in enumerate(result):
            a = r["constraints"][name]
            verify(close(a["joint_family_bh_q"], joint[k]), f"joint BH {k} {name}")
            verify(
                close(a["fine_primary_family_bh_q"], fineq.get(k) if name == "primary" else None),
                f"fine BH {k} {name}",
            )
            verify(
                a["joint_q_le_005_and_positive"]
                == (joint[k] <= 0.05 and a["observed_chain_count"] > a["null_mean_count"]),
                f"screening flag {k} {name}",
            )
    for item in summary["primary_results"]:
        rr = [r for r in result if r["representation"] == item["representation"]]
        verify(item["patterns"] == len(rr), f"primary pattern count {item}")
        verify(
            item["joint_q_le_005_positive"]
            == sum(r["constraints"]["primary"]["joint_q_le_005_and_positive"] for r in rr),
            f"primary screens {item}",
        )
        verify(
            item["all_four_blocks_observed"]
            == sum(all(r["constraints"]["primary"]["observed_block_counts"]) for r in rr),
            f"primary blocks {item}",
        )
    catalog = rows(RUN / "order_evaluation/real_full_multiset_alternatives.jsonl.gz")
    expected_catalog = {}
    for rep, groups in all_groups.items():
        alts = eligible_groups = 0
        for multiset, indices in groups.items():
            variants = defaultdict(list)
            for i in indices:
                variants[tuple(seqs[rep][i]["sequence"])].append(i)
            if len(variants) < 2:
                continue
            alts += 1
            matches = len({contexts[i]["match_id"] for i in indices})
            gate = len(indices) >= 20 and matches >= 5
            eligible_groups += gate
            expected_catalog[rep, multiset] = {
                "representation": rep,
                "full_multiset": list(multiset),
                "length": len(multiset),
                "chain_count": len(indices),
                "match_count": matches,
                "display_gate_pass": gate,
                "variant_count": len(variants),
                "variants": [
                    {
                        "sequence": list(seq),
                        "chain_count": len(ids),
                        "match_count": len({contexts[i]["match_id"] for i in ids}),
                        "chain_indices": ids,
                    }
                    for seq, ids in sorted(variants.items())
                ],
            }
        report = next(r for r in summary["multiset_summary"] if r["representation"] == rep)
        verify(
            report
            == {
                "representation": rep,
                "all_multiset_group_count": len(groups),
                "real_alternative_order_groups": alts,
                "gate_eligible_real_alternative_groups": eligible_groups,
            },
            f"multiset summary {rep}",
        )
    verify(len(catalog) == len(expected_catalog), "multiset catalog length")
    for r in catalog:
        verify(
            r == expected_catalog.get((r["representation"], tuple(r["full_multiset"]))),
            f"multiset catalog record {r['representation']} {r['full_multiset']}",
        )
    for rel, digest in summary["source_sha256"].items():
        verify(
            hashlib.sha256((BASE / rel).read_bytes()).hexdigest() == digest, f"source digest {rel}"
        )
    limitations = [
        "Exploratory development selection remains; BH only addresses the frozen displayed family.",
        "The shuffled distribution is conditional on fixed token multisets and onset slots, not feasible football trajectories.",
        "Null intervals are distribution quantiles, not population-effect confidence intervals.",
        "All four development blocks are reused discovery data, not independent temporal validation.",
        "All-positive order screens cannot establish tactical intent, opportunity quality, or decision quality.",
    ]
    audit = {
        "status": "PASS" if not errors else "FAIL",
        "date": "2026-11-25",
        "independent_of_production_imports": True,
        "checks": checks,
        "error_count": len(errors),
        "errors": errors,
        "original_observations_checked": 24 * 3,
        "p_q_and_summary_patterns_checked": 24,
        "constraints_checked": list(cons),
        "full_replicates_reconstructed": audited_replicates,
        "full_replicate_support_cells_checked": len(audited_replicates) * 24 * 3,
        "shared_permutation_fingerprints": fingerprints,
        "multiset_records_checked": len(catalog),
        "denominator": n,
        "fine_family_size": len(fine),
        "joint_family_size": len(result),
        "known_limitations": limitations,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    (OUT / "independent_order_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, ensure_ascii=False), flush=True)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
