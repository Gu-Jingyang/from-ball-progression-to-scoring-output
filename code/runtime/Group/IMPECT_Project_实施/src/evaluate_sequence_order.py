#!/usr/bin/env python3
"""Evaluate the frozen displayed candidates; no new mining or outcome reading.

The paired action permutation is shared by both resolutions. Original clocks and
ordinals stay in their slots. This is a conditional exploratory order reference,
not a model of physically feasible football possession.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import platform
import struct
import time

import numpy as np

from build_paired_mining_inputs import provenance_name

BASE = Path(__file__).resolve().parents[1]
INPUT = BASE / "outputs/paired_mining_inputs_v1"
RUN = BASE / "outputs/sequence_development_v1"
OUT = RUN / "order_evaluation"
CONSTRAINTS = {"primary": (1, 200000), "gap0_span10": (0, 100000), "gap2_span20": (2, 200000)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def write_rows(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
            for value in values:
                compressed.write(
                    (
                        json.dumps(
                            value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                        )
                        + "\n"
                    ).encode()
                )


def exists(pattern, positions, ordinals, ticks, gap, span):
    """Keep all feasible frontiers: earliest-only greedy matching is unsafe."""
    if any(token not in positions for token in pattern):
        return False
    frontier = [(p, p) for p in positions[pattern[0]]]
    for token in pattern[1:]:
        following = set()
        for start, previous in frontier:
            for current in positions[token]:
                if current <= previous:
                    continue
                if ordinals[current] - ordinals[previous] - 1 > gap:
                    break
                if ticks[current] - ticks[start] <= span:
                    following.add((start, current))
        if not following:
            return False
        frontier = following
    return bool(frontier)


def positions_of(sequence):
    result = defaultdict(list)
    for index, token in enumerate(sequence):
        result[token].append(index)
    return result


def permutation(replicate, transaction_id, length):
    payload = json.dumps(
        [20261125, replicate, transaction_id], ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")
    return np.random.Generator(np.random.PCG64(seed)).permutation(length)


def bh(pvalues):
    n = len(pvalues)
    order = sorted(range(n), key=lambda i: (pvalues[i], i))
    qvalues = [1.0] * n
    previous = 1.0
    for rank in range(n, 0, -1):
        index = order[rank - 1]
        previous = min(previous, pvalues[index] * n / rank)
        qvalues[index] = previous
    return qvalues


def self_test():
    from itertools import combinations, product

    checks = 0
    for n in range(6):
        for seq in product("AB", repeat=n):
            pos = positions_of(seq)
            ordinal = [2 * i + 3 for i in range(n)]
            ticks = [i * 70000 for i in range(n)]
            for length in (2, 3):
                for pat in product("AB", repeat=length):
                    for gap, span in CONSTRAINTS.values():
                        expected = any(
                            tuple(seq[i] for i in inds) == pat
                            and all(
                                ordinal[b] - ordinal[a] - 1 <= gap for a, b in zip(inds, inds[1:])
                            )
                            and ticks[inds[-1]] - ticks[inds[0]] <= span
                            for inds in combinations(range(n), length)
                        )
                        assert exists(pat, pos, ordinal, ticks, gap, span) == expected
                        checks += 1
    assert bh([0.01, 0.04, 0.03]) == [0.03, 0.04, 0.04]
    assert sorted(permutation(1, "test", 8)) == list(range(8))
    return {
        "status": "PASS",
        "exhaustive_matcher_comparisons": checks,
        "bh_fixture": "PASS",
        "permutation_fixture": "PASS",
    }


def main(input_dir: Path = INPUT, run_dir: Path = RUN):
    output_dir = run_dir / "order_evaluation"
    started = time.perf_counter()
    tests = self_test()
    protocol = read(BASE / "configs/paired_mining_comparison_v1.json")
    runtime = read(input_dir / "runtime_snapshot.json")
    # Version is the one pinned by the input freeze; never silently change RNG.
    assert np.__version__ == runtime["shuffle_numpy_version_required"] == "2.5.5"
    assert protocol["shuffle_reference"]["replicates"] == 199
    source_paths = [
        Path(__file__),
        BASE / "configs/paired_mining_comparison_v1.json",
        input_dir / "paired_input_freeze_v1.json",
        input_dir / "runtime_snapshot.json",
        input_dir / "common_action_slots.jsonl.gz",
        input_dir / "common_context.jsonl.gz",
        input_dir / "fine_to_coarse_map.json",
        run_dir / "comparison/selected_patterns.json",
    ]
    source_paths += [input_dir / rep / "prefixspan_sequences.jsonl.gz" for rep in ("fine6", "coarse4")]
    sources = {provenance_name(p): sha(p) for p in source_paths}
    selected = [
        r
        for r in read(run_dir / "comparison/selected_patterns.json")["patterns"]
        if r["method"] == "prefixspan"
    ]
    unique = {}
    for row in selected:
        key = row["representation"], tuple(row["items"])
        if key not in unique:
            unique[key] = {**row, "report_views": []}
        unique[key]["report_views"].append(row["view"])
    patterns = list(unique.values())
    sequences = {
        rep: rows(input_dir / rep / "prefixspan_sequences.jsonl.gz") for rep in ("fine6", "coarse4")
    }
    slots = rows(input_dir / "common_action_slots.jsonl.gz")
    contexts = rows(input_dir / "common_context.jsonl.gz")
    n = len(slots)
    assert n == 16759 and len(contexts) == n
    for rep in sequences:
        assert [r["transaction_id"] for r in sequences[rep]] == [r["transaction_id"] for r in slots]
    assert [r["transaction_id"] for r in contexts] == [r["transaction_id"] for r in slots]
    pattern_counters = [Counter(r["items"]) for r in patterns]
    eligible = {rep: [[] for _ in range(n)] for rep in sequences}
    observed = np.zeros((len(patterns), 3), dtype=np.int64)
    observed_by_block = np.zeros((len(patterns), 3, 4), dtype=np.int64)
    eligible_total = Counter()
    multiset_rows, multiset_summary = [], []
    for rep, values in sequences.items():
        pattern_indices = [k for k, p in enumerate(patterns) if p["representation"] == rep]
        groups = defaultdict(list)
        for i, row in enumerate(values):
            seq = row["sequence"]
            assert len(seq) == len(slots[i]["period_elapsed_ticks"])
            groups[tuple(sorted(seq))].append(i)
            counter = Counter(seq)
            eligible[rep][i] = [k for k in pattern_indices if not (pattern_counters[k] - counter)]
            eligible_total[rep] += len(eligible[rep][i])
            pos = positions_of(seq)
            for k in eligible[rep][i]:
                for c, (gap, span) in enumerate(CONSTRAINTS.values()):
                    if exists(
                        patterns[k]["items"],
                        pos,
                        slots[i]["original_chain_action_ordinals"],
                        slots[i]["period_elapsed_ticks"],
                        gap,
                        span,
                    ):
                        observed[k, c] += 1
                        observed_by_block[k, c, contexts[i]["time_block"] - 1] += 1
        eligible_groups = 0
        for multiset, indices in sorted(groups.items()):
            variants = defaultdict(list)
            for i in indices:
                variants[tuple(values[i]["sequence"])].append(i)
            if len(variants) < 2:
                continue
            matches = {contexts[i]["match_id"] for i in indices}
            gate = len(indices) >= 20 and len(matches) >= 5
            eligible_groups += gate
            multiset_rows.append(
                {
                    "representation": rep,
                    "full_multiset": list(multiset),
                    "length": len(multiset),
                    "chain_count": len(indices),
                    "match_count": len(matches),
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
            )
        multiset_summary.append(
            {
                "representation": rep,
                "all_multiset_group_count": len(groups),
                "real_alternative_order_groups": sum(
                    r["representation"] == rep for r in multiset_rows
                ),
                "gate_eligible_real_alternative_groups": eligible_groups,
            }
        )
    for k, p in enumerate(patterns):
        for c, constraint in enumerate(CONSTRAINTS):
            assert observed[k, c] == p["bounded"][constraint]["chain_count"], (k, constraint)
    # Shuffle token order within each chain while keeping its action counts and
    # timestamps fixed. Apriori uses token sets, which are invariant to this shuffle.
    null = np.zeros((199, len(patterns), 3), dtype=np.int64)
    permutation_fingerprints = []
    for replicate in range(1, 200):
        fingerprint = hashlib.sha256()
        for i, slot in enumerate(slots):
            size = len(slot["period_elapsed_ticks"])
            perm = (
                permutation(replicate, slot["transaction_id"], size)
                if size > 1
                else np.arange(size)
            )
            fingerprint.update(slot["transaction_id"].encode("utf-8") + b"\0")
            fingerprint.update(struct.pack(">I", size))
            fingerprint.update(b"".join(struct.pack(">I", int(v)) for v in perm))
            for rep in sequences:
                if not eligible[rep][i]:
                    continue
                seq = sequences[rep][i]["sequence"]
                shuffled = [seq[int(j)] for j in perm]
                pos = positions_of(shuffled)
                for k in eligible[rep][i]:
                    for c, (gap, span) in enumerate(CONSTRAINTS.values()):
                        if exists(
                            patterns[k]["items"],
                            pos,
                            slot["original_chain_action_ordinals"],
                            slot["period_elapsed_ticks"],
                            gap,
                            span,
                        ):
                            null[replicate - 1, k, c] += 1
        permutation_fingerprints.append(fingerprint.hexdigest())
        if replicate % 20 == 0 or replicate == 199:
            print(
                json.dumps(
                    {
                        "replicate": replicate,
                        "replicates": 199,
                        "elapsed_seconds": round(time.perf_counter() - started, 1),
                    }
                ),
                flush=True,
            )
    pvalues = (1 + (null >= observed[None, :, :]).sum(axis=0)) / 200
    joint_q = np.array([bh(pvalues[:, c].tolist()) for c in range(3)]).T
    fine_indices = [
        k
        for k, p in enumerate(patterns)
        if p["representation"] == "fine6" and "fine_primary" in p["report_views"]
    ]
    fine_q = dict(zip(fine_indices, bh([float(pvalues[k, 0]) for k in fine_indices])))
    result_rows = []
    for k, p in enumerate(patterns):
        result = {
            "representation": p["representation"],
            "pattern_id": p["pattern_id"],
            "items": p["items"],
            "token_strings": p["token_strings"],
            "report_views": p["report_views"],
            "length": p["length"],
            "intrinsic_repetition": len(set(p["items"])) < len(p["items"]),
            "constraints": {},
        }
        for c, constraint in enumerate(CONSTRAINTS):
            samples = null[:, k, c]
            obs = int(observed[k, c])
            mean = float(samples.mean())
            result["constraints"][constraint] = {
                "observed_chain_count": obs,
                "chain_denominator": n,
                "observed_support": obs / n,
                "observed_block_counts": observed_by_block[k, c].tolist(),
                "null_mean_count": mean,
                "null_q025_count": float(np.quantile(samples, 0.025, method="linear")),
                "null_q975_count": float(np.quantile(samples, 0.975, method="linear")),
                "null_min_count": int(samples.min()),
                "null_max_count": int(samples.max()),
                "observed_minus_null_mean_count": obs - mean,
                "observed_minus_null_mean_support": (obs - mean) / n,
                "observed_over_null_mean": obs / mean if mean else None,
                "monte_carlo_upper_p": float(pvalues[k, c]),
                "joint_family_bh_q": float(joint_q[k, c]),
                "fine_primary_family_bh_q": fine_q.get(k) if constraint == "primary" else None,
                "joint_q_le_005_and_positive": bool(joint_q[k, c] <= 0.05 and obs > mean),
                "null_counts_199": samples.tolist(),
            }
        result_rows.append(result)
    assert sources == {provenance_name(p): sha(p) for p in source_paths}
    summary = {
        "version": "1.0.0",
        "date": "2026-11-25",
        "status": "COMPLETE_EXPLORATORY_DEVELOPMENT_ORDER_EVALUATION",
        "replicates": 199,
        "base_seed": 20261125,
        "minimum_monte_carlo_p": 0.005,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "unique_displayed_patterns": len(patterns),
        "fine_primary_family_size": len(fine_indices),
        "joint_primary_family_size": len(patterns),
        "sensitivity_families_separate": True,
        "deduplication_key": "representation + exact items + constraint; identical report views combined",
        "constraints": CONSTRAINTS,
        "chain_denominator": n,
        "eligible_pattern_chain_pairs_before_order": dict(eligible_total),
        "primary_results": [
            {
                "representation": rep,
                "patterns": sum(p["representation"] == rep for p in result_rows),
                "joint_q_le_005_positive": sum(
                    p["representation"] == rep
                    and p["constraints"]["primary"]["joint_q_le_005_and_positive"]
                    for p in result_rows
                ),
                "all_four_blocks_observed": sum(
                    p["representation"] == rep
                    and all(p["constraints"]["primary"]["observed_block_counts"])
                    for p in result_rows
                ),
            }
            for rep in sequences
        ],
        "multiset_summary": multiset_summary,
        "matcher_self_test": tests,
        "source_sha256": sources,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "outcomes_read": False,
        "validation_read": False,
        "patterns_remined_in_shuffle": False,
        "limitations": [
            "Displayed candidates were selected on the same development data; all shuffle/BH results are exploratory.",
            "Shuffled movements may be physically infeasible; excess does not identify tactical intent, effectiveness, or decision quality.",
            "Null quantiles are reference-distribution intervals, not confidence intervals for a population effect.",
            "Development blocks overlap discovery and provide descriptive recurrence, not held-out temporal replication.",
            "The full multiset catalogue establishes observed alternatives, not exchangeability or causal order effects.",
        ],
    }
    save(output_dir / "order_evaluation_summary.json", summary)
    save(output_dir / "displayed_pattern_order_tests.json", {"patterns": result_rows})
    save(
        output_dir / "permutation_reconstruction.json",
        {
            "algorithm": protocol["shuffle_reference"]["determinism"],
            "size_0_1_note": "Identity permutation equals PCG64.permutation for n=0/1; no RNG draw is needed.",
            "fingerprint_format": "Per replicate, ordered slots: UTF8 transaction_id, NUL, uint32 big endian n, then uint32 big endian each permuted source index.",
            "replicate_sha256": permutation_fingerprints,
            "numpy_version": np.__version__,
        },
    )
    write_rows(output_dir / "real_full_multiset_alternatives.jsonl.gz", multiset_rows)
    print(
        json.dumps(
            {
                k: summary[k]
                for k in ("status", "primary_results", "multiset_summary", "elapsed_seconds")
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
