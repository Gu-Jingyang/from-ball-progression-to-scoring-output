#!/usr/bin/env python3
"""Replay the project's frozen association-analysis experiments from local preprocessing."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
from typing import Iterator

ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTATION = ROOT / "code/runtime/Group/IMPECT_Project_实施"
ORIGINAL = IMPLEMENTATION / "outputs"
PAIRED_FREEZE = ORIGINAL / "paired_mining_inputs_v1/paired_input_freeze_v1.json"
SEQUENCE_FREEZE = ORIGINAL / "sequence_development_v1/sequence_parameter_freeze.json"
JOINT_FREEZE = ORIGINAL / "joint_pattern_freeze_v2/joint_pattern_interpretation_freeze_v2.json"
REGISTRY = ORIGINAL / "joint_pattern_freeze_v2/evidence/display_pattern_registry.json"
DEFAULT_OUTPUT = ROOT / "local_work/teacher-replay/mining"

# Canonical uncompressed digests of the frozen artifacts. Confirmed against the
# original gzip SHA-256 first; compressed bytes can vary with the zlib version.
PAIRED_CONTENT_HASHES = {
    "coarse4/apriori_transactions.jsonl.gz": "62fa6409f8fbc83961e78b1f738732e1e7879d1b0be654d32af8510215a1759b",
    "coarse4/prefixspan_sequences.jsonl.gz": "3ec52610b7cc0684ccc66d784dca9a2c00c50f13a6154c80569e632887be68dc",
    "common_action_slots.jsonl.gz": "b1cefa5b8e11ea12c1f56a1f9a069a8a41b9439791d122fd844148356b0a2b91",
    "common_context.jsonl.gz": "2be638d425a66329ce5daccdeb41ade68ef0749b5759e1f85ea9c856cc244166",
    "fine6/apriori_transactions.jsonl.gz": "5c3f865b28cca077def47e074de140a7b7ce9a7adc54a56e60ac9ab0e243dfab",
    "fine6/prefixspan_sequences.jsonl.gz": "17eb6e523eafd1eaec1f6503b5c930903f6acdb1e54678005c2349461c6f4c80",
    "main_local_coverage_ledger.jsonl.gz": "596441c4092fb7e5f5ef8f3503cf4f2140465c40af1fa5168a49936f9dbdba20",
}
DEVELOPMENT_MATCH_SET_HASH = "5b6e3c688c6d600511d9e61921c7c63ed5e7b552b00de387cc94cb0c7534cdd8"
DEVELOPMENT_REFINEMENT_HASH = "e816674255fff897415179a48db4aabe724b93e426005c6f33d7a547f2a2eab1"
TEMPORAL_SUPPORT_HASH = "dad3d8b0832ca1b8509808c7480adb209f90b6f333ee44b6258f2f7f9841b109"
TEMPORAL_CONTENT_HASHES = {
    "all48_per_match_support.jsonl.gz": "db85925b0f4909390b23ed6b525979bb368c231858caeb94285acd96a4b50d45",
    "all48_matched_chain_sets.jsonl.gz": "a95b29f61092e9254a8d87c9575bf8a46d93039dbeb1a3262ad86aeff7727629",
    "primary_parent_pattern_anchors.jsonl.gz": "5e8c02113bb0c5a42dd32aebf181a425e153160ab6b2301f6c931454890a5800",
    "development_primary_parent_pattern_anchors.jsonl.gz": "82603583c9bf65fc409a9ec0285fe2c973ba0e4fb0b28c4fee3d9bc78c6b0b48",
    "OOV_summary.json": "7b6cea4c427d07d3c85c9e5ef640e616e442cb73de24340d11b33ee53f094764",
    "coarse_fine_consistency.json": "6ae0e98281616238f9aa52d189e45b9169f9308608ada9057382f609fbc9fe39",
    "coarse_repetition_sources.json": "e900cbfbad74ba9b1417238bf18c2565380e34cfcb4bb1d50226fc9ae4fe7a14",
    "cohort_per_match_coverage.jsonl.gz": "1b0c0af6cba692b42b6b469495f420281bc67e9b0e0038579e4a40df045a1524",
}
SHUFFLE_NUMPY = "2.5.5"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise RuntimeError(reason)


def text_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def gzip_content_hash(path: Path) -> str:
    with gzip.open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compact_hash(value: object, *, sort_keys: bool = False) -> str:
    data = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=sort_keys)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def verify_paired_inputs(input_dir: Path, frozen: dict) -> list[str]:
    prefix = "IMPECT_Project_实施/outputs/paired_mining_inputs_v1/"
    entries = {
        row["path_from_group"].removeprefix(prefix): row["sha256"]
        for row in frozen["artifacts"]
        if row["path_from_group"].startswith(prefix)
    }
    checked = []
    for name, expected in PAIRED_CONTENT_HASHES.items():
        require(name in entries, f"Missing frozen paired-input record for {name}")
        require(gzip_content_hash(input_dir / name) == expected, f"Paired-input content changed: {name}")
        checked.append(name)
    for name in (
        "development_blocks.json",
        "fine_to_coarse_map.json",
        "input_unit_manifest.json",
        "projection_trace_examples.json",
        "vocabulary_snapshot.json",
    ):
        require(text_hash(input_dir / name) == entries[name], f"Paired-input JSON changed: {name}")
        checked.append(name)
    return checked


def read_rows(path: Path) -> Iterator[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def run_temporal(
    output_dir: Path,
    input_dir: Path,
    selected_path: Path,
    patterns: list[dict],
    frozen: dict,
) -> dict:
    import apply_temporal_patterns_v1 as temporal
    from freeze_joint_patterns_v2 import coverage, occurrence_positions

    split_path = IMPLEMENTATION / "configs/match_split_v1.json"
    split = read_json(split_path)
    dev_ids = split["development"]["match_ids"]
    val_ids = split["validation"]["match_ids"]
    require(
        len(dev_ids) == len(set(dev_ids)) == 216
        and len(val_ids) == len(set(val_ids)) == 90
        and set(dev_ids).isdisjoint(val_ids),
        "The temporal match split changed.",
    )
    context_path = input_dir / "common_context.jsonl.gz"
    contexts = list(read_rows(context_path))
    ids = [row["transaction_id"] for row in contexts]
    views = read_json(selected_path)["patterns"]
    selected = {row["pattern_id"]: row for row in views if row["view"] == "paired_granularity"}
    development_sets = {}
    for pattern in patterns:
        pid = pattern["pattern_id"]
        match = selected[pid]
        record = match if pattern["method"] == "apriori" else match["bounded"]["primary"]
        development_sets[pid] = {ids[i] for i in record["matched_chain_indices"]}
    match_rows = sorted((pid, sorted(members)) for pid, members in development_sets.items())
    require(compact_hash(match_rows) == DEVELOPMENT_MATCH_SET_HASH,
            "The development pattern support sets changed.")

    # Rebuild which complete fine sequences refine each coarse family from the
    # development chains only. Sets prevent overlaps from inflating support.
    slots = list(read_rows(input_dir / "common_action_slots.jsonl.gz"))
    fine = list(read_rows(input_dir / "fine6/prefixspan_sequences.jsonl.gz"))
    coarse = list(read_rows(input_dir / "coarse4/prefixspan_sequences.jsonl.gz"))
    require(all([row["transaction_id"] for row in rows] == ids for rows in (slots, fine, coarse)),
            "The coarse and fine development input rows are not aligned.")
    refinements = defaultdict(dict)
    ref_rows = []
    folded = {row["fine_token_id"]: row["coarse_token_id"] for row in read_json(
        input_dir / "fine_to_coarse_map.json"
    )["rows"]}
    for pattern in patterns:
        if pattern["method"] != "prefixspan" or pattern["representation"] != "coarse4":
            continue
        pid = pattern["pattern_id"]
        members = defaultdict(set)
        for i, (f, c, slot) in enumerate(zip(fine, coarse, slots, strict=True)):
            if ids[i] not in development_sets[pid]:
                continue
            positions = occurrence_positions(c["sequence"], pattern["items"],
                slot["original_chain_action_ordinals"], slot["period_elapsed_ticks"])
            require(bool(positions), f"No valid occurrences in a matched chain for {pid}.")
            for occurrence in positions:
                branch = tuple(f["sequence"][j] for j in occurrence)
                require([folded[token] for token in branch] == pattern["items"],
                        f"Fine branch does not map to the expected coarse family: {pid}")
                members[branch].add(i)
        for branch, positions in members.items():
            refinements[pid][branch] = {"coverage": coverage(positions, contexts, len(contexts))}
            ref_rows.append((pid, list(branch), sorted(ids[i] for i in positions)))
    require(compact_hash(sorted(ref_rows)) == DEVELOPMENT_REFINEMENT_HASH,
            "The original coarse-to-fine development coverage changed.")

    fine_words = {row["token_id"]: row["token"] for row in read_json(
        IMPLEMENTATION / "configs/token_dictionary_v1.json"
    )["vocabulary"]}
    sources = [Path(__file__).resolve(), Path(temporal.__file__).resolve(), JOINT_FREEZE, REGISTRY,
               split_path, selected_path, context_path, input_dir / "fine_to_coarse_map.json",
               IMPLEMENTATION / "configs/token_dictionary_v1.json"]
    sources += [ORIGINAL / f"preprocessing_v1/{name}.jsonl.gz"
                for name in ("episode_first_ft", "token_transactions", "token_ledger")]
    print("[Mining] Applying the 48 frozen patterns to the 90 later matches", flush=True)
    summary = temporal.apply_frozen(
        output_dir,
        dev_ids=dev_ids,
        val_ids=val_ids,
        patterns=patterns,
        views=views,
        fine_words=fine_words,
        mapping=folded,
        sources=sources,
        context_path=context_path,
        development_sets=development_sets,
        dev_refinements=refinements,
        historic_exposure_limit=frozen["historical_holdout_limit"],
    )
    for name, expected in TEMPORAL_CONTENT_HASHES.items():
        digest = gzip_content_hash if name.endswith(".gz") else text_hash
        require(digest(output_dir / name) == expected, f"Temporal evaluation changed: {name}")
    supports = list(read_rows(output_dir / "all48_support_comparisons.jsonl.gz"))
    metrics = sorted((row["header_variant"], row["pattern_id"], row["validation_metrics"],
                      row["development_metrics"]) for row in supports)
    require(compact_hash(metrics, sort_keys=True) == TEMPORAL_SUPPORT_HASH,
            "Pattern support, coverage or sensitivity metrics differ from the recorded temporal application.")
    example = next(row for row in supports if row["header_variant"] == "primary"
                   and row["pattern_id"] == "coarse4:PS:c9af8beefa96edd4")
    dev = example["development_metrics"]["primary"]
    val = example["validation_metrics"]["primary"]
    return {
        "status": "MATCHED_FROZEN_SUPPORT_AND_COVERAGE",
        "validation_matches": len(val_ids),
        "validation_chains": val["chain_denominator"],
        "patterns": summary["unique_frozen_units"],
        "reports_checked_across_boundary_variants": len(metrics),
        "temporal_artifacts_verified": list(TEMPORAL_CONTENT_HASHES),
        "coarse_to_fine_development_branches_verified": len(ref_rows),
        "no_refit_or_reselection": True,
        "example_lateral_ground_pass_then_forward_carry": {
            "development_support_chains": dev["chain_count"],
            "validation_support_chains": val["chain_count"],
            "validation_match_coverage": val["match_count"],
        },
    }


def run(output_dir: Path = DEFAULT_OUTPUT, *, shuffle: bool = True) -> dict:
    """Run both original miners and apply all frozen patterns to the later matches."""
    output_dir = Path(output_dir).resolve()
    require(
        not output_dir.is_relative_to(IMPLEMENTATION),
        "Use an output directory outside the analysis source.",
    )
    receipt_path = output_dir / "mining_replay_receipt.json"
    receipt_path.unlink(missing_ok=True)
    pre = ORIGINAL / "preprocessing_v1"
    for name in ("episode_first_ft.jsonl.gz", "token_transactions.jsonl.gz", "token_ledger.jsonl.gz", "token_common_sample.json"):
        require((pre / name).is_file(), f"Missing preprocessing input {pre / name}; run preprocessing and tokenization first.")

    # The archived scripts are importable from their original execution directory.
    source = str(IMPLEMENTATION / "src")
    if source not in sys.path:
        sys.path.insert(0, source)
    import build_paired_mining_inputs as builder
    import run_apriori_development as apriori
    import run_prefixspan_development as prefixspan
    import summarize_sequence_development as comparison

    paired = read_json(PAIRED_FREEZE)
    frozen_sequence = read_json(SEQUENCE_FREEZE)
    frozen_joint = read_json(JOINT_FREEZE)
    require(
        text_hash(PAIRED_FREEZE)
        == frozen_sequence["input_freeze"]["sha256"]
        == frozen_joint["input_freeze"]["sha256"],
        "The paired input freeze changed.",
    )
    require(
        text_hash(REGISTRY) == frozen_joint["registry"]["sha256"],
        "The frozen pattern registry changed.",
    )
    registry = read_json(REGISTRY)["patterns"]
    for name, expected in paired["source_sha256"].items():
        if name.startswith("configs/"):
            require(text_hash(IMPLEMENTATION / name) == expected, f"Frozen mining configuration changed: {name}")

    input_dir = output_dir / "paired_inputs"
    development_dir = output_dir / "development"
    print("[Mining] Rebuilding the frozen coarse and fine inputs for both miners", flush=True)
    input_summary = builder.build(input_dir, public_freeze=paired)
    verified_inputs = verify_paired_inputs(input_dir, paired)
    shutil.copyfile(PAIRED_FREEZE, input_dir / PAIRED_FREEZE.name)
    write_json(input_dir / "runtime_snapshot.json", {
        "python_version": platform.python_version(),
        "shuffle_numpy_version_required": SHUFFLE_NUMPY,
    })

    print("[Mining] Running Apriori on the 216-match development cohort", flush=True)
    apriori.main(input_dir, development_dir / "apriori")
    print("[Mining] Running PrefixSpan and bounded matching on the same chains", flush=True)
    prefixspan.main(input_dir, development_dir / "prefixspan")
    comparison.main(input_dir, development_dir)
    selected_path = development_dir / frozen_sequence["selected_full_record"]["path_from_sequence_output"]
    require(text_hash(selected_path) == frozen_sequence["selected_full_record"]["sha256"],
            "Recomputed development results do not match the frozen comparison and matching sets.")
    views = read_json(selected_path)["patterns"]
    require(
        len(views) == 72 and {r["pattern_id"] for r in views} == {r["pattern_id"] for r in registry},
        "Recomputed development results disagree with the list of 48 frozen units.",
    )

    order = {"status": "SKIPPED_BY_REQUEST", "ordered_patterns": 0, "replicates": 0}
    if shuffle:
        import evaluate_sequence_order as order_eval

        print("[Mining] Checking the 24 ordered patterns against 199 within-chain shuffles", flush=True)
        order_eval.main(input_dir, development_dir)
        order_path = development_dir / "order_evaluation/displayed_pattern_order_tests.json"
        expected = {r["pattern_id"]: r["order_evidence"]["permutation_tests"] for r in registry if r["method"] == "prefixspan"}
        actual = {r["pattern_id"]: r for r in read_json(order_path)["patterns"]}
        require(actual == expected and len(actual) == 24, "The 199-shuffle results did not match the original frozen evidence.")
        order = {"status": "MATCHED_FROZEN_EVIDENCE", "ordered_patterns": len(actual), "replicates": 199}

    temporal_result = run_temporal(output_dir / "temporal", input_dir, selected_path, registry, frozen_joint)
    result = {
        "status": "PASSED",
        "development_matches": 216,
        "development_chains": input_summary["common"],
        "development_action_slots": input_summary["actions"],
        "paired_inputs_verified": verified_inputs,
        "methods": ["Apriori", "PrefixSpan"],
        "selected_results_match_frozen": True,
        "order_shuffle": order,
        "temporal": temporal_result,
    }
    write_json(receipt_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", "--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="Directory for regenerated local outputs")
    parser.add_argument("--skip-order-shuffle", action="store_true",
                        help="Skip the 199-replicate PrefixSpan order check (recorded in the receipt)")
    args = parser.parse_args()
    print(json.dumps(run(args.out, shuffle=not args.skip_order_shuffle), indent=2), flush=True)


if __name__ == "__main__":
    main()
