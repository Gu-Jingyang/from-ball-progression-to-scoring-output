#!/usr/bin/env python3
"""Descriptive development-only granularity counts; no pattern mining or refit."""

import gzip
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    base = Path(__file__).resolve().parents[1]
    source = base / "outputs/preprocessing_v1/token_transactions.jsonl.gz"
    counts, supports = defaultdict(Counter), defaultdict(Counter)
    lengths, matches, ids = Counter(), set(), set()
    with gzip.open(source, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if (
                row["header_variant"] != "primary"
                or row["split"] != "development"
                or not row["common_eligible"]
            ):
                continue
            assert row["transaction_id"] not in ids
            ids.add(row["transaction_id"])
            matches.add(row["match_id"])
            fine = row["ordered_raw_tokens_with_unknowns"]
            assert row["barrier_count"] == 0
            assert (
                len(fine)
                == row["original_progression_count"]
                == len(row["ordered_token_record_ids"])
            )
            assert all(isinstance(token, str) and len(token.split("|")) == 6 for token in fine)
            # Drop only start/end side, retaining form, direction and both depth tiers.
            coarse = [
                "|".join([p[0], p[1], p[3], p[5]]) for token in fine for p in [token.split("|")]
            ]
            assert len(fine) == len(coarse)
            lengths[len(fine)] += 1
            for name, sequence in [("fine6", fine), ("coarse4_depth_preserved", coarse)]:
                counts[name].update(sequence)
                supports[name].update(set(sequence))
    assert len(ids) == 16759 and len(matches) == 216
    assert lengths[0] == 694 and lengths[1] == 5281
    threshold = math.ceil(len(ids) * 0.005)
    actions = sum(length * n for length, n in lengths.items())
    result = {
        "version": "descriptive_token_granularity_audit_v1",
        "date": "2026-11-25",
        "scope": "Same primary-development common chains only; no sequence mining, model selection, validation analysis or segmentation changes",
        "transactions": len(ids),
        "matches": len(matches),
        "empty": lengths[0],
        "one_action": lengths[1],
        "two_or_more": sum(n for length, n in lengths.items() if length >= 2),
        "action_occurrences": actions,
        "chain_length_counts": dict(sorted(lengths.items())),
        "minimum_chain_count_at_0_5_percent": threshold,
        "coarse_mapping": "form|direction|start_side|start_depth|end_side|end_depth -> form|direction|start_depth|end_depth",
        "common_ids_sha256": hashlib.sha256(
            json.dumps(sorted(ids), separators=(",", ":")).encode()
        ).hexdigest(),
        "source": {
            "path_from_implementation": str(source.relative_to(base)),
            "sha256": digest(source),
        },
        "script_sha256": digest(Path(__file__).resolve()),
        "representations": {},
        "limits": [
            "826 common-chain words are a subset of the 841-word development dictionary, whose fit population is broader.",
            "Below-threshold words are not dropped; their action mass is not the proportion of chains without a useful pattern.",
            "Coarsening increases supports by construction and can hide lateral tactical differences.",
            "Short chains alone do not establish oversegmentation; boundary-cause audit is still pending.",
        ],
    }
    for name, frequency in counts.items():
        rare = {token for token, support in supports[name].items() if support < threshold}
        rare_actions = sum(frequency[token] for token in rare)
        result["representations"][name] = {
            "observed_words_in_common_subset": len(frequency),
            "words_below_84_chains": len(rare),
            "action_occurrences_in_those_words": rare_actions,
            "share_action_occurrences_in_those_words": rare_actions / actions,
            "maximum_word_chain_support": max(supports[name].values()),
        }
    out = base / "outputs/granularity_review_v1"
    out.mkdir(exist_ok=True)
    (out / "descriptive_token_granularity_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    # Preserve the earlier model delivery, including its pre-amendment docs.
    group = base.parent
    old_manifest = base / "outputs/kmeans_development_v1/development_delivery_manifest.json"
    old = json.loads(old_manifest.read_text(encoding="utf-8"))
    updated_docs = ["IMPECT_Project_研究总纲.md", "当前进度.md", "项目文档/研究日志.md"]
    snapshots = {name: out / "provenance/previous_documents" / name for name in updated_docs}
    for artifact in old["artifacts"]:
        name = artifact["path_from_group"]
        path = snapshots[name] if name in snapshots else group / name
        assert digest(path) == artifact["sha256"], (
            f"Prior delivery changed without a snapshot: {name}"
        )
    note = base / "粒度敏感性补充协议_v1.md"
    docs = [group / name for name in updated_docs] + [note]
    for doc in docs:
        for link in re.findall(r"(?<!!)\[[^\]]+\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            if "://" not in link:
                assert (doc.parent / link.split("#", 1)[0]).exists(), (
                    f"Broken local link: {doc}: {link}"
                )
    target = out / "granularity_review_delivery_manifest.json"
    files = {p for p in out.rglob("*") if p.is_file() and p != target}
    files.update(docs + [Path(__file__).resolve()])
    manifest = {
        "version": "granularity_review_delivery_v1",
        "date": "2026-11-25",
        "status": "descriptive_counts_complete_paired_pattern_and_boundary_audits_pending",
        "previous_kmeans_manifest_sha256": digest(old_manifest),
        "previous_kmeans_delivery_artifacts_verified": len(old["artifacts"]),
        "previous_document_relocations": {
            name: str(path.relative_to(group)) for name, path in snapshots.items()
        },
        "preprocessing_and_kmeans_outputs_changed": False,
        "artifacts": [
            {
                "path_from_group": str(p.relative_to(group)),
                "bytes": p.stat().st_size,
                "sha256": digest(p),
            }
            for p in sorted(files)
        ],
    }
    target.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in ["transactions", "matches", "action_occurrences", "representations"]
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
