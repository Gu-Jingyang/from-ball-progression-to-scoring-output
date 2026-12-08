#!/usr/bin/env python3
"""Independent validation-input and two-action frozen-pattern oracle.

No production matcher, mining routine or outcome table is imported. The fixed
registry happens to contain 48 two-action units; this oracle enumerates original
position pairs directly rather than using the production frontier matcher.
"""

from collections import Counter, defaultdict
from decimal import Decimal
import gzip
import hashlib
from itertools import combinations
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "outputs/temporal_recheck_v1/audit"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path, exact=False):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line, parse_float=Decimal) if exact else json.loads(line)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    paths = [
        "configs/match_split_v1.json",
        "configs/token_dictionary_v1.json",
        "outputs/paired_mining_inputs_v1/fine_to_coarse_map.json",
        "outputs/preprocessing_v1/token_transactions.jsonl.gz",
        "outputs/preprocessing_v1/token_ledger.jsonl.gz",
        "outputs/preprocessing_v1/episode_first_ft.jsonl.gz",
        "outputs/joint_pattern_freeze_v2/evidence/display_pattern_registry.json",
    ]
    split = read(BASE / paths[0])
    validation = set(split["validation"]["match_ids"])
    assert len(validation) == 90 and not validation.intersection(split["development"]["match_ids"])
    patterns = read(BASE / paths[-1])["patterns"]
    assert len(patterns) == len({p["pattern_id"] for p in patterns}) == 48
    assert all(len(p["items"]) == 2 for p in patterns)
    vocab = {r["token"]: r["token_id"] for r in read(BASE / paths[1])["vocabulary"]}
    assert len(vocab) == 841
    projection = {r["fine_token_id"]: r["coarse_token_id"] for r in read(BASE / paths[2])["rows"]}
    episodes = {
        r["episode_id"]: r
        for r in rows(BASE / paths[5])
        if r["match_id"] in validation and r["main_observation_eligible"]
    }
    tx = {
        r["transaction_id"]: r
        for r in rows(BASE / paths[3])
        if r["match_id"] in validation and r["main_observation_eligible"]
    }
    ledger = {}
    checks = 0
    for r in rows(BASE / paths[4], exact=True):
        if r["match_id"] not in validation or not r["main_observation_eligible"]:
            continue
        word = r["raw_token"]
        expected = vocab.get(word, "UNK") if word is not None else "UNK"
        assert r["token_id"] == expected, r["token_record_id"]
        assert r["is_barrier"] == (expected == "UNK")
        value = Decimal(str(r["raw_clock"]["gameTimeInSec"])) - 10000 * (r["period_id"] - 1)
        ticks = value * 10000
        assert ticks == ticks.to_integral_value()
        ledger[r["token_record_id"]] = {
            "ticks": int(ticks),
            "period": r["period_id"],
            "event_id": r["event_id"],
            "raw_index": r["raw_index"],
            "ordinal": r["chain_progression_ordinal"],
            "word": word,
            "token_id": r["token_id"],
            "barrier": r["is_barrier"],
        }
        checks += 3
    denominators = {}
    expected_rows = []
    for variant in ("primary", "header_context"):
        cohort = [r for r in tx.values() if r["header_variant"] == variant]
        common = [r for r in cohort if r["common_eligible"]]
        eps = [r for r in episodes.values() if r["header_variant"] == variant]
        assert len({r["match_id"] for r in eps}) == 90
        assert len({r["parent_id"] for r in eps}) == len(eps)
        reasons = Counter(
            x for r in cohort if not r["common_eligible"] for x in r["common_ineligibility_reasons"]
        )
        denominators[variant] = {
            "main_episodes": len(eps),
            "main_local_intersections": len(cohort),
            "common_chains": len(common),
            "common_parents": len({r["parent_id"] for r in common}),
            "common_empty": sum(r["is_observed_empty"] for r in common),
            "common_single": sum(r["original_progression_count"] == 1 for r in common),
            "excluded_chains": len(cohort) - len(common),
            "excluded_reasons": dict(reasons),
        }
        for r in cohort:
            ls = [ledger[k] for k in r["ordered_token_record_ids"]]
            assert [s["token_id"] for s in ls] == r["ordered_token_ids_with_barriers"]
            assert [s["raw_index"] for s in ls] == r["original_raw_indices"]
            assert [s["ordinal"] for s in ls] == r["original_chain_action_ordinals"]
            assert all(s["period"] == episodes[r["episode_id"]]["period_id"] for s in ls)
            assert all(a["raw_index"] < b["raw_index"] for a, b in zip(ls, ls[1:]))
            assert all(a["ticks"] <= b["ticks"] for a, b in zip(ls, ls[1:]))
            if r["common_eligible"]:
                assert not r["partial_unknown"] and not any(s["barrier"] for s in ls)
            checks += 7
        for p in patterns:
            configs = (
                [("unordered", None, None)]
                if p["method"] == "apriori"
                else [
                    ("gap0_span10", 0, 100000),
                    ("primary", 1, 200000),
                    ("gap2_span20", 2, 200000),
                ]
            )
            for constraint, gap, span in configs:
                matched, anchors = [], {}
                occurrences = 0
                for r in common:
                    ls = [ledger[k] for k in r["ordered_token_record_ids"]]
                    seq = [s["token_id"] for s in ls]
                    if p["representation"] == "coarse4":
                        seq = [projection[t] for t in seq]
                    pairs = []
                    if p["method"] == "apriori":
                        for a, b in combinations(range(len(seq)), 2):
                            if {seq[a], seq[b]} == set(p["items"]):
                                pairs.append((a, b))
                    else:
                        first = [i for i, t in enumerate(seq) if t == p["items"][0]]
                        second = [i for i, t in enumerate(seq) if t == p["items"][1]]
                        for a in first:
                            for b in second:
                                if (
                                    a < b
                                    and ls[b]["ordinal"] - ls[a]["ordinal"] - 1 <= gap
                                    and 0 <= ls[b]["ticks"] - ls[a]["ticks"] <= span
                                ):
                                    pairs.append((a, b))
                    checks += 1
                    if not pairs:
                        continue
                    matched.append(r["transaction_id"])
                    occurrences += len(pairs)
                    for a, b in pairs:
                        raw = (ls[a]["raw_index"], ls[b]["raw_index"])
                        key = (raw[-1], raw)
                        parent = r["parent_id"]
                        if parent not in anchors or key < anchors[parent]["key"]:
                            anchors[parent] = {
                                "key": key,
                                "parent_id": parent,
                                "episode_id": r["episode_id"],
                                "transaction_id": r["transaction_id"],
                                "match_id": r["match_id"],
                                "completion_raw_index": raw[-1],
                                "completion_event_id": ls[b]["event_id"],
                                "matched_raw_indices": list(raw),
                            }
                expected_rows.append(
                    {
                        "header_variant": variant,
                        "pattern_id": p["pattern_id"],
                        "method": p["method"],
                        "representation": p["representation"],
                        "constraint": constraint,
                        "chain_denominator": len(common),
                        "main_episode_denominator": len(eps),
                        "matched_transaction_ids": sorted(matched),
                        "chain_count": len(matched),
                        "parent_count": len(anchors),
                        "match_count": len({tx[t]["match_id"] for t in matched}),
                        "enumerated_pair_count": occurrences,
                        "parent_anchors": [
                            {k: v for k, v in x.items() if k != "key"} for x in anchors.values()
                        ],
                    }
                )
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "independent_pattern_oracle.jsonl.gz").open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
            for r in expected_rows:
                compressed.write(
                    (json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                )
    report = {
        "status": "PASS",
        "validation_matches": len(validation),
        "all48_retained": True,
        "production_matcher_imported": False,
        "outcomes_opened": False,
        "oracle_method": "Direct independent original-position pair enumeration; all48 fixed units have length2",
        "checks": checks,
        "denominators": denominators,
        "oracle_rows": len(expected_rows),
        "source_hashes": {p: hashlib.sha256((BASE / p).read_bytes()).hexdigest() for p in paths},
        "errors": [],
    }
    save(OUT / "independent_input_oracle_audit.json", report)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "source_hashes"}, ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
