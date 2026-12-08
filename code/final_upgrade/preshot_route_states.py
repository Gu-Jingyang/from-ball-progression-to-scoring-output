"""Resolve frozen pattern status on the observable prefix of each assigned arrival.

The mining unit remains the whole local chain in the original frozen experiment.
This separate outcome view ends immediately before the first shot. It searches the
unchanged 48 pairs within known runs and keeps missing evidence explicit.
"""

from collections import Counter, defaultdict
from decimal import Decimal
import csv
import gzip
import json
from math import fsum, isclose


def records(path, decimal=False):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            yield json.loads(line, parse_float=Decimal) if decimal else json.loads(line)


def dump_rows(path, rows):
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as out:
            for row in rows:
                out.write(
                    (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                )


def retained_prefixes(episodes_file, outcomes, shot_positions):
    prefixes = {}
    for ep in records(episodes_file):
        eid = ep["episode_id"]
        if eid not in outcomes:
            continue
        assert ep["header_variant"] == "primary" and ep["main_observation_eligible"]
        outcome = outcomes[eid]
        assert outcome["first_shot_assessable"] and not outcome["penalty_anchor"]
        shot_id = outcome["first_shot_id"]
        cut = shot_positions[shot_id] if shot_id is not None else None
        assert cut is not None or (outcome["complete"] and ep["window_followup_complete"])
        assert ep["window_followup_complete"] == outcome["complete"]
        # Only progression slots can realise the register. A null-chain touch that
        # isn't a PASS/DRIBBLE cannot itself hide a frozen action. Require coverage
        # of all actual pre-shot progression events when checking the transactions.
        progress = set(ep["progression_event_ids"])
        eligible_ids = {
            event
            for event, idx in zip(ep["behavior_event_ids"], ep["behavior_event_indices"])
            if event in progress and (cut is None or idx < cut)
        }
        assert len(eligible_ids) == outcome["action_count"]
        refs = {r["chain_id"]: r for r in ep["local_chain_refs"]}
        relevant = {
            k for k, ref in refs.items() if any(cut is None or i < cut for i in ref["indices"])
        }
        reasons = set()
        if not relevant:
            reasons.add("NO_OBSERVED_LOCAL_INTERSECTION_IN_PREFIX")
        if ep["left_censored"]:
            reasons.add("LEFT_CENSORED_ENTRY")
        for key in relevant:
            ref = refs[key]
            # A local interruption exactly at the pre-shot horizon never removes
            # an earlier recorded action. Unresolved stops before it remain unknown.
            if not ref["window_followup_complete"] and (cut is None or max(ref["indices"]) < cut):
                reasons.add("INCOMPLETE_LOCAL_WINDOW_IN_PREFIX")
        prefixes[eid] = {
            "cut": cut,
            "eligible_ids": eligible_ids,
            "refs": set(refs),
            "relevant": relevant,
            "seen": set(),
            "seen_refs": set(),
            "reasons": reasons,
            "n_barriers": 0,
        }
    assert set(prefixes) == set(outcomes)
    return prefixes


def match_known_run(slots, lookup, projection):
    """Match exactly two frozen items; return chronological raw-index witnesses.

    Unordered itemsets need both distinct items in the same run. Ordered sequences
    obey both original progression ordinals (gap <= 1) and onset span (<= 20s).
    """
    for rep in ("fine6", "coarse4"):
        first_seen = {}
        for j, s in enumerate(slots):
            token = s[0] if rep == "fine6" else projection[s[0]]
            for prior, i in first_seen.items():
                key = tuple(sorted((prior, token)))
                pid = lookup[rep, "apriori"].get(key)
                if pid is not None:
                    yield pid, slots[i], s
            first_seen.setdefault(token, j)
            for i in range(j - 1, -1, -1):
                prev = slots[i]
                if s[1] - prev[1] > 2 or s[2] - prev[2] > 200000:
                    break
                a = prev[0] if rep == "fine6" else projection[prev[0]]
                pid = lookup[rep, "prefixspan"].get((a, token))
                if pid is not None:
                    yield pid, prev, s


def verify_restored_witnesses(witnesses, events_dir, token_file, projection, registry):
    """Independently attest the reported pair at its original event IDs and clock."""
    wanted = defaultdict(set)
    for row in witnesses:
        wanted[row["episode_id"]].update(row["event_ids"])
    tokens = {}
    for row in records(token_file):
        eid = row["episode_id"]
        if eid in wanted and row["event_id"] in wanted[eid]:
            assert not row["is_barrier"] and row["header_variant"] == "primary"
            tokens[eid, row["event_id"]] = row
    by_match = defaultdict(list)
    for row in witnesses:
        by_match[row["match_id"]].append(row)
    for match_id, pairs in by_match.items():
        raw = json.loads((events_dir / f"events_{match_id}.json").read_text(), parse_float=Decimal)
        by_index = {r["index"]: r for r in raw}
        for row in pairs:
            p = registry[row["pattern_id"]]
            ids = row["event_ids"]
            source = [by_index[i] for i in row["raw_indices"]]
            assert [r["id"] for r in source] == ids
            assert all(
                r["squadId"] == row["squad_id"] and r["actionType"] in ("PASS", "DRIBBLE")
                for r in source
            )
            assert source[0]["periodId"] == source[1]["periodId"]
            pair = [tokens[row["episode_id"], i] for i in ids]
            assert all(r["chain_id"] == row["chain_id"] for r in pair)
            values = [r["token_id"] for r in pair]
            if p["representation"] == "coarse4":
                values = [projection[t] for t in values]
            if p["method"] == "apriori":
                assert sorted(values) == sorted(p["items"])
            else:
                assert values == p["items"]
                assert (
                    0
                    < pair[1]["chain_progression_ordinal"] - pair[0]["chain_progression_ordinal"]
                    <= 2
                )
                assert (
                    0
                    <= source[1]["gameTime"]["gameTimeInSec"]
                    - source[0]["gameTime"]["gameTimeInSec"]
                    <= 20
                )
            cut = row["first_shot_index"]
            if cut is not None:
                assert cut > row["raw_indices"][-1]
                assert (
                    by_index[cut]["id"] == row["first_shot_id"]
                    and by_index[cut]["actionType"] == "SHOT"
                )
    return {
        "raw_event_references_verified": 2 * len(witnesses),
        "original_match_files": len(by_match),
    }


def check_archived_tables(previous, outcomes, archived_table):
    # The old aggregate is an immutable audit source, not an input for new counts.
    old_by_pattern = defaultdict(set)
    for eid, pid in previous:
        old_by_pattern[pid].add(eid)
    cohorts = defaultdict(set)
    for eid, row in outcomes.items():
        for team in ("league", str(row["squad_id"])):
            for split in ("season", row["split"]):
                cohorts[team, split, row["style_group"]].add(eid)
    checked = 0
    with archived_table.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if row["style_group"] not in ("C0", "C1", "C2"):
                continue
            base = cohorts[row["squad_id"], row["split"], row["style_group"]]
            registered = base & old_by_pattern[row["pattern_id"]]
            for state, ids in (("present", registered), ("absent", base - registered)):
                assert int(row[state + "_first_shot_assessable"]) == len(ids)
                assert int(row[state + "_first_np_shots"]) == sum(
                    outcomes[e]["first_shot_np"] for e in ids
                )
                assert isclose(
                    float(row[state + "_first_npxg"]),
                    fsum(outcomes[e]["first_shot_npxg"] for e in ids),
                    abs_tol=1e-9,
                )
            checked += 1
    assert checked == 3 * 3 * 3 * 48
    return checked


def path_states(files, registry, outcomes, output):
    shot_positions = {r["shot_id"]: r["index"] for r in records(files["shots"])}
    prefix = retained_prefixes(files["episodes"], outcomes, shot_positions)
    mp = json.loads(files["projection"].read_text())["rows"]
    projection = {r["fine_token_id"]: r["coarse_token_id"] for r in mp}
    lookup = defaultdict(dict)
    for pid, pattern in registry.items():
        a, b = pattern["items"]
        key = (a, b)
        if pattern["method"] == "apriori":
            assert a != b
            key = tuple(sorted(key))
        table = lookup[pattern["representation"], pattern["method"]]
        assert key not in table
        table[key] = pid
    assert len(registry) == sum(map(len, lookup.values())) == 48 and len(projection) == 841
    main_derived = set()
    known = {}
    preshot = defaultdict(set)
    for tx in records(files["transactions"], decimal=True):
        eid = tx["episode_id"]
        if eid not in prefix:
            continue
        pre = prefix[eid]
        assert tx["header_variant"] == "primary" and tx["main_observation_eligible"]
        chain = tx["chain_id"]
        assert chain in pre["refs"] and chain not in pre["seen_refs"]
        pre["seen_refs"].add(chain)
        if chain not in pre["relevant"]:
            continue
        slots = []
        rows = zip(
            tx["ordered_token_ids_with_barriers"],
            tx["original_chain_action_ordinals"],
            tx["period_elapsed_s"],
            tx["original_raw_indices"],
            tx["ordered_token_record_ids"],
        )
        assert (
            len(tx["original_raw_indices"])
            == len(tx["ordered_token_record_ids"])
            == tx["original_progression_count"]
        )
        cut = pre["cut"]
        for token, ordinal, t, idx, record_id in rows:
            if cut is not None and idx >= cut:
                break
            event_id = int(record_id.split(":E")[-1])
            assert event_id in pre["eligible_ids"] and event_id not in pre["seen"]
            pre["seen"].add(event_id)
            if token == "UNK":
                pre["n_barriers"] += 1
                pre["reasons"].add("UNKNOWN_OR_OOV_TOKEN_IN_PREFIX")
                slots.append(None)
            else:
                assert token in projection
                # The preprocessing clock is normalized per half, printed to 1e-4s.
                # Floating subtraction in the historical file may leave <1e-8s tail.
                tick = t * 10000
                ticks = int(round(tick))
                assert abs(tick - ticks) < Decimal(".0001")
                slots.append((token, ordinal, ticks, idx, event_id))
        # Split at unknown and out-of-vocabulary tokens so neither matching method
        # joins actions across an unobserved part of the chain.
        run = []
        for slot in slots + [None]:
            if slot is not None:
                run.append(slot)
                continue
            if len(run) >= 2:
                assert all(
                    a[1] < b[1] and a[2] <= b[2] and a[3] < b[3] for a, b in zip(run, run[1:])
                )
                for pid, first, last in match_known_run(run, lookup, projection):
                    pair = (eid, pid)
                    if tx["common_eligible"]:
                        main_derived.add(pair)
                    witness = (last[3], first[3], chain, first[4], last[4], tx["common_eligible"])
                    if pair not in known or witness < known[pair]:
                        known[pair] = witness
                    preshot[pid].add(eid)
            run = []
    for eid, pre in prefix.items():
        assert pre["refs"] == pre["seen_refs"]
        if pre["eligible_ids"] != pre["seen"]:
            pre["reasons"].add("PROGRESSION_WITHOUT_LOCAL_CHAIN")
    fully_known = {eid for eid, pre in prefix.items() if not pre["reasons"]}
    # Equality against the legacy primary-link archive isolates the outcome-view
    # correction from accidental changes to the frozen mining semantics.
    previous = {
        (r["episode_id"], r["pattern_id"])
        for r in records(files["links"])
        if r["episode_id"] in outcomes and r["valid_for_first_shot_profile"]
    }
    assert previous == main_derived, (len(previous - main_derived), len(main_derived - previous))
    checked_old_cells = check_archived_tables(previous, outcomes, files["legacy_aggregates"])
    extra = set(known) - previous
    # The later split has an independently saved known-run oracle. The original
    # dev export recorded only eligible-chain positives; replay checks it above.
    later_oracle = set()
    for r in records(files["later_known_runs"]):
        eid = r["episode_id"]
        if (
            eid in prefix
            and r["header_variant"] == "primary"
            and r["constraint"] in ("unordered", "primary")
        ):
            assert outcomes[eid]["split"] == "validation"
            cut = prefix[eid]["cut"]
            if cut is None or r["completion_raw_index"] < cut:
                later_oracle.add((eid, r["pattern_id"]))
    assert later_oracle - previous == {
        pair for pair in extra if outcomes[pair[0]]["split"] == "validation"
    }
    assert len(later_oracle - previous) == 189
    # One row per assigned entry. Registry order is fixed and all 48 statuses
    # are reconstructible even when all known runs have zero matches.
    meta_rows = []
    for eid in sorted(outcomes):
        obj = outcomes[eid]
        pre = prefix[eid]
        meta_rows.append(
            {
                "episode_id": eid,
                "match_id": obj["match_id"],
                "squad_id": obj["squad_id"],
                "split": obj["split"],
                "style": obj["style_group"],
                "first_shot_id": obj["first_shot_id"],
                "first_shot_index": pre["cut"],
                "complete_to_original_end": obj["complete"],
                "prefix_fully_observable": eid in fully_known,
                "unknown_reasons": sorted(pre["reasons"]),
                "unknown_or_oov_slots_in_prefix": pre["n_barriers"],
                "observed_present_pattern_ids": [pid for pid in registry if (eid, pid) in known],
            }
        )
    dump_rows(output / "route_status_by_episode.jsonl.gz", meta_rows)
    exception_rows = []
    for eid, pid in sorted(extra):
        i, j, chain, a, b, _ = known[eid, pid]
        obj = outcomes[eid]
        exception_rows.append(
            {
                "split": obj["split"],
                "match_id": obj["match_id"],
                "squad_id": obj["squad_id"],
                "episode_id": eid,
                "pattern_id": pid,
                "method": registry[pid]["method"],
                "style": obj["style_group"],
                "chain_id": chain,
                "raw_indices": [j, i],
                "event_ids": [a, b],
                "first_shot_id": obj["first_shot_id"],
                "first_shot_index": prefix[eid]["cut"],
            }
        )
    dump_rows(output / "restored_route_witnesses.jsonl.gz", exception_rows)
    witness_check = verify_restored_witnesses(
        exception_rows, files["raw_dir"], files["tokens"], projection, registry
    )
    summary = {}
    for split in ("development", "validation", "season"):
        ids = {eid for eid, r in outcomes.items() if split == "season" or r["split"] == split}
        n = len(ids)
        added = {(eid, pid) for eid, pid in extra if eid in ids}
        present_pairs = sum(len(v & ids) for v in preshot.values())
        absent_pairs = sum(len((fully_known & ids) - v) for v in preshot.values())
        summary[split] = {
            "assigned_arrivals": n,
            "all_episode_pattern_pairs": 48 * n,
            "present_pairs": present_pairs,
            "absent_pairs": absent_pairs,
            "unknown_pairs": 48 * n - present_pairs - absent_pairs,
            "legacy_primary_present_pairs": sum(eid in ids for eid, pid in previous),
            "restored_present_pairs": len(added),
            "restored_distinct_episodes": len({e for e, p in added}),
            "restored_distinct_matches": len({outcomes[e]["match_id"] for e, p in added}),
            "restored_distinct_patterns": len({p for e, p in added}),
            "restored_by_method": dict(
                sorted(Counter(registry[p]["method"] for e, p in added).items())
            ),
            "prefix_unobservable_episodes": len(ids - fully_known),
            "reasons_by_episode_nonexclusive": dict(
                sorted(Counter(reason for e in ids for reason in prefix[e]["reasons"]).items())
            ),
        }
    summary["evidence_checks"] = {
        "full_legacy_primary_positive_set_reconstructed_both_splits": True,
        "archived_league_and_two_club_counts_shots_xg_cells_reconciled": checked_old_cells,
        "later_pre_shot_known_run_positives_match_frozen_lower_bound_oracle": True,
        "original_mining_register_and_dictionaries_used_without_refitting": True,
        **witness_check,
    }
    return preshot, fully_known, summary
