#!/usr/bin/env python3
"""Recompute delivered research in a separate directory, without reselection.

This is a scoped calculation acceptance run, not a claim that the original
105-fit search, 199 shuffles, bootstrap searches or all 306 raw matches were
rerun. Production functions are imported unchanged. See reproduction/README.txt.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from decimal import Decimal
import gzip
import hashlib
import importlib
import io
import itertools
import json
import math
from pathlib import Path
import platform
import shutil
import sys
import time
import traceback

sys.dont_write_bytecode = True


def link_or_copy_directory(destination, source):
    """Use a symlink when permitted; otherwise copy into this run's scratch.

    Windows often restricts symlink creation. Copying is slower but requires
    no administrator rights and never modifies the protected source directory.
    """
    try:
        destination.symlink_to(source, target_is_directory=True)
    except OSError:
        shutil.copytree(source, destination)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def save_rows(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        path.open("wb") as binary,
        gzip.GzipFile(filename="", mode="wb", fileobj=binary, mtime=0) as z,
    ):
        for value in values:
            z.write(
                (
                    json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                    + "\n"
                ).encode()
            )


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def equivalent(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equivalent(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return (
            isinstance(a, (int, float))
            and isinstance(b, (int, float))
            and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
        )
    return a == b


class Reproduction:
    def __init__(self, group, out):
        self.group, self.out = group.resolve(), out.resolve()
        self.base = self.group / "IMPECT_Project_实施"
        self.pre = self.base / "outputs/preprocessing_v1"
        self.split = read(self.base / "configs/match_split_v1.json")
        self.registry = read(
            self.base / "outputs/joint_pattern_freeze_v2/evidence/display_pattern_registry.json"
        )["patterns"]
        self.checks, self.errors, self.stages = Counter(), [], {}
        self.inputs = {}
        sys.path.insert(0, str(self.base / "src"))
        self.bind(self.base / "configs/match_split_v1.json")
        self.bind(
            self.base / "outputs/joint_pattern_freeze_v2/evidence/display_pattern_registry.json"
        )
        self.bind(Path(__file__))

    def check(self, name, okay, context=None):
        self.checks[name] += 1
        if not okay:
            self.errors.append({"check": name, "context": context})
        return bool(okay)

    def bind(self, path):
        path = path.resolve()
        key = str(path.relative_to(self.group))
        if key not in self.inputs:
            self.inputs[key] = digest(path)
        return path

    def mod(self, name):
        module = importlib.import_module(name)
        for imported in tuple(sys.modules.values()):
            path = getattr(imported, "__file__", None)
            if path and Path(path).resolve().is_relative_to(self.base / "src"):
                self.bind(Path(path))
        return module

    def match_rows(self, path, mid):
        self.bind(path)
        return [r for r in rows(path) if r.get("match_id") == mid]

    def compare_rows(self, name, actual, expected, keys):
        aa = {tuple(r[k] for k in keys): r for r in actual}
        ee = {tuple(r[k] for k in keys): r for r in expected}
        self.check(name + ":unique_keys", len(aa) == len(actual) and len(ee) == len(expected))
        self.check(name + ":same_keys", aa.keys() == ee.keys())
        for key in aa.keys() & ee.keys():
            self.check(name + ":row_equal", equivalent(aa[key], ee[key]), str(key))

    def environment(self):
        import numpy
        import scipy
        import sklearn
        import joblib
        import threadpoolctl
        import narwhals
        import cloudpickle

        expected = {
            "numpy": "2.5.5",
            "scipy": "1.18.1",
            "scikit-learn": "1.9.1",
            "joblib": "1.6.0",
            "threadpoolctl": "3.8.0",
            "narwhals": "2.29.0",
            "cloudpickle": "3.1.3",
        }
        actual = dict(
            zip(
                expected,
                [
                    m.__version__
                    for m in (numpy, scipy, sklearn, joblib, threadpoolctl, narwhals, cloudpickle)
                ],
            )
        )
        for name, version in actual.items():
            self.check("locked_core_dependency", version == expected[name], name)
        self.check("python_312", sys.version_info[:2] == (3, 12))
        self.check("isolated_venv", sys.prefix != sys.base_prefix)
        cfg = Path(sys.prefix) / "pyvenv.cfg"
        self.check(
            "no_system_site_packages",
            cfg.exists() and "include-system-site-packages = false" in cfg.read_text(),
        )
        self.stages["environment"] = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "executable": sys.executable,
            "prefix": sys.prefix,
            "base_prefix": sys.base_prefix,
            "isolated": sys.prefix != sys.base_prefix,
            "versions": actual,
        }

    def frozen_transform(self, row, transform):
        v = []
        for c in transform["columns"]:
            stat, value = transform["statistics"][c], row["features"][c]
            if value is None:
                self.check(
                    "structural_na_only",
                    row["applicability"][c] == "STRUCTURAL_NA",
                    row["episode_id"] + ":" + c,
                )
            z = (
                0.0
                if value is None or not stat["active"]
                else (value - stat["mean"]) / stat["population_std"]
            )
            v.append(max(-4, min(4, z)) * stat["group_factor"] if stat["active"] else 0.0)
        return v

    def raw_match(self):
        """First development match, selected by frozen ID order, without outcomes."""
        mid = self.split["development"]["match_ids"][0]
        work = self.out / "scratch/IMPECT_Project_实施"
        dataset = self.group / "IMPECT/IMPECT_DM_Candidate_2026-11-24"
        linked_dataset = work.parent / "IMPECT/IMPECT_DM_Candidate_2026-11-24"
        linked_dataset.parent.mkdir(parents=True, exist_ok=True)
        link_or_copy_directory(linked_dataset, dataset)
        work.mkdir(parents=True, exist_ok=True)
        link_or_copy_directory(work / "configs", self.base / "configs")
        raw = dataset / "raw/data"
        self.bind(dataset / "metadata/source.json")
        for name in ("football_data_2324_D1.csv", "football_data_source.json"):
            self.bind(self.base / "outputs/state_v0_1/external" / name)
        for rel in (
            f"events/events_{mid}.json",
            f"events_kpis/events_kpis_{mid}.json",
            f"lineups/lineups_{mid}.json",
            f"player_kpis/player_kpis_{mid}.json",
            "matches/matches_743.json",
            "squads/squads_743.json",
        ):
            self.bind(raw / rel)
        events = read(raw / f"events/events_{mid}.json")
        by_id = {e["id"]: e for e in events}
        rep, arrival, state, join = [
            work / "outputs" / s
            for s in ("representation_v0_1", "arrival_v0_1", "state_v0_1", "analysis_join_v0_1")
        ]
        for p in (rep, arrival, state, join, work / "outputs/preprocessing_v1"):
            p.mkdir(parents=True, exist_ok=True)
        sm = self.mod("build_match_state")
        link_or_copy_directory(state / "external", self.base / "outputs/state_v0_1/external")
        old_read, old_render, old_argv = sm.read_json, sm.render_markdown, sys.argv

        def selected_read(path):
            obj = old_read(path)
            return (
                [m for m in obj if m["id"] == mid] if Path(path).name == "matches_743.json" else obj
            )

        sm.read_json = selected_read
        # The season prose renderer indexes season-wide goal/card Counter keys
        # that need not exist in one match. Replace prose only, never state logic.
        sm.render_markdown = lambda audit: "Scoped one-match calculation; see JSON audit.\n"
        sys.argv = ["build_match_state.py", "--dataset", str(dataset), "--out", str(state)]
        try:
            with redirect_stdout(io.StringIO()):
                sm.main()
        finally:
            sm.read_json, sm.render_markdown, sys.argv = old_read, old_render, old_argv
        state_rows = list(rows(state / "event_state.jsonl.gz"))
        self.compare_rows(
            "raw_state",
            state_rows,
            self.match_rows(self.base / "outputs/state_v0_1/event_state.jsonl.gz", mid),
            ["event_id"],
        )
        rm = self.mod("build_representation")
        primary, parents, chains = rm.segment(mid, events)
        confirmed = rm.backdated_starts(events, frozenset())
        headers = rm.isolated_headers(events, parents)
        alt, alt_parents, alt_chains = rm.segment(mid, events, headers, "header_context")
        assignments, standards = [], []
        for i, (e, ass) in enumerate(zip(events, primary)):
            row = {
                "match_id": mid,
                **ass,
                "index": e.get("index"),
                "period_id": e.get("periodId"),
                "squad_id": e.get("squadId"),
                "action_type": e.get("actionType"),
                "isolated_header_boundary_ambiguous": i in headers,
                "candidate_start_confirmed_by": events[confirmed[i]]["id"]
                if i in confirmed
                else None,
            }
            assignments.append(row)
            if e.get("actionType") in rm.HANDLING | rm.TOUCH | rm.RESTART:
                nxt = events[i + 1] if i + 1 < len(events) else None
                link = rm.candidate_row(mid, e, nxt) if e["actionType"] == "PASS" else None
                standards.append(rm.standard(e, mid, row, link, nxt, i in headers))
        for p in parents:
            p["boundary_ambiguous"] = any(events[i]["id"] in p["own_handling_ids"] for i in headers)
        alt_assignments = [
            {"match_id": mid, **a, "event_index": e.get("index")} for a, e in zip(alt, events)
        ]
        objects = {
            "event_assignment": assignments,
            "standard_action": standards,
            "parent_attack": parents,
            "local_chain": chains,
            "sensitivity_parent_attack": alt_parents,
            "sensitivity_event_assignment": alt_assignments,
        }
        for name, data in objects.items():
            save_rows(rep / (name + ".jsonl.gz"), data)
            self.compare_rows(
                "raw_" + name,
                data,
                self.match_rows(
                    self.base / "outputs/representation_v0_1" / (name + ".jsonl.gz"), mid
                ),
                [
                    "event_id"
                    if "assignment" in name or name == "standard_action"
                    else "chain_id"
                    if name == "local_chain"
                    else "parent_id"
                ],
            )
        am = self.mod("build_arrival_anchors")
        arrivals = {}
        primary_map = {r["event_id"]: r for r in assignments}
        for prefix, ars, prs in (
            ("", assignments, parents),
            ("sensitivity_", alt_assignments, alt_parents),
        ):
            anchors, pas, carry = am.build_match(mid, events, ars, prs, primary_map)
            for name, data in (
                ("arrival_anchor", anchors),
                ("parent_arrival", pas),
                ("carry_evidence", carry),
            ):
                save_rows(arrival / (prefix + name + ".jsonl.gz"), data)
                # Carry filename differs historically; compare the two analytic tables.
                if name != "carry_evidence":
                    self.compare_rows(
                        "raw_" + prefix + name,
                        data,
                        self.match_rows(
                            self.base / "outputs/arrival_v0_1" / (prefix + name + ".jsonl.gz"), mid
                        ),
                        ["anchor_id" if name == "arrival_anchor" else "parent_id"],
                    )
            arrivals[prefix] = (anchors, pas)
        save(
            arrival / "arrival_summary.json",
            {
                "passed": True,
                "scope": "single-match direct production build_match; every output row compared with frozen source; not the full-season arrival audit",
            },
        )
        jm = self.mod("build_analysis_joins")
        expected_season_gate = False
        try:
            with redirect_stdout(io.StringIO()):
                jm.run(work)
        except SystemExit as exc:
            # Production runner deliberately hard-codes 8,069 season shots.
            # Keep its failure visible; do not alter that audit to label it PASS.
            summary = read(join / "analysis_join_summary.json")
            expected_season_gate = (
                exc.code == 1
                and summary["totals"]["shots"]
                == summary["totals"]["unique_shots"]
                == sum(e["actionType"] == "SHOT" for e in events)
                and not summary["passed_accounting"]
            )
        self.check("single_match_season_gate_explicitly_not_applicable", expected_season_gate)
        joined = {}
        for name in (
            "state_at_anchor",
            "sensitivity_state_at_anchor",
            "shot_outcome",
            "parent_outcome",
            "sensitivity_parent_outcome",
        ):
            data = list(rows(join / (name + ".jsonl.gz")))
            joined[name] = data
            self.compare_rows(
                "raw_join_" + name,
                data,
                self.match_rows(
                    self.base / "outputs/analysis_join_v0_1" / (name + ".jsonl.gz"), mid
                ),
                [
                    "shot_id"
                    if name == "shot_outcome"
                    else "anchor_id"
                    if "state_at_anchor" in name
                    else "parent_id"
                ],
            )
        em, fm, tm = (
            self.mod("build_analytic_samples"),
            self.mod("build_behavior_features"),
            self.mod("build_behavior_tokens"),
        )
        cfg = read(self.bind(self.base / "configs/sample_policy_v1.json"))
        fcfg = read(self.bind(self.base / "configs/feature_dictionary_v1.json"))
        vocabulary = {
            r["token"]: r["token_id"]
            for r in read(self.bind(self.base / "configs/token_dictionary_v1.json"))["vocabulary"]
        }
        shots = {r["shot_id"]: r for r in joined["shot_outcome"]}
        standards_by_id = {r["event_id"]: r for r in standards}
        episodes, results, features, tokens, transactions = [], [], [], [], []
        for prefix, prs, ars, crs, variant, header in (
            ("", parents, assignments, chains, "primary", "primary"),
            (
                "sensitivity_",
                alt_parents,
                alt_assignments,
                alt_chains,
                "sensitivity",
                "header_context",
            ),
        ):
            anchors, pas = arrivals[prefix]
            pa_map = {r["parent_id"]: r for r in pas}
            anchors_by_parent = defaultdict(list)
            amap = {r["anchor_id"]: r for r in anchors}
            astates = {r["anchor_id"]: r for r in joined[prefix + "state_at_anchor"]}
            for a in anchors:
                anchors_by_parent[a["parent_id"]].append(a)
            for parent in prs:
                pa = pa_map[parent["parent_id"]]
                if pa["first_ft_anchor_id"] is None:
                    continue
                anchor = amap[pa["first_ft_anchor_id"]]
                ep, result = em.build_episode(
                    parent,
                    pa,
                    anchor,
                    astates[anchor["anchor_id"]],
                    anchors_by_parent[parent["parent_id"]],
                    {r["event_id"]: r for r in ars},
                    {r["chain_id"]: r for r in crs},
                    by_id,
                    shots,
                    "development",
                    variant,
                    header,
                    cfg,
                )
                episodes.append(ep)
                results.append(result)
                feature, _ = fm.build_episode(ep, by_id, standards_by_id, fcfg)
                features.append(feature)
                mapping = tm.episode_maps(ep)
                chain_ordinals, by_chain = Counter(), defaultdict(list)
                actions = sorted(
                    (standards_by_id[eid] for eid in ep["progression_event_ids"]),
                    key=lambda e: e["index"],
                )
                for ordinal, event in enumerate(actions, 1):
                    cid = mapping.get(event["event_id"])
                    chain_ordinals[cid] += 1
                    record = tm.token_record(
                        ep,
                        event,
                        mapping,
                        vocabulary,
                        ordinal,
                        chain_ordinals[cid] if cid else None,
                    )
                    tokens.append(record)
                    by_chain[cid].append(record)
                txs = [
                    tm.make_transaction(ep, ref, by_chain[ref["chain_id"]])
                    for ref in ep["local_chain_refs"]
                ]
                transactions.extend(txs or [tm.make_transaction(ep, None, [])])
        for name, data, keys in (
            ("episode_first_ft", episodes, ["episode_id"]),
            ("episode_result", results, ["episode_id"]),
            ("feature_table", features, ["episode_id"]),
            ("token_ledger", tokens, ["token_record_id"]),
            ("token_transactions", transactions, ["transaction_id"]),
        ):
            save_rows(work / "outputs/preprocessing_v1" / (name + ".jsonl.gz"), data)
            self.compare_rows(
                "raw_pre_" + name, data, self.match_rows(self.pre / (name + ".jsonl.gz"), mid), keys
            )
        transform = read(self.bind(self.pre / "feature_transform.json"))
        expected_matrix = {
            r["episode_id"]: r for r in self.match_rows(self.pre / "feature_matrix.jsonl.gz", mid)
        }
        matrix = []
        for f in features:
            if f["cluster_eligible"]:
                vector = self.frozen_transform(f, transform)
                self.check(
                    "raw_frozen_transform_equal",
                    equivalent(vector, expected_matrix[f["episode_id"]]["model_input"]),
                    f["episode_id"],
                )
                matrix.append({"episode_id": f["episode_id"], "model_input": vector})
        save_rows(work / "outputs/preprocessing_v1/replayed_frozen_matrix.jsonl.gz", matrix)
        # Compute all frozen matches on the raw-derived one-match transactions.
        pm = self.mod("apply_temporal_patterns_v1")
        old_pre = pm.PRE
        pm.PRE = work / "outputs/preprocessing_v1"
        mapping_rows = read(
            self.bind(self.base / "outputs/paired_mining_inputs_v1/fine_to_coarse_map.json")
        )["rows"]
        mapping = {r["fine_token_id"]: r["coarse_token_id"] for r in mapping_rows}
        words = {
            r["token_id"]: r["token"]
            for r in read(self.base / "configs/token_dictionary_v1.json")["vocabulary"]
        }
        try:
            _, txs, _ = pm.load_cohort([mid], "development", words, mapping)
        finally:
            pm.PRE = old_pre
        ep_map = {
            ep["episode_id"]: ep
            for ep in episodes
            if ep["header_variant"] == "primary" and ep["main_observation_eligible"]
        }
        om = self.mod("analyze_opportunity_state_v1")
        states = {r["event_id"]: r for r in state_rows}
        out_rows, support_rows = [], []
        registry = {r["pattern_id"]: r for r in self.registry}
        for p in self.registry:
            anchors, matched = {}, set()
            for tx in txs:
                if tx["header_variant"] != "primary" or not tx["common_eligible"]:
                    continue
                seq = tx["_fine" if p["representation"] == "fine6" else "_coarse"]
                if p["method"] == "apriori":
                    pos = pm.set_completion(seq, p["items"])
                    positions = [pos] if pos is not None else []
                else:
                    positions = pm.occurrence_positions(
                        seq, p["items"], tx["_ordinals"], tx["_ticks"], 1, 200000
                    )
                if positions:
                    matched.add(tx["transaction_id"])
                for pos in positions:
                    occ = pm.row_occurrence(
                        tx,
                        ep_map[tx["episode_id"]],
                        p,
                        pos,
                        "unordered" if p["method"] == "apriori" else "primary",
                    )
                    key = (occ["completion_raw_index"], tuple(occ["raw_index_tuple"]))
                    if occ["parent_id"] not in anchors or key < anchors[occ["parent_id"]][0]:
                        anchors[occ["parent_id"]] = (
                            key,
                            pm.anchor_context(occ, tx, ep_map[tx["episode_id"]], p),
                        )
            support_rows.append(
                {
                    "pattern_id": p["pattern_id"],
                    "chain_count": len(matched),
                    "matched_transaction_ids": sorted(matched),
                    "parent_count": len(anchors),
                }
            )
            for _, anchor in anchors.values():
                out_rows.append(
                    om.post_completion(
                        anchor,
                        ep_map[anchor["episode_id"]],
                        standards_by_id,
                        states,
                        shots,
                        arrivals[""][0],
                        registry,
                    )
                )
        expected_opportunity = [
            r
            for r in self.match_rows(
                self.base
                / "outputs/opportunity_state_v1/first_completion_opportunity_ledger.jsonl.gz",
                mid,
            )
            if r["split"] == "development"
        ]
        self.compare_rows(
            "raw_to_final_opportunity", out_rows, expected_opportunity, ["parent_id", "pattern_id"]
        )
        save_rows(self.out / "raw_match_final_opportunities.jsonl.gz", out_rows)
        save(self.out / "raw_match_all48_support.json", support_rows)
        self.stages["raw_match"] = {
            "match_id": mid,
            "selection": "first ID in frozen development order; no outcome selection",
            "raw_events": len(events),
            "raw_shots": len(shots),
            "primary_parents": len(parents),
            "primary_chains": len(chains),
            "primary_arrivals": len(ep_map),
            "both_header_episode_rows": len(episodes),
            "frozen_feature_vectors": len(matrix),
            "token_rows": len(tokens),
            "transactions": len(transactions),
            "all48_retained": len(support_rows),
            "final_parent_pattern_opportunity_rows": len(out_rows),
            "full_pipeline": "raw events + lineup + raw KPI -> state/representation/arrival -> joined shot/state -> episode -> behavior/token -> frozen transform + all48 matching -> final opportunity ledger",
            "season_only_gate": "original join runner correctly rejects one-match totals against its hard-coded 8,069 season shots; expected NOT_APPLICABLE recorded, all per-shot and analytic rows independently equal frozen saved match",
            "new_transform_or_dictionary_fit": False,
        }
        print("raw_match complete", flush=True)

    def mining(self):
        ap, ps = self.mod("run_apriori_development"), self.mod("run_prefixspan_development")
        paired = self.base / "outputs/paired_mining_inputs_v1"
        slots = list(rows(self.bind(paired / "common_action_slots.jsonl.gz")))
        self.check("development_common_denominator", len(slots) == 16759)
        output = []
        for representation in ("fine6", "coarse4"):
            transactions = [
                r["items"]
                for r in rows(self.bind(paired / representation / "apriori_transactions.jsonl.gz"))
            ]
            sequences = [
                r["sequence"]
                for r in rows(self.bind(paired / representation / "prefixspan_sequences.jsonl.gz"))
            ]
            universe = sorted(set().union(*(set(t) for t in transactions)))
            result = ap.apriori(ap.vertical(transactions, universe), 84, 4, 250000)
            self.check("apriori_complete", result["status"] == "complete", representation)
            expected = {
                tuple(r["items"]): r
                for r in rows(
                    self.bind(
                        self.base
                        / "outputs/sequence_development_v1/apriori"
                        / representation
                        / "s005/itemsets.jsonl.gz"
                    )
                )
            }
            self.check(
                "apriori_candidate_keys_equal",
                set(result["patterns"]) == set(expected),
                representation,
            )
            for pattern, bits in result["patterns"].items():
                self.check(
                    "apriori_support_set_equal",
                    ap.indices(bits) == expected[pattern]["matched_chain_indices"],
                    representation + ":" + str(pattern),
                )
            generated, _, state = ps.enumerate_prefixes(sequences, 84, 4, 250000)
            expected_ps = {
                tuple(r["items"]): r
                for r in rows(
                    self.bind(
                        self.base
                        / "outputs/sequence_development_v1/prefixspan"
                        / representation
                        / "s005/patterns.jsonl.gz"
                    )
                )
            }
            self.check("prefixspan_generation_complete", state["result_complete"], representation)
            self.check(
                "prefixspan_candidate_keys_equal",
                {p for p, _ in generated} == set(expected_ps),
                representation,
            )
            bounded_counts = Counter()
            for pattern, indices in generated:
                self.check(
                    "prefixspan_unconstrained_set_equal",
                    indices == expected_ps[pattern]["matched_chain_indices"],
                    representation + ":" + str(pattern),
                )
                for constraint, (gap, span) in ps.CONSTRAINTS.items():
                    actual = [
                        i
                        for i in indices
                        if ps.bounded_occurrences(
                            sequences[i],
                            pattern,
                            slots[i]["original_chain_action_ordinals"],
                            slots[i]["period_elapsed_ticks"],
                            gap,
                            span,
                        )
                    ]
                    self.check(
                        "prefixspan_bounded_set_equal",
                        actual
                        == expected_ps[pattern]["bounded"][constraint]["matched_chain_indices"],
                        representation + ":" + constraint + ":" + str(pattern),
                    )
                    bounded_counts[constraint] += len(actual) >= 84
            output.append(
                {
                    "representation": representation,
                    "denominator": len(sequences),
                    "threshold": 0.005,
                    "minimum": 84,
                    "apriori_all_itemsets": len(result["patterns"]),
                    "prefixspan_all_unconstrained_candidates": len(generated),
                    "prefixspan_frequent_bounded_counts": dict(bounded_counts),
                    "supports_compared_as_exact_chain_index_sets": True,
                }
            )
            print("mining complete " + representation, flush=True)
        self.stages["mining"] = {
            "cells": output,
            "scope": "complete enumeration at previously selected s005 on all 16,759 development common chains, both representations; all three existing bounded constraints; no threshold/model/pattern reselection; no 199 shuffles rerun",
        }
        save(self.out / "mining_recalculation.json", self.stages["mining"])

    def kmeans(self):
        import numpy as np
        from sklearn.cluster import KMeans
        from sklearn.metrics import adjusted_rand_score
        from threadpoolctl import threadpool_limits

        km = self.mod("run_kmeans_development")
        models = read(self.bind(self.base / "outputs/kmeans_development_v1/reference_models.json"))
        protocol = read(self.bind(self.base / "configs/development_experiments_v1.json"))["kmeans"]
        ids = read(self.bind(self.base / "outputs/kmeans_development_v1/sample_ids.json"))
        all_matrix = {
            r["episode_id"]: r for r in rows(self.bind(self.pre / "feature_matrix.jsonl.gz"))
        }
        matrix = {eid: r for eid, r in all_matrix.items() if km.development(r)}
        x = np.asarray([matrix[eid]["model_input"] for eid in ids], dtype=float)
        self.check("kmeans_full_fit_shape", x.shape == (14317, 36))
        frozen = models["full36:k2"]
        with threadpool_limits(limits=1):
            estimator = KMeans(
                n_clusters=2,
                init=protocol["init"],
                n_init=protocol["n_init"],
                max_iter=protocol["max_iter"],
                tol=protocol["tol"],
                random_state=frozen["seed"],
                algorithm="lloyd",
            )
            labels = estimator.fit_predict(x)
        centers = np.asarray(frozen["centers"])
        self.check(
            "single_fixed_fit_centers_equal",
            np.allclose(estimator.cluster_centers_, centers, rtol=1e-10, atol=1e-10),
        )
        expected_record = next(
            r
            for r in read(
                self.bind(self.base / "outputs/kmeans_development_v1/candidate_results.json")
            )
            if r["branch"] == "full36" and r["k"] == 2 and r["seed"] == frozen["seed"]
        )
        self.check(
            "single_fixed_fit_inertia_equal",
            math.isclose(
                estimator.inertia_, expected_record["inertia"], rel_tol=1e-10, abs_tol=1e-8
            ),
        )
        self.check(
            "single_fixed_fit_cluster_counts_equal",
            np.bincount(labels).tolist() == expected_record["cluster_counts"],
        )
        transform = read(self.bind(self.pre / "feature_transform.json"))
        assignments = {
            r["episode_id"]: r
            for r in rows(
                self.bind(
                    self.base
                    / "outputs/temporal_recheck_v1/cluster/cluster_assignments_validation.jsonl.gz"
                )
            )
            if r["header_variant"] == "primary" and r["main_observation_eligible"]
        }
        fs = [
            r
            for r in rows(self.bind(self.pre / "feature_table.jsonl.gz"))
            if r["header_variant"] == "primary"
            and r["split"] == "validation"
            and r["main_observation_eligible"]
        ]
        fit_fs = [r for r in fs if r["cluster_eligible"]]
        xx = np.asarray([self.frozen_transform(r, transform) for r in fit_fs])
        for f, vector in zip(fit_fs, xx):
            self.check(
                "all90_frozen_transform_values_equal",
                np.allclose(vector, all_matrix[f["episode_id"]]["model_input"], rtol=0, atol=1e-14),
                f["episode_id"],
            )
        replay = self.mod("apply_temporal_clusters_v1")
        branches = {}
        for key, field in (
            ("full36:k2", "cluster_label"),
            ("full36:k7", "cluster_label_k7_diagnostic"),
            ("without_scale34:k2", "without_scale34_k2_label"),
            ("scale_only2:k2", "scale_only2_k2_label"),
        ):
            prediction = replay.predict(xx, models[key])
            actual = prediction[0] if isinstance(prediction, tuple) else prediction
            expected = np.asarray([assignments[r["episode_id"]][field] for r in fit_fs])
            self.check(
                "all90_frozen_cluster_predictions_equal", np.array_equal(actual, expected), key
            )
            branches[key] = {
                "n": len(expected),
                "counts": np.bincount(expected).tolist(),
                "ari_against_saved": float(adjusted_rand_score(actual, expected)),
            }
        self.check(
            "all90_null_assignment_preserved",
            len(fs) == len(assignments) == 6836
            and all(
                assignments[r["episode_id"]]["cluster_label"] is None
                for r in fs
                if not r["cluster_eligible"]
            ),
        )
        self.stages["kmeans"] = {
            "development_refit": {
                "rows": len(x),
                "dimensions": 36,
                "k": 2,
                "seed": frozen["seed"],
                "n_init": protocol["n_init"],
                "inertia": float(estimator.inertia_),
                "iterations": int(estimator.n_iter_),
                "cluster_counts": np.bincount(labels).tolist(),
                "maximum_centroid_absolute_difference": float(
                    np.abs(estimator.cluster_centers_ - centers).max()
                ),
                "scope": "one fixed previously selected fit; no 105-fit search or 200 bootstrap refits",
            },
            "validation_frozen_application": branches,
            "main_arrivals": len(fs),
            "unassigned_null": len(fs) - len(fit_fs),
        }
        save(self.out / "kmeans_recalculation.json", self.stages["kmeans"])
        print("kmeans complete", flush=True)

    def temporal(self):
        pm = self.mod("apply_temporal_patterns_v1")
        words = {
            r["token_id"]: r["token"]
            for r in read(self.bind(self.base / "configs/token_dictionary_v1.json"))["vocabulary"]
        }
        mapping = {
            r["fine_token_id"]: r["coarse_token_id"]
            for r in read(
                self.bind(self.base / "outputs/paired_mining_inputs_v1/fine_to_coarse_map.json")
            )["rows"]
        }
        mids = self.split["validation"]["match_ids"]
        self.bind(self.pre / "episode_first_ft.jsonl.gz")
        self.bind(self.pre / "token_transactions.jsonl.gz")
        self.bind(self.pre / "token_ledger.jsonl.gz")
        eps, txs, _ = pm.load_cohort(mids, "validation", words, mapping)
        expected_rows = [
            r
            for r in rows(
                self.bind(
                    self.base
                    / "outputs/temporal_recheck_v1/patterns/all48_support_comparisons.jsonl.gz"
                )
            )
            if r["header_variant"] == "primary"
        ]
        expected = {r["pattern_id"]: r for r in expected_rows}
        expected_sets = {
            r["pattern_id"]: r
            for r in rows(
                self.bind(
                    self.base
                    / "outputs/temporal_recheck_v1/patterns/all48_matched_chain_sets.jsonl.gz"
                )
            )
            if r["header_variant"] == "primary"
        }
        results = []
        main_txs = [
            t
            for t in txs
            if t["header_variant"] == "primary"
            and t["main_observation_eligible"]
            and t["common_eligible"]
        ]
        self.check(
            "all90_fixed_pattern_denominator",
            len(main_txs) == 6911 and len({t["match_id"] for t in main_txs}) == 90,
        )
        for p in self.registry:
            summary = {"pattern_id": p["pattern_id"], "constraints": {}}
            for constraint, bounds in (
                ([("unordered", None)]) if p["method"] == "apriori" else pm.CONSTRAINTS.items()
            ):
                matched = []
                for tx in main_txs:
                    seq = tx["_fine" if p["representation"] == "fine6" else "_coarse"]
                    okay = (
                        pm.set_completion(seq, p["items"]) is not None
                        if bounds is None
                        else bool(
                            pm.occurrence_positions(
                                seq, p["items"], tx["_ordinals"], tx["_ticks"], *bounds
                            )
                        )
                    )
                    if okay:
                        matched.append(tx)
                actual = {
                    "chain_count": len(matched),
                    "parent_count": len({t["parent_id"] for t in matched}),
                    "match_count": len({t["match_id"] for t in matched}),
                }
                e = expected[p["pattern_id"]]["validation_metrics"][constraint]
                self.check(
                    "all90_fixed_pattern_counts_equal",
                    actual == {k: e[k] for k in actual},
                    p["pattern_id"] + ":" + constraint,
                )
                self.check(
                    "all90_fixed_pattern_chain_sets_equal",
                    {t["transaction_id"] for t in matched}
                    == set(
                        expected_sets[p["pattern_id"]]["matched_transaction_ids_by_constraint"][
                            constraint
                        ]
                    ),
                    p["pattern_id"] + ":" + constraint,
                )
                summary["constraints"][constraint] = actual
            results.append(summary)
        all_main = [
            t for t in txs if t["header_variant"] == "primary" and t["main_observation_eligible"]
        ]
        oov = {
            "all_action_slots": sum(len(t["_records"]) for t in all_main),
            "barrier_slots": sum(r["is_barrier"] for t in all_main for r in t["_records"]),
            "out_of_vocabulary_slots": sum(
                "OUT_OF_DEVELOPMENT_VOCABULARY" in r["barrier_reasons"]
                for t in all_main
                for r in t["_records"]
            ),
        }
        expected_oov = next(
            r
            for r in read(
                self.bind(self.base / "outputs/temporal_recheck_v1/patterns/OOV_summary.json")
            )["rows"]
            if r["header_variant"] == "primary" and r["main_observation_eligible"]
        )
        self.check("all90_OOV_barriers_preserved", oov == {k: expected_oov[k] for k in oov})
        self.stages["temporal_patterns"] = {
            "matches": 90,
            "common_chains": len(main_txs),
            "patterns": len(results),
            "header": "primary",
            "all_existing_match_constraints": True,
            "no_fit_no_added_words_no_winner_filter": True,
            "exact_chain_sets_compared": True,
            "OOV": oov,
            "support_parent_match_counts": results,
        }
        save(self.out / "all90_all48_recalculation.json", self.stages["temporal_patterns"])
        print("temporal patterns complete", flush=True)

    def compare_stream(self, name, actual, expected):
        self.bind(expected)
        sentinel = object()
        count = 0
        for index, (a, b) in enumerate(
            itertools.zip_longest(rows(actual), rows(expected), fillvalue=sentinel), 1
        ):
            self.check(
                name + ":row_equal",
                a is not sentinel and b is not sentinel and equivalent(a, b),
                index,
            )
            count += 1
        return count

    def closure(self):
        """Actually rerun both new descriptive supplements, fully and isolated."""
        import numpy as np

        output = {}
        for label, module_name, directory, option in (
            (
                "team_usage_stability",
                "analyze_team_usage_stability_v1",
                "team_usage_stability_v1",
                "--output",
            ),
            ("depth_followup", "analyze_depth_followup_v1", "depth_followup_v1", "--out"),
        ):
            module = self.mod(module_name)
            original = self.base / "outputs" / directory
            generated = self.out / "scratch" / directory
            generated.mkdir(parents=True, exist_ok=True)
            for p in original.glob("*.json"):
                if p.name == "analysis_protocol.json" or "_spec" in p.name:
                    self.bind(p)
                    shutil.copyfile(p, generated / p.name)
            # Only redirect new report/output destinations. Calculations still
            # read every frozen original row and execute the production module.
            old_argv = sys.argv
            old_report = getattr(module, "REPORT", None)
            if old_report is not None:
                module.REPORT = generated / "scoped_generated_report.html"
            sys.argv = [module_name + ".py", option, str(generated)]
            log = io.StringIO()
            try:
                with redirect_stdout(log):
                    module.main()
            finally:
                sys.argv = old_argv
                if old_report is not None:
                    module.REPORT = old_report
            (generated / "execution_stdout.txt").write_text(log.getvalue(), encoding="utf-8")
            comparisons = []
            for p in sorted(generated.iterdir()):
                expected = original / p.name
                if not expected.is_file():
                    continue
                if p.name.endswith(".jsonl.gz"):
                    n = self.compare_stream(label + ":" + p.name, p, expected)
                    comparisons.append(
                        {
                            "file": p.name,
                            "records": n,
                            "comparison": "every regenerated JSON record",
                        }
                    )
                elif p.suffix == ".csv":
                    self.bind(expected)
                    with (
                        p.open(encoding="utf-8-sig", newline="") as fa,
                        expected.open(encoding="utf-8-sig", newline="") as fb,
                    ):
                        aa, bb = list(csv.DictReader(fa)), list(csv.DictReader(fb))

                    def typed(value):
                        try:
                            return json.loads(value)
                        except (ValueError, TypeError):
                            return value

                    continuous_columns = {
                        "reference_coverage",
                        "difference_percentage_points",
                        "ordinary_valid_fraction",
                        "ordinary_percentile_ci95_pp",
                        "ordinary_conditional_valid_q025_q975_pp",
                        "positive_weight_sensitivity_range95_pp",
                        "leave_one_out_difference_min_max_pp",
                        "leave_one_out_max_abs_change_pp",
                        "unique_later_nonpenalty_xg_sum",
                        "conditional_nonpenalty_xg_mean",
                        "nonpenalty_xg_sum",
                        "xg_pre_shot",
                        "conditional_xg_mean",
                    }
                    same = len(aa) == len(bb)
                    for ar, br in zip(aa, bb):
                        same = (
                            same
                            and ar.keys() == br.keys()
                            and all(
                                equivalent(typed(ar[k]), typed(br[k]))
                                if k in continuous_columns
                                else ar[k] == br[k]
                                for k in ar
                            )
                        )
                    self.check(label + ":csv_equal", same, p.name)
                    comparisons.append(
                        {
                            "file": p.name,
                            "records": len(aa),
                            "comparison": "complete generated CSV; only listed continuous columns tolerance1e-12; ID/count/category/other columns exact",
                            "continuous_columns_tolerance": sorted(set(aa[0]) & continuous_columns)
                            if aa
                            else [],
                        }
                    )
                elif p.name in {"analysis_summary.json", "support_retention_by_team_cohort.json"}:
                    self.bind(expected)
                    actual_summary, saved_summary = read(p), read(expected)
                    # Summary tables may be lists; only dictionaries carry source fingerprints.
                    fingerprints = {"code_sha256", "script_sha256"}
                    if isinstance(actual_summary, dict):
                        for key in fingerprints & actual_summary.keys():
                            self.check(
                                label + ":current_executable_fingerprint",
                                actual_summary[key] == digest(Path(module.__file__)),
                                key,
                            )
                        actual_values = {
                            k: v for k, v in actual_summary.items() if k not in fingerprints
                        }
                        saved_values = {
                            k: v for k, v in saved_summary.items() if k not in fingerprints
                        }
                    else:
                        actual_values, saved_values = actual_summary, saved_summary
                    self.check(
                        label + ":summary_equal", equivalent(actual_values, saved_values), p.name
                    )
                    comparisons.append(
                        {"file": p.name, "comparison": "complete generated JSON summary"}
                    )
                elif p.suffix == ".npz":
                    self.bind(expected)
                    with np.load(p) as a, np.load(expected) as b:
                        self.check(
                            label + ":resampling_arrays_equal",
                            set(a.files) == set(b.files)
                            and all(np.array_equal(a[k], b[k]) for k in a.files),
                            p.name,
                        )
                    comparisons.append(
                        {"file": p.name, "comparison": "all generated resampling arrays"}
                    )
            summary = read(generated / "analysis_summary.json")
            self.check(label + ":production_completed", summary["status"] == "PASS")
            expected_tables = {
                p.name
                for p in original.iterdir()
                if p.is_file() and (p.suffix == ".csv" or p.name.endswith(".jsonl.gz"))
            }
            generated_tables = {
                p.name
                for p in generated.iterdir()
                if p.is_file() and (p.suffix == ".csv" or p.name.endswith(".jsonl.gz"))
            }
            self.check(
                label + ":all_saved_analytic_tables_recreated",
                expected_tables <= generated_tables,
                sorted(expected_tables - generated_tables),
            )
            if label == "team_usage_stability":
                self.check("closure_all3456_team_cells", summary["rows"] == 3456)
            else:
                self.check(
                    "closure_all24_depth_patterns",
                    len(
                        {
                            r["alias"]
                            for r in rows(generated / "all24_anchor_followup_ledger.jsonl.gz")
                        }
                    )
                    == 24,
                )
            output[label] = {
                "source_module": str(Path(module.__file__).relative_to(self.group)),
                "scope": "complete supplement production recalculation with original fixed inputs and seeds; output/report redirected to scratch",
                "all_saved_analytic_tables_recreated": sorted(expected_tables),
                "comparisons": comparisons,
                "summary": summary,
            }
            print("closure complete " + label, flush=True)
        self.stages["closure_supplements"] = output
        save(self.out / "closure_recalculation.json", output)

    def finish(self):
        unchanged = {p: digest(self.group / p) == h for p, h in self.inputs.items()}
        for p, same in unchanged.items():
            self.check("protected_inputs_unchanged", same, p)
        result = {
            "schema_version": "scoped_computation_reproduction_v1",
            "status": "PASS" if not self.errors else "FAIL",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "checks": dict(self.checks),
            "check_count": sum(self.checks.values()),
            "errors": self.errors,
            "stages": self.stages,
            "input_sha256_before": self.inputs,
            "inputs_unchanged_after": unchanged,
            "not_rerun": [
                "all306 raw-match preprocessing",
                "105-fit Kmeans model search",
                "200 model bootstrap refits",
                "199 shuffled-order discovery references",
                "full-season opportunity bootstrap and all team/state tables",
            ],
            "research_status": "calculation reproducibility of specified scopes only; no new scientific validation, tuning or replacement of original frozen outputs",
        }
        save(self.out / "acceptance.json", result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--out", type=Path, required=True, help="New output directory; must not already exist"
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=["raw", "mining", "kmeans", "temporal", "closure"],
        default=["raw", "mining", "kmeans", "temporal", "closure"],
    )
    parser.add_argument(
        "--keep-scratch",
        action="store_true",
        help="Retain one-match generated intermediates; otherwise remove only this run's scratch",
    )
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        parser.error("--out must be a new directory; existing output is never overwritten")
    if (args.group.resolve() / "IMPECT_Project_实施").is_relative_to(out) or out.is_relative_to(
        args.group.resolve() / "IMPECT_Project_实施"
    ):
        parser.error("--out may not contain or sit inside the protected original implementation")
    out.mkdir(parents=True)
    runner = Reproduction(args.group, out)
    started = time.monotonic()
    try:
        runner.environment()
        for stage in args.stages:
            getattr(
                runner,
                {
                    "raw": "raw_match",
                    "mining": "mining",
                    "kmeans": "kmeans",
                    "temporal": "temporal",
                    "closure": "closure",
                }[stage],
            )()
            save(
                out / "progress.json",
                {
                    "completed_stages": list(runner.stages),
                    "checks": dict(runner.checks),
                    "errors": runner.errors,
                },
            )
    except Exception:
        runner.check("execution_completed_without_exception", False, traceback.format_exc())
    result = runner.finish()
    result["elapsed_seconds"] = round(time.monotonic() - started, 3)
    save(out / "acceptance.json", result)
    if not args.keep_scratch:
        shutil.rmtree(out / "scratch", ignore_errors=True)
    print(
        json.dumps(
            {
                "status": result["status"],
                "checks": result["check_count"],
                "errors": len(result["errors"]),
                "elapsed_seconds": result["elapsed_seconds"],
                "out": str(out),
            },
            ensure_ascii=False,
        )
    )
    raise SystemExit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
