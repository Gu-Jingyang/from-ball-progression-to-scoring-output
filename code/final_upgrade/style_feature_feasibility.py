# Resolve portable paths before importing local analysis modules.
# ruff: noqa: E402
#!/usr/bin/env python3
"""Audit relational and spatial descriptors using only the 216 development matches."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import itertools
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

GROUP = Path(__file__).resolve().parents[2]
RUN = GROUP / "code/runtime"
BASE = RUN / "Group/IMPECT_Project_实施"
DATA = RUN / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data"
STYLE = RUN / "output/football_value_redesign_2026-11-26/style_preshot_v2"
OUT = GROUP / "results/final_upgrade/style_feasibility"
# Reuse the established independent verifier of the source PASS -> next contact contract.
sys.dont_write_bytecode = True
sys.path.insert(0, str(BASE / "src"))
from audit_pass_coverage_by_action import replay_status, TEAM_RECEPTION

OPEN_PHASES = {"IN_POSSESSION", "ATTACKING_TRANSITION", "SECOND_BALL"}
FLANKS = {"LEFT_WING", "RIGHT_WING"}
MIN_EDGES = 10
MIN_REPEAT_SENDERS = 2
MIN_OUTGOING = 3
MIN_WINDOW_STRICT = 20
MAX_CHAIN_TIME = 3.0
MAX_SHORT_DISTANCE = 15.0
MIN_SWITCH_DISTANCE_Y = 30.0


def load(path):
    return json.loads(path.read_bytes())


def stream(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        yield from map(json.loads, source)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    low = math.floor((len(values) - 1) * fraction)
    high = math.ceil((len(values) - 1) * fraction)
    if low == high:
        return values[low]
    return values[low] + (values[high] - values[low]) * ((len(values) - 1) * fraction - low)


def entropy(counts):
    total = sum(counts)
    return -math.fsum((c / total) * math.log2(c / total) for c in counts if c)


def directed_network(edges):
    """Unweighted Fagiolo node-average on defined nodes + event-weighted conditional receiver entropy."""
    out_neighbors, in_neighbors, receivers = (
        defaultdict(set),
        defaultdict(set),
        defaultdict(Counter),
    )
    for (sender, receiver), occurrences in edges.items():
        assert sender != receiver and occurrences > 0
        out_neighbors[sender].add(receiver)
        in_neighbors[receiver].add(sender)
        receivers[sender][receiver] += occurrences
    nodes = set(out_neighbors) | set(in_neighbors)
    n = sum(edges.values())
    coefficients = []
    for i in nodes:
        oi, ii = out_neighbors.get(i, set()), in_neighbors.get(i, set())
        degree = len(oi) + len(ii)
        denom = degree * (degree - 1) - 2 * len(oi & ii)
        if not denom:
            continue
        sm3_half = 0
        for j, k in itertools.combinations(oi | ii, 2):
            sij = int(j in oi) + int(j in ii)
            sik = int(k in oi) + int(k in ii)
            sjk = int(k in out_neighbors.get(j, ())) + int(j in out_neighbors.get(k, ()))
            sm3_half += sij * sik * sjk
        coefficients.append(sm3_half / denom)
    qualified = [r for r in receivers.values() if sum(r.values()) >= MIN_OUTGOING]
    repeat_n = sum(sum(r.values()) for r in qualified)
    h = (
        math.fsum(entropy(r.values()) * sum(r.values()) for r in qualified) / repeat_n
        if n >= MIN_EDGES and len(qualified) >= MIN_REPEAT_SENDERS
        else None
    )
    cc = statistics.mean(coefficients) if coefficients else None
    assert cc is None or 0 <= cc <= 1
    return {
        "strict_edges": n,
        "nodes": len(nodes),
        "distinct_directed_edges": len(edges),
        "cc_defined_nodes": len(coefficients),
        "directed_cc": cc,
        "triangle_observed": int(any(c > 0 for c in coefficients)),
        "senders_ge3_strict": len(qualified),
        "entropy_strict_edges_used": repeat_n,
        "receiver_entropy_bits": h,
    }


def network_check():
    assert directed_network(Counter({(1, 2): 1, (2, 3): 1}))["directed_cc"] == 0
    assert directed_network(Counter({(1, 2): 1, (2, 1): 1}))["directed_cc"] is None
    cycle = {(1, 2): 1, (2, 3): 1, (3, 1): 1}
    assert directed_network(cycle)["directed_cc"] == 0.5
    bidirectional = {**cycle, **{(b, a): 1 for a, b in cycle}}
    assert directed_network(bidirectional)["directed_cc"] == 1
    regular = {(i, j): 3 for i, j in bidirectional}
    assert directed_network(regular)["receiver_entropy_bits"] == 1


def read_episodes(dev):
    assignments = {
        r["episode_id"]: r
        for r in stream(STYLE / "episode_assignments.jsonl.gz")
        if r["match_id"] in dev
    }
    by_match = defaultdict(list)
    for eid, r in assignments.items():
        assert r["split"] == "development"
        by_match[r["match_id"]].append(eid)
    slots = defaultdict(list)
    for r in stream(BASE / "outputs/preprocessing_v1/behavior_action_ledger.jsonl.gz"):
        if r["match_id"] not in dev or r["header_variant"] != "primary":
            continue
        eid = r["episode_id"]
        if eid not in assignments:
            continue
        cutoff = assignments[eid]["first_shot_index"]
        if cutoff is not None and r["index"] >= cutoff:
            continue
        link = r["pass_contact_link"] or {}
        same_chain = bool(
            r["linked_contact_in_episode_window"] and r["linked_contact_in_same_local_chain"]
        )
        slots[eid].append(
            (r["index"], r["event_id"], r["chain_id"], link.get("status"), same_chain)
        )
    return assignments, by_match, slots


def span(values):
    return max(values) - min(values) if len(values) >= 2 else None


def episode_metrics(meta, slots, events, status, examples):
    edges_by_chain = defaultdict(Counter)
    xs, ys = [], []
    seen_passes, strict_passes, short_passes, unknown, opponent, regain, out_of_chain = (
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    switch_attempts, confirmed_switches, switch_observable = 0, 0, 0
    linked_pairs, linked_short_pairs, fast_short_pairs, longest_run, current_run = 0, 0, 0, 0, 0
    combined = Counter()
    previous = None
    last_idx = -1
    for idx, event_id, chain, prior_status, same_chain in slots:
        e = events[idx]
        assert e["id"] == event_id and idx > last_idx and e["squadId"] == meta["squad_id"]
        last_idx = idx
        for loc in ("start", "end"):
            xy = (e.get(loc) or {}).get("adjCoordinates") or {}
            if xy.get("x") is not None and xy.get("y") is not None:
                xs.append(xy["x"])
                ys.append(xy["y"])
        if e["actionType"] != "PASS":
            previous = None
            current_run = 0
            continue
        seen_passes += 1
        assert prior_status == status[idx]
        unknown += status[idx].startswith(("UNKNOWN", "CONFLICT"))
        opponent += status[idx].startswith("VERIFIED_OPPONENT")
        regain += status[idx] == "VERIFIED_TEAMMATE_CONTACT_REGAIN_NOT_RECEPTION"
        strict = status[idx] == TEAM_RECEPTION
        strict_passes += strict
        if strict and (not same_chain or chain is None):
            out_of_chain += 1
        start = e["start"] or {}
        end = e["end"] or {}
        sy = (start.get("adjCoordinates") or {}).get("y")
        ey = (end.get("adjCoordinates") or {}).get("y")
        switch_obs = sy is not None and ey is not None and start.get("lane") and end.get("lane")
        switch_observable += bool(switch_obs)
        is_switch = bool(
            switch_obs
            and {start["lane"], end["lane"]} == FLANKS
            and abs(ey - sy) >= MIN_SWITCH_DISTANCE_Y
        )
        switch_attempts += is_switch
        if not strict or not same_chain or chain is None:
            previous = None
            current_run = 0
            continue
        rec = events[idx + 1]
        assert (
            rec["actionType"] == "RECEPTION"
            and rec["player"]["id"] == e["pass"]["receiver"]["playerId"]
        )
        assert meta["first_shot_index"] is None or rec["index"] < meta["first_shot_index"]
        sender, receiver = e["player"]["id"], rec["player"]["id"]
        edges_by_chain[chain][sender, receiver] += 1
        combined[sender, receiver] += 1
        confirmed_switches += is_switch
        distance = (e["pass"] or {}).get("distance")
        short = (
            e["action"] == "LOW_PASS"
            and distance is not None
            and 0 <= distance <= MAX_SHORT_DISTANCE
        )
        short_passes += short
        if (
            previous
            and previous["chain"] == chain
            and previous["index"] + 2 == idx
            and previous["receiver"] == sender
        ):
            linked_pairs += 1
            # Compare source time stamps, not inferred physical control latency.
            delay = e["gameTime"]["gameTimeInSec"] - previous["receive_time"]
            assert delay >= 0
            if previous["short"] and short:
                linked_short_pairs += 1
                if round(delay, 6) <= MAX_CHAIN_TIME:
                    fast_short_pairs += 1
                    current_run = max(1, current_run) + 1
                    if len(examples["quick_chain"]) < 3:
                        examples["quick_chain"].append(
                            {
                                "match_id": meta["match_id"],
                                "episode_id": meta["episode_id"],
                                "event_ids": [
                                    previous["pass_id"],
                                    previous["receipt_id"],
                                    event_id,
                                    rec["id"],
                                ],
                                "wait_seconds": round(delay, 6),
                                "player_ids": [previous["sender"], sender, receiver],
                            }
                        )
                else:
                    current_run = 1
            else:
                current_run = int(short)
        else:
            current_run = int(short)
        longest_run = max(current_run, longest_run)
        previous = {
            "chain": chain,
            "index": idx,
            "pass_id": event_id,
            "receipt_id": rec["id"],
            "sender": sender,
            "receiver": receiver,
            "receive_time": rec["gameTime"]["gameTimeInSec"],
            "short": short,
        }
    assert (
        len(slots) == meta["action_count"]
        and seen_passes == strict_passes + unknown + opponent + regain
    )
    network = directed_network(combined)
    assert network["strict_edges"] == strict_passes - out_of_chain
    supported = [directed_network(edges) for edges in edges_by_chain.values()]
    return {
        "episode_id": meta["episode_id"],
        "match_id": meta["match_id"],
        "squad_id": meta["squad_id"],
        "k3": meta["cluster_label"],
        "status": meta["status"],
        "actions": len(slots),
        "passes": seen_passes,
        "all_strict_passes": strict_passes,
        "strict_outside_same_chain_window": out_of_chain,
        "receiver_unknown_or_conflict": unknown,
        "observed_opponent": opponent,
        "observed_teammate_regain": regain,
        **network,
        "triangle_in_single_chain": int(any(c["triangle_observed"] for c in supported)),
        "strict_short_ground_passes": short_passes,
        "consecutive_strict_pass_pairs": linked_pairs,
        "consecutive_strict_short_pairs": linked_short_pairs,
        "rapid_short_pairs": fast_short_pairs,
        "longest_witnessed_rapid_short_run": longest_run or None,
        "switch_observable_passes": switch_observable,
        "opposite_wing_30m_attempts": switch_attempts,
        "strict_same_chain_switches": confirmed_switches,
        "event_width_range_m": span(ys),
        "event_depth_range_m": span(xs),
    }


def inspect_schema(events, fields, list_fields):
    # Compute observed field types on all development records, including null and rare shot fields.
    # A non-null list, regardless of its field name, is recorded as a potential collection.
    for e in events:
        fields["event"].update(e.keys())
        for k, value in e.items():
            if isinstance(value, list):
                list_fields[k] += 1
        for k in ("shot", "player", "formation", "opponent", "start", "end", "pass"):
            data = e.get(k)
            if isinstance(data, dict):
                fields[k].update(data.keys())
                for sub, val in data.items():
                    if isinstance(val, list):
                        list_fields[k + "." + sub] += 1
                    if isinstance(val, dict) and k in ("shot", "pass"):
                        fields[k + "." + sub].update(val.keys())
        for k in ("opponents", "pressure", "distanceToOpponent"):
            if e.get(k) is not None:
                fields["type." + k][type(e[k]).__name__] += 1


def regulated_time(e):
    return e["gameTime"]["gameTimeInSec"] - 10000 * (e["periodId"] - 1)


def whole_match_windows(mid, teams, events, status, action_cover):
    windows = {
        (s, h, i): {"edges": Counter(), "statuses": Counter(), "spilled": 0, "gap_seconds": 0.0}
        for s in teams
        for h in (1, 2)
        for i in range(3)
    }
    for e in events:
        per, t = e["periodId"], regulated_time(e)
        assert per in (1, 2) and t >= 0
        if e["actionType"] == "NO_VIDEO":
            end = t + e["duration"]
            for i in range(3):
                gap = max(0.0, min(end, (i + 1) * 900) - max(t, i * 900))
                for s in teams:
                    windows[s, per, i]["gap_seconds"] += gap
        if e["actionType"] != "PASS" or e["phase"] not in OPEN_PHASES or t >= 2700:
            continue
        s, i = e["squadId"], int(t // 900)
        w = windows[s, per, i]
        flag = status[e["index"]]
        w["statuses"][flag] += 1
        action_cover[e["action"]][flag] += 1
        if flag == TEAM_RECEPTION:
            rec = events[e["index"] + 1]
            if regulated_time(rec) >= (i + 1) * 900:
                w["spilled"] += 1
                continue
            w["edges"][e["player"]["id"], rec["player"]["id"]] += 1
    result = []
    for (s, h, i), w in windows.items():
        n = sum(w["statuses"].values())
        network = directed_network(w["edges"])
        assert network["strict_edges"] + w["spilled"] == w["statuses"][TEAM_RECEPTION]
        result.append(
            {
                "match_id": mid,
                "squad_id": s,
                "period": h,
                "start_minute_in_half": 15 * i,
                "attempted_open_phase_passes": n,
                "strict_receipts_across_window_end": w["spilled"],
                "unknown_or_conflict": sum(
                    count
                    for st, count in w["statuses"].items()
                    if st.startswith(("UNKNOWN", "CONFLICT"))
                ),
                "gap_seconds": round(w["gap_seconds"], 6),
                **network,
            }
        )
    return result


def metrics(rows):
    n = len(rows)

    def count(prop):
        return sum(prop(r) for r in rows)

    def med(prop):
        vals = [r[prop] for r in rows if r[prop] is not None]
        return statistics.median(vals) if vals else None

    d = {
        "n": n,
        "strict_ge2": count(lambda r: r["strict_edges"] >= 2),
        "strict_ge3": count(lambda r: r["strict_edges"] >= 3),
        "cc_defined": count(lambda r: r["directed_cc"] is not None),
        "with_triangle": count(lambda r: r["triangle_observed"]),
        "entropy_eligible": count(lambda r: r["receiver_entropy_bits"] is not None),
        "strict_ge20": count(lambda r: r["strict_edges"] >= MIN_WINDOW_STRICT),
        "median_strict": med("strict_edges"),
        "median_nodes": med("nodes"),
        "median_directed_cc_if_defined": med("directed_cc"),
        "median_entropy_if_eligible": med("receiver_entropy_bits"),
    }
    if n and "passes" in rows[0]:
        for key in (
            "passes",
            "all_strict_passes",
            "receiver_unknown_or_conflict",
            "observed_opponent",
            "observed_teammate_regain",
            "strict_outside_same_chain_window",
            "strict_edges",
            "consecutive_strict_pass_pairs",
            "consecutive_strict_short_pairs",
            "rapid_short_pairs",
            "strict_short_ground_passes",
            "opposite_wing_30m_attempts",
            "strict_same_chain_switches",
            "switch_observable_passes",
        ):
            d["total_" + key] = sum(r[key] for r in rows)
        d.update(
            {
                "episodes_with_triangle_within_one_chain": count(
                    lambda r: r["triangle_in_single_chain"]
                ),
                "episodes_with_fast_short_pair": count(lambda r: r["rapid_short_pairs"] > 0),
                "episodes_with_switch_attempt": count(
                    lambda r: r["opposite_wing_30m_attempts"] > 0
                ),
                "median_ball_path_event_width_m": med("event_width_range_m"),
                "median_ball_path_event_depth_m": med("event_depth_range_m"),
            }
        )
    return d


def csv_output(path, rows):
    with path.open("wb") as binary:
        with gzip.GzipFile(filename="", mode="wb", fileobj=binary, mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    network_check()
    split = load(BASE / "configs/match_split_v1.json")
    dev = set(split["development"]["match_ids"])
    assert len(dev) == 216 and dev.isdisjoint(split["validation"]["match_ids"])
    fixtures = {
        r["id"]: [r["homeSquadId"], r["awaySquadId"]]
        for r in load(DATA / "matches/matches_743.json")
        if r["id"] in dev
    }
    assignments, by_match, slots = read_episodes(dev)
    assert set(by_match) == set(fixtures) == dev
    episodes, windows, raw_digests = [], [], []
    schema, list_fields = defaultdict(Counter), Counter()
    action_cover, by_type = defaultdict(Counter), defaultdict(Counter)
    examples = {"quick_chain": []}
    n_raw = 0
    for mid in sorted(dev):
        raw = (DATA / f"events/events_{mid}.json").read_bytes()
        events = json.loads(raw)
        raw_digests.append((mid, hashlib.sha256(raw).hexdigest()))
        n_raw += len(events)
        inspect_schema(events, schema, list_fields)
        assert all(e["index"] == i for i, e in enumerate(events))
        status = {
            i: replay_status(e, events[i + 1] if i + 1 < len(events) else None)
            for i, e in enumerate(events)
            if e["actionType"] == "PASS"
        }
        for eid in by_match[mid]:
            meta = assignments[eid]
            for i, _, _, _, _ in slots[eid]:
                if events[i]["actionType"] == "PASS":
                    by_type[events[i]["action"]][status[i]] += 1
            episodes.append(episode_metrics(meta, slots[eid], events, status, examples))
        windows.extend(whole_match_windows(mid, fixtures[mid], events, status, action_cover))
    assert len(episodes) == len(assignments) == 16266 and len(windows) == 216 * 2 * 2 * 3
    assert len(
        {(r["match_id"], r["squad_id"], r["period"], r["start_minute_in_half"]) for r in windows}
    ) == len(windows)
    assigned = [r for r in episodes if r["k3"] is not None]
    assert len(assigned) == 9833
    episode_groups = {
        "all_development_arrivals": episodes,
        "assigned_k3": assigned,
        "unassigned": [r for r in episodes if r["k3"] is None],
    }
    for group in range(3):
        episode_groups[f"C{group}"] = [r for r in assigned if r["k3"] == group]
        episode_groups[f"C{group}_exact_four_actions"] = [
            r for r in assigned if r["k3"] == group and r["actions"] == 4
        ]

    def supply(d):
        return {
            action: {
                "passes": sum(c.values()),
                "strict_named_receptions": c[TEAM_RECEPTION],
                "strict_share": ratio(c[TEAM_RECEPTION], sum(c.values())),
                "by_status": dict(sorted(c.items())),
            }
            for action, c in sorted(d.items())
        }

    def wmask(min_edges, require_no_gap=False):
        return [
            r
            for r in windows
            if r["strict_edges"] >= min_edges and (not require_no_gap or r["gap_seconds"] == 0)
        ]

    window_groups = {
        "all": windows,
        "ge20": wmask(20),
        "ge30": wmask(30),
        "ge50": wmask(50),
        "ge20_no_recorded_gap": wmask(20, True),
    }
    window_output = {k: metrics(v) for k, v in window_groups.items()}
    for label, sampled in window_groups.items():
        window_output[label]["events_per_window_p10_p90"] = [
            percentile([r["strict_edges"] for r in sampled], q) for q in (0.1, 0.9)
        ]
    window_output["all"]["total_attempts"] = sum(r["attempted_open_phase_passes"] for r in windows)
    window_output["all"]["total_strict_within_window"] = sum(r["strict_edges"] for r in windows)
    window_output["all"]["total_strict_straddled"] = sum(
        r["strict_receipts_across_window_end"] for r in windows
    )
    window_output["all"]["with_any_recorded_video_gap"] = sum(r["gap_seconds"] > 0 for r in windows)
    window_output["all"]["gap_seconds_p50_p90"] = [
        percentile([r["gap_seconds"] for r in windows], q) for q in (0.5, 0.9)
    ]
    window_output["all"]["total_unknown_or_conflict"] = sum(
        r["unknown_or_conflict"] for r in windows
    )
    window_output["all"]["with_ge20_and_entropy_eligible"] = sum(
        r["receiver_entropy_bits"] is not None and r["strict_edges"] >= MIN_WINDOW_STRICT
        for r in windows
    )
    assert window_output["all"]["total_attempts"] == sum(
        sum(c.values()) for c in action_cover.values()
    )
    protocol = {
        "population": "Only raw matches listed in the frozen 216 development IDs were opened. Aggregated archived tables are filtered by their development match ID. The first-shot index only truncates the historical K3 process. No outcome magnitude or later-period number is an input to feature design.",
        "episode": "One primary main eligible first-final-third arrival. Only PASS/DRIBBLE starts strictly before first shot. Network edges require the immediate named verified teammate RECEPTION before first shot in the same recorded local chain/window. All unknowns, opponents, regains and strict contacts outside this chain stay visible. The separate 15-minute view uses a different population.",
        "pass_contact": "Replay the established exact same-period, ID, team, event type, endpoint/start coordinates, decimal duration/time contract. An absent edge is not a failed pass. Confirmed pass frequency depends on pass type.",
        "network": "Players are passer/receiver IDs seen on confirmed passes. A directed binary adjacency collapses repeats only for triangles. For node i, S=A+A^T, degree is incoming plus outgoing degree, r is reciprocal neighbors, CC_i=(S^3)_ii / [2*(degree*(degree-1)-2*r)]. Node means exclude mathematically undefined nodes. A triangle aggregates directed edges of any orientation over the unit and has no time-order or simultaneous-position implication. Local-chain triangle occurrence is also reported. Zero observed triangles is not evidence that support was unavailable.",
        "entropy": "H(receiver|sender) in bits on verified edges. Retain senders with >=3 observed outgoing passes and give them weight proportional to their outgoing count. Require >=10 verified passes and >=2 eligible senders in the unit. Null otherwise. Entropy of observed destinations is sensitive to sample volume, unconfirmed passes and substitutions. It does not measure available options or intrinsic unpredictability.",
        "quick": "Within a single raw local chain, exact consecutive PASS / teammate RECEPTION / PASS by that receiver / teammate RECEPTION. Both passes are LOW_PASS and provider distance <=15m. Wait from first RECEPTION to next PASS onset <=3s. No intervening raw events or inferred contacts. The wait is a provider event-timestamp interval, sometimes only a recording tick. It cannot resolve a physical one-touch count. Flight time is excluded. Two/three players may recur. A short-pair count of zero means no such pair witnessed.",
        "switch_and_span": "A single recorded pass between opposite wing lanes and absolute attacking-coordinate y displacement >=30m. Report attempts and strict same-chain receipts separately. This measures a ball switch; defender density on the receiving side is unavailable. Width and depth are max-min of observed ball-action start/end coordinates in the episode and can grow with action count.",
        "window": "Per team, half, fixed nonoverlapping regulation [0,15), [15,30), [30,45) minutes. Exclude stoppage time. Raw seconds minus 10000*(period-1). PASS starts only in IN_POSSESSION, ATTACKING_TRANSITION or SECOND_BALL, throughout pitch. For strict network, the verified receiver must also be inside the bin. Both teams and all six bins per match retained. Aggregate across possessions and substitutions. NO_VIDEO spans are counted by overlap with the bin. One independent temporal sample per fixture is inappropriate because its windows and teams are correlated.",
        "thresholds": "10, 20, 30 and 50 are size diagnostics; the gate for conditional entropy is project-defined. A count of 20 passes is a feasibility display reference. 50-count here filters separate fixed 15-minute windows, a different design from a fixed-length rolling 50-pass network. Gates are not evidence of validated tactical labels.",
        "citations": [
            "Fagiolo (2007), Clustering in complex directed networks, https://doi.org/10.1103/PhysRevE.76.026107 (unweighted directed coefficient, eligible-node averaging disclosed above).",
            "Buldú et al. (2019), Defining a historic football team: Using Network Science to analyze Guardiola’s F.C. Barcelona, https://doi.org/10.1038/s41598-019-49969-2 (50-pass rolling networks as an aggregation reference).",
        ],
        "classification": "Existing labels provide descriptive group membership only. No clustering, choice of k, fits, transfer estimates or human-label accuracy were added. The window network is a candidate for a separate team style question.",
    }
    summary = {
        "protocol": protocol,
        "development_matches": len(dev),
        "team_count": len(set(itertools.chain.from_iterable(fixtures.values()))),
        "raw_events_read": n_raw,
        "raw_manifest_digest": hashlib.sha256(json.dumps(raw_digests).encode()).hexdigest(),
        "episode_groups": {name: metrics(rows) for name, rows in episode_groups.items()},
        "window_groups": window_output,
        "first_arrival_pass_coverage_by_action": supply(by_type),
        "window_pass_coverage_by_action": supply(action_cover),
        "schema_field_occurrences": {
            name: dict(sorted(counts.items())) for name, counts in sorted(schema.items())
        },
        "event_array_fields_nonnull": dict(sorted(list_fields.items())),
        "schema_verdict": "No all-player same-instant XY frames in this dataset. start/end are ball-event locations; formation is a pair of labels, player.position a position label, pressure a scalar, opponents the count radially goal-side of ball. Nearest-opponent distance bands do not give teammate coordinates. Inspect the observed nested shot fields and shape types below. Neither local support within 15m, weak-side defender density, positional width/length/variance, nor rest-defense shape can be measured.",
        "examples": examples,
    }
    assert (
        sum(s["passes"] for s in summary["first_arrival_pass_coverage_by_action"].values())
        == summary["episode_groups"]["all_development_arrivals"]["total_passes"]
    )
    csv_output(out / "development_episode_features.csv.gz", episodes)
    csv_output(out / "development_team_15minute_networks.csv.gz", windows)
    (out / "feasibility.json").write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Checked {len(episodes):,} development entries and {len(windows):,} team windows in {len(dev)} matches."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    run(parser.parse_args().output_dir)
