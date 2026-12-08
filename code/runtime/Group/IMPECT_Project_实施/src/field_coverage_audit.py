#!/usr/bin/env python3
"""Audit actual IMPECT fields by action instead of assuming template coverage.

The provider's documentation describes several data versions.  This script
reports what the fixed 2023/24 files actually contain, preserves both body-part
columns, and records semantic disagreements without deciding which label is
true.  It does not build tactical episodes or run mining models.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


FIELDS = (
    "bodyPart",
    "bodyPartExtended",
    "previousPassHeight",
    "pass",
    "pass.distance",
    "pass.angle",
    "pass.receiver",
    "pass.receiver.playerId",
    "pass.receiver.type",
    "shot",
    "shot.distance",
    "shot.angle",
    "shot.targetPoint",
    "shot.targetPoint.y",
    "shot.targetPoint.z",
    "shot.gk",
    "shot.gk.coordinates",
    "shot.woodwork",
    "opponent",
    "dribble",
    "duel",
    "duel.duelType",
    "duel.playerId",
    "pressure",
    "opponents",
    "distanceToOpponent",
    "pressingPlayerId",
    "fouledPlayerId",
    "start",
    "start.coordinates.x",
    "start.adjCoordinates.x",
    "start.pitchPosition",
    "end",
    "end.coordinates.x",
    "end.adjCoordinates.x",
    "end.pitchPosition",
    "currentAttackingSquadId",
    "result",
    "phase",
    "setPiece",
    "setPiece.id",
    "setPiece.subPhaseId",
    "setPiece.mainEvent",
    "sequenceIndex",
    "inferredSetPiece",
    "duration",
    "formation.team",
    "formation.opponent",
)
MISSING = object()


def nested(event, field):
    value = event
    for part in field.split("."):
        if not isinstance(value, dict) or part not in value:
            return MISSING
        value = value[part]
    return value


def coarse_body(value):
    if value in {"FOOT", "FOOT_LOW", "FOOT_HIGH", "FOOT_LEFT", "FOOT_RIGHT"}:
        return "FOOT"
    return value


def value_label(value):
    return "<NULL>" if value is None else str(value)


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def audit(data_root, output_root):
    output_root.mkdir(parents=True, exist_ok=True)
    action_counts = Counter()
    coverage = defaultdict(Counter)
    body_counts = Counter()
    body_crosswalk = Counter()
    results = Counter()
    phase_setpiece = Counter()
    disagreements = []
    semantic_exceptions = []
    samples = {}
    event_count = 0
    files = sorted((data_root / "events").glob("events_*.json"))
    for path in files:
        match_id = int(path.stem.split("_")[-1])
        events = json.loads(path.read_text(encoding="utf-8"))
        for event in events:
            event_count += 1
            action = event.get("actionType")
            action_counts[action] += 1
            for field in FIELDS:
                value = nested(event, field)
                state = (
                    "missing_key" if value is MISSING else "null" if value is None else "nonnull"
                )
                coverage[(action, field)][state] += 1
            for field in ("bodyPart", "bodyPartExtended", "previousPassHeight"):
                body_counts[(action, field, value_label(event.get(field)))] += 1
            bp = event.get("bodyPart")
            bpe = event.get("bodyPartExtended")
            body_crosswalk[(action, value_label(bp), value_label(bpe))] += 1
            results[(action, value_label(event.get("result")))] += 1
            phase = event.get("phase")
            sp = event.get("setPiece")
            has_id = isinstance(sp, dict) and sp.get("id") is not None
            phase_setpiece[(action, value_label(phase), has_id)] += 1
            identity = {
                "match_id": match_id,
                "event_id": event.get("id"),
                "index": event.get("index"),
                "period_id": event.get("periodId"),
                "game_time": (event.get("gameTime") or {}).get("gameTime"),
                "action_type": action,
                "action": event.get("action"),
            }
            if bp is not None and bpe is not None and coarse_body(bp) != coarse_body(bpe):
                row = dict(
                    identity,
                    bodyPart=bp,
                    bodyPartExtended=bpe,
                    bodyPart_coarse=coarse_body(bp),
                    bodyPartExtended_coarse=coarse_body(bpe),
                    # HAND on goalkeeper actions is a version-semantic
                    # difference.  It is not declared an annotation error.
                    classification=(
                        "goalkeeper_hand_semantics"
                        if action in {"GK_CATCH", "GK_SAVE"} and bpe == "HAND"
                        else "coarse_body_disagreement"
                    ),
                )
                disagreements.append(row)
                samples.setdefault(f"body:{action}:{bp}->{bpe}", dict(identity, event=event))
            if action == "DRIBBLE" and event.get("result") == "NEUTRAL":
                semantic_exceptions.append(
                    dict(identity, issue="DRIBBLE_NEUTRAL_documentation_exception")
                )
                samples.setdefault("DRIBBLE_NEUTRAL", dict(identity, event=event))
            if (phase == "SET_PIECE") != has_id:
                issue = (
                    "SET_PIECE_phase_without_id"
                    if phase == "SET_PIECE"
                    else "setPiece_id_other_phase"
                )
                semantic_exceptions.append(dict(identity, issue=issue))
                samples.setdefault(issue + ":" + action, dict(identity, event=event))
            receiver = (event.get("pass") or {}).get("receiver") or {}
            if action == "PASS" and receiver.get("type") == "OPPONENT":
                samples.setdefault("PASS_receiver_OPPONENT", dict(identity, event=event))
            if action == "SHOT" and (event.get("shot") or {}).get("targetPoint") is not None:
                samples.setdefault("SHOT_targetPoint", dict(identity, event=event))

    coverage_rows = [
        dict(
            action_type=action,
            action_count=action_counts[action],
            field=field,
            nonnull=counts["nonnull"],
            null=counts["null"],
            missing_key=counts["missing_key"],
            nonnull_pct=round(100 * counts["nonnull"] / action_counts[action], 6),
        )
        for (action, field), counts in sorted(coverage.items())
    ]
    write_csv(
        output_root / "field_coverage_by_action.csv",
        ["action_type", "action_count", "field", "nonnull", "null", "missing_key", "nonnull_pct"],
        coverage_rows,
    )
    write_csv(
        output_root / "field_bodypart_counts.csv",
        ["action_type", "field", "value", "count"],
        [
            dict(action_type=a, field=f, value=v, count=n)
            for (a, f, v), n in sorted(body_counts.items())
        ],
    )
    write_csv(
        output_root / "field_bodypart_crosswalk.csv",
        ["action_type", "bodyPart", "bodyPartExtended", "count"],
        [
            dict(action_type=a, bodyPart=b, bodyPartExtended=x, count=n)
            for (a, b, x), n in sorted(body_crosswalk.items())
        ],
    )
    write_csv(
        output_root / "field_bodypart_disagreements.csv",
        [
            "match_id",
            "event_id",
            "index",
            "period_id",
            "game_time",
            "action_type",
            "action",
            "bodyPart",
            "bodyPartExtended",
            "bodyPart_coarse",
            "bodyPartExtended_coarse",
            "classification",
        ],
        disagreements,
    )
    write_csv(
        output_root / "field_result_counts.csv",
        ["action_type", "result", "count"],
        [dict(action_type=a, result=r, count=n) for (a, r), n in sorted(results.items())],
    )
    write_csv(
        output_root / "field_phase_setpiece_counts.csv",
        ["action_type", "phase", "has_setPiece_id", "count"],
        [
            dict(action_type=a, phase=p, has_setPiece_id=s, count=n)
            for (a, p, s), n in sorted(phase_setpiece.items())
        ],
    )
    write_csv(
        output_root / "field_semantic_exceptions.csv",
        [
            "match_id",
            "event_id",
            "index",
            "period_id",
            "game_time",
            "action_type",
            "action",
            "issue",
        ],
        semantic_exceptions,
    )
    shot_disagreements = [x for x in disagreements if x["action_type"] == "SHOT"]
    summary = {
        "match_files": len(files),
        "events": event_count,
        "action_counts": dict(action_counts),
        "shot_bodyPart": {
            v: n for (a, f, v), n in body_counts.items() if a == "SHOT" and f == "bodyPart"
        },
        "shot_bodyPartExtended": {
            v: n for (a, f, v), n in body_counts.items() if a == "SHOT" and f == "bodyPartExtended"
        },
        "shot_coarse_body_disagreements": len(shot_disagreements),
        "shot_disagreement_pairs": dict(
            Counter(f"{x['bodyPart']}->{x['bodyPartExtended']}" for x in shot_disagreements)
        ),
        "all_body_disagreement_classes": dict(Counter(x["classification"] for x in disagreements)),
        "dribble_results": {r: n for (a, r), n in results.items() if a == "DRIBBLE"},
        "shot_phase_setpiece": [
            dict(phase=p, has_setPiece_id=s, count=n)
            for (a, p, s), n in phase_setpiece.items()
            if a == "SHOT"
        ],
        "semantic_exception_counts": dict(Counter(x["issue"] for x in semantic_exceptions)),
        "policy": {
            "body_columns": "Preserve both raw columns. Never overwrite one with the other. bodyPartExtended is not uniformly more detailed.",
            "shot_foot": "FOOT_LEFT/FOOT_RIGHT exist in SHOT bodyPart. For body-part-specific sensitivity use concordant coarse categories; retain the 68 disagreeing shots with a flag in all-shot totals.",
            "phase_setpiece": "phase=SET_PIECE and presence of setPiece.id are distinct observations and must not be silently substituted.",
            "dribble_result": "NEUTRAL occurs in this data despite the generic documentation claim. Retain the observed three-way result.",
            "availability": "Coverage is action-specific; absent V4 objects do not imply absence of every informative V3 field.",
        },
    }
    (output_root / "field_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_root / "field_samples.json").write_text(
        json.dumps(samples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    here = Path(__file__).resolve()
    parser.add_argument(
        "--data-root",
        type=Path,
        default=here.parents[2] / "IMPECT" / "IMPECT_DM_Candidate_2026-11-24" / "raw" / "data",
    )
    parser.add_argument("--output-root", type=Path, default=here.parents[1] / "audits")
    args = parser.parse_args()
    print(json.dumps(audit(args.data_root, args.output_root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
