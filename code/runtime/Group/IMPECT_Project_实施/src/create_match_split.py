#!/usr/bin/env python3
"""Freeze chronological whole-match IDs before behavioral representation tuning."""

import hashlib
import json
from collections import Counter
from pathlib import Path

base = Path(__file__).resolve().parents[1]
source = (
    base.parent
    / "IMPECT"
    / "IMPECT_DM_Candidate_2026-11-24"
    / "raw"
    / "data"
    / "matches"
    / "matches_743.json"
)
matches = sorted(
    json.loads(source.read_text(encoding="utf-8")), key=lambda m: (m["scheduledDate"], m["id"])
)
assert len(matches) == len({m["id"] for m in matches}) == 306
dev, val = matches[:216], matches[216:]
assert max(m["scheduledDate"] for m in dev) < min(m["scheduledDate"] for m in val)
assert not {m["id"] for m in dev} & {m["id"] for m in val}


def view(rows):
    counts = Counter(sid for m in rows for sid in (m["homeSquadId"], m["awaySquadId"]))
    return {
        "matches": len(rows),
        "match_ids": [m["id"] for m in rows],
        "first_scheduled_date": rows[0]["scheduledDate"],
        "last_scheduled_date": rows[-1]["scheduledDate"],
        "team_match_counts": dict(sorted(counts.items())),
    }


config = {
    "version": "1.0.0",
    "frozen_on": "2026-11-24",
    "status": "whole_match_ids_frozen_before_feature_token_tuning",
    "dataset_commit": "d412b35943340d50867a48deddf64fb7b65c6191",
    "match_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "rule": "Order scheduledDate then match ID; first 216 matches development, final 90 chronological validation. In this snapshot these are rounds 1-24 and 25-34.",
    "rationale": "Most matches for development with ten complete rounds for temporal replication; no score, xG, clusters, patterns or team outcomes used to choose the split.",
    "development": view(dev),
    "validation": view(val),
    "inheritance": "All events, both teams, parents, local chains, anchors and shots inherit their match side under both segmentation variants.",
    "fit_policy": "Data semantics/accounting may be audited season-wide. Fit encoding/scaling, behavioral vocabulary, weights, k, support/span constraints and pattern selection on development only; apply frozen transforms and patterns to validation.",
    "prior_exposure": "Historical exploration accessed full-season material. This is a new-protocol temporal replication set, not a pristine external test set.",
    "not_yet_frozen": [
        "Main analytic sample/phase/source policy",
        "Feature/token dictionary",
        "Model parameters and reporting/stop rules",
    ],
}
destination = base / "configs" / "match_split_v1.json"
destination.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(
    json.dumps(
        {
            "development_matches": len(dev),
            "validation_matches": len(val),
            "development_team_match_counts": sorted(
                set(config["development"]["team_match_counts"].values())
            ),
            "validation_team_match_counts": sorted(
                set(config["validation"]["team_match_counts"].values())
            ),
            "path": str(destination),
        },
        ensure_ascii=False,
    )
)
