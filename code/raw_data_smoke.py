#!/usr/bin/env python3
"""Verify a pinned IMPECT match and run the production segmentation and arrival rules."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

GROUP = Path(__file__).resolve().parent / "runtime" / "Group"
METADATA = GROUP / "IMPECT" / "IMPECT_DM_Candidate_2026-11-24" / "metadata"
MATCH = 122838  # First match in the frozen development split.
EXPECTED = {
    "events": 2978,
    "parents": 275,
    "local_chains": 290,
    "final_third_anchors": 134,
    "box_anchors": 35,
    "conserved_shots": 30,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, help="Use an already downloaded match JSON")
    args = parser.parse_args()
    source = json.loads((METADATA / "source.json").read_bytes())
    tree = json.loads((METADATA / "tree.json").read_bytes())
    path = f"data/events/events_{MATCH}.json"
    blob = next(b for b in tree["tree"] if b["path"] == path and b["type"] == "blob")
    if args.events is not None:
        payload = args.events.read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/{source['repository']}/{source['commit']}/{path}"
        request = Request(url, headers={"User-Agent": "Bundesliga-attacking-analysis"})
        with urlopen(request, timeout=60) as response:
            payload = response.read()
    git_hash = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
    if len(payload) != blob["size"] or git_hash != blob["sha"]:
        raise SystemExit("Input bytes differ from the pinned provider file")

    sys.path.insert(0, str(GROUP / "IMPECT_Project_实施" / "src"))
    from build_arrival_anchors import build_match
    from build_representation import segment

    events = json.loads(payload)
    assignment, parents, chains = segment(MATCH, events)
    anchors, _, _ = build_match(
        MATCH, events, assignment, parents, {row["event_id"]: row for row in assignment}
    )
    counts = Counter(a["target"] for a in anchors)
    recorded = Counter(e["id"] for e in events if e["actionType"] == "SHOT")
    assigned = Counter(shot for p in parents for shot in p["shot_ids"])
    if recorded != assigned:
        raise SystemExit("Shot conservation check failed")
    actual = {
        "events": len(events),
        "parents": len(parents),
        "local_chains": len(chains),
        "final_third_anchors": counts["FT"],
        "box_anchors": counts["BOX"],
        "conserved_shots": sum(assigned.values()),
    }
    if actual != EXPECTED:
        raise SystemExit(f"Calculated counts differ from the recorded check: {actual}")
    print(json.dumps({"status": "PASS", "match_id": MATCH, **actual}, indent=2))


if __name__ == "__main__":
    main()
