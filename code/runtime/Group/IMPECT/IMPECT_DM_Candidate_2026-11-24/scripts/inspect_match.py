#!/usr/bin/env python3
"""Read one packaged match without installing dependencies or contacting an API."""

import argparse
from collections import Counter
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--match", type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    source = json.loads((root / "metadata/source.json").read_text())
    if source["provider"] == "StatsBomb":
        matches = json.loads((root / "metadata/matches.json").read_text())
        mid = args.match or matches[0]["match_id"]
        events = json.loads((root / f"raw/data/events/{mid}.json").read_text())
        types = Counter(e.get("type", {}).get("name") for e in events)
        frames = json.loads((root / f"raw/data/three-sixty/{mid}.json").read_text())
        event_ids = {e["id"] for e in events}
        details = dict(
            frames=len(frames), frames_joined=sum(f.get("event_uuid") in event_ids for f in frames)
        )
    else:
        matches = json.loads((root / "raw/data/matches/matches_743.json").read_text())
        mid = args.match or matches[0]["id"]
        events = json.loads((root / f"raw/data/events/events_{mid}.json").read_text())
        types = Counter(e.get("actionType") for e in events)
        kpis = json.loads((root / f"raw/data/events_kpis/events_kpis_{mid}.json").read_text())
        event_ids = {e["id"] for e in events}
        details = dict(
            event_kpi_rows=len(kpis),
            kpi_rows_joined=sum(k.get("eventId") in event_ids for k in kpis),
            note="KPI rows are long-format and include player/position. Do not join on eventId alone without an explicit aggregation rule.",
        )
    print(
        json.dumps(
            dict(
                provider=source["provider"],
                commit=source["commit"],
                match_id=mid,
                events=len(events),
                event_types=dict(types),
                **details,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
