# Resolve portable paths before importing local analysis modules.
# ruff: noqa: E402
#!/usr/bin/env python3

# PORTABLE_RUNTIME_ROOT_V1
from pathlib import Path as _PortablePath


def _portable_runtime_root():
    for _candidate in _PortablePath(__file__).resolve().parents:
        if (_candidate / "Group/IMPECT_Project_实施").is_dir() and (_candidate / "output").is_dir():
            return _candidate
    raise FileNotFoundError("Cannot find packaged code/runtime containing Group and output")


_PORTABLE_RUNTIME_ROOT_TEXT = str(_portable_runtime_root())
import json
from pathlib import Path

ROOT = Path(_PORTABLE_RUNTIME_ROOT_TEXT)
OUT = ROOT / "output/football_value_redesign_2026-11-26/style_preshot_v2"
RAW = ROOT / "Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/data/events"
cases = json.loads((OUT / "representative_paths.json").read_text())
cache = {}
checks = []
action_n = 0
for case in cases:
    mid = case["match_id"]
    if mid not in cache:
        cache[mid] = {e["id"]: e for e in json.loads((RAW / f"events_{mid}.json").read_text())}
    passed = True
    fail = []
    for a in case["actions"]:
        action_n += 1
        e = cache[mid][a["event_id"]]
        expected = {
            "index": e["index"],
            "action": e["action"],
            "raw_time": e["gameTime"]["gameTimeInSec"],
            "start_lane": e["start"]["lane"],
            "end_lane": e["end"]["lane"],
            "start_depth": e["start"]["pitchPosition"],
            "end_depth": e["end"]["pitchPosition"],
            "start_xy": e["start"]["adjCoordinates"],
            "end_xy": e["end"]["adjCoordinates"],
        }
        for key, value in expected.items():
            if a[key] != value:
                passed = False
                fail.append({"event_id": a["event_id"], "key": key})
    checks.append(
        {
            "episode_id": case["episode_id"],
            "split": case["split"],
            "cluster": case["cluster"],
            "representative_rank": case["representative_rank"],
            "action_count": len(case["actions"]),
            "passed_raw_field_match": passed,
            "failures": fail,
        }
    )
report = {
    "status": "PASS" if all(c["passed_raw_field_match"] for c in checks) else "FAIL",
    "case_n": len(checks),
    "source_match_n": len(cache),
    "original_action_n": action_n,
    "field_checks_per_action": 9,
    "scope": "All 18 nearest-centroid representative paths, 3 per cluster per split; original source action, event index, time, 5-channel lanes, depth and adjusted coordinates compared exactly. Local membership derives from prior frozen ledger, not independently rerun here.",
    "checks": checks,
}
(OUT / "raw_representative_verification.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2) + "\n"
)
print(json.dumps({k: v for k, v in report.items() if k != "checks"}))
