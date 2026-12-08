#!/usr/bin/env python3
"""Run the public course-project replay from the pinned source data."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

CODE = Path(__file__).resolve().parent
REPO = CODE.parent
GROUP = CODE / "runtime/Group"
DATA = GROUP / "IMPECT/IMPECT_DM_Candidate_2026-11-24"
PROJECT = GROUP / "IMPECT_Project_实施"
OUTPUTS = PROJECT / "outputs"
WORK = REPO / "local_work/teacher-replay"
PREPROCESSING = (
    "build_representation",
    "build_arrival_anchors",
    "build_match_state",
    "build_analysis_joins",
    "build_analytic_samples",
    "build_behavior_features",
    "build_behavior_tokens",
)
MODELS = (
    ("kmeans", "Refit the six-group 33-feature K=3 model"),
    ("mining", "Replay the Apriori and PrefixSpan experiments"),
    ("advanced", "Fit process baselines and score the published neural weights"),
    ("outcomes", "Rebuild entry coverage, club comparisons and season accounting"),
)


def call(script, *args):
    start = time.monotonic()
    print(f"\nRunning {script.name}", flush=True)
    subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(script), *map(str, args)], cwd=REPO, check=True
    )
    print(f"Completed {script.name} in {time.monotonic() - start:.1f} s", flush=True)


def read_json(path):
    return json.loads(path.read_bytes())


def check_packages():
    mismatches = []
    for line in (CODE / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.partition("#")[0].strip()
        if not line:
            continue
        package, pinned = line.split("==")
        try:
            installed = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            installed = "not installed"
        if installed != pinned:
            mismatches.append(f"{package} (need {pinned}; found {installed})")
    if mismatches:
        raise SystemExit(
            "Install the replay dependencies with: python -m pip install -r code/requirements.txt\n"
            + "\n".join(mismatches)
        )


def smoke(events=None):
    sample = DATA / "raw/data/events/events_122838.json"
    if events is None and sample.is_file():
        events = sample
    call(CODE / "raw_data_smoke.py", *(["--events", events] if events is not None else []))


def fetch(args):
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")
    # A cache is optional. Every byte is still checked against the official manifests.
    flags = ["--workers", args.workers]
    if args.cache is not None:
        flags.extend(["--cache", args.cache.resolve()])
    call(DATA / "scripts/download_data.py", *flags)
    verify_data()


def verify_data():
    call(DATA / "scripts/verify_files.py")


def preprocess():
    for stage in PREPROCESSING:
        call(PROJECT / "src" / f"{stage}.py")
    representation = read_json(OUTPUTS / "representation_v0_1/representation_summary.json")
    arrival = read_json(OUTPUTS / "arrival_v0_1/arrival_summary.json")
    joins = read_json(OUTPUTS / "analysis_join_v0_1/analysis_join_summary.json")
    samples = read_json(OUTPUTS / "preprocessing_v1/sample_policy_summary.json")
    tokens = read_json(OUTPUTS / "preprocessing_v1/token_summary.json")
    counts = {
        "events": representation["counts"]["events"],
        "primary_parents": representation["counts"]["parents_primary"],
        "primary_local_chains": representation["counts"]["chains_primary"],
        "shots": representation["counts"]["shots"],
        "primary_region_anchors": arrival["counts"]["anchors"],
        "primary_development_entries": samples["counts"]["primary:development:main_observations"],
        "primary_later_entries": samples["counts"]["primary:validation:main_observations"],
    }
    expected = {
        "events": 939200,
        "primary_parents": 96460,
        "primary_local_chains": 104805,
        "shots": 8069,
        "primary_region_anchors": 51187,
        "primary_development_entries": 16266,
        "primary_later_entries": 6836,
    }
    if counts != expected or not all((
        representation["passed"], arrival["passed"], joins["passed_accounting"],
        samples["passed_accounting"], tokens["passed"],
    )):
        raise ValueError(f"Preprocessing differs from the frozen cohort: {counts}")
    out = WORK / "preprocessing.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {"status": "PASS", "counts": counts}
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


def check_preprocessing():
    required = (
        "preprocessing_v1/feature_table.jsonl.gz",
        "preprocessing_v1/behavior_action_ledger.jsonl.gz",
        "preprocessing_v1/episode_first_ft.jsonl.gz",
        "analysis_join_v0_1/shot_outcome.jsonl.gz",
    )
    if any(not (OUTPUTS / file).is_file() for file in required):
        raise SystemExit("Run `python code/teacher_replay.py preprocess` before model replay.")


def replay_models(stages):
    check_packages()
    check_preprocessing()
    for stage in stages:
        result_file = "mining_replay_receipt.json" if stage == "mining" else "acceptance.json"
        (WORK / stage / result_file).unlink(missing_ok=True)
        if stage == "outcomes" and not (WORK / "kmeans/episode_assignments.jsonl.gz").is_file():
            raise SystemExit("Run `python code/teacher_replay.py kmeans` before outcomes.")
        call(CODE / f"teacher_replay_{stage}.py", "--out", WORK / stage)
        result = read_json(WORK / stage / result_file)
        if result["status"] not in ("PASS", "PASSED"):
            raise SystemExit(f"The {stage} replay did not pass its acceptance checks.")
    print(f"\nPASS: {', '.join(stages)}. Results: {WORK}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    quick = commands.add_parser("smoke", help="Verify one official match and run preprocessing")
    quick.add_argument("--events", type=Path, help="Use an existing copy of the pinned match file")
    for command, help_text in (
        ("fetch", "Download and verify all 306 matches"),
        ("all", "Fetch data, preprocess, and replay the main experiments"),
    ):
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument("--workers", type=int, default=8, help="Concurrent downloads (default: 8)")
        sub.add_argument("--cache", type=Path, help="Optional existing original-byte raw directory")
    commands.add_parser("preprocess", help="Validate the local raw data and rebuild model inputs")
    commands.add_parser("models", help="Replay the core experiments from local model inputs")
    for name, help_text in MODELS:
        commands.add_parser(name, help=help_text)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error("Use Python 3.12. See the repository README for setup commands.")

    if not __debug__:
        parser.error("Run without -O so that experiment assertions remain enabled.")

    try:
        match args.command:
            case "smoke":
                smoke(args.events.resolve() if args.events else None)
            case "fetch":
                fetch(args)
            case "preprocess":
                verify_data()
                preprocess()
            case "all":
                check_packages()
                fetch(args)
                preprocess()
                replay_models([name for name, _ in MODELS])
            case "models":
                replay_models([name for name, _ in MODELS])
            case stage:
                replay_models([stage])
    except subprocess.CalledProcessError as exc:
        sys.exit(f"{Path(exc.cmd[4]).name} failed (exit {exc.returncode}). See the error above.")


if __name__ == "__main__":
    main()
