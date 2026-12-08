#!/usr/bin/env python3
"""Run verification and reproducible analyses without overwriting submitted data."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time

PACKAGE = Path(__file__).resolve().parents[1]
RUNTIME = PACKAGE / "code/runtime"
VALIDATION = PACKAGE / "code/validation"


def read_json(path):
    """Read package metadata using the documented UTF-8 encoding."""
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def registry():
    return read_json(PACKAGE / "code/stage_registry.json")


def ordered_stages(names, records):
    """Topologically order analysis prerequisites; reject cycles and unknown IDs."""
    ordered, visited, pending = [], set(), set()

    def visit(name):
        if name not in records:
            raise ValueError(f"Unknown stage: {name}")
        if name in pending:
            raise ValueError(f"Dependency cycle at {name}")
        if name in visited:
            return
        pending.add(name)
        for dependency in records[name].get("depends_on", []):
            visit(dependency)
        pending.remove(name)
        visited.add(name)
        ordered.append(name)

    for name in names:
        visit(name)
    return ordered


def subprocess_environment():
    """Use deterministic thread limits and UTF-8 in every child process."""
    environment = os.environ.copy()
    environment.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[name] = "1"
    return environment


def call(script, arguments=(), cwd=PACKAGE, log=None):
    command = [sys.executable, "-X", "utf8", "-B", str(script), *map(str, arguments)]
    result = subprocess.run(
        command,
        cwd=cwd,
        env=subprocess_environment(),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"Execution failed: {script.name}\n{result.stderr[-3000:]}")
    return result.stdout


def validate_destination(value):
    """Reject existing destinations and paths containing protected package files."""
    destination = Path(value).resolve()
    if destination.exists():
        raise ValueError("Output directory must not already exist")
    if destination.is_relative_to(PACKAGE) or PACKAGE.is_relative_to(destination):
        raise ValueError("Output directory must be outside the submitted Group directory")
    return destination


def verify(fast=False):
    """Check current files and optionally replay saved scientific results."""
    started = time.monotonic()
    manifest = read_json(PACKAGE / "package_manifest.json")
    missing, changed = [], []
    for record in manifest["files"]:
        path = PACKAGE / record["path"]
        if not path.is_file():
            missing.append(record["path"])
        elif sha256(path) != record["sha256"]:
            changed.append(record["path"])
    if missing or changed:
        raise ValueError({"missing": missing, "changed": changed})
    python_files = list(PACKAGE.rglob("*.py"))
    for path in python_files:
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    records = registry()
    ordered_stages(records, records)
    for stage, record in records.items():
        base = PACKAGE if record.get("base") == "package" else RUNTIME
        for name in record.get("scripts", [record["script"]]):
            if not (base / name).is_file():
                raise FileNotFoundError(f"{stage}: {name}")
        for name in record.get("requires_saved_inputs", []):
            if not (PACKAGE / name).exists():
                raise FileNotFoundError(name)
    references = read_json(PACKAGE / "references/literature_method_mapping.json")
    bibliography = (PACKAGE / "references/references.bib").read_text(encoding="utf-8")
    citation_keys = set(re.findall(r"@\w+\s*\{\s*([^,]+)", bibliography))
    for method in references["mapping"]:
        for key in method.get("citation_keys", []):
            if key not in citation_keys:
                raise ValueError(f"Unresolved citation key: {key}")
        for name in method.get("packaged_source_code_paths", []):
            if not (PACKAGE / name).is_file():
                raise FileNotFoundError(f"Method {method['id']}: {name}")
    run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + str(time.time_ns() % 1000000000)
    directory = PACKAGE / "logs/verification" / run_id
    directory.mkdir(parents=True, exist_ok=False)
    call(VALIDATION / "test_project.py", log=directory / "unit_tests.txt")
    audits = []
    if not fast:
        targets = [
            VALIDATION / "verify_saved_results.py",
            RUNTIME
            / "output/controlled_cluster_closure_2026-11-26/verify_controlled_cluster_closure.py",
            VALIDATION / "verify_upgrade.py",
            VALIDATION / "verify_frontier.py",
        ]
        for number, target in enumerate(targets, 1):
            print(f"Checking {number}/{len(targets)}: {target.name}", flush=True)
            call(target, log=directory / f"{target.stem}.txt")
            audits.append(str(target.relative_to(PACKAGE)))
    result = {
        "status": "PASS",
        "python_sources": len(python_files),
        "manifest_files": len(manifest["files"]),
        "stages": len(records),
        "scientific_audits": audits,
        "fast_only": fast,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "scope": "Saved-input replay and integrity; not model retraining",
    }
    (directory / "acceptance.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def reproduce(scope, destination):
    destination = validate_destination(destination)
    if scope == "current33":
        script = VALIDATION / "current33.py"
        args = ["--out", destination]
    else:
        script = RUNTIME / "Group/tools/reproduce_computation.py"
        args = ["--group", RUNTIME / "Group", "--out", destination]
    print(call(script, args), end="")


def run_analysis(stages, destination, with_dependencies):
    """Run analyses on a disposable package copy; preserve submitted results."""
    destination = validate_destination(destination)
    records = registry()
    names = ordered_stages(stages, records) if with_dependencies else stages
    for name in names:
        if name not in records:
            raise ValueError(f"Unknown stage: {name}")
    workspace = destination / "Group"
    shutil.copytree(PACKAGE, workspace, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    logs = destination / "execution"
    for name in names:
        entry = records[name]
        base = workspace if entry.get("base") == "package" else workspace / "code/runtime"
        for index, script in enumerate(entry.get("scripts", [entry["script"]])):
            print(f"Running {name}: {script}", flush=True)
            call(base / script, cwd=workspace / "code/runtime", log=logs / f"{name}_{index}.txt")
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "completed.json").write_text(
        json.dumps(
            {
                "status": "PASS",
                "stages": names,
                "input_contract": "Supplied preprocessing/fitted assets; not a from-empty raw-data rebuild",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan", help="Print ordered stages, inputs and scope")
    check = commands.add_parser("verify", help="Check integrity and replay saved results")
    check.add_argument("--fast", action="store_true", help="Integrity, paths and unit tests only")
    replay = commands.add_parser(
        "reproduce", help="Recalculate a documented scope in a new directory"
    )
    replay.add_argument("scope", choices=["core", "current33"])
    replay.add_argument("--out", required=True, type=Path)
    run = commands.add_parser("run", help="Execute analyses on an isolated package copy")
    run.add_argument("stages", nargs="+", choices=list(registry()))
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--with-dependencies", action="store_true")
    args = parser.parse_args()
    if args.command != "plan" and not (PACKAGE / "package_manifest.json").is_file():
        if args.command == "reproduce" and args.scope == "current33":
            destination = validate_destination(args.out)
            print(call(PACKAGE / "code/teacher_replay_kmeans.py", ["--out", destination]), end="")
            return
        parser.exit(
            2,
            "This is the public source release. Run `python code/teacher_replay.py all` "
            "from the repository root, or see README.md for the one-match check. "
            "The original saved-input audit requires the private working archive.\n",
        )
    if args.command == "plan":
        records = registry()
        for index, name in enumerate(ordered_stages(records, records), 1):
            row = records[name]
            print(
                f"{index:02d} {name}; prerequisites={','.join(row['depends_on']) or 'saved preprocessing'}"
            )
            print("   " + row["scope"])
    elif args.command == "verify":
        verify(args.fast)
    elif args.command == "reproduce":
        reproduce(args.scope, args.out)
    else:
        run_analysis(args.stages, args.out, args.with_dependencies)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
