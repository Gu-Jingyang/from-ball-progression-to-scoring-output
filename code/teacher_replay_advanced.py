#!/usr/bin/env python3
"""Refit the process models, then score the released neural weights on rebuilt entries."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_OUT = ROOT / "local_work/teacher-replay/advanced"
PUBLISHED = ROOT / "results/final_upgrade"


def write_cutoffs(process, out):
    """Rebuild only the shot cutoffs needed by the four-action training cohort."""
    feature_file = process.PRE / "feature_table.jsonl.gz"
    shots_file = process.PIPE / "outputs/analysis_join_v0_1/shot_outcome.jsonl.gz"
    entry_file = process.PRE / "episode_first_ft.jsonl.gz"
    required = (feature_file, shots_file, entry_file, process.SOURCE[2])
    if missing := [str(path.relative_to(ROOT)) for path in required if not path.is_file()]:
        raise FileNotFoundError("Run season preprocessing first; missing " + ", ".join(missing))
    match_ids = set(json.loads(process.SPLIT.read_bytes())["development"]["match_ids"])
    # Use the same primary main-observation cohort as the pre-shot style ledger.
    # A K-means assignment is unnecessary: this stage uses no cluster labels.
    entry_ids = {
        row["episode_id"]
        for row in process.read_rows(feature_file)
        if row["header_variant"] == "primary"
        and row["main_observation_eligible"]
        and row["match_id"] in match_ids
    }
    shot_index = {row["shot_id"]: row["index"] for row in process.read_rows(shots_file)}
    seen = set()
    with gzip.open(out, "wt", encoding="utf-8") as handle:
        for entry in process.read_rows(entry_file):
            key = entry["episode_id"]
            if key not in entry_ids:
                continue
            if key in seen:
                raise ValueError(f"Duplicate entry in pre-shot cohort: {key}")
            seen.add(key)
            row = {
                "episode_id": key,
                "match_id": entry["match_id"],
                "first_shot_index": min(
                    (shot_index[s] for s in entry["window_shot_ids"]), default=None
                ),
            }
            handle.write(json.dumps(row) + "\n")
    if seen != entry_ids or len(seen) != 16_266:
        raise ValueError(
            f"Pre-shot cutoffs contain {len(seen):,} of {len(entry_ids):,} entries; expected 16,266"
        )
    return (process.SPLIT, out, process.SOURCE[2], entry_file)


def compare_tables(read_csv, replay, reference, files, *, tolerance):
    """Check identities and counts exactly, allowing small numerical backend differences."""
    errors = {}
    for name in files:
        got, expected = map(read_csv, (replay / name, reference / name))
        if len(got) != len(expected):
            raise ValueError(f"{name}: {len(got)} rows, expected {len(expected)}")
        maximum = 0.0
        for index, (new, old) in enumerate(zip(got, expected), 1):
            if new.keys() != old.keys():
                raise ValueError(f"{name}: different columns at row {index}")
            for field, value in old.items():
                if value == new[field]:
                    continue
                try:
                    a, b = float(new[field]), float(value)
                except ValueError:
                    equal = False
                else:
                    # Integer CSV cells are counts or category IDs, never approximate.
                    equal = not value.isdecimal() and math.isclose(
                        a, b, abs_tol=tolerance, rel_tol=0.0
                    )
                    maximum = max(maximum, abs(a - b))
                if not equal:
                    raise ValueError(f"{name} row {index}, {field}: {new[field]} != {value}")
        errors[name] = maximum
    return errors


def run(out=DEFAULT_OUT):
    """Generate all advanced comparison artifacts without PyTorch or private saved inputs."""
    if not __debug__:
        raise RuntimeError("Run without -O so the model checks are enabled.")
    out = Path(out).resolve()
    if out.is_relative_to(ROOT) and not out.is_relative_to(ROOT / "local_work"):
        raise ValueError("Choose an output directory under local_work or outside the repository.")

    # The original analysis scripts import other model modules from their directory.
    model_path = str(HERE / "final_upgrade")
    if model_path not in sys.path:
        sys.path.insert(0, model_path)
    import lem3_comparator as lem
    import neural_event_comparator as neural
    import sequence_process as process
    from threadpoolctl import threadpool_limits

    process_dir = out / "sequence_process"
    neural_dir = out / "neural_comparator"
    lem_dir = out / "lem3_comparator"
    out.mkdir(parents=True, exist_ok=True)
    acceptance_file = out / "acceptance.json"
    acceptance_file.unlink(missing_ok=True)
    print("Rebuilding the four-action cohort from season preprocessing...", flush=True)
    sources = write_cutoffs(process, out / "first_shot_cutoffs.jsonl.gz")
    cohort = process.load_data(sources)
    with threadpool_limits(limits=1):
        print("Refitting the process models and their baselines...", flush=True)
        process_fit = process.run(process_dir, sources=sources, cohort=cohort)
        process_errors = compare_tables(
            neural.read_csv,
            process_dir,
            PUBLISHED / process_dir.name,
            ("model_comparison.csv", "paired_differences.csv", "component_profiles.csv"),
            tolerance=1e-7,
        )
        print("Scoring the published Transformer weights...", flush=True)
        neural.run(
            neural_dir,
            process_dir=process_dir,
            cohort=cohort,
            weights_dir=PUBLISHED / neural_dir.name,
        )
        print("Scoring the published LEM3 weights and checking comparison tables...", flush=True)
        result = lem.run(
            lem_dir,
            process_dir=process_dir,
            common_dir=neural_dir,
            cohort=cohort,
            weights_dir=PUBLISHED / lem_dir.name,
        )
    neural_errors = compare_tables(
        neural.read_csv,
        lem_dir,
        PUBLISHED / lem_dir.name,
        ("model_metrics.csv", "per_class_metrics.csv", "paired_differences.csv"),
        tolerance=1e-5,
    )
    contrast = next(
        row
        for row in process_fit["paired"]
        if row["baseline"] == "kmeans_density" and row["metric"] == "fourth_joint_log_density"
    )
    acceptance = {
        "status": "PASS",
        "fit_matches": result["fit_fixtures"],
        "assessment_matches": result["assessment_fixtures"],
        "fit_episodes": result["fit_episodes"],
        "assessment_episodes": result["assessment_episodes"],
        "later_90_contributing_entries": result["original_later_90_contributors"],
        "raw_provider_actions_rechecked": result["raw_assessment_actions_checked"],
        "process_models_refit": list(dict.fromkeys(row["model"] for row in process_fit["metrics"])),
        "neural_weights": "released Transformer and LEM3 parameters rescored; no PyTorch required",
        "mixture_vs_kmeans_density": contrast,
        "models_at_seed_17": result["metrics_at_seed_17"],
        "comparison_max_absolute_differences": {
            "process": process_errors,
            "neural": neural_errors,
        },
        "comparison_absolute_tolerance": {"process": 1e-7, "neural": 1e-5},
    }
    process.dump_json(acceptance_file, acceptance)
    return acceptance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEFAULT_OUT, type=Path, help="output directory")
    args = parser.parse_args()
    print(json.dumps(run(args.out), indent=2))


if __name__ == "__main__":
    main()
