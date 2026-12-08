#!/usr/bin/env python3
"""Refit the reported K=3 model from regenerated pre-shot features."""

import argparse
import gzip
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parent
STYLE = CODE / "runtime/output/football_value_redesign_2026-11-26"
DEFAULT_OUT = CODE.parent / "local_work/teacher-replay/kmeans"


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def replay(out):
    sys.path.insert(0, str(STYLE))
    from prototype_tactical_style_preshot_v2 import (
        assignment_rows,
        fit_transform,
        new_kmeans,
        prepare_features,
    )

    reference_dir = STYLE / "style_preshot_v2"
    reference_transform = json.loads((reference_dir / "fitted_transform.json").read_bytes())
    reference_centroids = json.loads((reference_dir / "fitted_centroids.json").read_bytes())
    data = prepare_features()
    z, transform = fit_transform(data)
    for name in ("columns", "active", "dev_n", "app_n"):
        if transform[name] != reference_transform[name]:
            raise ValueError(f"The replay differs from the published feature contract: {name}")
    transform_errors = {}
    for name in ("mean", "std", "factors"):
        transform_errors[name] = float(
            np.max(np.abs(np.array(transform[name]) - reference_transform[name]))
        )
        np.testing.assert_allclose(transform[name], reference_transform[name], atol=1e-12, rtol=1e-12)

    if reference_centroids["numeric_display_k"] != 3 or (
        reference_centroids["columns"] != transform["columns"]
    ):
        raise ValueError("The published K=3 feature order is inconsistent")
    frozen = np.asarray(reference_centroids["centroids"]["3"])
    with threadpool_limits(limits=1):
        model = new_kmeans(3).fit(z["development"])
        # Cluster IDs are arbitrary; align the refit to the published C0/C1/C2 labels.
        order = min(
            itertools.permutations(range(3)),
            key=lambda ix: np.square(model.cluster_centers_[list(ix)] - frozen).sum(),
        )
        centers = model.cluster_centers_[list(order)]
        np.testing.assert_allclose(centers, frozen, atol=1e-8, rtol=1e-8)
        from_refit = np.argsort(order)
        labels = {s: from_refit[model.predict(x)] for s, x in z.items()}
        for s, x in z.items():
            from_frozen = np.square(x[:, None, :] - frozen[None, :, :]).sum(axis=2).argmin(axis=1)
            np.testing.assert_array_equal(labels[s], from_frozen)

    assignments = assignment_rows(data, {3: labels}, 3, 3)
    split = {}
    expected = {
        "development": (216, 16266, [3090, 4179, 2564]),
        "validation": (90, 6836, [1322, 1832, 1125]),
    }
    for s, (n_matches, n_entries, cluster_sizes) in expected.items():
        cohort = [a for a in assignments if a["split"] == s]
        counts = np.bincount(labels[s], minlength=3).tolist()
        matches = len({a["match_id"] for a in cohort})
        if (matches, len(cohort), counts) != (n_matches, n_entries, cluster_sizes):
            raise ValueError(f"Unexpected matches, entry count or cluster sizes in {s}")
        split[s] = {
            "matches": matches,
            "entries": len(cohort),
            "assigned": len(labels[s]),
            "C0_C1_C2_counts": counts,
            "coverage_by_status": dict(sorted(Counter(a["status"] for a in cohort).items())),
        }

    out.mkdir(parents=True, exist_ok=True)
    save(out / "fitted_transform.json", transform)
    save(
        out / "fitted_centroids.json",
        {**reference_centroids, "centroids": {"3": centers.tolist()}},
    )
    with gzip.open(out / "episode_assignments.jsonl.gz", "wt", encoding="utf-8") as stream:
        for row in assignments:
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    report = {
        "status": "PASS",
        "scope": "fixed K=3 refit and frozen-centroid replay; no new search over K",
        "features": len(transform["columns"]),
        "transform_max_absolute_errors": transform_errors,
        "centroid_max_absolute_error": float(np.max(np.abs(centers - frozen))),
        "identical_labels_to_published_centroids": True,
        "splits": split,
    }
    save(out / "acceptance.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    replay(parser.parse_args().out.resolve())


if __name__ == "__main__":
    main()
