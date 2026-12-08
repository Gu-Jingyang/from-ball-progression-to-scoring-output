# From Ball Progression to Scoring Output

This is the public source companion to the Data Mining course report. It identifies how teams continue attacks after entering the final third, then connects those processes to observed first shots, shot quality and team-season results. The report is submitted separately through the course portal.

This snapshot contains all 149 original Python source files, their method configurations and dependency locks, the frozen pattern registry and selected fitted parameters. The included `results/final_upgrade/` CSV files are aggregate results from the original study, not outputs freshly reproduced by this public package. `code/raw_data_smoke.py` was added to test the production preprocessing against an official source file.

## Data access and attribution

**Data source: IMPECT.** The study uses Bundesliga 2023/24, iteration 743, 306 matches, including the provider's shot xG. Use the [official repository at commit `d412b35943340d50867a48deddf64fb7b65c6191`](https://github.com/ImpectAPI/open-data/tree/d412b35943340d50867a48deddf64fb7b65c6191) and read its [terms of use](https://github.com/ImpectAPI/open-data/blob/d412b35943340d50867a48deddf64fb7b65c6191/LICENSE.pdf). This source companion does not redistribute the provider's files or row-level derivatives. The optional score cross-check source and its recorded hash are identified in [`football_data_source.json`](code/runtime/Group/IMPECT_Project_实施/outputs/state_v0_1/external/football_data_source.json); it is not a model feature source.

## Quick check

From the repository root, use Python 3.12. The quick check uses only the Python standard library, and downloads one official match file (5.4 MB) unless a local copy is provided.

```sh
python3.12 -B code/raw_data_smoke.py
python3.12 -B code/run_project.py plan
```

The first command verifies the pinned file and runs the original segmentation and arrival code. It checks 2,978 events, 275 parent attacks, 290 local chains, 134 final-third anchors, 35 box anchors and conservation of all 30 shots. These anchor counts precede the later analytic eligibility rules. The second command lists all 24 registered analysis stages and their dependencies; it does not execute them.

## Download the full dataset and build the first preprocessing stages

Run these commands in a local copy. The downloader obtains and validates the original provider bytes and writes them to the relative `raw/` directory expected by the analysis. It can resume after interruptions. Allow at least 4 GB for the data and initial outputs, and more for downstream experiments.

```sh
cd code/runtime/Group/IMPECT/IMPECT_DM_Candidate_2026-11-24
python3.12 -B scripts/download_data.py
python3.12 -B scripts/verify_files.py
cd ../..
python3.12 -B "IMPECT_Project_实施/src/build_representation.py"
python3.12 -B "IMPECT_Project_实施/src/build_arrival_anchors.py"
```

The input set comprises 1,235 provider files, including 1,230 JSON files and five documentation or image files. The first preprocessing stage should report 939,200 events, 96,460 primary parent attacks, 104,805 primary local chains and 8,069 shots; the arrival stage should report 51,187 primary region anchors before analytic selection. These are pipeline counts, distinct from the final report's front-entry and first-shot denominators.

## Implementation and results guide

| Part of the study | Implementation |
|---|---|
| Event order, pass links, segmentation, arrival and analytic sample construction | `code/runtime/Group/IMPECT_Project_实施/src/` (`foundation_audit.py`, `pass_link_audit.py`, `build_representation.py`, `build_arrival_anchors.py`, `build_analysis_joins.py`, `build_analytic_samples.py`) |
| Six-group, 33-feature pre-shot K-means | `code/runtime/output/football_value_redesign_2026-11-26/prototype_tactical_style_preshot_v2.py` |
| Apriori, PrefixSpan and the order-shuffle check | `run_apriori_development.py`, `run_prefixspan_development.py`, `evaluate_sequence_order.py` in the preprocessing source directory above |
| Next-action baselines, process mixture, Transformer and LEM₃ | `code/final_upgrade/sequence_process.py`, `neural_event_comparator.py`, `lem3_comparator.py` |
| Football outcome analysis | `code/final_upgrade/league_diagnostics.py`, `window_sequence_bridge.py` and `code/runtime/output/outcome_causal_audit_2026-11-26/season_decomposition.py` |

For the main evaluation tables, see the files `lem3_comparator/model_metrics.csv`, `sequence_process/paired_differences.csv`, `league/all54_context_contrasts.csv` and `media/all18_season_waterfall.csv` under `results/final_upgrade/`. The bibliography and implementation mapping are under `references/`.

For model work, install `code/requirements.txt` in an isolated Python 3.12 environment; optional neural training uses `code/final_upgrade/modern_requirements.txt`. The original `run_project.py verify`, `reproduce` and several `run` stages require locally generated event-level ledgers and other saved inputs omitted from this public snapshot. Downloading the raw source alone does not populate those files. The quick check and first preprocessing stages cover the validated raw-only path; this snapshot is not a one-command reproduction of every report table. The stage registry and frozen protocols are preserved for inspection. Keep regenerated provider data and granular ledgers in a separate local work copy.
