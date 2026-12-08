# From Ball Progression to Scoring Output

The public source for the Data Mining course project on Bundesliga chance creation. You can reproduce the main experiments in a new checkout from official IMPECT files. The report is in the course submission ZIP; the repository contains the source, experiment settings, model weights, and aggregate reference tables.

## Run it

1. Open or download this public repository and extract it. No GitHub account or IMPECT API key is required. If using Git:

   ```sh
   git clone https://github.com/Gu-Jingyang/from-ball-progression-to-scoring-output.git
   cd from-ball-progression-to-scoring-output
   ```

2. Use **Python 3.12**. The one-match check needs no extra Python packages and fetches about 5.4 MB from IMPECT:

   ```sh
   python3.12 code/teacher_replay.py smoke
   ```

   It should print `PASS`: 2,978 events, 290 local chains, 134 final-third anchors, and all 30 shots conserved. On Windows, use `py -3.12` in place of `python3.12`.

3. For the full main replay, allow **at least 5 GB of free disk space** and an internet connection for the initial dependency and data downloads. From the repository root, run on macOS/Linux:

   ```sh
   python3.12 -m venv .venv
   .venv/bin/python -m pip install -r code/requirements.txt
   .venv/bin/python code/teacher_replay.py all
   ```

   On Windows (PowerShell):

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r code/requirements.txt
   .\.venv\Scripts\python.exe code/teacher_replay.py all
   ```

   The data download includes 1,235 files totaling 3.22 GB. If interrupted, rerun the same command; downloaded files are reused once their checksums pass. Allow several minutes for computation after the data are ready. The duration of the download depends on the connection.

### Run in stages

In an active Python 3.12 virtual environment, use any of these commands from the repository root. You can also replace `python` with the virtual environment's executable shown above.

| Command | What it does |
|---|---|
| `python code/teacher_replay.py fetch` | Downloads and verifies all 306 matches at the pinned provider revision. |
| `python code/teacher_replay.py preprocess` | Verifies local raw files and rebuilds segmentation, arrival, state, outcome joins, eligible episodes, features, and tokens. It checks 939,200 events and 23,102 primary analytic entries. |
| `python code/teacher_replay.py kmeans` | Refits the 33-feature K=3 model on the first 216 matches and applies it to the later 90. It checks the transform and assignments against the published centroids. |
| `python code/teacher_replay.py mining` | Runs Apriori and PrefixSpan on the same 16,759 development chains, checks the 24 ordered patterns against 199 within-chain shuffles, and applies all 48 frozen patterns to 90 later matches. |
| `python code/teacher_replay.py advanced` | Refits the process models and baselines; scores the released Transformer and LEM₃ weights on the reconstructed fourth-action assessment. No PyTorch is required for this replay. |
| `python code/teacher_replay.py outcomes` | Uses the replayed K=3 labels to rebuild the first-shot coverage audit, club-style performance comparisons, and 18-club season accounting. |
| `python code/teacher_replay.py models` | Runs the four experiment stages above in order after preprocessing. |

`fetch` and `all` support `--workers 4` if you need to lower download concurrency. If dependencies and the data are already present, `preprocess` and `models` can run offline. To use a separate cache of the exact provider bytes, pass `--cache /path/to/raw` to `fetch` or `all`; the directory must contain `data/`, and the files are still verified.

## Find the outputs

Generated experiment outputs go to `local_work/teacher-replay/`. The raw files are stored under `code/runtime/Group/IMPECT/IMPECT_DM_Candidate_2026-11-24/raw/`; reconstructed preprocessing tables go under `code/runtime/Group/IMPECT_Project_实施/outputs/`. These local data and outputs are excluded from Git. The checked-in aggregate tables under `results/final_upgrade/` remain available for comparison.

| Output under `local_work/teacher-replay/` | What to look for |
|---|---|
| `preprocessing.json` | Counts and status from the seven preprocessing stages. |
| `kmeans/acceptance.json` | 9,833 development and 4,279 later entries assigned; season totals C0: 4,412, C1: 6,011, C2: 3,689. Entries without a cluster label remain in the assignment ledger. |
| `mining/mining_replay_receipt.json` | Rebuilt paired inputs, order-shuffle test, and frozen-pattern support and coverage on the later matches. |
| `advanced/acceptance.json` | 4,008 fit and 1,312 evaluation episodes (162/54 matches); LEM₃ macro F1 about 0.45791; process mixture vs. K-means density baseline joint log-density difference about +0.15915. |
| `outcomes/acceptance.json` | First-shot coverage, 162 club/style/metric contrasts, and season goal accounting for all 18 clubs. |

The replay fixes K at the reported value, uses the already frozen 48-pattern registry, and uses the released neural parameters for scoring. It does not repeat model selection, train the neural networks from scratch, or regenerate every supplementary analysis and figure. The original exploratory source and settings are retained for inspection. `code/run_project.py plan` lists those historical stages; for the public raw-to-results replay, use `code/teacher_replay.py` as shown above.

## Data and source map

**Data source: IMPECT**, Bundesliga 2023/24, iteration 743, with the provider's shot xG. The [official data revision](https://github.com/ImpectAPI/open-data/tree/d412b35943340d50867a48deddf64fb7b65c6191) and [provider terms](https://github.com/ImpectAPI/open-data/blob/d412b35943340d50867a48deddf64fb7b65c6191/LICENSE.pdf) are public. The replay fetches original provider files directly and verifies their Git blob and SHA-256 hashes. This repository does not redistribute those files or event-level derived data. The separate Football-Data score cross-check is outside the main replay.

- **Preprocessing and association mining:** `code/runtime/Group/IMPECT_Project_实施/src/`, including `build_representation.py`, `build_analytic_samples.py`, `run_apriori_development.py`, `run_prefixspan_development.py`, and `evaluate_sequence_order.py`.
- **K-means:** `code/runtime/output/football_value_redesign_2026-11-26/prototype_tactical_style_preshot_v2.py` contains the production feature and model definitions.
- **Advanced models:** `code/final_upgrade/sequence_process.py`, `neural_event_comparator.py`, and `lem3_comparator.py`.
- **Football outcomes:** `code/final_upgrade/league_diagnostics.py`, `coverage_context.py`, and `code/runtime/output/outcome_causal_audit_2026-11-26/season_decomposition.py`.
- **Research references and mapping to the implementation:** `references/`.
