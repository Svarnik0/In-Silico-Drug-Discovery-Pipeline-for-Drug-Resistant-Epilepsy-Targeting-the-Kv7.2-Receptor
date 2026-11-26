# Script reference (core scripts)

Complete reference for the core scripts: what each one does, how to run it, what it reads and writes. Generated from the code (docstrings, argument parsers, file references) and then checked by hand; **if a script changes, regenerate or edit its entry**.

**Conventions.** Run from the project root. Any script can be started with `python scripts\run.py <name> [arguments]` (sets the import path); core scripts also run directly. *Reads* and *Writes* are file names found in the code (paths are relative to `reports\`, `data\` or `models\`; some are templates with `{}`). The Reads/Writes lists are static: a file may be read only under some options. Scripts marked *run once* refuse to overwrite their result (see the [experiment log](experiment_log.md) for the reason).

Archived experiments (E-numbers that are superseded or purely historical) are indexed in [ARCHIVE.md](ARCHIVE.md); they are not documented one by one.

## Contents

- [0. Top-level entry points](#0-top-level-entry-points)
- [1. Environment, shared libraries and the runner](#1-environment-shared-libraries-and-the-runner)
- [2. Data acquisition and the ChEMBL benchmark](#2-data-acquisition-and-the-chembl-benchmark)
- [3. HTS benchmark and the plain model C2 (frozen)](#3-hts-benchmark-and-the-plain-model-c2-frozen)
- [4. Training pool, extractions and evaluation libraries](#4-training-pool-extractions-and-evaluation-libraries)
- [5. Production models W and C](#5-production-models-w-and-c)
- [6. Vendor library scoring and the Phase 3 filters](#6-vendor-library-scoring-and-the-phase-3-filters)
- [7. Within-series ranking and the logP programme](#7-within-series-ranking-and-the-logp-programme)
- [8. CRO packages and pre-CRO predictions](#8-cro-packages-and-pre-cro-predictions)
- [9. After the lab (Post_CRO) and hit follow-up](#9-after-the-lab-postcro-and-hit-follow-up)
- [10. Evaluation records and gates](#10-evaluation-records-and-gates)
- [11. Phase 1 biology (independent of the models)](#11-phase-1-biology-independent-of-the-models)
- [12. Docking track (closed; kept so the old gates stay reproducible)](#12-docking-track-closed-kept-so-the-old-gates-stay-reproducible)


## 0. Top-level entry points

### `run_pipeline.py`

**The whole pipeline as one modular, skippable driver (data -> models -> vendor table -> CRO design -> round-1 readout).**

*role: driver · 331 lines*

Defines 8 stages and 40 steps (ids `0.1` ... `7.3`) as a table of (script, arguments, outputs, prerequisites, kind). A step is DONE when all its outputs exist; ONE-TIME steps are never rerun from it; LONG steps need confirmation. Calls `scripts\run.py` for each step. Full option list and rules: [RUNNING.md](RUNNING.md#the-driver-run_pipelinepy).

| Option | Default | Notes |
|---|---|---|
| `--status` / `--list` / `--dry-run` / `--run` | | what to show or do (status is the default) |
| `--stages`, `--only`, `--from`, `--to`, `--skip` | | select steps |
| `--rerun`, `--reason` | | rerun a done step; the reason is required and logged |
| `--allow-one-time`, `--keep-going`, `--yes` | | |
| `--workers` | 8 | |
| `--catalogue`, `--lab-results`, `--tag` | | user inputs for steps 4.4 and 7.3 |

**Reads:** the `produces` / `needs` files of each step (see `STEPS` in the script). **Writes:** `logs\pipeline_<time>.log`, `reports\pipeline_run_<time>.json`. Does not include the E229e / pre-CRO scripts.

### `main.py` (project root)

**Older entry point: runs the Phase 0-2 groundwork steps of the closed docking track.**

*role: driver · 77 lines*

```
python main.py                          # check, pdb, chembl, inspect, structures
python main.py --steps geo geo_inspect
python main.py --steps benchmark receptors protonate check_receptors
python main.py --steps decoys baseline
python main.py --steps pdbqt redock
python main.py --refresh                # re-download ChEMBL data
```

Steps map to scripts: check -> `check_environment`, pdb/chembl/inspect/structures/benchmark/receptors/protonate/check_receptors/decoys/baseline/pdbqt/redock -> `chembl_track\*`, geo/geo_inspect -> `download_geo`/`inspect_geo`. Stops at the first failing step. Longer or argument-taking scripts (`dock_benchmark`, `evaluate_docking`, `analyze_expression`, the HTS scripts) are run directly.

## 1. Environment, shared libraries and the runner

### `run_pipeline.py`

**The whole pipeline as one modular, skippable driver (data -> models -> vendor table -> CRO design -> round-1 readout).**

*role: driver · 331 lines · not an experiment*

Run from the project root as `python run_pipeline.py`. Executes steps `0.1`-`7.3` through `run.py`; skips steps whose outputs exist; never reruns a done one-time step; writes `logs\pipeline_<time>.log` and `reports\pipeline_run_<time>.json`. Full description and step table: [RUNNING.md](RUNNING.md#the-two-drivers). It does not include the E229e route (run by hand).

| Option | Default | Notes |
|---|---|---|
| `--status` | | table of every step (default when no other action) |
| `--list` | | one line per step |
| `--dry-run` | | print what would run |
| `--run` | | execute every TODO step in order |
| `--stages` | | comma list of stages 0-7 |
| `--only` / `--from` / `--to` / `--skip` | | step selection by id (e.g. `5.1`) |
| `--rerun` | | rerun named steps; needs `--reason` |
| `--reason` | | text written to the run log |
| `--allow-one-time` | | permit a one-time step that is NOT yet done |
| `--keep-going` | | continue after a failed or blocked step |
| `--yes` | | confirm LONG steps (3.1, 3.2, 5.1) non-interactively |
| `--workers` | 8 | passed to steps that take `--workers` |
| `--catalogue` | | vendor catalogue CSV for step 4.4 |
| `--lab-results` | | lab file for step 7.3 |
| `--tag` | | tag for step 7.3 |

**Writes:** `logs\pipeline_*.log`, `reports\pipeline_run_*.json`

### `main.py` (project root)

**First-phase driver for the closed docking track and the Phase 1 biology downloads.**

*role: driver (old) · 77 lines*

```
python main.py                                  # check, pdb, chembl, inspect, structures
python main.py --steps geo geo_inspect
python main.py --steps benchmark receptors protonate check_receptors
python main.py --steps decoys baseline
python main.py --steps pdbqt redock
python main.py --refresh                        # re-download ChEMBL
```

Steps: `check`, `pdb`, `chembl`, `inspect`, `structures`, `geo`, `geo_inspect`, `benchmark`, `receptors`, `protonate`, `check_receptors`, `decoys`, `baseline`, `pdbqt`, `redock`. Scripts that need arguments (`dock_benchmark`, `evaluate_docking`, `analyze_expression`) and the HTS scripts are run directly. Stops on the first failing step. Superseded for current work by `run_pipeline.py`.


### `check_environment.py`

**Phase 0 smoke test: libraries, external tools (incl. the Windows Vina .exe) and folders.**

*role: pipeline entry · 95 lines*

**Uses project modules:** `common`

### `run.py`

**Runs any project script wherever it lives (core, chembl_track, archive) with the correct import path; `--list`, `--where`, `--check`.**

*role: runner · 75 lines*

Run any project script wherever it lives (scripts\, scripts\chembl_track\, scripts\archive\*\) with the right import path. python scripts\run.py <script_name> [script arguments] e.g. python scripts\run.py e212_retrain_pool --workers 8 python scripts\run.py --list [text] list scripts (core + archive) whose name contains text python scripts\run.py --where <script_name> print where it is python scripts\run.py --check pre-flight against scripts\pipeline_manifest.csv (NOT PRESENT in the project: fails; use run_pipeline.py --status)

**Usage**

```
python scripts\run.py <script_name> [script arguments]     e.g.  python scripts\run.py e212_retrain_pool --workers 8
python scripts\run.py --list [text]                        list scripts (core + archive) whose name contains text
python scripts\run.py --where <script_name>                print where it is
python scripts\run.py --check                              pre-flight against scripts\pipeline_manifest.csv (NOT PRESENT in the project: fails; use run_pipeline.py --status)
python scripts\x.py); archived experiments need this runner (or PYTHONPATH set to scripts and the archive folder).
```

**Reads:** `pipeline_manifest.csv` (only for `--check`; the file does not exist, so `--check` fails)

### `common.py`

**Shared paths and helpers for the KCNQ2 / drug-resistant epilepsy in silico project.**

*role: library module · 88 lines*

### `chem_utils.py`

**Chemistry helpers shared by the HTS pipeline and the ChEMBL-track scripts.**

*role: library module · 104 lines*

**Reads:** `kv7_benchmark_compounds.csv`

**Uses project modules:** `common`

### `stats_utils.py`

**Statistics helpers shared by the HTS pipeline and the ChEMBL-track scripts.**

*role: library module · 64 lines*

**Uses project modules:** `metrics`

### `metrics.py`

**Small, dependency-light metrics shared by the baseline and (later) docking evaluations.**

*role: library module · 67 lines*


## 2. Data acquisition and the ChEMBL benchmark

### `chembl_track/download_chembl.py`

**Download human KCNQ1-KCNQ5 targets and their bioactivity records from ChEMBL.**

*role: pipeline entry · 203 lines*

**Usage**

```
python scripts/chembl_track/download_chembl.py             # reuse cache when present
python scripts/chembl_track/download_chembl.py --refresh   # re-download everything
```

| Option | Default | Notes |
|---|---|---|
| `--refresh` | (flag) | ignore cache and re-download |

**Reads:** `/status.json`, `_activities.json`

**Writes:** `chembl_download_manifest.json`, `kcnq_targets.csv`, `kv7_activity_raw.csv`

**Uses project modules:** `common`

### `chembl_track/inspect_chembl.py`

**Inspect the raw ChEMBL Kv7 download and prepare files for Phase 2 labeling.**

*role: pipeline entry · 145 lines*

**Reads:** `kv7_activity_raw.csv`

**Writes:** `activity_summary_by_target.csv`, `kv7_activity_review.csv`, `kv7_assay_review_template.csv`

**Uses project modules:** `common`, `labeling`

### `chembl_track/apply_assay_labels.py`

**Create data/processed/kv7_assay_labels.csv from the assay review template.**

*role: pipeline entry · 109 lines · refuses to overwrite without a force flag*

**Usage**

```
python scripts/chembl_track/apply_assay_labels.py
python scripts/chembl_track/apply_assay_labels.py --input kv7_assay_review_template_v2.csv
```

| Option | Default | Notes |
|---|---|---|
| `--input` | str(DIRS['chembl_raw'] / 'kv7_assay_review_template.csv') |  |
| `--output` | str(DIRS['processed'] / 'kv7_assay_labels.csv') |  |
| `--force` | (flag) | overwrite an existing labels file |

**Reads:** `kv7_assay_labels.csv`, `kv7_assay_review_template.csv`

**Uses project modules:** `common`

### `chembl_track/labeling.py`

**Keyword helpers that PROPOSE opener/blocker labels for ChEMBL assay descriptions.**

*role: pipeline entry · 50 lines*

### `chembl_track/build_benchmark.py`

**Phase 2 groundwork: turn the labeled ChEMBL data into a clean compound table for benchmarking.**

*role: pipeline entry · 193 lines*

**Usage**

```
python scripts/chembl_track/build_benchmark.py [--active-pec50 5.0] [--cluster-cutoff 0.6]
```

| Option | Default | Notes |
|---|---|---|
| `--active-pec50` | 5.0 | pEC50 threshold for 'potent' (5 = 10 uM) |
| `--cluster-cutoff` | 0.6 | Butina distance cutoff (1 - Tanimoto) |
| `--folds` | 5 |  |

**Reads:** `kv7_activity_raw.csv`, `kv7_assay_labels.csv`, `kv7_benchmark_compounds.csv`, `reference_ligands.csv`

**Writes:** `benchmark_summary.json`

**Uses project modules:** `chem_utils`, `common`

### `download_pubchem_hts.py`

**Download the PubChem KCNQ2 potentiator HTS data for the HTS validation (docs/experiment_log.md, "FROZEN HTS plan").**

*role: pipeline entry · 139 lines*

**Usage**

```
python scripts/download_pubchem_hts.py --describe
python scripts/download_pubchem_hts.py --download [--n-inactives 10000] [--seed 0]
```

| Option | Default | Notes |
|---|---|---|
| `--describe` | (flag) |  |
| `--download` | (flag) |  |
| `--n-inactives` | 10000 |  |
| `--seed` | 0 |  |

**Reads:** `_cids.txt`, `pubchem_hts_compounds.csv`

**Writes:** `_summary.json`, `aid{}_summary.json`

**Uses project modules:** `common`

### `pubchem_kcnq2_fetch.py`

**E78 step 1: build the KCNQ2 screen groups (P, H_art, H_unc, H_sel, R) from PubChem BioAssay tables.**

*role: library module · 121 lines · declared in the experiment log*

**Usage**

```
python scripts/pubchem_kcnq2_fetch.py [--n-ref 2000]
```

| Option | Default | Notes |
|---|---|---|
| `--n-ref` | 2000 |  |

**Reads:** `.gz`, `.zip`

**Writes:** `e78_pubchem_groups.csv`

**Uses project modules:** `common`

### `fetch_unused_inactives.py`

**E48 step 1: fetch a random sample of the AID 2239 primary inactives that are NOT in our benchmark (never used for training or validation).**

*role: pipeline entry · 36 lines*

**Usage**

```
python scripts/fetch_unused_inactives.py [--n 5000]       (about 10 minutes for 5,000)
```

| Option | Default | Notes |
|---|---|---|
| `--n` | 5000 |  |

**Reads:** `hts_excluded.csv`, `hts_split.csv`, `pubchem_hts_compounds.csv`

**Writes:** `hts_unused_inactives.csv`

**Uses project modules:** `common`, `download_pubchem_hts`

### `fetch_cross_assay.py`

**Step 2b of the quality plan (E32): for every HTS compound, how often was it active in the OTHER flux assays? Reads the roles you assigned in data/processed/cross_assay_aids.csv (columns aid, role; roles: unrelated | kcnq_family | ignore), downloads the active/inactive CID lists (cached in data/raw/pubchem/) and writes data/processed/hts_cross_assay.csv: cid, tested_unrel, active_unrel, tested_kcnq, active_kcnq, promisc_unrel (active/tested, NaN if tested < 3), artefact_flag (active in >= 2 unrelated assays) It then prints a built-in sanity check (descriptive, no gate): among flux-confirmed DEV positives, the artefact_flag rate in - positives that PASSED patch clamp (AID 2603 active) vs FAILED it (2603 inactive): the idea predicts a LOWER rate in the passers; - thiocarbonyl positives (the E24 sulfur class) vs other positives.**

*role: pipeline entry · 81 lines*

Step 2b of the quality plan (E32): for every HTS compound, how often was it active in the OTHER flux assays? Reads the roles you assigned in data/processed/cross_assay_aids.csv (columns aid, role; roles: unrelated | kcnq_family | ignore), downloads the active/inactive CID lists (cached in data/raw/pubchem/) and writes data/processed/hts_cross_assay.csv: cid, tested_unrel, active_unrel, tested_kcnq, active_kcnq, promisc_unrel (active/tested, NaN if tested < 3), artefact_flag (active in >= 2 unrelated assays) It then prints a built-in sanity check (descriptive, no gate): among flux-confirmed DEV positives, the artefact_flag rate in - positives that PASSED patch clamp (AID 2603 active) vs FAILE...

**Usage**

```
python scripts/fetch_cross_assay.py
```

**Reads:** `cross_assay_aids.csv`, `hts_split.csv`

**Writes:** `hts_cross_assay.csv`

**Uses project modules:** `common`, `download_pubchem_hts`

### `set_cross_assay_roles.py`

**Fills the 'role' column of data/processed/cross_assay_aids.csv with the roles declared in log entry E32 (decided from the assay names, before any outcome).**

*role: pipeline entry · 32 lines · run once*

**Usage**

```
python scripts/set_cross_assay_roles.py
```

**Reads:** `cross_assay_aids.csv`

**Uses project modules:** `common`

### `cross_activity_model.py`

**E34: a model for 'cross-active' HTS positives, i.e. flux-confirmed KCNQ2 hits that were ALSO active in a potentiator-mode thallium-flux assay on another channel (AID 1511, hERG 'protect from block').**

*role: pipeline entry · 169 lines*

**Usage**

```
python scripts/cross_activity_model.py [--workers 4] [--n-boot 2000]
```

| Option | Default | Notes |
|---|---|---|
| `--workers` | 4 |  |
| `--n-boot` | 2000 |  |

**Reads:** `hts_cross_labels.csv`, `hts_split.csv`

**Writes:** `_xact.csv`, `cross_activity.joblib`, `cross_activity_model.json`, `{}_xact.csv`

**Uses project modules:** `common`, `download_pubchem_hts`, `metrics`, `stats_utils`, `train_hts_models`, `transfer_chembl_test`

### `bindingdb_extract.py`

**Extract the KCNQ2 / KCNQ3 rows from the big BindingDB TSV zip files (streamed straight from the zip; nothing is unzipped to disk).**

*role: pipeline entry · 61 lines*

**Usage**

```
python scripts\bindingdb_extract.py data\external\bindingdb_kcnq.tsv PATENTS.zip ARTICLES.zip
```

**Reads:** `.tsv`

### `bindingdb_worklist.py`

**E52: what is in the BindingDB KCNQ extract? (descriptive; rules declared in docs/experiment_log.md before the run) Reads data/external/bindingdb_kcnq.tsv (from bindingdb_extract.py) and, per patent / article, reports how many KCNQ2/KCNQ3 rows and compounds it holds, how many have an EC50 <= 10 uM (candidate positives), how many are clearly inactive (EC50 > 30 uM or '>' qualifier with a value >= 30 uM), and - the point of this script - how many of the candidate positives are NEW: not in our ChEMBL Kv7 benchmark (connectivity key, all classes) and novel against the HTS positives (max Morgan-r2 Tanimoto < 0.40 AND Murcko scaffold absent from the HTS set; the G-C definition).**

*role: pipeline entry · 183 lines · declared in the experiment log*

**Usage**

```
python scripts/bindingdb_worklist.py [--tsv data/external/bindingdb_kcnq.tsv]
```

| Option | Default | Notes |
|---|---|---|
| `--tsv` | 'data/external/bindingdb_kcnq.tsv' |  |

**Reads:** `data/external/bindingdb_kcnq.tsv`, `hts_split.csv`, `kv7_benchmark_compounds.csv`

**Writes:** `bindingdb_candidates.csv`, `bindingdb_worklist.csv`

**Uses project modules:** `common`


## 3. HTS benchmark and the plain model C2 (frozen)

### `build_hts_benchmark.py`

**Build the HTS benchmark and its frozen split (docs/hts_model_plan.md, sections 3, 4 and 7).**

*role: pipeline entry · 224 lines*

**Usage**

```
python scripts/build_hts_benchmark.py
```

| Option | Default | Notes |
|---|---|---|
| `--cluster-cutoff` | 0.6 |  |
| `--overwrite` | (flag) |  |
| `--no-fetch-2558` | (flag) |  |

**Reads:** `hts_split.csv`, `hts_split_report.json`, `kv7_benchmark_compounds.csv`, `pubchem_hts_compounds.csv`

**Writes:** `hts_excluded.csv`

**Uses project modules:** `chem_utils`, `common`, `download_pubchem_hts`

### `evaluate_hts.py`

**HTS validation (docs/experiment_log.md, "FROZEN HTS plan" and its amendment).**

*role: pipeline entry · 186 lines · run once*

**Usage**

```
python scripts/evaluate_hts.py
```

| Option | Default | Notes |
|---|---|---|
| `--n-boot` | 2000 |  |
| `--min-positives` | 30 |  |
| `--near-dup` | 0.7 |  |

**Reads:** `kv7_benchmark_compounds.csv`, `pubchem_hts_compounds.csv`

**Writes:** `hts_evaluation.json`, `hts_scores.csv`

**Uses project modules:** `chem_utils`, `common`, `metrics`, `stats_utils`

### `train_hts_models.py`

**Dev-fold development of the HTS models (docs/hts_model_plan.md section 5, experiment_log E14).**

*role: pipeline entry · 343 lines*

**Usage**

```
python scripts/train_hts_models.py                 (add --quick for a fast smoke test)
python scripts/train_hts_models.py --variants      (also fits V1 and V2; rewrites hts_final_candidate.json with the same rule)
```

| Option | Default | Notes |
|---|---|---|
| `--quick` | (flag) |  |
| `--workers` | 4 |  |
| `--n-boot` | 300 |  |
| `--variants` | (flag) | also fit V1 (C2 + atom pairs + MACCS) and V2 (C2 + Gobbi Pharm2D) |

**Reads:** `hts_split.csv`, `kv7_benchmark_compounds.csv`

**Writes:** `hts_dev_oof_scores.csv`, `hts_dev_results.csv`, `hts_final_candidate.json`

**Uses project modules:** `chem_utils`, `common`, `metrics`, `stats_utils`

### `locked_hts_test.py`

**SINGLE-USE locked test of the frozen HTS candidate (docs/hts_model_plan.md, gates P.1-P.5).**

*role: pipeline entry · 237 lines · single-use (refuses to rerun) · run once*

**Usage**

```
python scripts/locked_hts_test.py --confirm-single-use
```

| Option | Default | Notes |
|---|---|---|
| `--confirm-single-use` | (flag) |  |
| `--force-rerun` | (flag) |  |
| `--expect-split-sha` | FROZEN_SPLIT_SHA |  |
| `--n-boot` | 1000 |  |
| `--workers` | 4 |  |
| `--p5-diagnostic` | 0 | POST HOC diagnostic of gate P.5: train N label-shuffled models (different seeds) and score the locked rows. Needs the locked test to have been run already; never touches the results, the marker or the gate verdicts. |

**Reads:** `hts_final_candidate.json`, `hts_locked_done.json`, `hts_split.csv`, `kv7_benchmark_compounds.csv`

**Writes:** `hts_locked_results.json`, `hts_locked_scores.csv`, `hts_p5_diagnostic.json`

**Uses project modules:** `chem_utils`, `common`, `metrics`, `stats_utils`, `train_hts_models`

### `applicability_domain.py`

**Applicability-domain (AD) flag for the frozen HTS model C2 (docs/experiment_log.md, E23, declared BEFORE this was run).**

*role: pipeline entry · 279 lines · declared in the experiment log*

**Usage**

```
python scripts/applicability_domain.py --library FILE.csv [--smiles-col smiles] [--include-locked]
python scripts/applicability_domain.py [--quick] [--n-boot 500]
```

| Option | Default | Notes |
|---|---|---|
| `--quick` | (flag) | smoke test on a 6,000-compound dev subsample (thresholds written but unusable) |
| `--n-boot` | 500 |  |
| `--library` |  | CSV of compounds to flag (library mode) |
| `--smiles-col` | 'smiles' |  |
| `--include-locked` | (flag) | library mode: also use locked compounds as reference (only if the locked test is done) |
| `--out` |  |  |

**Reads:** `ad_flags_library.csv`, `hts_dev_oof_scores.csv`, `hts_locked_done.json`, `hts_split.csv`

**Writes:** `hts_ad_dev_flags.csv`, `hts_ad_dev_validation.csv`, `hts_ad_thresholds.json`

**Uses project modules:** `chem_utils`, `common`, `evaluate_hts`, `metrics`, `stats_utils`

### `bagged_c2.py`

**Default scoring recipe adopted in E72 (bagging, described as VARIANCE REDUCTION, not as an accuracy gain): the 8-model bootstrap bag of C2.**

*role: library module · 33 lines*

**Uses project modules:** `transfer_chembl_test`

### `report_scores_with_tier.py`

**Report C2 scores with the applicability-domain tier next to them (E23/E25).**

*role: library module · 88 lines*

**Usage**

```
python scripts/report_scores_with_tier.py --table reports/ad_flags_library.csv --score-col score_C2 --id-col cid
python scripts/report_scores_with_tier.py --table scores.csv --flags reports/ad_flags_library.csv --id-col cid --score-col score_C2
python scripts/report_scores_with_tier.py --dev
```

| Option | Default | Notes |
|---|---|---|
| `--table` |  |  |
| `--flags` |  |  |
| `--dev` | (flag) | use dev out-of-fold C2 scores and tiers (reports/hts_ad_dev_flags.csv) |
| `--id-col` | 'cid' |  |
| `--score-col` | 'score_C2' |  |
| `--top` | 25 |  |
| `--out` |  |  |

**Reads:** `hts_ad_dev_flags.csv`, `scores_with_tier.csv`

**Uses project modules:** `common`

### `transfer_chembl_test.py`

**Step 3 of the quality plan (E33): does adding ChEMBL Kv7 opener data to C2 help? Declared BEFORE any real run (see log E33).**

*role: library module · 230 lines · declared in the experiment log*

**Usage**

```
python scripts/transfer_chembl_test.py [--workers 4] [--n-boot 2000] [--skip-hts] [--quick]     (about 20-40 min; --quick only for a smoke test)
```

| Option | Default | Notes |
|---|---|---|
| `--workers` | 4 |  |
| `--n-boot` | 2000 |  |
| `--skip-hts` | (flag) |  |
| `--quick` | (flag) |  |

**Reads:** `hts_final_candidate.json`, `hts_split.csv`, `kv7_benchmark_compounds.csv`, `kv7_decoys.csv`

**Writes:** `transfer_gc_positives.csv`, `transfer_test.json`

**Uses project modules:** `common`, `metrics`, `stats_utils`, `train_hts_models`

### `gc_v2_decoys.py`

**E48 step 2: G-C with a second decoy set (declared before the real run; no new model).**

*role: library module · 122 lines · declared in the experiment log*

**Usage**

```
python scripts/gc_v2_decoys.py [--workers 4] [--n-boot 2000] [--quick]         (about 6 min)
```

| Option | Default | Notes |
|---|---|---|
| `--workers` | 4 |  |
| `--n-boot` | 2000 |  |
| `--quick` | (flag) |  |

**Reads:** `hts_final_candidate.json`, `hts_split.csv`, `hts_unused_inactives.csv`, `kv7_benchmark_compounds.csv`, `kv7_decoys.csv`

**Writes:** `gc_v2_decoys.json`

**Uses project modules:** `chem_utils`, `common`, `train_hts_models`, `transfer_chembl_test`

### `gc_v3_matched.py`

**E49: G-C against PROPERTY-MATCHED unused-MLSMR decoys (G-C3), and a re-read of the E47 'fewer negatives' trend on it.**

*role: pipeline entry · 145 lines*

**Usage**

```
python scripts/gc_v3_matched.py [--workers 4] [--n-boot 2000] [--draws 5] [--per-pos 50] [--quick]     (about 8 min)
```

| Option | Default | Notes |
|---|---|---|
| `--workers` | 4 |  |
| `--n-boot` | 2000 |  |
| `--draws` | 5 |  |
| `--per-pos` | 50 |  |
| `--quick` | (flag) |  |

**Reads:** `hts_final_candidate.json`, `hts_split.csv`, `hts_unused_inactives.csv`, `kv7_benchmark_compounds.csv`, `kv7_decoys.csv`

**Writes:** `gc_v3_matched.json`

**Uses project modules:** `chem_utils`, `common`, `gc_v2_decoys`, `train_hts_models`, `transfer_chembl_test`


## 4. Training pool, extractions and evaluation libraries

### `build_medchem_pool.py`

**E63 step 1 (data only, no model, no verdict): build a pool of published med-chem compounds that are NOT Kv7 openers, to serve as style-matched decoys.**

*role: pipeline entry · 100 lines*

**Usage**

```
python scripts/build_medchem_pool.py [--max-pages 3]     (about 5-15 minutes; resumable)
```

| Option | Default | Notes |
|---|---|---|
| `--max-pages` | 3 |  |

**Reads:** `e63_pool_cache.json`

**Writes:** `e63_medchem_pool.csv`, `e63_pool_targets.csv`

**Uses project modules:** `common`

### `e54_filter.py`

**E54 step: novelty filter and pooled series count for a parsed extraction (default: reports/e54_source1_parsed.csv).**

*role: pipeline entry · 46 lines*

**Usage**

```
python scripts/e54_filter.py [--file reports/e54_source1_parsed.csv]
```

| Option | Default | Notes |
|---|---|---|
| `--file` | 'reports/e54_source1_parsed.csv' |  |

**Reads:** `data/processed/hts_split.csv`, `data/processed/kv7_benchmark_compounds.csv`, `reports/bindingdb_candidates.csv`, `reports/e54_source1_parsed.csv`

**Writes:** `_novel.csv`

### `e133_overlap_audit.py`

**E133 (declared in docs/experiment_log.md BEFORE it is run): structure-level overlap audit.**

*role: library module · 163 lines · declared in the experiment log*

**Usage**

```
python scripts\e133_overlap_audit.py [--workers 8] [--n-boot 2000]
```

| Option | Default | Notes |
|---|---|---|
| `--workers` | 4 |  |
| `--n-boot` | 2000 |  |

**Reads:** `e110_overlap_table.csv`, `e128c_scores.csv`, `e78_pubchem_groups.csv`, `e78_scores.csv`, `hts_split.csv`

**Writes:** `e133_result.json`

**Uses project modules:** `chem_utils`, `common`, `company_eval`

### `e166_new_source_audit.py`

**E166 (declared in docs/experiment_log.md BEFORE it is run): overlap and novelty audit of the new paper compounds (2026-11-21 amendment 2: also reports\e171_wang_grtx_rows.csv (Wang 2024 compound 1025c; GRT-X is grey and dropped) and reports\e172_knopp_patent_rows.csv (Knopp US9481653, 101 ACTIVE rows; the 44 +/- rows are grey and dropped; EVALUATION-ONLY locked-set candidates, never trained on: the Knopp rows are not read by the training scripts E168-E170, which merge only the e166/e167 CSVs); reports\e166_new_paper_compounds.csv AND, by the 2026-11-21 amendment, reports\e167_new_paper_compounds_2.csv: Bock 2019, Yang 2018, HN37, Ostacolo 2020; grey rows dropped; QI2011 pyrazolo[1,5-a]pyrimidin-7(4H)-ones 25 rows, ZHANG2025 benzothiazoles 7, SCR2682 1) before any of them is used for anything.**

*role: pipeline entry · 91 lines · declared in the experiment log*

E166 (declared in docs/experiment_log.md BEFORE it is run): overlap and novelty audit of the new paper compounds (2026-11-21 amendment 2: also reports\e171_wang_grtx_rows.csv (Wang 2024 compound 1025c; GRT-X is grey and dropped) and reports\e172_knopp_patent_rows.csv (Knopp US9481653, 101 ACTIVE rows; the 44 +/- rows are grey and dropped; EVALUATION-ONLY locked-set candidates, never trained on: the Knopp rows are not read by the training scripts E168-E170, which merge only the e166/e167 CSVs); reports\e166_new_paper_compounds.csv AND, by the 2026-11-21 amendment, reports\e167_new_paper_compounds_2.csv: Bock 2019, Yang 2018, HN37, Ostacolo 2020; grey rows dropped; QI2011 pyrazolo[1,5-a]pyrimi...

**Usage**

```
python scripts\e166_new_source_audit.py
```

**Reads:** `bindingdb_candidates.csv`, `e112b_trainable.csv`, `e112d_robust_rows_d_chembl.csv`, `e166_new_paper_compounds.csv`, `e167_new_paper_compounds_2.csv`, `e171_wang_grtx_rows.csv`, `e172_knopp_patent_rows.csv`, `e75_compounds.csv`, `e75b_ml213_compounds.csv`, `e75c_hernandez_compounds.csv`, `e77a_liu_compounds.csv`, `e77b_amato_compounds.csv`, `e81_musella_compounds.csv`, `hts_split.csv`

**Writes:** `e166_audit_rows.csv`

**Uses project modules:** `chembl_variant_eval`, `common`, `company_eval`, `e133_overlap_audit`, `icagen_eval`

### `build_e167_papers.py`

**(no docstring)**

*role: pipeline entry · 73 lines*

**Reads:** `7110d117-jm0c02252_si_002.csv`, `fccbcbef-jm9b00796_si_003.csv`

**Writes:** `e167_new_paper_compounds_2.csv`

### `e185_paper_table_overlap.py`

**E185 (declared in docs/experiment_log.md BEFORE it is run; descriptive, no gate): overlap of the extracted paper-table series with the training pool.**

*role: pipeline entry · 387 lines · declared in the experiment log*

**Usage**

```
python scripts\e185_paper_table_overlap.py --workers 8      (no fits; about a minute)
```

| Option | Default | Notes |
|---|---|---|
| `--workers` | 4 |  |
| `--n-boot` | 5000 |  |
| `--assign` | 10 |  |
| `--seeds` | 10 |  |
| `--repeats` | 3 |  |
| `--folds` | 6 |  |
| `--ladder` | (flag) |  |
| `--quick` | (flag) |  |
| `--drop-borderline` | (flag) |  |
| `--source` | 'chembl' |  |
| `--caliper` | 0.1 |  |
| `--score-locked` | (flag) |  |
| `--layers` | 'AB' |  |
| `--min-pos` | 8 |  |
| `--a-repeats` | 5 |  |
| `--only` | '' |  |
| `--merge-angelini` | (flag) |  |

**Reads:** `bindingdb_candidates.csv`, `e112b_trainable.csv`, `e166_audit_rows.csv`, `e166_new_paper_compounds.csv`, `e167_new_paper_compounds_2.csv`, `e171_wang_grtx_rows.csv`, `e172_knopp_patent_rows.csv`, `e54_s4_parsed.csv`, `e54_s4_parsed_novel.csv`, `e63_medchem_pool.csv`, `e75_compounds.csv`, `e75b_ml213_compounds.csv`, `e77a_liu_compounds.csv`, `e77b_amato_compounds.csv`

**Writes:** `e185_series_not_in_pool.csv`

**Uses project modules:** `chem_utils`, `chembl_variant_eval`, `common`, `company_eval`, `gc_v2_decoys`, `icagen_eval`, `loco_company_eval`, `train_hts_models`, `transfer_chembl_test`

### `build_all_extractions.py`

**Combine every extracted compound table (papers, patents) into ONE csv: reports\all_extractions_combined.csv.**

*role: pipeline entry · 52 lines*

**Usage**

```
python scripts\build_all_extractions.py   (run from the project root; missing files are skipped and listed)
```

**Reads:** `e166_new_paper_compounds.csv`, `e167_new_paper_compounds_2.csv`, `e171_wang_grtx_rows.csv`, `e172_knopp_patent_rows.csv`, `e186_legacy_patent_rows.csv`, `e187_biohaven_wo2023133256_rows.csv`, `e189_zhimeng_us11365181_rows.csv`, `e190_hansoh_wo2024067819_rows.csv`, `e191_valeant_us8293911_rows.csv`, `e192_biohaven_wo2023164537_rows.csv`, `e195_simcere_wo2014048165_rows.csv`, `e199_lundbeck_us10590067_rows.csv`, `e200_icagen_roche_us20240316020_rows.csv`, `e201_biohaven_wo2023164536_rows.csv`

**Writes:** `all_extractions_combined.csv`

### `company_eval.py`

**E54b: company-wise test. Does plain C2 rank the 82 novel Angelini positives (WO2024121046, Kv7.2/7.3 patch clamp) above property-matched decoys, as it ranked the 80 Icagen positives (E53d)? Declared in docs/experiment_log.md BEFORE this script was run.**

*role: library module · 173 lines · declared in the experiment log*

**Usage**

```
python scripts/company_eval.py [--workers 4] [--n-boot 5000] [--per-pos 50] [--quick]
```

| Option | Default | Notes |
|---|---|---|
| `--workers` | 4 |  |
| `--n-boot` | 5000 |  |
| `--per-pos` | 50 |  |
| `--quick` | (flag) |  |

**Reads:** `bindingdb_candidates.csv`, `e54_source2_parsed_novel.csv`, `hts_final_candidate.json`, `hts_split.csv`, `hts_unused_inactives.csv`

**Writes:** `company_eval.json`

**Uses project modules:** `chem_utils`, `common`, `gc_v2_decoys`, `icagen_eval`, `train_hts_models`, `transfer_chembl_test`

### `icagen_eval.py`

**E53d: does plain C2 rank the 80 verified Icagen positives (2 patents, 8 Butina series) above property-matched decoys? Declared in docs/experiment_log.md BEFORE this script was run.**

*role: library module · 163 lines · declared in the experiment log*

**Usage**

```
python scripts/icagen_eval.py [--workers 4] [--n-boot 5000] [--per-pos 50] [--quick]     (about 3 min)
```

| Option | Default | Notes |
|---|---|---|
| `--workers` | 4 |  |
| `--n-boot` | 5000 |  |
| `--per-pos` | 50 |  |
| `--quick` | (flag) |  |

**Reads:** `bindingdb_candidates.csv`, `hts_final_candidate.json`, `hts_split.csv`, `hts_unused_inactives.csv`

**Writes:** `icagen_eval.json`

**Uses project modules:** `chem_utils`, `common`, `gc_v2_decoys`, `train_hts_models`, `transfer_chembl_test`

### `chembl_variant_eval.py`

**E62 (= D4 of E44): does adding ChEMBL Kv7 data to C2 help where it can be tested fairly? Declared in docs/experiment_log.md BEFORE this script was run.**

*role: library module · 275 lines · run once · declared in the experiment log*

**Usage**

```
python scripts/chembl_variant_eval.py [--workers 4] [--n-boot 5000] [--per-pos 50] [--quick]
```

| Option | Default | Notes |
|---|---|---|
| `--workers` | 4 |  |
| `--n-boot` | 5000 |  |
| `--per-pos` | 50 |  |
| `--quick` | (flag) |  |

**Reads:** `bindingdb_candidates.csv`, `d4_confirmation_done.json`, `e54_s3_parsed_novel.csv`, `e54_s5a_parsed_novel.csv`, `e54_s5b_parsed_novel.csv`, `e54_source2_parsed_novel.csv`, `hts_final_candidate.json`, `hts_split.csv`, `hts_unused_inactives.csv`, `kv7_benchmark_compounds.csv`

**Writes:** `chembl_variant_eval.json`

**Uses project modules:** `chem_utils`, `common`, `company_eval`, `gc_v2_decoys`, `icagen_eval`, `train_hts_models`, `transfer_chembl_test`

### `loco_company_eval.py`

**E66 (route 3): leave-one-company-out training with other companies' patent positives.**

*role: library module · 353 lines · declared in the experiment log*

**Usage**

```
python scripts/loco_company_eval.py [--workers 4] [--n-boot 5000] [--seeds 3] [--quick]     (about 37 fits; allow roughly an hour and a half)
```

| Option | Default | Notes |
|---|---|---|
| `--workers` | 4 |  |
| `--n-boot` | 5000 |  |
| `--seeds` | 3 |  |
| `--quick` | (flag) |  |

**Reads:** `bindingdb_candidates.csv`, `e54_s4_parsed.csv`, `e54_s4_parsed_novel.csv`, `e63_medchem_pool.csv`, `e66_tr_confirmation_done.json`, `hts_final_candidate.json`, `hts_split.csv`, `hts_unused_inactives.csv`, `kv7_benchmark_compounds.csv`

**Writes:** `loco_company_eval.json`

**Uses project modules:** `chem_utils`, `chembl_variant_eval`, `common`, `company_eval`, `gc_v2_decoys`, `icagen_eval`, `train_hts_models`, `transfer_chembl_test`

### `gf_followup_eval.py`

**E103: is the GF result of E69 (C2 + chemprop initialised from CheMeleon, EN_GF) robust and useful on the screen side? Declared in docs/experiment_log.md BEFORE it is run.**

*role: library module · 344 lines · declared in the experiment log*

**Usage**

```
python scripts/gf_followup_eval.py [--workers 8] [--n-boot 3000] [--per-pos 50]   (several minutes to an hour: chemprop predicts about 60-80k molecules once)
```

| Option | Default | Notes |
|---|---|---|
| `--workers` | 4 |  |
| `--n-boot` | 3000 |  |
| `--per-pos` | 50 |  |

**Reads:** `bindingdb_candidates.csv`, `e103_gf_cache.pkl`, `e63_medchem_pool.csv`, `e78_scores.csv`, `hts_split.csv`, `hts_unused_inactives.csv`, `kv7_benchmark_compounds.csv`

**Writes:** `e103_potency_sets.csv`

**Uses project modules:** `analog_ranking_suite`, `artefact_rules_eval`, `chem_utils`, `chembl_variant_eval`, `common`, `company_eval`, `gc_v2_decoys`, `icagen_eval`, `potency_graded_eval`, `potency_replication_eval`, `pretrained_views_eval`, `screen_series_eval`, `style_matched_eval`, `transfer_chembl_test`

### `style_matched_eval.py`

**E63 / E63b: yardstick repair.**

*role: library module · 229 lines · declared in the experiment log*

**Usage**

```
python scripts/style_matched_eval.py [--workers 4] [--n-boot 5000] [--per-pos 50] [--quick]
```

| Option | Default | Notes |
|---|---|---|
| `--workers` | 4 |  |
| `--n-boot` | 5000 |  |
| `--per-pos` | 50 |  |
| `--quick` | (flag) |  |

**Reads:** `bindingdb_candidates.csv`, `e63_medchem_pool.csv`, `hts_final_candidate.json`, `hts_split.csv`, `hts_unused_inactives.csv`, `kv7_benchmark_compounds.csv`

**Writes:** `style_matched_eval_v2.json`

**Uses project modules:** `chem_utils`, `chembl_variant_eval`, `common`, `company_eval`, `gc_v2_decoys`, `icagen_eval`, `train_hts_models`, `transfer_chembl_test`

### `pretrained_views_eval.py`

**E69: pretrained embeddings and graph networks as additional views for C2.**

*role: library module · 537 lines · declared in the experiment log*

**Usage**

```
python scripts/pretrained_views_eval.py [--workers 8] [--n-boot 5000] [--per-pos 50] [--only emb,g0,gf] [--quick]     (allow several hours; embeddings and graph training are cached)
```

| Option | Default | Notes |
|---|---|---|
| `--workers` | 4 |  |
| `--n-boot` | 5000 |  |
| `--per-pos` | 50 |  |
| `--only` | 'emb,g0,gf' |  |
| `--followup` | (flag) | E69b: EMB alone vs a bagged control and style checks |
| `--quick` | (flag) |  |

**Reads:** `_confirmation_done.json`, `_in.csv`, `_pred.csv`, `_train.csv`, `bindingdb_candidates.csv`, `e63_medchem_pool.csv`, `e69_EMBALONE_confirmation_done.json`, `e69_emb_cache.pkl`, `hts_final_candidate.json`, `hts_split.csv`, `hts_unused_inactives.csv`, `kv7_benchmark_compounds.csv`

**Writes:** `pretrained_views_eval.json`, `pretrained_views_followup.json`

**Uses project modules:** `chem_utils`, `chembl_variant_eval`, `common`, `company_eval`, `gc_v2_decoys`, `icagen_eval`, `style_matched_eval`, `train_hts_models`, `transfer_chembl_test`

### `screen_series_eval.py`

**E86: within-series ranking on series mined from the PubChem KCNQ2 screen itself (AID 2239 with retests 2287/2282), the chemotype-expansion of E85a.**

*role: library module · 184 lines · declared in the experiment log*

**Usage**

```
python scripts/screen_series_eval.py [--workers 8] [--n-boot 5000] [--quick]
```

| Option | Default | Notes |
|---|---|---|
| `--workers` | 4 |  |
| `--n-boot` | 5000 |  |
| `--quick` | (flag) |  |

**Reads:** `hts_final_candidate.json`, `hts_split.csv`

**Writes:** `e86_unretested_actives.csv`

**Uses project modules:** `bagged_c2`, `chem_utils`, `common`, `gc_v2_decoys`, `pubchem_kcnq2_fetch`, `train_hts_models`, `transfer_chembl_test`

### `potency_options_eval.py`

**E94: three further ways to make the model rank potency (issue register item 1).**

*role: library module · 188 lines · declared in the experiment log*

**Usage**

```
python scripts/potency_options_eval.py [--workers 8] [--n-boot 5000] [--quick]
```

| Option | Default | Notes |
|---|---|---|
| `--workers` | 4 |  |
| `--n-boot` | 5000 |  |
| `--quick` | (flag) |  |

**Reads:** `hts_split.csv`

**Writes:** `e94_potency_groups.csv`

**Uses project modules:** `analog_ranking_suite`, `common`, `gc_v2_decoys`, `potency_graded_eval`, `transfer_chembl_test`

### `potency_replication_eval.py`

**E96: (A) does a potent-versus-weak CLASSIFIER, trained on exact AND censored ChEMBL values, rank potency better than the E94 lead PROPSTRUCT? (B) does PROPSTRUCT replicate on literature panels that did not pick it? Declared in docs/experiment_log.md BEFORE it is run.**

*role: library module · 230 lines · declared in the experiment log*

**Usage**

```
python scripts/potency_replication_eval.py [--workers 8] [--n-boot 5000] [--quick]
```

| Option | Default | Notes |
|---|---|---|
| `--workers` | 4 |  |
| `--n-boot` | 5000 |  |
| `--quick` | (flag) |  |

**Reads:** `e74b_cache_*.json`, `e75b_ml213_compounds.csv`, `e77a_liu_compounds.csv`, `e77b_amato_compounds.csv`, `e81_musella_compounds.csv`

**Writes:** `e96_groups.csv`, `e96_panels.csv`

**Uses project modules:** `analog_ranking_suite`, `common`, `gc_v2_decoys`, `potency_graded_eval`, `potency_options_eval`, `transfer_chembl_test`

### `potency_graded_eval.py`

**E93: does training on GRADED screen information (instead of a hit / non-hit label) make the model rank potency? Declared in docs/experiment_log.md BEFORE it is run.**

*role: library module · 290 lines · declared in the experiment log*

**Usage**

```
python scripts/potency_graded_eval.py [--workers 8] [--n-boot 5000] [--quick]
```

| Option | Default | Notes |
|---|---|---|
| `--workers` | 4 |  |
| `--n-boot` | 5000 |  |
| `--quick` | (flag) |  |

**Reads:** `e75b_ml213_compounds.csv`, `e77a_liu_compounds.csv`, `e77b_amato_compounds.csv`, `e78_scores.csv`, `e81_musella_compounds.csv`, `hts_split.csv`

**Writes:** `e93_panels.csv`, `e93_potency_groups.csv`

**Uses project modules:** `analog_ranking_suite`, `artefact_rules_eval`, `common`, `pubchem_kcnq2_fetch`, `train_hts_models`, `transfer_chembl_test`


## 5. Production models W and C

### `e194_confirm_C.py`

**Frozen confirmation test of model C on families outside the pool; builds the leave-one-family-out pass-1 cache that later scripts reuse. Reading: C NOT CONFIRMED.**

*role: pipeline entry · 472 lines · refuses to overwrite without a force flag · declared in the experiment log*

E194 (declared in docs/experiment_log.md BEFORE it is run): frozen confirmation of the E193 arm C (learned W/GF blend) on families that were in neither the 22-family pool nor E193. Frozen C: the E193 arm exactly (logistic regression C=1 on [logit W, logit GF, maxsim_HTS, maxsim_lit, u, logitW*maxsim_lit, logitGF*(maxsim_HTS-maxsim_lit)], positives vs 3,000 MLSMR decoys, every family weight 1), fitted ONCE on all 22 families' leave-one-company-out features (pass 1 is identical to E193 and is cached in reports\e194_pass1_cache.pkl). Confirmation set: the E185 series not in the pool (ARDP2022, CMDC2022, ML213, LIU2019, MUSELLA2022; reports\e185_series_not_in_pool.csv, minus anything now in the ...

**Usage**

```
python scripts\e194_confirm_C.py --workers 8   (pass 1 repeats E193's cost once, then it is cached; one job at a time)
```

| Option | Default | Notes |
|---|---|---|
| `--workers` | 4 |  |
| `--n-boot` | 5000 |  |
| `--assign` | 10 |  |
| `--seeds` | 10 |  |
| `--repeats` | 3 |  |
| `--folds` | 6 |  |
| `--ladder` | (flag) |  |
| `--quick` | (flag) |  |
| `--drop-borderline` | (flag) |  |
| `--source` | 'chembl' |  |
| `--caliper` | 0.1 |  |
| `--score-locked` | (flag) |  |
| `--layers` | 'AB' |  |
| `--min-pos` | 8 |  |
| `--a-repeats` | 5 |  |
| `--only` | '' |  |
| `--mode` | 'dev' |  |
| `--members` | 5 |  |
| `--refresh` | (flag) |  |
| `--force-rescore` | (flag) |  |
| `--merge-angelini` | True |  |

**Reads:** `bindingdb_candidates.csv`, `e112b_trainable.csv`, `e166_audit_rows.csv`, `e166_new_paper_compounds.csv`, `e167_new_paper_compounds_2.csv`, `e171_wang_grtx_rows.csv`, `e172_knopp_patent_rows.csv`, `e185_series_not_in_pool.csv`, `e186_legacy_patent_rows.csv`, `e187_biohaven_wo2023133256_rows.csv`, `e189_zhimeng_us11365181_rows.csv`, `e190_hansoh_wo2024067819_rows.csv`, `e191_valeant_us8293911_rows.csv`, `e192_biohaven_wo2023164537_rows.csv`

**Writes:** `e194_confirm_compounds.csv`, `e194_confirm_table.csv`

**Uses project modules:** `chem_utils`, `chembl_variant_eval`, `common`, `company_eval`, `gc_v2_decoys`, `gf_followup_eval`, `icagen_eval`, `loco_company_eval`, `train_hts_models`, `transfer_chembl_test`

### `e196_bagw_under_c.py`

**Decides whether bagged W is used under C (gates G1-G4) and which features the production C uses; writes `e196_result.json`.**

*role: pipeline entry · 501 lines · declared in the experiment log*

E196 (declared in docs/experiment_log.md BEFORE it is run): does BAGGED W under C hold? Dev-only leave-one-family-out over the 23 families (the 22 of E193 + Simcere WO2014048165, burned in E195). Per family (training = all other company groups minus compounds >= 0.70 to the family, as E193): single W, 8-member bagged W (stratified bootstrap, seeds SEED + 700 + i, the production recipe of E175), and the arm C (nested leave-one-company-out logistic meta-model, E193 recipe) built on each W input: Cs = single W + 5-subsample u (E193 C); Cb = bagged W + 5-subsample u; Cbu = bagged W + the bag's own member disagreement as u. Gates (declared): G1 mean(Cb - Cs) >= -0.005 over the evaluable families;...

**Usage**

```
python scripts\e196_bagw_under_c.py --workers 8   (pass 1 is about 14 W fits per family; one job at a time)
```

| Option | Default | Notes |
|---|---|---|
| `--workers` | 4 |  |
| `--n-boot` | 5000 |  |
| `--assign` | 10 |  |
| `--seeds` | 10 |  |
| `--repeats` | 3 |  |
| `--folds` | 6 |  |
| `--ladder` | (flag) |  |
| `--quick` | (flag) |  |
| `--drop-borderline` | (flag) |  |
| `--source` | 'chembl' |  |
| `--caliper` | 0.1 |  |
| `--score-locked` | (flag) |  |
| `--layers` | 'AB' |  |
| `--min-pos` | 8 |  |
| `--a-repeats` | 5 |  |
| `--only` | '' |  |
| `--mode` | 'dev' |  |
| `--members` | 5 |  |
| `--refresh` | (flag) |  |
| `--force-rescore` | (flag) |  |
| `--merge-angelini` | True |  |

**Reads:** `bindingdb_candidates.csv`, `e112b_trainable.csv`, `e166_audit_rows.csv`, `e166_new_paper_compounds.csv`, `e167_new_paper_compounds_2.csv`, `e171_wang_grtx_rows.csv`, `e172_knopp_patent_rows.csv`, `e186_legacy_patent_rows.csv`, `e187_biohaven_wo2023133256_rows.csv`, `e189_zhimeng_us11365181_rows.csv`, `e190_hansoh_wo2024067819_rows.csv`, `e191_valeant_us8293911_rows.csv`, `e192_biohaven_wo2023164537_rows.csv`, `e194_pass1_cache.pkl`

**Writes:** `e196_pass1_cache.pkl`, `e196_result.json`, `e196_table.csv`

**Uses project modules:** `chem_utils`, `chembl_variant_eval`, `common`, `company_eval`, `gc_v2_decoys`, `gf_followup_eval`, `icagen_eval`, `loco_company_eval`, `train_hts_models`, `transfer_chembl_test`

### `e212_retrain_pool.py`

**Retrains the production W (bagged) and C on the current pool and writes the vendor table `phase3_table_newC2.csv`. THE production script.**

*role: pipeline entry · 585 lines · refuses to overwrite without a force flag · declared in the experiment log*

E212 (declared in docs/experiment_log.md BEFORE it is run): RETRAIN of the production W and C on the E197 pool PLUS all newly burned or used sets, as a patched copy of scripts\e197_production_wc.py (same recipe, same fixed rules, nothing tuned; Steps 1-4 as in the E197 declaration). Pool additions (label A only, flat-structure dedup against everything already in the pool, added AFTER E185_ALL so the cached families keep their indices): Biohaven2023c = E201 (WO2023164536) + E202 (WO2023164538); Lundbeck = E199 (scored in E205); Ono = E207 (scored in E210). Not added: E200 (already in the pool, E206), E203 (3 compounds), E208 (its actives are already in the pool, E209; one new A), the G and I ...

**Usage**

```
python scripts\e212_retrain_pool.py --workers 8
```

| Option | Default | Notes |
|---|---|---|
| `--workers` | 4 |  |
| `--n-boot` | 5000 |  |
| `--assign` | 10 |  |
| `--seeds` | 10 |  |
| `--repeats` | 3 |  |
| `--folds` | 6 |  |
| `--ladder` | (flag) |  |
| `--quick` | (flag) |  |
| `--drop-borderline` | (flag) |  |
| `--source` | 'chembl' |  |
| `--caliper` | 0.1 |  |
| `--score-locked` | (flag) |  |
| `--layers` | 'AB' |  |
| `--min-pos` | 8 |  |
| `--a-repeats` | 5 |  |
| `--only` | '' |  |
| `--mode` | 'dev' |  |
| `--members` | 5 |  |
| `--refresh` | (flag) |  |
| `--force-rescore` | (flag) |  |
| `--merge-angelini` | True |  |

**Reads:** `bindingdb_candidates.csv`, `e112b_trainable.csv`, `e166_audit_rows.csv`, `e166_new_paper_compounds.csv`, `e167_new_paper_compounds_2.csv`, `e171_wang_grtx_rows.csv`, `e172_knopp_patent_rows.csv`, `e185_series_not_in_pool.csv`, `e186_legacy_patent_rows.csv`, `e187_biohaven_wo2023133256_rows.csv`, `e189_zhimeng_us11365181_rows.csv`, `e190_hansoh_wo2024067819_rows.csv`, `e191_valeant_us8293911_rows.csv`, `e192_biohaven_wo2023164537_rows.csv`

**Writes:** `c_production_v2.joblib`, `e196_pass1_cache.pkl`, `e212_heldout_negatives.csv`, `e212_production_info.json`, `phase3_table_newC2.csv`, `w_production_v3.joblib`

**Uses project modules:** `chem_utils`, `chembl_variant_eval`, `common`, `company_eval`, `gc_v2_decoys`, `gf_followup_eval`, `icagen_eval`, `loco_company_eval`, `train_hts_models`, `transfer_chembl_test`


## 6. Vendor library scoring and the Phase 3 filters

### `score_new_library.py`

**Score a NEW compound library (a vendor catalogue you downloaded) with the frozen C2 model, add the applicability tier, and write the table that the Phase 3 filters read.**

*role: pipeline entry · 222 lines*

**Usage**

```
python scripts/score_new_library.py --library catalogue.csv --smiles-col smiles --id-col id [--source-col vendor] [--max-rows 20000] [--workers 4]
```

| Option | Default | Notes |
|---|---|---|
| `--library` |  | **required**.  |
| `--smiles-col` | 'smiles' |  |
| `--id-col` | None |  |
| `--source-col` | None |  |
| `--sep` | None | column separator (default: sniffed; use '\t' for tab) |
| `--max-rows` | 20000 |  |
| `--chunk` | 5000 |  |
| `--top` | 2000 |  |
| `--min-heavy` | 12 |  |
| `--max-heavy` | 40 |  |
| `--keep-hts` | (flag) |  |
| `--workers` | 4 |  |
| `--out` | str(PROJECT_DIR / 'reports' / 'new_candidates.csv') |  |

**Reads:** `c2_final.joblib`, `hts_ad_thresholds.json`, `hts_dev_oof_scores.csv`, `hts_final_candidate.json`, `hts_locked_done.json`, `hts_split.csv`, `new_candidates.csv`

**Uses project modules:** `admet_common`, `applicability_domain`, `chem_utils`, `common`, `report_scores_with_tier`, `train_hts_models`

### `admet_common.py`

**Shared pieces for Phase 3 steps 3.2 (BBB) and 3.6 (CYP): task list, features, leak-guard keys, similarity to the training set, the CYP spot-check panel and the pre-declared thresholds (E27).**

*role: library module · 162 lines*

**Uses project modules:** `chem_utils`

### `fetch_admet_data.py`

**Phase 3 step 3.2/3.6 data: download the BBB and five CYP-inhibition datasets from the Therapeutics Data Commons (TDC) once, save plain CSVs.**

*role: pipeline entry · 47 lines*

**Usage**

```
python scripts/fetch_admet_data.py [--set core|safety]   (safety = Pgp_Broccatelli, hERG_Karim, DILI from TDC; the two ChEMBL efflux sets come from fetch_efflux_chembl.py)
```

| Option | Default | Notes |
|---|---|---|
| `--set` | 'core' |  |

**Writes:** `{}.csv`

**Uses project modules:** `admet_common`, `common`

### `train_admet.py`

**Phase 3 steps 3.2 (BBB) and 3.6 (CYP): train one gradient-boosting model per task and check it against the PRE-DECLARED gate (E27).**

*role: pipeline entry · 99 lines*

**Usage**

```
python scripts/train_admet.py [--set core|safety|all] [--tasks BBB CYP2C19 PGP ...] [--asd data/reference/asd_reference.csv]
```

| Option | Default | Notes |
|---|---|---|
| `--set` | 'core' | core = BBB + CYP (E27), safety = P-gp, BCRP, hERG, DILI (E28) |
| `--tasks` | None |  |
| `--asd` | str(PROJECT_DIR / 'data' / 'reference' / 'asd_reference.csv') |  |

**Reads:** `admet_train_summary.json`, `asd_reference.csv`

**Writes:** `{}.joblib`

**Uses project modules:** `admet_common`, `common`

### `predict_admet.py`

**Phase 3 steps 3.2 (BBB) and 3.6 (CYP): apply the trained models, validate them on the reference drugs, and add the columns to a compound table.**

*role: pipeline entry · 158 lines*

**Usage**

```
python scripts/predict_admet.py --validate            validation on the 26 anti-seizure drugs (BBB recall gate) and the CYP spot check
python scripts/predict_admet.py --library FILE.csv --smiles-col smiles [--out reports/library_admet.csv]
```

| Option | Default | Notes |
|---|---|---|
| `--validate` | (flag) |  |
| `--library` |  |  |
| `--smiles-col` | 'smiles' |  |
| `--out` | str(PROJECT_DIR / 'reports' / 'library_admet.csv') |  |
| `--admet-ai` | (flag) |  |
| `--tasks` | list(TASKS) |  |
| `--asd` | str(PROJECT_DIR / 'data' / 'reference' / 'asd_reference.csv') |  |

**Reads:** `asd_reference.csv`, `library_admet.csv`

**Uses project modules:** `admet_common`, `common`

### `fetch_efflux_chembl.py`

**Phase 3 step 3.3: build the P-gp (ABCB1) and BCRP (ABCG2) INTERACTION datasets from ChEMBL IC50 data (declared in E28).**

*role: pipeline entry · 87 lines*

**Usage**

```
python scripts/fetch_efflux_chembl.py
```

**Reads:** `/activity.json`

**Writes:** `{}.csv`

**Uses project modules:** `admet_common`, `common`

### `predict_safety.py`

**Phase 3 steps 3.3 (P-gp / BCRP interaction), 3.4 (hERG) and 3.5 (liver toxicity): apply the models trained by `train_admet.py --set safety`, validate them on the pre-declared panels (E28) and add flag columns to a compound table.**

*role: pipeline entry · 120 lines*

**Usage**

```
python scripts/predict_safety.py --validate
python scripts/predict_safety.py --library reports/top_candidates.csv --smiles-col smiles [--out reports/library_safety.csv]
```

| Option | Default | Notes |
|---|---|---|
| `--validate` | (flag) |  |
| `--library` |  |  |
| `--smiles-col` | 'smiles' |  |
| `--out` | str(PROJECT_DIR / 'reports' / 'library_safety.csv') |  |
| `--asd` | str(PROJECT_DIR / 'data' / 'reference' / 'asd_reference.csv') |  |

**Reads:** `asd_reference.csv`, `library_safety.csv`

**Uses project modules:** `admet_common`, `common`, `predict_admet`

### `practical_filters.py`

**Phase 3, practical filter 1: synthetic accessibility (SA score, Ertl & Schuffenhauer; 1 = easy, 10 = hard) plus structural-alert flags.**

*role: pipeline entry · 83 lines*

**Usage**

```
python scripts/practical_filters.py --selfcheck
python scripts/practical_filters.py --library reports/scores_with_tier.csv --smiles-col smiles --out reports/library_practical.csv
```

| Option | Default | Notes |
|---|---|---|
| `--selfcheck` | (flag) |  |
| `--asd` | str(PROJECT_DIR / 'data' / 'reference' / 'asd_reference.csv') |  |
| `--library` |  |  |
| `--smiles-col` | 'smiles' |  |
| `--out` | str(PROJECT_DIR / 'reports' / 'library_practical.csv') |  |

**Reads:** `asd_reference.csv`, `library_practical.csv`

**Uses project modules:** `common`

### `check_availability.py`

**Phase 3 step 3.7: can the compound be bought? A lookup, not a prediction (declared in E28).**

*role: pipeline entry · 96 lines*

**Usage**

```
python scripts/check_availability.py --table reports/top_candidates.csv --smiles-col smiles --catalog my_vendor_catalogue.csv
python scripts/check_availability.py --table reports/top_candidates.csv --cid-col cid --pubchem
```

| Option | Default | Notes |
|---|---|---|
| `--table` |  | **required**.  |
| `--smiles-col` | 'smiles' |  |
| `--cid-col` | 'cid' |  |
| `--catalog` |  |  |
| `--catalog-smiles-col` | 'smiles' |  |
| `--pubchem` | (flag) |  |
| `--out` | str(PROJECT_DIR / 'reports' / 'library_availability.csv') |  |

**Reads:** `library_availability.csv`

**Uses project modules:** `admet_common`, `common`

### `make_candidate_table.py`

**Build a table of the top-ranked compounds WITH their structures, ready for the Phase 3 filters (predict_admet.py, practical_filters.py).**

*role: pipeline entry · 46 lines*

**Usage**

```
python scripts/make_candidate_table.py --top 500
```

| Option | Default | Notes |
|---|---|---|
| `--top` | 500 |  |
| `--scores` | None |  |
| `--out` | None |  |

**Reads:** `hts_split.csv`, `scores_with_tier.csv`, `top_candidates.csv`

**Uses project modules:** `common`

### `build_phase3_table.py`

**Merge everything Phase 3 produced into ONE table per compound (E28).**

*role: pipeline entry · 113 lines*

**Usage**

```
python scripts/build_phase3_table.py            (the HTS top-500 run)
python scripts/build_phase3_table.py --tag new     (a new library: reads reports/new_candidates.csv, library_admet_new.csv, library_safety_new.csv,
```

| Option | Default | Notes |
|---|---|---|
| `--tag` | '' |  |

**Reads:** `hts_cross_labels.csv`, `new_candidates.csv`

**Writes:** `phase3_table{}.csv`

**Uses project modules:** `common`

### `make_shortlist.py`

**Apply the shortlist rule declared in E30 (docs/experiment_log.md) to reports/phase3_table.csv.**

*role: pipeline entry · 73 lines · declared in the experiment log*

**Usage**

```
python scripts/make_shortlist.py [--max 50] [--sim 0.70]      (the defaults ARE the declared values; changing them makes it a new, logged run)
```

| Option | Default | Notes |
|---|---|---|
| `--max` | 50 |  |
| `--sim` | 0.7 |  |
| `--tag` | '' | e.g. new: reads phase3_table_new.csv, writes shortlist_new.csv |


**Writes:** `shortlist{}.csv`

**Uses project modules:** `common`


## 7. Within-series ranking and the logP programme

### `e214_series_trained_biohaven.py`

**E214 (declared in docs/experiment_log.md BEFORE it is run): WITHIN-SERIES MODELS TRAINED ON THE LABELLED BIOHAVEN SERIES.**

*role: library module · 251 lines · refuses to overwrite without a force flag · declared in the experiment log*

**Usage**

```
python scripts\e214_series_trained_biohaven.py --workers 8
```

| Option | Default | Notes |
|---|---|---|
| `--workers` | 4 |  |
| `--repeats` | 3 |  |
| `--n-boot` | 1000 |  |
| `--force-rescore` | (flag) |  |

**Reads:** `e187_biohaven_wo2023133256_rows.csv`, `e192_biohaven_wo2023164537_rows.csv`, `e201_biohaven_wo2023164536_rows.csv`, `e202_biohaven_wo2023164538_rows.csv`, `e208_biohaven_us12351559_rows.csv`

**Writes:** `e214_oof_scores.csv`, `e214_result.json`

**Uses project modules:** `chem_utils`, `common`, `gc_v2_decoys`

### `e219_stratified_cro_design.py`

**E219 (declared in docs/experiment_log.md BEFORE it is run): A STRATIFIED PROSPECTIVE CRO DESIGN THAT ALSO TESTS THE LIPOPHILICITY TREND, with a power calculation, fixed BEFORE any compound is ordered.**

*role: pipeline entry · 165 lines · refuses to overwrite without a force flag · declared in the experiment log*

**Usage**

```
python scripts\e219_stratified_cro_design.py
```

| Option | Default | Notes |
|---|---|---|
| `--n-per-stratum` | 20 |  |
| `--force-rescore` | (flag) |  |

**Reads:** `phase3_table_newC2.csv`

**Writes:** `e219_cro_design.csv`, `e219_power.csv`, `e219_result.json`

**Uses project modules:** `chem_utils`, `common`, `e214_series_trained_biohaven`

### `e220_controls_le_temporal.py`

**E220 (declared in docs/experiment_log.md BEFORE it is run): THREE LITERATURE-DRIVEN ADDITIONS, fixed before any compound is ordered.**

*role: pipeline entry · 316 lines · refuses to overwrite without a force flag · declared in the experiment log*

**Usage**

```
python scripts\e220_controls_le_temporal.py
```

| Option | Default | Notes |
|---|---|---|
| `--n-pairs` | 20 |  |
| `--n-controls` | 20 |  |
| `--n-boot` | 5000 |  |
| `--skip-dates` | (flag) | skip Part C (temporal split), which needs reports\series_dates.csv; Parts A and B run unchanged and the output goes to e220_partial.json |
| `--force-rescore` | (flag) |  |

**Reads:** `all_extractions_combined.csv`, `e219_cro_design.csv`, `e220_partial.json`, `e220_result.json`, `phase3_table_newC2.csv`, `series_dates.csv`

**Writes:** `e220_design.csv`, `e220_temporal.csv`

**Uses project modules:** `chem_utils`, `common`, `e214_series_trained_biohaven`, `gc_v2_decoys`

### `e222_specialists_and_potency.py`

**E222 (declared in docs/experiment_log.md BEFORE it is run): (1) DO GROUP-SPECIALISED MODELS, COMBINED, SEPARATE ACTIVES FROM INACTIVES INSIDE A SERIES BETTER THAN ONE ORDINAL MODEL OR LOGP, and (2) CAN POTENCY RANK COMPOUNDS INSIDE A CHEMOTYPE (and does it need series-specific data).**

*role: pipeline entry · 299 lines · refuses to overwrite without a force flag · declared in the experiment log*

**Usage**

```
python scripts\e222_specialists_and_potency.py     (about 15-30 minutes)
```

| Option | Default | Notes |
|---|---|---|
| `--n-boot` | 5000 |  |
| `--force-rescore` | (flag) |  |

**Reads:** `all_extractions_combined.csv`

**Writes:** `e222_part1_loso.csv`, `e222_part2_potency.csv`, `e222_result.json`

**Uses project modules:** `chem_utils`, `common`, `e214_series_trained_biohaven`, `gc_v2_decoys`

### `e223b_qian2024_series.py`

**E223 stage 2a (declared in docs/experiment_log.md BEFORE it is run): FIRST UNSEEN SERIES = Qian et al., Eur J Med Chem 280 (2024) 116953, flupirtine/retigabine oxygen-linked analogues (compounds 15-38), KCNQ2/3 EC50 in HEK293 (Tables 1-4, user-supplied PDF).**

*role: pipeline entry · 169 lines · declared in the experiment log*

**Usage**

```
python scripts\e223b_qian2024_series.py      (needs reports\all_extractions_combined.csv and reports\e222_part1_loso.csv; ~2 min)
```

| Option | Default | Notes |
|---|---|---|
| `--n-boot` | 5000 |  |
| `--force-rescore` | (flag) |  |

**Reads:** `all_extractions_combined.csv`, `e222_part1_loso.csv`

**Writes:** `e223b_result.json`

**Uses project modules:** `chem_utils`, `common`

### `e226_routing_and_selection.py`

**E226 (declared in docs/experiment_log.md BEFORE it is run): CAN THE BETTER OF LOGP AND THE LEARNED MODEL BE CHOSEN PER SERIES - (A) FROM LABEL-FREE FEATURES OF THE SERIES (routing), (B) FROM A FEW LABELLED COMPOUNDS (a CRO round-1 readout, selection)? No model is adopted; production untouched; no gate moves.**

*role: pipeline entry · 250 lines · declared in the experiment log*

**Usage**

```
python scripts\e226_routing_and_selection.py      (recomputes the 12 per-compound score sets, a few minutes; needs reports\all_extractions_combined.csv and e223b_qian2024_series.py in scripts)
```

| Option | Default | Notes |
|---|---|---|
| `--n-boot` | 5000 |  |
| `--draws` | 200 |  |
| `--force-rescore` | (flag) |  |

**Reads:** `all_extractions_combined.csv`

**Writes:** `e226_compound_scores.csv`, `e226_result.json`

**Uses project modules:** `chem_utils`, `common`, `e223b_qian2024_series`

### `e227_union_mix_router_design.py`

**E227 (declared in docs/experiment_log.md BEFORE it is run): FREEZE THE LABEL-FREE ROUTER OF E226 AND TEST TWO NON-ROUTING RULES (MIX, UNION OF RANKINGS) - all computational, no laboratory needed for the parts run here.**

*role: pipeline entry · 202 lines · declared in the experiment log*

**Usage**

```
python scripts\e227_union_mix_router_design.py     (needs reports\e226_compound_scores.csv, all_extractions_combined.csv, phase3_table_newC2.csv, scripts\e223b_qian2024_series.py, e214 helpers; a few minutes)
```

| Option | Default | Notes |
|---|---|---|
| `--n-boot` | 5000 |  |
| `--force-rescore` | (flag) |  |

**Reads:** `all_extractions_combined.csv`, `e226_compound_scores.csv`, `phase3_table_newC2.csv`

**Writes:** `e227_result.json`, `e227_vendor_families.csv`

**Uses project modules:** `chem_utils`, `common`, `e214_series_trained_biohaven`, `e223b_qian2024_series`

### `analog_ranking_suite.py`

**E87 (part A) and E88 (part B): ranking analogues.**

*role: library module · 419 lines · declared in the experiment log*

**Usage**

```
python scripts/analog_ranking_suite.py [--part A|B|AB] [--workers 8] [--n-boot 5000] [--quick]
```

| Option | Default | Notes |
|---|---|---|
| `--part` | 'AB' |  |
| `--workers` | 4 |  |
| `--n-boot` | 5000 |  |
| `--quick` | (flag) |  |

**Reads:** `e74b_cache_*.json`, `e75_compounds.csv`, `e75c_hernandez_compounds.csv`, `e77a_liu_compounds.csv`, `e81_musella_compounds.csv`, `hts_final_candidate.json`, `hts_split.csv`

**Writes:** `e87_potency_groups.csv`, `e88_features.csv`

**Uses project modules:** `bagged_c2`, `chem_utils`, `common`, `gc_v2_decoys`, `train_hts_models`, `transfer_chembl_test`

### `artefact_rules_eval.py`

**E84a: what separates confirmed clean KCNQ2 openers (P) from parental-cell artefacts (H_art) among the compounds retested in AID 2287/2282, and do pre-declared mechanism rules or a properties-only model help? Declared in docs/experiment_log.md BEFORE it is run.**

*role: library module · 210 lines · declared in the experiment log*

**Usage**

```
python scripts/artefact_rules_eval.py [--n-boot 5000]
```

| Option | Default | Notes |
|---|---|---|
| `--n-boot` | 5000 |  |

**Reads:** `e78_pubchem_groups.csv`

**Writes:** `e84_retested_for_upload.csv`, `e84a_scores.csv`

**Uses project modules:** `chem_utils`, `common`


## 8. CRO packages and pre-CRO predictions

### `e229_round1_package.py`

**E229 (declared in docs/experiment_log.md BEFORE it is run): ROUND-1 CRO PACKAGE = finalised design (build), availability substitution (substitute) and the pre-declared READOUT (readout).**

*role: pipeline entry · 373 lines · declared in the experiment log*

**Usage**

```
python scripts\e229_round1_package.py build [--reserve-pairs 20] [--reserve-controls 10]
python scripts\e229_round1_package.py substitute --unavailable R1-007,R1-031 --reason "vendor out of stock"
python scripts\e229_round1_package.py readout --results LAB.csv --tag FINAL
```

**Commands:** `build`, `substitute`, `readout`

| Option | Default | Notes |
|---|---|---|
| `--reserve-pairs` | 20 |  |
| `--reserve-controls` | 10 |  |
| `--unavailable` |  | **required**.  |
| `--reason` |  | **required**.  |
| `--results` |  | **required**.  |
| `--tag` |  | **required**.  |

**Reads:** `e220_design.csv`, `e229_order_addendum_*.csv`, `e229_order_sheet.csv`, `e229_substitution_log.csv`, `phase3_table_newC2.csv`

**Writes:** `e229_assay_spec.md`, `e229_hits_{}.csv`, `e229_master.csv`, `e229_results_TEMPLATE.csv`

**Uses project modules:** `chem_utils`, `common`, `e214_series_trained_biohaven`

### `e229e_top100_package.py`

**Builds the CRO package: the top-N eligible vendor compounds by `rank_best` plus matched controls; blinded order sheet and private master; post-lab `readout`.**

*role: pipeline entry · 172 lines · refuses to overwrite without a force flag · declared in the experiment log*

E229e (declared in docs/experiment_log.md BEFORE it is run; user: "top 100 compounds ... including the appropriate amount of controls"): ALTERNATIVE ROUND-1 PACKAGE = the top 100 eligible vendor compounds by rank_best + 50 matched controls (150 compounds), instead of the E229 stratified design (20 HIGH/LOW pairs + 20 controls). Does NOT touch e229_* files or the production models; no gate moves; nothing is adopted as a model. Send to a vendor/CRO ONLY e229e_order_sheet.csv and e229e_assay_spec.md.

**Usage**

```
python scripts\e229e_top100_package.py build [--n-model N] [--n-control M] [--max-per-cluster K] [--force]
python scripts\e229e_top100_package.py readout --results LAB.csv --tag TAG       (LAB.csv columns as E229: blind_id, ec50_uM_run1, ec50_uM_run2, parental_active, optional purity_pct; refuses to overwrite a tag)
```

**Commands:** `build`, `readout`

| Option | Default | Notes |
|---|---|---|
| `--n-model` | 100 | number of top eligible compounds (model arm) |
| `--n-control` | None | number of matched controls (default: half of --n-model) |
| `--max-per-cluster` | 0 | 0 = off (literal top N); k > 0 = accept at most k compounds per Tanimoto >= 0.40 neighbourhood |
| `--force` | (flag) | overwrite an existing e229e package (only if nothing has been sent) |
| `--results` |  | **required**.  |
| `--tag` |  | **required**.  |

**Reads:** `e229_assay_spec.md`, `phase3_table_newC2.csv`

**Writes:** `e229e_assay_spec.md`, `e229e_hits_{}.csv`, `e229e_master.csv`, `e229e_order_sheet.csv`, `e229e_results_TEMPLATE.csv`

### `e229c_precro_calls.py`

**Four-point pre-CRO calls (rank, logP window, AD band, flags) -> PREDICTED-ACTIVE / UNCERTAIN / PREDICTED-INACTIVE, per ranking column; post-lab `readout`.**

*role: pipeline entry · 179 lines · declared in the experiment log*

E229c (declared in docs/experiment_log.md BEFORE it is run): PRE-CRO ACTIVE / UNCERTAIN / INACTIVE CALLS for the E229 compounds, and the post-lab check of those calls. Production models, e229_order_sheet.csv and e229_master.csv are NOT modified; nothing is adopted as a model; no gate moves. Calls are written to a separate PRIVATE file and are never sent to the CRO.

**Usage**

```
python scripts\e229c_precro_calls.py call [--package e229|e229e] [--master FILE]   (default package e229; e229e reads reports\e229e_master.csv and writes reports\e229e_calls_PRIVATE.csv; the arm column is used as the stratum)
python scripts\e229c_precro_calls.py readout --results LAB.csv --tag TAG [--package e229|e229e]
```

**Commands:** `call`, `readout`

| Option | Default | Notes |
|---|---|---|
| `--rank-col` | 'rank_best' | column used by point 1 (default rank_best; all = three runs) |
| `--results` |  | **required**.  |
| `--tag` |  | **required**.  |
| `--rank-col` | 'rank_best' |  |
| `--package` | 'e229' | e229 = stratified 60-compound package (default); e229e = top-100 + controls package |
| `--master` | None | explicit master csv (overrides --package's default file; needs blind_id, rank_best, logP, smiles) |

**Reads:** `_PRIVATE.csv`, `_model_scores_PRIVATE.csv`, `e229_master.csv`, `e229e_master.csv`, `phase3_table_newC2.csv`, `phase3_table_newW_ad.csv`

### `e229d_logp_predictions.py`

**Frozen logP-based predictions (WINDOW / LOW / MID) with borderline flags, a PASS/BORDERLINE/FAIL summary, and a list of predicted actives with all flags; post-lab `readout`.**

*role: pipeline entry · 236 lines · declared in the experiment log*

E229d (declared in docs/experiment_log.md BEFORE it is run): FROZEN logP PREDICTIONS for the E229 compounds (or any SMILES list), written before the lab. Uses only Crippen logP; no model, no table. Production untouched; no gate moves; output is PRIVATE and never sent to the CRO.

**Usage**

```
python scripts\e229d_logp_predictions.py predict [--package e229|e229e]   (default package e229: reports\e229_master.csv, status ACTIVE rows; e229e: reports\e229e_master.csv, writes reports\e229e_logp_predictions_PRIVATE.csv, no p
python scripts\e229d_logp_predictions.py predict --package e229e --zones reports\e231_logp_zones.json   (E231 candidate zones: LOW / MID (logP-UNCERTAIN) / WINDOW; the readout R1 still compares WINDOW with LOW; MID is listed and n
python scripts\e229d_logp_predictions.py predict --input FILE.csv --smiles-col smiles --out reports\e229d_logp_predictions_PRIVATE.csv
python scripts\e229d_logp_predictions.py readout --results LAB.csv --tag TAG       (after the lab; needs the predictions file; same LAB.csv as E229)
```

**Commands:** `predict`, `readout`

| Option | Default | Notes |
|---|---|---|
| `--input` | None |  |
| `--smiles-col` | 'smiles' |  |
| `--out` | None |  |
| `--no-list` | (flag) | do not print the list of predicted actives |
| `--list-file` | None | text file for the list (default reports\<package>_predicted_actives_PRIVATE.txt) |
| `--border-delta` | 0.5 | width of the BORDERLINE flag around the 4.0 cut-off and the 5.45 cap (default 0.5) |
| `--zones` | None | optional E231 zones file (reports\e231_logp_zones.json): 3-zone bands LOW / MID / WINDOW instead of the fixed 4.0 cut-off |
| `--results` |  | **required**.  |
| `--tag` |  | **required**.  |
| `--predictions` | None |  |
| `--package` | 'e229' | e229 = stratified 60-compound package (default); e229e = top-100 + controls package (no pairs: only the band reading and the AUC apply) |

**Reads:** `_logp_predictions_PRIVATE.csv`, `_model_scores_PRIVATE.csv`, `_predicted_actives_PRIVATE.txt`, `e229_master.csv`, `e229d_logp_predictions_PRIVATE.csv`, `e229e_master.csv`, `phase3_table_newC2.csv`

### `e229f_flag_report.py`

**E229f (descriptive; declared in docs/experiment_log.md): FLAG REPORT for a built package.**

*role: pipeline entry · 37 lines*

**Usage**

```
python scripts\e229f_flag_report.py [--package e229|e229e]
```

| Option | Default | Notes |
|---|---|---|
| `--package` | 'e229e' |  |

**Reads:** `_flags_PRIVATE.csv`, `_master.csv`, `phase3_table_newC2.csv`

### `e229g_per_model_scores.py`

**Adds separate W and C ranks/percentiles and the `source` (which model brought a compound in) to a package; post-lab W-vs-C comparison.**

*role: pipeline entry · 105 lines · declared in the experiment log*

E229g (declared in docs/experiment_log.md BEFORE it is run): SEPARATE W AND C SCORES for a built package (descriptive; selection stays rank_best = min(rank_W, rank_C); production models, vendor table and master are NOT modified; no gate moves; nothing adopted). USAGE (project root) python scripts\e229g_per_model_scores.py scores [--package e229e|e229] writes reports\<package>_model_scores_PRIVATE.csv and prints the list python scripts\e229g_per_model_scores.py readout --results LAB.csv --tag TAG [--package e229e|e229] after the lab (same LAB.csv) scores: joins rank_W, rank_C, pctW, pctC (and rank_best, top100_both when present) from reports\phase3_table_newC2.csv onto reports\<package>_maste...

**Usage**

```
python scripts\e229g_per_model_scores.py scores [--package e229e|e229]          writes reports\<package>_model_scores_PRIVATE.csv and prints the list
python scripts\e229g_per_model_scores.py readout --results LAB.csv --tag TAG [--package e229e|e229]   after the lab (same LAB.csv)
```

**Commands:** `scores`, `readout`

| Option | Default | Notes |
|---|---|---|
| `--results` |  | **required**.  |
| `--tag` |  | **required**.  |
| `--package` | 'e229e' |  |

**Reads:** `_master.csv`, `_model_scores_PRIVATE.csv`, `phase3_table_newC2.csv`

### `e229g_overlap_check.py`

**E229g overlap check (descriptive; declared in docs/experiment_log.md BEFORE it is run): how much do the PREDICTED-ACTIVE sets of the three rankings (rank_best, rank_W, rank_C) overlap? Reads reports\<package>_calls_PRIVATE.csv, _calls_rank_W_PRIVATE.csv, _calls_rank_C_PRIVATE.csv (made by e229c_precro_calls.py call --rank-col all).**

*role: pipeline entry · 30 lines · declared in the experiment log*

**Usage**

```
python scripts\e229g_overlap_check.py [--package e229e]
```

| Option | Default | Notes |
|---|---|---|
| `--package` | 'e229e' |  |

**Reads:** `_PRIVATE.csv`, `_rank_C_PRIVATE.csv`, `_rank_W_PRIVATE.csv`

### `e230_rediscovery_dryrun.py`

**E230 (declared in docs/experiment_log.md BEFORE it is run): REDISCOVERY DRY RUN.**

*role: pipeline entry · 484 lines · declared in the experiment log*

**Usage**

```
python scripts\e230_rediscovery_dryrun.py template
python scripts\e230_rediscovery_dryrun.py build [--decoys-per-active 50] [--decoys-csv CATALOGUE.csv --decoy-smiles-col smiles]
python scripts\e230_rediscovery_dryrun.py score [--workers 8]
python scripts\e230_rediscovery_dryrun.py readout --tag TAG
```

**Commands:** `template`, `build`, `score`, `readout`

| Option | Default | Notes |
|---|---|---|
| `--variant` | 'numeric' |  |
| `--decoys-per-active` | 50 |  |
| `--decoys-csv` | None |  |
| `--decoy-smiles-col` | 'smiles' |  |
| `--workers` | 8 |  |
| `--tag` |  | **required**.  |

**Reads:** `_pool_master.csv`, `_pool_scored.csv`, `_pool_to_score.csv`, `c_production_v2.joblib`, `e212_heldout_negatives.csv`, `e230_heldout_actives.csv`, `e230_heldout_actives_TEMPLATE.csv`, `e230b_binned_actives.csv`, `e230b_binned_actives_TEMPLATE.csv`, `hts_split.csv`, `phase3_table_newC2.csv`

**Writes:** `{}_hits_{}.csv`, `{}_inactives_{}_{}.csv`

**Uses project modules:** `chem_utils`, `chembl_variant_eval`, `common`, `gf_followup_eval`, `icagen_eval`, `train_hts_models`, `transfer_chembl_test`

### `e231_logp_calibration.py`

**E231 (declared in docs/experiment_log.md BEFORE it is run): CALIBRATION OF THE logP BOUNDARIES of the pre-CRO calls (E229d) on the labelled literature, and the prospective re-fit after the lab.**

*role: pipeline entry · 159 lines · refuses to overwrite without a force flag · declared in the experiment log*

**Usage**

```
python scripts\e231_logp_calibration.py retro            (no lab data; about 1-2 minutes; writes reports\e231_logp_zones.json and reports\e231_result.json; refuses to run twice without --force-rescore and a logged reason)
python scripts\e231_logp_calibration.py fit --results LAB.csv --tag TAG [--package e229|e229e]     (after the lab; needs the master and the E229 LAB.csv; descriptive)
```

**Commands:** `retro`, `fit`

| Option | Default | Notes |
|---|---|---|
| `--n-boot` | 5000 |  |
| `--force-rescore` | (flag) |  |
| `--results` |  | **required**.  |
| `--tag` |  | **required**.  |
| `--package` | 'e229e' |  |

**Reads:** `_master.csv`, `all_extractions_combined.csv`, `e231_result.json`

**Writes:** `e231_logp_zones.json`

**Uses project modules:** `chem_utils`, `e217_trend_shape_and_selection_rule`


## 9. After the lab (Post_CRO) and hit follow-up

### `Post_CRO/00_check_lab_file.py`

**Post-CRO step 0 (EXCLUSIVELY post-CRO; descriptive helper, no model, no scoring; declared in docs/experiment_log.md): check the LAB.csv the CRO returned BEFORE any readout is run.**

*role: post-CRO tool · 60 lines*

**Usage**

```
python Post_CRO\00_check_lab_file.py --results LAB.csv [--package e229e|e229]
```

| Option | Default | Notes |
|---|---|---|
| `--results` |  | **required**.  |
| `--package` | 'e229e' |  |

**Reads:** `_master.csv`

### `Post_CRO/hit_followup.py`

**Post-CRO step 6 (EXCLUSIVELY post-CRO; descriptive helper, no model, no scoring; declared in docs/experiment_log.md): for each confirmed hit of a readout, print its arm, logP, flags (from reports\<package>_flags_PRIVATE.csv, made by e229f_flag_report.py before or after the lab) and the ready-to-run E228 follow-up commands.**

*role: post-CRO tool · 31 lines · unvalidated tool*

**Usage**

```
python Post_CRO\hit_followup.py --package e229e --tag FINAL
```

| Option | Default | Notes |
|---|---|---|
| `--package` | 'e229e' |  |
| `--tag` |  | **required**.  |

**Reads:** `_flags_PRIVATE.csv`

### `Post_CRO/e228_make_analogue_file.py`

**E228 helper (declared in docs/experiment_log.md; convenience only, no scoring, no model): build the analogue file for scripts\e228_followup_ranker.py from the VENDOR table.**

*role: pipeline entry · 70 lines*

**Usage**

```
python scripts\e228_make_analogue_file.py --hit-smiles "<SMILES>" --out analogues_hitA.csv [--min-sim 0.40] [--max 60] [--keep-flagged]
python scripts\e228_followup_ranker.py rank --analogues analogues_hitA.csv --name hitA
```

| Option | Default | Notes |
|---|---|---|
| `--hit-smiles` |  |  |
| `--hit-file` |  |  |
| `--out` |  | **required**.  |
| `--min-sim` | 0.4 |  |
| `--max` | 60 |  |
| `--keep-flagged` | (flag) |  |

**Reads:** `phase3_table_newC2.csv`

**Uses project modules:** `chem_utils`, `common`

### `Post_CRO/e228_followup_ranker.py`

**E228 (declared in docs/experiment_log.md BEFORE it is run): ROUND-2 FOLLOW-UP RANKER = a separate, clearly labelled UNVALIDATED tool for ordering the ANALOGUES OF A CONFIRMED HIT.**

*role: pipeline entry · 209 lines · unvalidated tool · declared in the experiment log*

**Usage**

```
python scripts\e228_followup_ranker.py train                         fit S_ORD once on the 18 training series, write models\e228_followup_v1.joblib (no production model touched)
python scripts\e228_followup_ranker.py selftest                      retrospective check: ranks the Qian 2024 series (never in training) and must reproduce the E226 numbers (LOGP AUC 0.347, S_ORD about 0.69)
python scripts\e228_followup_ranker.py rank --analogues FILE.csv --name FAMILYNAME      FILE.csv needs a smiles column (optional id); writes reports\e228_rank_<name>.csv and prints IND2, the route and warnings
python scripts\e228_followup_ranker.py evaluate --name FAMILYNAME --results RESULTS.csv  RESULTS.csv needs id (or smiles) and ec50_uM; A = EC50 <= 10 uM, I = EC50 > 10 uM; appends to reports\e228_prospective_log.csv
```

**Commands:** `train`, `selftest`, `rank`, `evaluate`

| Option | Default | Notes |
|---|---|---|
| `--analogues` |  | **required**.  |
| `--name` |  | **required**.  |
| `--name` |  | **required**.  |
| `--results` |  | **required**.  |

**Reads:** `e228_followup_v1.joblib`, `e228_prospective_log.csv`

**Uses project modules:** `chem_utils`, `common`, `e223b_qian2024_series`, `e227_union_mix_router_design`


## 10. Evaluation records and gates

### `check_all_gates.py`

**Status of EVERY gate in docs/gates.md, computed from the files on disk (read-only; nothing is modified except the two report files it writes).**

*role: pipeline entry · 431 lines*

**Usage**

```
python scripts/check_all_gates.py [--site pore_7CR2] [--run-bias]   (--run-bias reruns the archived ChEMBL bias checks; normally not needed)
```

| Option | Default | Notes |
|---|---|---|
| `--site` | 'pore_7CR2' |  |
| `--run-bias` | (flag) | run scripts/chembl_track/bias_checks.py first (default arguments) |

**Reads:** `_panel_per_sample.csv`, `_panel_summary.csv`, `_scores.csv`, `_scores_backup.csv`, `baseline_metrics_uncapped.json`, `bias_summary.json`, `data/raw/chembl/chembl_download_manifest.json`, `data/raw/geo/geo_download_manifest.csv`, `data/raw/pdb/download_manifest.csv`, `experiment_log.md`, `expression_GSE134697_compare_epilepsy_neocortex_vs_control_neocortex.csv`, `hts_dev_results.csv`

**Writes:** `gate_status.csv`, `gate_status.md`

**Uses project modules:** `common`

### `final_model_evaluation.py`

**Records the production models as they are: Layer A (60/40), Layer B (LOFO), the drug panel and a file stamp. Not an experiment.**

*role: evaluation record · 822 lines · not an experiment (no declaration)*

FINAL MODEL EVALUATION (not an experiment: no declaration, no prediction, no gate, no verdict). Records the state of the production models AS THEY ARE NOW: the bagged W (models\w_production_v3.joblib) and C (models\c_production_v2.joblib), from LAYER A grouped 60/40 split of the pooled positives (E179 splitting rule: whole Butina 0.60 groups until the training share reaches 60 %), recomputed for the production bagged W AND for C (C's meta-model is trained on inner grouped-fold out-of-fold signals of the training side only) and for the plain-property BASE; --a-repeats repeats (default 5). LAYER B leave-one-family-out (LOFO) over all families of the CURRENT pool (E212 pool: E196 families + E18...

**Usage**

```
python scripts\final_model_evaluation.py layers --tag V1 --workers 8 [--layers AB] [--a-repeats 5] [--inner-folds 4]    long run (hours); RESUMABLE: re-run the same command with the same --tag after an interruption; caches reports
python scripts\final_model_evaluation.py panel  --tag V1 --workers 8                                                 minutes; writes reports\final_panel_scores.csv and final_panel_<tag>.json
python scripts\final_model_evaluation.py report --tag V1                                                            stamps + assembles reports\final_evaluation_<tag>.json and .md (also prints the stored E179 / E196 numbers for ref
```

**Commands:** `layers`, `panel`, `report`

| Option | Default | Notes |
|---|---|---|
| `--tag` |  | **required**.  |
| `--workers` | 4 |  |
| `--layers` | 'AB' |  |
| `--a-repeats` | 5 |  |
| `--inner-folds` | 4 |  |
| `--members` | 5 |  |
| `--quick` | (flag) |  |
| `--tag` |  | **required**.  |
| `--workers` | 4 |  |
| `--tag` |  | **required**.  |

**Reads:** `bindingdb_candidates.csv`, `c_production_v2.joblib`, `e112b_trainable.csv`, `e166_audit_rows.csv`, `e166_new_paper_compounds.csv`, `e167_new_paper_compounds_2.csv`, `e171_wang_grtx_rows.csv`, `e172_knopp_patent_rows.csv`, `e179_layerA_rows.csv`, `e179_lofo_summary.csv`, `e185_series_not_in_pool.csv`, `e186_legacy_patent_rows.csv`, `e187_biohaven_wo2023133256_rows.csv`

**Writes:** `final_layerA_rows_{}.csv`, `final_layerB_table_{}.csv`, `final_panel_scores.csv`

**Uses project modules:** `chem_utils`, `chembl_variant_eval`, `common`, `company_eval`, `gc_v2_decoys`, `gf_followup_eval`, `icagen_eval`, `loco_company_eval`, `train_hts_models`, `transfer_chembl_test`


## 11. Phase 1 biology (independent of the models)

### `download_geo.py`

**Download GEO files for the Phase 1 expression datasets (series matrix, SOFT, supplementary files).**

*role: pipeline entry · 109 lines*

**Usage**

```
python scripts/download_geo.py                       # default Phase 1 series
python scripts/download_geo.py --series GSE134697
python scripts/download_geo.py --list-only           # just show what exists
python scripts/download_geo.py --max-mb 1000         # allow bigger files (default 300 MB)
```

| Option | Default | Notes |
|---|---|---|
| `--series` | DEFAULT_SERIES |  |
| `--list-only` | (flag) |  |
| `--max-mb` | 300 |  |
| `--force` | (flag) |  |

**Reads:** `geo_download_manifest.csv`

**Uses project modules:** `common`

### `inspect_geo.py`

**Inspect downloaded GEO series: build a sample table and describe the data files.**

*role: pipeline entry · 178 lines*

**Usage**

```
python scripts/inspect_geo.py [--series GSE134697 GSE127871]
```

| Option | Default | Notes |
|---|---|---|
| `--series` |  | default: every series folder found in data/raw/geo |

**Reads:** `.gz`, `_samples_template.csv`

**Uses project modules:** `common`

### `set_groups.py`

**Fill the 'group' column of a GEO samples template from a numeric column, using a threshold.**

*role: pipeline entry · 51 lines*

**Usage**

```
python scripts/set_groups.py --samples data/processed/geo/GSE127871_samples_template.csv ^
```

| Option | Default | Notes |
|---|---|---|
| `--samples` |  | **required**.  |
| `--column` |  | **required**.  |
| `--threshold` |  | **required**. values <= threshold go to --low |
| `--low` | 'low' |  |
| `--high` | 'high' |  |

### `analyze_expression.py`

**Phase 1 evidence layer: is Kv7 (KCNQ2/KCNQ3) expressed in resected epilepsy tissue, and what does the efflux-transporter / cell-type / inflammation context look like?**

*role: pipeline entry · 361 lines*

| Option | Default | Notes |
|---|---|---|
| `--name` |  | **required**.  |
| `--counts` |  |  |
| `--counts-dir` |  |  |
| `--value-col` | -1 |  |
| `--samples` |  | **required**.  |
| `--use-suggested-groups` | (flag) |  |
| `--sample-map` |  |  |
| `--patient-from-key` |  |  |
| `--sep` | None |  |
| `--gene-map` |  |  |
| `--compare` |  |  |
| `--normalize-to` | None |  |
| `--match-leftovers` | (flag) |  |
| `--lengths-from` |  |  |

**Reads:** `hgnc_complete_set.txt`, `https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt`

**Writes:** `_panel_heatmap.png`, `_panel_per_sample.csv`, `_panel_summary.csv`, `{}_compare_{}_vs_{}.csv`, `{}_panel_heatmap.png`, `{}_panel_per_sample.csv`, `{}_panel_summary.csv`

**Uses project modules:** `common`


## 12. Docking track (closed; kept so the old gates stay reproducible)

### `chembl_track/download_pdb.py`

**Download KCNQ2 cryo-EM structures from the RCSB PDB and record what each entry is.**

*role: pipeline entry · 169 lines · refuses to overwrite without a force flag*

**Usage**

```
python scripts/chembl_track/download_pdb.py
python scripts/chembl_track/download_pdb.py --ids 7CR0 7CR2 7CR3
python scripts/chembl_track/download_pdb.py --force
```

| Option | Default | Notes |
|---|---|---|
| `--ids` | DEFAULT_IDS | PDB IDs to download |
| `--force` | (flag) | re-download existing files |

**Writes:** `download_manifest.csv`, `download_manifest.json`

**Uses project modules:** `common`

### `chembl_track/inspect_structures.py`

**Inspect the downloaded KCNQ2 structures directly from the coordinate files (needs gemmi).**

*role: pipeline entry · 139 lines*

**Usage**

```
python scripts/chembl_track/inspect_structures.py [--contact 4.5] [--min-heavy 10]
```

| Option | Default | Notes |
|---|---|---|
| `--contact` | 4.5 | contact distance in angstrom |
| `--min-heavy` | 10 | min heavy atoms to treat as a drug-like ligand |

**Reads:** `*.pdb`, `download_manifest.csv`, `structure_inspection.csv`

**Uses project modules:** `common`

### `chembl_track/check_receptors.py`

**Receptor integrity check (a Phase 2 gate): are there chain breaks near the docking pocket, and are all the pocket residues present in the prepared receptor?**

*role: pipeline entry · 87 lines*

**Usage**

```
python scripts/chembl_track/check_receptors.py [--gap-distance 12]
```

| Option | Default | Notes |
|---|---|---|
| `--gap-distance` | 12.0 | flag chain breaks closer than this (angstrom) to the box centre |

**Reads:** `*_box.json`, `_receptor.pdb`, `receptor_checks.csv`

**Uses project modules:** `common`

### `chembl_track/trim_receptors.py`

**Phase 2 groundwork: build clean docking receptors and search boxes from the co-crystal structures.**

*role: pipeline entry · 113 lines*

**Usage**

```
python scripts/chembl_track/trim_receptors.py
python scripts/chembl_track/trim_receptors.py --site pore_7CR2=7CR2:FBX --site vsd_7CR1=7CR1:GB9 --box-size 22
```

| Option | Default | Notes |
|---|---|---|
| `--site` |  | NAME=PDBID:LIGAND (repeatable) |
| `--box-size` | 22.0 |  |

**Reads:** `.pdb`, `_ligand_ref.pdb`, `_receptor.pdb`

**Writes:** `_box.json`, `_vina_box.txt`, `{}_box.json`, `{}_vina_box.txt`

**Uses project modules:** `common`

### `chembl_track/protonate_receptors.py`

**Add missing atoms and hydrogens to the trimmed receptors with PDBFixer (needs pdbfixer + openmm).**

*role: pipeline entry · 56 lines*

**Usage**

```
python scripts/chembl_track/protonate_receptors.py [--ph 7.0]
```

| Option | Default | Notes |
|---|---|---|
| `--ph` | 7.0 |  |

**Reads:** `*_receptor.pdb`, `_H.pdb`

**Uses project modules:** `common`

### `chembl_track/prepare_receptors_pdbqt.py`

**Convert the protonated receptors (docking/receptors/<site>_receptor_H.pdb) to Vina PDBQT with Meeko.**

*role: pipeline entry · 174 lines*

**Usage**

```
python scripts/chembl_track/prepare_receptors_pdbqt.py
```

**Reads:** `*_receptor_H.pdb`, `.pdbqt`, `_box.json`, `_receptor_H.pdb`, `_receptor_meeko.pdb`

**Uses project modules:** `common`

### `chembl_track/dock_utils.py`

**Shared docking helpers: ligand preparation (RDKit + Meeko), the Vina runner, and pose RMSD.**

*role: pipeline entry · 144 lines*

**Reads:** `_box.json`, `_receptor.pdbqt`

**Uses project modules:** `common`

### `chembl_track/redock.py`

**Gate 2.1: redocking. Dock each co-crystal ligand back into its own receptor and compare with the crystal pose.**

*role: pipeline entry · 122 lines*

**Usage**

```
python scripts/chembl_track/redock.py [--seeds 3] [--exhaustiveness 16] [--cpu 4]
```

| Option | Default | Notes |
|---|---|---|
| `--pair` |  | SITE=LIGAND_NAME (repeatable); default retigabine/pore and ztz240/vsd |
| `--seeds` | 3 |  |
| `--exhaustiveness` | 16 |  |
| `--cpu` | os.cpu_count() or 1 |  |
| `--num-modes` | 9 |  |
| `--no-cross` | (flag) | skip the other-pocket control |

**Reads:** `_in.pdbqt`, `_ligand_ref.pdb`, `_out.pdbqt`, `reference_ligands.csv`

**Writes:** `redocking_results.csv`

**Uses project modules:** `common`, `dock_utils`

### `chembl_track/dock_benchmark.py`

**Dock benchmark compounds into one site and save Vina scores (gates 2.2 / 2.3 / 2.4 need these).**

*role: pipeline entry · 171 lines*

**Usage**

```
python scripts/chembl_track/dock_benchmark.py --site pore_7CR2 --timing 20
python scripts/chembl_track/dock_benchmark.py --site pore_7CR2 --folds 3 4
python scripts/chembl_track/dock_benchmark.py --site pore_7CR2
```

| Option | Default | Notes |
|---|---|---|
| `--site` |  | **required**.  |
| `--folds` |  |  |
| `--kinds` | ['active', 'decoy', 'real_negative'] |  |
| `--decoys-tag` | '_uncapped' |  |
| `--limit` |  |  |
| `--timing` |  | dock N compounds only, report speed and estimated total time |
| `--exhaustiveness` | 8 |  |
| `--workers` | os.cpu_count() or 1 |  |
| `--cpu-per-job` | 1 |  |
| `--num-modes` | 9 |  |
| `--seed` | 1 |  |
| `--force` | (flag) | re-dock the selected compounds even if results exist (old rows for them are replaced, a .bak copy is kept) |

**Reads:** `.pdbqt`, `_scores.csv`, `_timing.csv`, `kv7_benchmark_compounds.csv`

**Uses project modules:** `common`, `dock_utils`

### `chembl_track/evaluate_baseline.py`

**Gates 2.3 / 2.6 / 2.8 groundwork: the similarity baseline docking has to beat, a leakage report, and uncertainty.**

*role: pipeline entry · 135 lines*

**Usage**

```
python scripts/chembl_track/evaluate_baseline.py [--n-boot 2000] [--decoys-tag _uncapped]
```

| Option | Default | Notes |
|---|---|---|
| `--n-boot` | 2000 |  |
| `--decoys-tag` | '' | use kv7_decoys<tag>.csv and write outputs with the same tag |

**Reads:** `kv7_benchmark_compounds.csv`

**Writes:** `baseline_metrics{}.json`, `baseline_scores{}.csv`

**Uses project modules:** `common`, `metrics`

### `chembl_track/evaluate_docking.py`

**Score docking against the similarity baseline on exactly the same compounds (gates 2.2, 2.3, 2.8).**

*role: pipeline entry · 113 lines*

**Usage**

```
python scripts/chembl_track/evaluate_docking.py --site pore_7CR2 [--decoys-tag _uncapped]
```

| Option | Default | Notes |
|---|---|---|
| `--site` |  | **required**.  |
| `--decoys-tag` | '_uncapped' |  |
| `--n-boot` | 2000 |  |

**Reads:** `_scores.csv`, `kv7_benchmark_compounds.csv`

**Uses project modules:** `common`, `metrics`

### `chembl_track/make_decoys.py`

**Gate 2.7: build property-matched decoys for the potent actives.**

*role: pipeline entry · 164 lines*

**Usage**

```
python scripts/chembl_track/make_decoys.py [--per-active 10] [--pool-size 100000] [--max-sim 0.35]
python scripts/chembl_track/make_decoys.py --max-sim 1.01 --tag _uncapped   # no similarity cap: measures the cap's bias
```

| Option | Default | Notes |
|---|---|---|
| `--per-active` | 10 |  |
| `--pool-size` | 100000 |  |
| `--max-sim` | 0.35 |  |
| `--seed` | 7 |  |
| `--tag` | '' | suffix for output files, e.g. _uncapped |

**Reads:** `.csv.gz`, `kv7_benchmark_compounds.csv`, `zinc250k.csv`

**Writes:** `decoy_quality{}.json`

**Uses project modules:** `build_benchmark`, `common`

### `chembl_track/analyze_poses.py`

**Step-3 pose analysis on ALREADY DOCKED poses (no new docking): six checks, with the decision rules written in advance.**

*role: pipeline entry · 428 lines*

**Usage**

```
python scripts/chembl_track/analyze_poses.py --site pore_7CR2
```

| Option | Default | Notes |
|---|---|---|
| `--site` |  | **required**.  |
| `--scores-file` | None | Score CSV filename in docking/results |
| `--decoys-tag` | '_uncapped' |  |
| `--folds` | DEV_FOLDS |  |
| `--unlock-test-folds` | (flag) |  |
| `--target` |  | NAME=CHAIN:RESNUM:ATOM (default SER B303 OG and TRP A236 NE1) |
| `--redock-ligand` | 'retigabine' |  |
| `--n-perm` | 5000 |  |
| `--n-boot` | 2000 |  |

**Reads:** `.pdbqt`, `__seed*_out.pdbqt`, `_box.json`, `_ligand_ref.pdb`, `_receptor.pdbqt`, `_scores.csv`, `kv7_benchmark_compounds.csv`

**Writes:** `_compounds.csv`, `_controls.csv`, `pose_analysis_{}_compounds.csv`, `pose_analysis_{}_controls.csv`

**Uses project modules:** `common`, `metrics`

### `chembl_track/bias_checks.py`

**Benchmark-bias and model-validity checks on the DEV folds (3 and 4).**

*role: pipeline entry · 552 lines*

**Usage**

```
python scripts/chembl_track/bias_checks.py            (add --with-3d for 3D compactness descriptors; --extra-features FILE for your own)
```

| Option | Default | Notes |
|---|---|---|
| `--folds` | DEV_FOLDS |  |
| `--decoys-tag` | '_uncapped' |  |
| `--ser303-col` | 'hit_S303' |  |
| `--extra-features` |  | CSV with compound_id plus your own feature columns |
| `--extra-set` |  | NAME=col1,col2 (a descriptor set built from --extra-features columns) |
| `--with-3d` | (flag) |  |
| `--drop-g-feature` | [] | remove a feature from G (e.g. vsd_favorable) so models can be scored on compounds that lack it |
| `--n-boot` | 1000 |  |
| `--match-reps` | 100 |  |
| `--match-k` | 3 |  |
| `--forks-tried` | 0 | how many model variants you tried in total (for the optimism allowance) |
| `--baseline` |  |  |
| `--pore-scores` |  |  |
| `--vsd-scores` |  |  |
| `--pose-file` |  |  |
| `--multipose-file` |  |  |

**Reads:** `pore_7CR2_hbond_compounds_all.csv`, `pore_7CR2_scores.csv`, `pore_7CR2_scores_backup.csv`, `pose_analysis_pore_7CR2_compounds.csv`, `vsd_7CR1_scores.csv`

**Writes:** `bias_summary.json`, `descriptor_distributions.csv`, `distributions.png`, `matched_table.csv`, `model_table.csv`, `parity_audit.csv`, `real_negative_table.csv`, `stratified_table.csv`

**Uses project modules:** `chem_utils`, `common`, `metrics`, `stats_utils`

### `chembl_track/locked_test.py`

**SINGLE-USE test of the two FROZEN candidates on the locked folds (0, 1, 2).**

*role: pipeline entry · 267 lines · single-use (refuses to rerun)*

**Usage**

```
python scripts/chembl_track/locked_test.py --confirm-single-use                       (all candidates whose features exist)
python scripts/chembl_track/locked_test.py --confirm-single-use --candidates M2       (descriptor model only)
```

| Option | Default | Notes |
|---|---|---|
| `--confirm-single-use` | (flag) | required: acknowledges that each candidate can be tested once |
| `--candidates` | ['M1', 'M2'] |  |
| `--force-rerun` | (flag) | re-test a candidate that was already tested (logged as a post-hoc rerun) |
| `--decoys-tag` | '_uncapped' |  |
| `--ser303-col` | 'hit_S303' |  |
| `--n-boot` | 2000 |  |
| `--pore-scores` |  |  |
| `--vsd-scores` |  |  |
| `--pose-file` |  |  |
| `--multipose-file` |  |  |

**Reads:** `locked_test_done.json`, `pore_7CR2_hbond_compounds_all.csv`, `pore_7CR2_scores.csv`, `pore_7CR2_scores_backup.csv`, `pose_analysis_pore_7CR2_compounds.csv`, `vsd_7CR1_scores.csv`

**Writes:** `locked_test_predictions_{}.csv`, `locked_test_results.json`

**Uses project modules:** `bias_checks`, `chem_utils`, `common`, `metrics`

### `chembl_track/diagnose_baseline.py`

**DIAGNOSTIC ONLY: why does the similarity baseline A score 0.93 on folds 0-2 but 0.66 on folds 3-4? Uses all five folds to explain a measurement, never to choose features or models (that would contaminate anything you report).**

*role: pipeline entry · 85 lines*

**Usage**

```
python scripts/chembl_track/diagnose_baseline.py
```

| Option | Default | Notes |
|---|---|---|
| `--decoys-tag` | '_uncapped' |  |
| `--repeats` | 20 |  |

**Writes:** `baseline_diagnosis.csv`

**Uses project modules:** `bias_checks`, `common`, `metrics`

### `chembl_track/diagnose_redocking.py`

**Diagnose a redocking failure (or confirm a pass) with controls, on one or more receptors.**

*role: pipeline entry · 192 lines*

**Usage**

```
python scripts/chembl_track/diagnose_redocking.py --sites pore_7CR2 pore_7CR7 --ligand retigabine
```

| Option | Default | Notes |
|---|---|---|
| `--sites` |  | **required**.  |
| `--ligand` | 'retigabine' | name in ligands/reference_ligands.csv |
| `--seeds` | 3 |  |
| `--exhaustiveness` | 32 |  |
| `--num-modes` | 20 |  |
| `--energy-range` | 5.0 |  |
| `--cpu` | os.cpu_count() or 1 |  |

**Reads:** `.pdbqt`, `_crystal.pdbqt`, `_ligand_ref.pdb`, `_local.pdbqt`, `redock_diagnostics.csv`, `reference_ligands.csv`

**Uses project modules:** `common`, `dock_utils`

### `chembl_track/quick_checks.py`

**Two quick diagnostics on the docking scores you already have (no new docking).**

*role: pipeline entry · 88 lines*

**Usage**

```
python scripts/chembl_track/quick_checks.py [--scores-file pore_7CR2_scores.csv] [--site pore_7CR2]
```

| Option | Default | Notes |
|---|---|---|
| `--site` | 'pore_7CR2' |  |
| `--scores-file` | 'pore_7CR2_scores.csv' |  |
| `--decoys-tag` | '_uncapped' |  |
| `--ligand` | 'retigabine' |  |

**Reads:** `kv7_benchmark_compounds.csv`, `pore_7CR2_scores.csv`, `redocking_results.csv`

**Uses project modules:** `common`
