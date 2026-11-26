# Kv7.2 (KCNQ2) opener selection: an in silico pipeline with a pre-registered CRO test

In silico ranking of vendor-catalogue compounds as potential **Kv7.2 (KCNQ2) openers** for drug-resistant focal epilepsy, plus a blinded, pre-registered experimental test of the ranking.

> **Status (read first).** The models are frozen and the first CRO package is built but **not yet tested in the lab**. Nothing here is prospectively validated. Model **C** is **NOT CONFIRMED**; production ranking uses **W** and **C** through `rank_best`. A retrospective rediscovery run (E230) showed that the models recognise known chemical families but do not order compounds within a family. This repository documents a method and its test design, not a validated discovery platform.

## What it does
1. Builds training pools from public HTS data (PubChem), ChEMBL, and hand-extracted patent and paper tables (Kv7 openers and inactives).
2. Trains two production models on that pool:
   - **W**, the production scorer, and **C**, a candidate scorer (`models\w_production_v3.joblib`, `models\c_production_v2.joblib`).
   - **Vendor table:** `reports\phase3_table_newC2.csv` holds the scored vendor library with `rank_W`, `rank_C`, `rank_best = min(rank_W, rank_C)`, AD band, and safety/ADMET flags (hERG, P-gp, PAINS, synthetic accessibility, BBB, DILI, CYP, availability).
3. Selects the top-ranked, flag-free compounds plus logP-matched controls (package **E229e**, N = 150 + 142), blinds them, and defines the readout **before** any lab number exists.
4. After the lab: scores the declared readings (model arm vs controls, W vs C, logP bands), and proposes follow-up analogues for confirmed hits (E228).

## Design principles
- **Declare first, then run.** Every experiment is written in `docs/experiment_log.md` (and the script docstring) with blind predictions *before* it runs; results are logged afterwards with the declared readings as written.
- **No gate moves, frozen production models.** Thresholds are not changed after seeing results. Retrospective results are never logged as prospective hits.
- **Blinded CRO package.** The CRO sees only the order sheet; the master (blind id to structure, arm, rank) and all `*_PRIVATE.csv` files stay private.
- **Hit rule.** EC50 <= 10 uM in two runs and parental cell line inactive; purity >= 85 %; ligand efficiency >= 0.30 reported; Fisher exact one-sided alpha 0.10; Wilson intervals.

## Repository layout
| Path | Contents |
|---|---|
| `scripts/` | all pipeline and experiment scripts (`e<number>_*.py` = declared experiments) |
| `run_pipeline.py` | step driver (project root): `python run_pipeline.py --status` |
| `Post_CRO/` | everything to run after the lab results arrive, with `HOW_TO_RUN_POST_CRO.md` |
| `reports/` | tables, results, hand-extracted source tables (**irreplaceable inputs**) |
| `models/` | frozen production models (not in git; see below) |
| `docs/` | `ARCHITECTURE.md`, `RUNNING.md`, `SCRIPTS.md`, `ARCHIVE.md`, `experiment_log.md`, `literature_registry.md/.csv` |

## Setup
- Windows, Python via conda (env `kcnq2_project`). Main libraries: scikit-learn (logistic regression, ridge, histogram gradient boosting, grouped cross-validation), RDKit (fingerprints, Crippen logP, clustering), pandas, NumPy, SciPy (exact and rank tests), joblib, requests.
- chemprop / PyTorch (CheMeleon initialisation), called as a separate program: needed for the graph-model input (GF) of the production model C and for the E69 / E103 experiments.
- Run everything **from the project root**, e.g. `python run_pipeline.py --status`.
- Export your environment with `conda env export --no-builds > environment.yml` and commit it.

## Not in the repository
Large or restricted files are git-ignored: trained models (`*.joblib`), long caches (`*.pkl`, `reports/*_cache.json`, `reports/e69_work/`), raw and processed data, vendor catalogues, and copyrighted PDFs (patents, papers). The source tables extracted from them are kept in `reports/`. Blinded and private files (`*_PRIVATE.*`, `*_master.csv`, lab results) are never committed. See `.gitignore`.

## Pipeline overview
Full order, inputs and outputs: **[docs/RUNNING.md](docs/RUNNING.md)**. In short:
- **Build** (steps 1-13): data download, benchmark, pools, model training, vendor scoring, production retrain (`e212_retrain_pool.py`). Largely one-time; on a finished project `run_pipeline.py --run` executes nothing.
- **Design the CRO package** (steps 23-29): `e229e_top100_package.py build`, `e229c_precro_calls.py call --rank-col all`, `e229d_logp_predictions.py predict`, `e229g_per_model_scores.py scores`, `e229f_flag_report.py`.
- **After the lab:** follow `Post_CRO/HOW_TO_RUN_POST_CRO.md`: intake check of the lab file, readouts, W vs C comparison, hit follow-up.

## Key results so far (retrospective; no lab data yet)
- Within a chemical series, calculated logP is the strongest single separator found (AUC about 0.72), with a threshold near 4 and saturation above; it conflicts with P-gp and hERG liability flags, so a window of 4.0-5.45 is used.
- W and C rank compounds almost independently (Spearman 0.00 in the model arm), so `rank_best` is a union of two different shortlists.
- The predicted-active sets under `rank_best`, `rank_W` and `rank_C` overlap strongly (Jaccard 0.87-0.93); the four-point call is driven by logP, AD and flags, not by the ranking.
- Rediscovery dry run (E230): the family is recognised; there is no within-family ordering; it is not a test of discovery power.

## Documentation
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): data flow, models W and C, filters, pre-CRO call, evaluation rules
- [docs/RUNNING.md](docs/RUNNING.md): run order, one-time steps, post-lab workflow
- [docs/SCRIPTS.md](docs/SCRIPTS.md): reference for every core script (options, inputs, outputs)
- [docs/ARCHIVE.md](docs/ARCHIVE.md): index of the 196 archived experiments
- [docs/experiment_log.md](docs/experiment_log.md), [docs/literature_registry.md](docs/literature_registry.md)

## Limitations
- No prospective validation yet; small expected hit counts give wide intervals.
- Hit chemotypes near the training data demonstrate family recognition more than novelty.
- logP is calculated (Crippen, error about 0.5), not measured.
- The E228 follow-up ranker is unvalidated.

## Contributing / reproducibility
Do not rerun steps marked ONE-TIME (frozen splits, locked tests, declared experiments). Log changes in `docs/experiment_log.md`. Keep `Post_CRO/` copies in sync with `scripts/`.

## Licence and data

**Code.** Copyright (c) 2026 <Your Name>. All rights reserved. This repository is private and shared only with the people you invite. No licence is granted to copy, modify or redistribute the code unless a separate agreement says so.

**Third-party data and literature.** The following are not covered by any licence on this repository and are not redistributed here:
- PubChem HTS data and ChEMBL records, which are public databases used under their own terms (ChEMBL is CC BY-SA 3.0; check the PubChem source's terms).
- Patents and journal articles. Only compound structures and activity values extracted by hand are stored, as source tables for research, with a reference for each in `docs/literature_registry.md`.
- Vendor catalogue data, which is used under the vendor's terms and is not stored in the repository.

**Experimental results.** CRO results and the blinding keys are confidential and are not committed.

**Citation.** If you share this work, cite it as: <Svarnik0>, "In Silico Drug Discovery Pipeline for Drug Resistant Epilepsy Targeting the Kv7.2 Receptor", 2026, <https://github.com/Svarnik0/In-Silico-Drug-Discovery-Pipeline-for-Drug-Resistant-Epilepsy-Targeting-the-Kv7.2-Receptor/edit/main/README.md>.
