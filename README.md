# Kv7.2 (KCNQ2) opener selection: an in silico pipeline with a pre-registered CRO test

In silico ranking of vendor-catalogue compounds as potential **Kv7.2 (KCNQ2) openers** for drug-resistant focal epilepsy, plus a blinded, pre-registered experimental test of the ranking.

> **Status (read first).** The models are frozen and the first CRO package is built but **not yet tested in the lab**. Nothing here is prospectively validated. Model **C** is **NOT CONFIRMED**; production ranking uses **W** and **C** through `rank_best`. A retrospective rediscovery run (E230) showed that the models recognise known chemical families but do not order compounds within a family, for that reason logP predictions are implemented as mentioned in the results section. This repository documents a method and its test design, not a validated discovery platform.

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

## Results

**Summary.** The models recognise known Kv7 openers and rank them above diverse non-openers (drug panel AUC 0.94-0.98 on compounds outside the training pool) and rank held-out chemotype families well above chance (Layer B median 0.97-0.98). Calculated logP is a weak but consistent separator inside chemical series, and a cut-off of 4.0 is supported. None of this is a test of discovery power: no compound has been measured in the lab, so C stays NOT CONFIRMED and the numbers below are retrospective.

### logP (E231, retrospective; 11 evaluation series, 1,397 labelled compounds)

| logP band | Lift in opener share | 95 % interval (series bootstrap) | Series | Zone |
|---|---|---|---|---|
| < 2 | -0.308 | too few series | 1 | UNCERTAIN |
| 2-3 | -0.438 | [-0.717, -0.132] | 6 | INACTIVE-LEANING |
| 3-4 | -0.111 | [-0.230, -0.018] | 10 | INACTIVE-LEANING |
| 4-5 | +0.093 | [+0.020, +0.173] | 10 | ACTIVE-LEANING |
| 5-5.45 | +0.167 | [+0.015, +0.392] | 5 | ACTIVE-LEANING |

- Chosen cut-off per held-out series: 4.0 in 9 series, 3.75 in 2; median 4.00. The declared reading is **cut-off 4.0 confirmed**. Nested balanced accuracy is 0.648 against 0.658 for the fixed 4.0 rule: logP is a weak separator (within-series AUC about 0.72), not a classifier.
- The 4.0-5.45 window is also bounded above because P-gp and hERG liabilities rise with lipophilicity. Crippen logP has an error of about 0.5, so compounds within 0.5 of a limit are flagged BORDERLINE.
- In the E229e package (N = 150 model + 142 control compounds), 70 of 292 fall in the window (42 of the 150 model compounds); 52 of those 70 are within 0.5 of a limit. The model shortlist leans towards lower logP, which the logP-matched controls compensate for.
- The pre-CRO calls (four points: rank <= 500, logP window, AD IN/BORDER, no counted flags) give 30 PREDICTED-ACTIVE and 120 UNCERTAIN in the model arm; 91 controls are PREDICTED-INACTIVE and 51 UNCERTAIN. The calls were nearly identical whether ranked by `rank_best`, `rank_W` or `rank_C` (Jaccard 0.87-0.93), so they are driven by logP, applicability domain and flags more than by the ranking.

### Final model evaluation (`scripts/final_model_evaluation.py`, not an experiment)

**Screening drug panel** (55 known compounds: 15 openers, 40 non-openers; 8 flagged TRAINED because they are in the pool; percentile of each model's score against property-matched MLSMR decoys):

| Subset | Score | AUC | Openers at >= 0.90 | Non-openers at >= 0.90 |
|---|---|---|---|---|
| NOT_TRAINED (7 openers, 40 non-openers) | W | 0.975 | 0.71 | 0.00 |
| | C | 0.943 | 0.57 | 0.05 |
| ALL (15 openers, 40 non-openers) | W | 0.988 | 0.87 | 0.00 |
| | C | 0.973 | 0.80 | 0.05 |

Reading: the NOT_TRAINED rows are the honest ones; ALL includes training compounds. With 7 openers, the W-C difference (0.03 AUC, about 9 of 280 pairs) is within noise. GF is the weakest and works only as an input to C. The panel is a recognition check, easier than ranking hits against decoys inside a library.

**Layer A (grouped 60/40 splits, E179 rule, 5 repeats) and Layer B (leave-one-family-out)**, recomputed on the current pool (1,414 positives, 27 families). Metric: cluster-weighted share of 50 property-matched MLSMR decoys that a compound outscores (0.5 = chance, 1.0 = perfect).

| | W | C | Baseline |
|---|---|---|---|
| Layer A, 60/40: mean (SD) | 0.941 (0.022) | 0.962 (0.014) | 0.611 (0.022) |
| Layer A: range over 5 repeats | 0.901-0.966 | 0.946-0.982 | 0.582-0.637 |
| Layer B: median over 26 families | 0.973 | 0.978 | |
| Layer B: mean | 0.928 | 0.950 | |
| Layer B: worst family | 0.642 | 0.799 | |
| Layer B: families scoring >= 0.70 | 96 % | 100 % | |

- **C minus W.** Layer A: +0.021 (SD 0.014), C ahead in all 5 repeats. Layer B: mean +0.022 (95 % family-bootstrap +0.006 to +0.042), median +0.004, C better in 17 of 26 families, worst case -0.034.
- **Where C helps.** In the 9 harder families (W below 0.90) C gains +0.049 on average, mostly in Ostacolo 2020 (0.642 to 0.842), Legacy, Knopp and chembl_g2. In the easy families both models are near 1.0 and the difference is noise. W is ahead of C in a few (for example Lundbeck, chembl_g5, Biohaven2023b).
- **Hardest families** for both: Biohaven2023c (0.81 / 0.80), Biohaven2023b (0.86 / 0.84) and chembl_g0 (0.79 / 0.83). Ono (14 matched compounds) is reported but not evaluable.
- **Reading.** Both models rank held-out chemotypes far above chance and above a fingerprint baseline, and C is modestly better than W, mainly where W is weakest. This is a retrospective, within-pool measure: the held-out compounds come from known opener families, so it shows how well new members of known families are recognised, not discovery of new chemotypes. C stays NOT CONFIRMED (the frozen confirmation test, E194, did not confirm it), and no gate is applied to these numbers.
- **Which W.** The evaluation scored the single W (the one feeding C). The ranking W in the vendor table is an 8-member bag of the same recipe; in the earlier E196 comparison bagged and single W were practically equal (median difference +0.002).
- **Held-out negatives.** The held-out check in `e212_production_info.json` reads **NOT LEARNED**: the held-out same-series negatives were scored at or above the 0.90 percentile by both W and C (share 1.0). The models rank families, not individual compounds inside a family, which fits the E230 finding of no within-family ordering.
- **Caveats.** Layer A test shares vary between 0.23 and 0.40 because whole Butina groups are held out. The numbers are not comparable one-to-one with the earlier E179 (single W, older pool: 0.871 at 60/40) or E196 results. In Layer B the trained inactives from E208 are part of every W fit, which may leak a little same-series negative information for the Biohaven families.

**Bagged W (8-member bag, used for ranking).** The bag was not rescored in the final evaluation above. The last comparison is E196 (Layer B, 23 families, pool of that date): single W median 0.953 / mean 0.907 / min 0.639; bagged W median 0.960 / mean 0.908 / min 0.642; bagged minus single mean +0.001, median +0.002, better in 13 of 23 families. C on bagged-W features gave median 0.984 / mean 0.948 against 0.976 / 0.947 on single-W features. So the bag is practically equal to the single W, which is why C keeps the single W as input.

Full per-family tables: `reports\final_layerB_table_V1.csv`, `reports\final_layerA_rows_V1.csv`, `reports\final_evaluation_V1.md`.

### Other retrospective findings
- W and C rank compounds almost independently (Spearman 0.00 in the model arm), so `rank_best` is a union of two different shortlists.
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

**Citation.** If you share this work, cite it as: Svarnik0, "In Silico Drug Discovery Pipeline for Drug Resistant Epilepsy Targeting the Kv7.2 Receptor", 2026, <https://github.com/Svarnik0/In-Silico-Drug-Discovery-Pipeline-for-Drug-Resistant-Epilepsy-Targeting-the-Kv7.2-Receptor>.
