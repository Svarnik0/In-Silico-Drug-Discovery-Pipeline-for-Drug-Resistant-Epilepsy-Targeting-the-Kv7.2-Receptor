# Running the pipeline

Run everything from the project root. Any script can be started with `python scripts\run.py <name> [args]` (it finds the script in `scripts\`, `scripts\chembl_track\` or `scripts\archive\*\` and sets the import path); core scripts also run directly.

* `python scripts\run.py --list [text]` lists scripts, `--where <name>` shows the location.
* `python scripts\run.py --check` is meant to compare `scripts\pipeline_manifest.csv` with the files on disk, but **that manifest file does not exist in the project**, so `--check` fails with a missing-file error. Use `python run_pipeline.py --status` instead: it has its own built-in step table and shows DONE / TODO / BLOCKED for every step.
* `python run_pipeline.py --status` shows each step; see "The two drivers" below.

## Read first

1. **Hand-extracted tables.** About 18 `reports\e*_rows.csv`, `e54_s4_parsed*.csv` and `e112b_trainable.csv` files (patent and paper compounds) are not written by any script. They are inputs: keep them backed up.
2. **One-time steps** refuse to overwrite (frozen HTS split, locked tests, declared experiments). Do not rerun them; `--force-rescore` needs a logged reason.
3. **Long caches** (`e194_pass1_cache.pkl`, `e196_pass1_cache.pkl`) hold leave-one-family-out work and are reused by `e212`. Rebuilding takes hours.

## The two drivers

**`run_pipeline.py`** (current) runs the whole pipeline as skippable steps with ids `0.1` ... `7.3`. Nothing runs unless it is selected and not already done; DONE means every output of the step exists.

```
python run_pipeline.py --status                  # table of every step (default)
python run_pipeline.py --dry-run                 # show what would run
python run_pipeline.py --run                     # execute every TODO step in order
python run_pipeline.py --run --stages 4,5        # only some stages
python run_pipeline.py --run --only 5.1          # exactly one step
python run_pipeline.py --run --from 3.1 --to 5.1 # a range
python run_pipeline.py --run --skip 1.5,2.2      # leave steps out
python run_pipeline.py --run --rerun 1.8 --reason "text"   # rerun a done step; reason goes to the log
python run_pipeline.py --list
```

Stages: 0 setup, 1 benchmark + HTS data, 2 literature/patent pool, 3 pass-1 caches, 4 vendor library, 5 production fit, 6 CRO design + follow-up modules, 7 round-1 order sheet + lab readout. Options: `--workers N` (default 8), `--catalogue FILE`, `--lab-results FILE`, `--tag TAG`, `--allow-one-time`, `--keep-going`, `--yes`.

Step statuses: DONE, TODO, BLOCKED (a required file is missing), NEEDS-INPUT (needs `--catalogue` or `--lab-results`), ONE-TIME (not done; needs `--allow-one-time`), SKIP-OPT (optional, e.g. 4.8), LAB (wet lab, not automated).

Rules built into the driver:
* A done one-time step (1.6, 1.7, 1.9, 6.1-6.6, 7.1) can never be rerun from here. Use the script's own `--force-rescore` with a logged reason.
* Long steps (3.1, 3.2, 5.1) ask for confirmation, or need `--yes` when not interactive.
* Inputs only you have are never invented: the hand-extracted tables (2.1, a check only), the reviewed ChEMBL assay template (1.3), the vendor catalogue (4.4), the lab results (7.3).
* Each run writes `logs\pipeline_<time>.log` and `reports\pipeline_run_<time>.json`.
* **The driver stops at the old E229 route (7.1-7.3).** The current E229e route, the pre-CRO calls, the per-model scores, the overlap check, the E231 calibration, the E230 dry run and `final_model_evaluation.py` are run by hand (section B below).
* The step list was tested only with stub scripts; the real scripts were not run through it.

| Step | Script | Kind | Produces |
|---|---|---|---|
| 0.1 | check_environment | | (none) |
| 1.1-1.5 | download_chembl, inspect_chembl, apply_assay_labels (INPUT), build_benchmark, download_pubchem_hts | | ChEMBL download, benchmark, PubChem HTS |
| 1.6, 1.7 | build_hts_benchmark, evaluate_hts | ONE-TIME | frozen split, evaluation |
| 1.8 | train_hts_models | | C2 candidate, OOF scores |
| 1.9 | locked_hts_test --confirm-single-use | ONE-TIME | locked test record |
| 1.10-1.14 | applicability_domain, fetch_unused_inactives, fetch_cross_assay, set_cross_assay_roles, cross_activity_model | | AD thresholds, cross-assay labels |
| 2.1-2.8 | hand-table check, build_medchem_pool, bindingdb_extract, bindingdb_worklist, e166_new_source_audit, build_e167_papers, e185_paper_table_overlap, build_all_extractions | | training pool |
| 3.1, 3.2 | e194_confirm_C, e196_bagw_under_c | LONG | pass-1 caches, `e196_result.json` |
| 4.1-4.9 | fetch_admet_data, fetch_efflux_chembl, train_admet, score_new_library (INPUT), predict_admet, predict_safety, practical_filters, check_availability (optional), build_phase3_table | | `phase3_table_new.csv` |
| 5.1 | e212_retrain_pool | LONG | production W and C, `phase3_table_newC2.csv` |
| 6.1-6.6 | e219, e220, e222, e226, e227, e228 train | ONE-TIME | CRO design and follow-up modules |
| 7.1 | e229_round1_package build | ONE-TIME | master, order sheet, assay spec |
| 7.2 | wet lab | LAB | |
| 7.3 | e229_round1_package readout (INPUT) | | readout JSON |

**`main.py`** (project root, old) is the first-phase driver and is only needed for the closed docking track and the Phase 1 biology downloads. It runs named steps with `python main.py --steps ...`; the default is `check pdb chembl inspect structures`. Available steps: `check`, `pdb`, `chembl` (add `--refresh` to re-download), `inspect`, `structures`, `geo`, `geo_inspect`, `benchmark`, `receptors`, `protonate`, `check_receptors`, `decoys`, `baseline`, `pdbqt`, `redock`. It stops at the first failing step. It does not know about the HTS pipeline, the models or the CRO route; use `run_pipeline.py` for those.

## The driver: `run_pipeline.py`

`python run_pipeline.py` runs steps 0-13 and the old round-1 route as one skippable sequence. Nothing runs unless it is selected **and** not already done (a step is DONE when all its output files exist).

| Command | Effect |
|---|---|
| `--status` (default) | table of every step: DONE / TODO / BLOCKED / NEEDS-INPUT / ONE-TIME / SKIP-OPT / LAB |
| `--dry-run` | print what a run would execute, run nothing |
| `--run` | execute every TODO step in order |
| `--run --stages 4,5` | only those stages |
| `--run --only 5.1` | exactly one step |
| `--run --from 3.1 --to 5.1` | a contiguous range |
| `--run --skip 1.5,2.2` | leave steps out |
| `--run --rerun 1.8 --reason "text"` | rerun a done step; the reason goes in the run log |
| `--list` | one line per step |
| `--workers N` (default 8), `--yes`, `--keep-going`, `--allow-one-time` | worker count; confirm LONG steps non-interactively; continue past failures; permit a not-yet-done ONE-TIME step |
| `--catalogue FILE`, `--lab-results FILE`, `--tag TAG` | user inputs for step 4.4 and 7.3 |

Stages: 0 setup, 1 benchmark + HTS data, 2 literature/patent pool, 3 pass-1 caches, 4 vendor library, 5 production fit, 6 CRO design + follow-up modules, 7 round-1 order sheet + lab readout.

Rules enforced by the driver:
* ONE-TIME steps are never rerun from here once done (use the script's own `--force-rescore` with a logged reason, by hand).
* LONG steps (3.1, 3.2, 5.1: hours) ask for confirmation, or need `--yes` when not interactive.
* Steps needing something only you have are BLOCKED or NEEDS-INPUT: the hand-extracted tables (2.1, check only), the reviewed ChEMBL assay template (1.3), the vendor catalogue (4.4), the lab file (7.3). The driver never invents them.
* A step with missing prerequisites stops the run (`--keep-going` continues with independent steps). Each run writes `logs\pipeline_<time>.log` and `reports\pipeline_run_<time>.json`.
* The wet-lab step (7.2) and `e229_round1_package substitute` are not automated.

Step ids vs the numbers in section A: 1.x = steps 1-8 (benchmark, HTS, cross-assay), 2.x = step 9 (pool), 3.1/3.2 = steps 10/11, 4.x = step 12, 5.1 = step 13, 6.x = e219-e228 design modules, 7.x = the older E229 round-1 package and readout.

**Not in the driver** (run by hand, section B): `e229e_top100_package`, `e229c_precro_calls`, `e229d_logp_predictions`, `e229f_flag_report`, `e229g_per_model_scores`, `e229g_overlap_check`, `e230_rediscovery_dryrun`, `e231_logp_calibration`, `final_model_evaluation`, and everything in `Post_CRO\`. The driver's 7.1 / 7.3 are the older 20-pair E229 route, superseded by E229e for ordering. The driver was tested only with stub scripts.

## `main.py` (older entry point)

`python main.py [--steps ...] [--refresh]` runs the Phase 0-2 groundwork steps of the closed docking track, each as a subprocess from the project root, and stops at the first failure. Default steps: `check pdb chembl inspect structures`. Other steps: `geo geo_inspect benchmark receptors protonate check_receptors decoys baseline pdbqt redock`. `--refresh` re-downloads ChEMBL. It does not cover the HTS pipeline, vendor scoring or the CRO route; use `run_pipeline.py` for those.

## A. Rebuild from raw data to the vendor table

| # | Script | Needs | Produces |
|---|---|---|---|
| 0 | `check_environment` | | smoke test |
| 1 | `chembl_track\download_chembl`, `inspect_chembl`, hand review of the assay template, `apply_assay_labels`, `build_benchmark` | internet | `data\processed\kv7_benchmark_compounds.csv` |
| 2 | `download_pubchem_hts` | internet | `pubchem_hts_compounds.csv` |
| 3 | `build_hts_benchmark` (ONE-TIME) | 1, 2 | `hts_split.csv` (frozen) |
| 4 | `evaluate_hts` (ONE-TIME) | 3 | `hts_evaluation.json` |
| 5 | `train_hts_models` | 3 | `hts_final_candidate.json`, `hts_dev_oof_scores.csv` |
| 6 | `locked_hts_test --confirm-single-use` (ONE-TIME) | 5 | `hts_locked_done.json` |
| 7 | `applicability_domain` | 5 | `hts_ad_thresholds.json` |
| 8 | `fetch_unused_inactives`, `fetch_cross_assay`, `set_cross_assay_roles`, `cross_activity_model` | internet | `hts_unused_inactives.csv`, `hts_cross_labels.csv` |
| 9 | `build_medchem_pool`, `bindingdb_extract` -> `bindingdb_worklist` -> `e166_new_source_audit`, `build_e167_papers`, `e185_paper_table_overlap`, `build_all_extractions` | internet, BindingDB files, hand tables | training pool |
| 10 | `e194_confirm_C --workers 8` | 1-9 | `e194_pass1_cache.pkl` |
| 11 | `e196_bagw_under_c --workers 8` | 10 | `e196_pass1_cache.pkl`, `e196_result.json` |
| 12 | `fetch_admet_data --set all`, `fetch_efflux_chembl`, `train_admet --set all`, `score_new_library --library CATALOGUE.csv ...`, `predict_admet`, `predict_safety`, `practical_filters`, (optional `check_availability`), `build_phase3_table --tag new` | vendor CSV | filtered vendor table |
| 13 | `e212_retrain_pool --workers 8` | 9, 11, 12 | `models\c_production_v2.joblib`, `models\w_production_v3.joblib`, `reports\phase3_table_newC2.csv` |

Step 13 is the production model and vendor table. The older fits (`e175`, `e197`) are archived.

## B. CRO design (current route: E229e)

Pre-lab, from the project root:

| # | Command | Produces |
|---|---|---|
| 23 | `python scripts\e229e_top100_package.py build --n-model 150 --n-control 150 [--max-per-cluster K] [--force]` | `e229e_master.csv` (PRIVATE), order sheet, assay spec |
| 24 | `python scripts\e229g_per_model_scores.py scores --package e229e` | `e229e_model_scores_PRIVATE.csv` |
| 25 | `python scripts\e229c_precro_calls.py call --package e229e --rank-col all` | `e229e_calls[_rank_W/_rank_C]_PRIVATE.csv` |
| 26 | `python scripts\e229d_logp_predictions.py predict --package e229e --zones reports\e231_logp_zones.json` | `e229e_logp_predictions_PRIVATE.csv`, flag summary, predicted-active list |
| 27 | `python scripts\e231_logp_calibration.py retro` | `e231_logp_zones.json` (retrospective) |
| 28 | `python scripts\e229f_flag_report.py --package e229e` | `e229e_flags_PRIVATE.csv` |
| 29 | `python scripts\e229g_overlap_check.py` | overlap of the three call sets |
| 30 | `python scripts\e230_rediscovery_dryrun.py template/build/score/readout` | retrospective dry run (not a power test) |
| 31 | `python scripts\final_model_evaluation.py layers --tag V1 --workers 8`, then `panel --tag V1`, `report --tag V1` | Layer A / Layer B for W and C, drug panel, report (not an experiment) |

Never send `e229e_master.csv` or any `*_PRIVATE.csv` to the CRO. Only the blinded order sheet and assay spec go out.

## C. After the lab

Use `Post_CRO\`; `Post_CRO\HOW_TO_RUN_POST_CRO.md` has the order: intake check `00_check_lab_file.py`, the readouts of e229e / e229c / e229d / e229g, `e231 fit`, `hit_followup.py`, then `e228_make_analogue_file` and `e228_followup_ranker rank/evaluate` per hit. These scripts exist only in `Post_CRO\`.

## D. Do not rerun

`build_hts_benchmark`, `evaluate_hts`, `locked_hts_test`, and every step marked ONE-TIME.

## E. Notes

* `make_candidate_table` / `make_shortlist` are the old HTS filter run and shortlist, superseded by `rank_best`.
* Phase 1 biology (`download_geo`, `inspect_geo`, `set_groups`, `analyze_expression`) is independent of the models.
* `chembl_track\` docking is closed; kept so the old gates stay reproducible.
* Before declaring or running any experiment, add the declaration with blind predictions to `docs/experiment_log.md`.
