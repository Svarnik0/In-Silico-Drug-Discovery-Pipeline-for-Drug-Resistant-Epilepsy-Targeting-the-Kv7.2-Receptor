# Pipeline: which scripts to run, in which order

Run everything from the project root. Use `python scripts\run.py <name> [args]` for any script (it sets the import path); core scripts also run directly.
`python scripts\run.py --check` compares `scripts\pipeline_manifest.csv` with the files on disk and shows which steps are DONE / MISSING.

**Read this first.** The order below comes from static reading of what each script imports, reads and writes, plus the log. I checked that every script compiles and that every import resolves in the new layout. I did NOT run the pipeline on data: the cloud sandbox has none of your data. Three things cannot be reproduced "from zero" by scripts alone:
1. **Hand-extracted tables.** About 18 `reports\e*_rows.csv` / `e54_s4_parsed*.csv` / `e112b_trainable.csv` files (patent and paper compounds) have no script that writes them. They are inputs. Back them up; if one is lost, the model cannot be rebuilt.
2. **One-time steps** that refuse to overwrite (frozen HTS split, locked tests, declared experiments). On your machine these are DONE. Do not rerun them (`--force-rescore` needs a logged reason).
3. **Long pass-1 caches** (`e194_pass1_cache.pkl`, `e196_pass1_cache.pkl`) hold leave-one-family-out work. `e212` reuses them. Rebuilding takes hours.

## Driver
`python scripts\run_pipeline.py --status` shows every step (DONE / TODO / BLOCKED / ONE-TIME / NEEDS-INPUT); `--run` executes the TODO steps in order and skips done ones; `--stages 4,5`, `--only 5.1`, `--from 3.1 --to 5.1`, `--skip 1.5`, `--dry-run` select parts. See its docstring. On a finished project it executes nothing.

## A. Rebuild from raw data to the production vendor table (what exists, in order)

| # | Script | Needs | Produces |
|---|---|---|---|
| 0 | `check_environment` | | smoke test |
| 1 | `chembl_track\download_chembl`, `inspect_chembl`, (hand review of the assay template), `apply_assay_labels`, `build_benchmark` | internet | `data\processed\kv7_benchmark_compounds.csv` |
| 2 | `download_pubchem_hts` | internet | `pubchem_hts_compounds.csv` |
| 3 | `build_hts_benchmark` (ONE-TIME) | 1, 2 | `hts_split.csv` (frozen) |
| 4 | `evaluate_hts` (ONE-TIME, done) | 3 | `hts_evaluation.json` |
| 5 | `train_hts_models` | 3 | `hts_final_candidate.json`, `hts_dev_oof_scores.csv` (plain C2) |
| 6 | `locked_hts_test --confirm-single-use` (ONE-TIME, done) | 5 | `hts_locked_done.json` |
| 7 | `applicability_domain` | 5 | `hts_ad_thresholds.json` |
| 8 | `fetch_unused_inactives`, `fetch_cross_assay`, `set_cross_assay_roles`, `cross_activity_model` | internet | `hts_unused_inactives.csv`, `hts_cross_labels.csv` |
| 9 | `build_medchem_pool`, `bindingdb_extract` -> `bindingdb_worklist` -> `e166_new_source_audit`, `build_e167_papers`, `e185_paper_table_overlap`, `build_all_extractions` | internet, BindingDB files, hand tables | pool CSVs, `all_extractions_combined.csv` |
| 10 | `e194_confirm_C --workers 8` | 1-9 | `e194_pass1_cache.pkl` |
| 11 | `e196_bagw_under_c --workers 8` | 10 | `e196_pass1_cache.pkl`, `e196_result.json` |
| 12 | Vendor library: `fetch_admet_data --set all`, `fetch_efflux_chembl`, `train_admet --set all`, `score_new_library --library CATALOGUE.csv ...`, then `predict_admet`, `predict_safety`, `practical_filters` (each with `--library reports\new_candidates.csv --out reports\library_*_new.csv`), optional `check_availability`, then `build_phase3_table --tag new` | 5, 7, 8, catalogue file | `phase3_table_new.csv` (with `n_flags`) |
| 13 | `e212_retrain_pool --workers 8` | 9, 11, 12 | `models\c_production_v2.joblib`, `models\w_production_v3.joblib`, `reports\phase3_table_newC2.csv` |

Step 13 is the production model and vendor table. The older production fits (`e175`, `e197`) are archived: `e212` supersedes them and only reads `phase3_table_newC.csv` for an optional comparison.

## B. After the vendor table exists: CRO design and follow-up (what you run now)

| # | Script | Status | Produces |
|---|---|---|---|
| 14 | `e219_stratified_cro_design` | ONE-TIME | `e219_cro_design.csv` |
| 15 | `e220_controls_le_temporal --skip-dates` | ONE-TIME | `e220_design.csv` (20 pairs + 20 controls) |
| 16 | `e222_specialists_and_potency`, `e226_routing_and_selection`, `e227_union_mix_router_design` | ONE-TIME | specialists, router constants, family table |
| 17 | `e228_followup_ranker train` | ONE-TIME | `models\e228_followup_v1.joblib` |
| 18 | `e229_round1_package build` | ONE-TIME | `e229_master.csv` (private), `e229_order_sheet.csv`, `e229_assay_spec.md` |
| 19 | `e229_round1_package substitute --unavailable IDS --reason TEXT` | as needed | order addendum, substitution log |
| 20 | (lab) | wet | results file in `e229_results_TEMPLATE.csv` format |
| 21 | `e229_round1_package readout --results LAB.csv --tag FINAL` | auto | verdicts, hits |
| 22 | `e228_make_analogue_file` per hit, then `e228_followup_ranker rank` / `evaluate` | auto | round-2 ranking and log |

### B2. Current CRO route (E229e, N model + matched controls; supersedes 18-22 for ordering)
Pre-lab (all from `scripts\`, project root):
| # | Command | Produces |
|---|---|---|
| 23 | `python scripts\e229e_top100_package.py build --n-model 150 --n-control 150 [--max-per-cluster K] [--force]` | `e229e_master.csv` (PRIVATE), order sheet, assay spec |
| 24 | `python scripts\e229c_precro_calls.py call --package e229e --rank-col all` (run step 29 first for rank_W / rank_C) | `e229e_calls_PRIVATE.csv` (rank_best), `e229e_calls_rank_W_PRIVATE.csv`, `e229e_calls_rank_C_PRIVATE.csv` (4-point calls; point 1 uses that ranking) |
| 25 | `python scripts\e229d_logp_predictions.py predict --package e229e` | `e229e_logp_predictions_PRIVATE.csv` (frozen logP bands + borderline flags; now also rank_W / rank_C and a PASS / BORDERLINE / FAIL summary split by top-500 of rank_best / rank_W / rank_C; ends with the predicted-actives list) |
| 26 | `python scripts\e231_logp_calibration.py retro` | `e231_logp_zones.json`, `e231_result.json` (retrospective) |
| 27 | `python scripts\e229f_flag_report.py --package e229e` | `e229e_flags_PRIVATE.csv` (BBB, efflux, hERG, PAINS, SA, DILI, CYP, availability) |
| 29 | `python scripts\e229g_per_model_scores.py scores --package e229e` | `e229e_model_scores_PRIVATE.csv` (rank_W, rank_C, pctW, pctC, source per compound; selection unchanged) |
| 30 | `final_model_evaluation.py layers / panel / report --tag V1` (not an experiment; recomputes Layer A 60/40 and Layer B LOFO for bagged W and C on the current pool, re-scores the drug panel, stamps the files; layers takes hours and is resumable) | `final_evaluation_V1.json/.md` |
| 28 | `python scripts\e230_rediscovery_dryrun.py template/build/score/readout [--variant binned]` | retrospective rediscovery dry run (not a power test) |

After the lab: use the **`Post_CRO\`** folder; `Post_CRO\HOW_TO_RUN_POST_CRO.md` has the order (intake check `00_check_lab_file.py`, the three/four readouts, `e231 fit`, `hit_followup.py`, E228 per hit). Exclusively post-CRO: `00_check_lab_file.py`, `hit_followup.py`, `e228_make_analogue_file.py`, E228 `rank`/`evaluate`. `Post_CRO\` holds copies; recopy after editing `scripts\`.
Never send `e229e_master.csv` or any `*_PRIVATE.csv` to the CRO.

## C. If you only want to use the existing models (your normal case)
Steps 1-13 are already done on your machine. Check with `python scripts\run.py --check`. Then run 23 (E229e build) after you decide: N, vendor availability, assay format (older 20-pair route: 18).

## D. Do not rerun
`build_hts_benchmark`, `evaluate_hts`, `locked_hts_test`, and every step marked ONE-TIME: they are frozen, single-use, or write a result file that blocks rerun.

## E. Notes
* `make_candidate_table` / `make_shortlist` are the old HTS top-500 filter run and the E30 shortlist; superseded by `rank_best` from step 13 for CRO selection (kept, optional).
* Phase-1 biology (`download_geo`, `inspect_geo`, `set_groups`, `analyze_expression`) is independent of the models.
* `chembl_track\` (docking benchmark) is closed; kept so the old gates stay reproducible. Steps 1 uses part of it for the benchmark table.
* If the preflight shows a step MISSING that you believe was done, the file name in the manifest may differ from your run (static reading); tell me and I will correct the manifest.
