# Cleanup report (2026-11-25)

Input: scripts.rar = 288 top-level .py, 22 in chembl_track, 61 .pyc, README.md. Nothing was edited except the 10 path lines listed below. The original rar remains your backup.

## Deleted (20 scripts + 61 cache files)
* All `__pycache__` / `.pyc` files (61): regenerated automatically.
* 19 top-level scripts that are stale pre-refactor duplicates of `chembl_track\` scripts. The `chembl_track` copies are canonical (README: helpers moved to `chem_utils.py` / `stats_utils.py`; the top-level versions still carry their own copy of those helpers). Only difference: path and usage lines, and the re-imports of the moved helpers. `diagnose_baseline.py` at top level is byte-identical to `download_pubchem_hts.py`.
  analyze_poses, apply_assay_labels, bias_checks, build_benchmark, diagnose_baseline
  dock_benchmark, dock_utils, download_chembl, download_pdb, evaluate_baseline, evaluate_docking
  inspect_chembl, labeling, locked_test, make_decoys, prepare_receptors_pdbqt, protonate_receptors
  redock, trim_receptors
* `debug_vendors.py`: one-off diagnostic for `check_availability --pubchem` (aspirin control), nothing depends on it.
Imports of the removed duplicates (`bias_checks`, `build_benchmark`, `dock_utils`, `labeling` by `locked_test`, `make_decoys`, `inspect_chembl`, `redock`, `dock_benchmark`, `e224`, `vsd_dock_icagen`) now resolve to `chembl_track\` through `run.py` (which puts it on the path) and through the `sys.path` line those scripts already carry.

## Kept as core (72)
* 47 pipeline entry points (see PIPELINE.md).
* 25 library modules that production scripts import (`common`, `chem_utils`, `stats_utils`, `metrics`, `transfer_chembl_test`, `train_hts_models`, `gc_v2_decoys`, `company_eval`, `icagen_eval`, `chembl_variant_eval`, `loco_company_eval`, `gf_followup_eval` and the experiment modules it pulls in: `potency_*`, `analog_ranking_suite`, `artefact_rules_eval`, `pretrained_views_eval`, `style_matched_eval`, `screen_series_eval`, `bagged_c2`). They started life as experiments (E54b, E53d, E103 ...) but `e194/e196/e212` import them, so moving them would break the production fit. They are listed in the index with category `core`.

## Archived (196), by folder
Each folder has a `LOG_EXTRACT_*.md` with the log sections for that E-number range, copied verbatim, and `EXPERIMENT_INDEX.csv` lists every script. The scripts of E193, E169, E175, E197 are the superseded production history (07).

## Edited (path lookup only), 10 archived scripts
ablate_structural_features_v4, aggregate_validated_aromatic_features, analog_search, audit_aromatic_interactions_v4, compare_model_G_hydrophobic_aromatic_v4, compare_models_ABCDG_VSD, e182_hard_families_band, evidence_ranked_actives, explore_structural_features_v4, extract_structural_interaction_fingerprints
Change: `Path(__file__).resolve().parents[1]` (and the equivalent `.parent.parent` / `HERE`) was replaced by a search upwards for the folder containing `scripts\common.py`, because the files now sit two levels deeper. Behaviour at the old location is identical.

## Not verified
Scripts were compiled and their imports resolved in the new tree; none was run on project data. `run.py --check` shows which pipeline outputs exist on your machine.
