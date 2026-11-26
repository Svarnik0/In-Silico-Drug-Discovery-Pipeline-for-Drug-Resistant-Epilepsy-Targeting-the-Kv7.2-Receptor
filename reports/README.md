# reports/ (cleaned 2026-11-15)

Generated outputs only; every file here can be traced to a script in `scripts/` and an entry in `docs/experiment_log.md`.

## HTS track (current)
- `hts_split_report.json` split statistics (the frozen split is `data/processed/hts_split.csv`, sha256 in the log, E14)
- `hts_evaluation.json` ChEMBL-trained models on the HTS data (E13, gates H.2 / H.3)
- `hts_dev_results.csv`, `hts_dev_oof_scores.csv` dev-fold results and out-of-fold scores (E15, E16); read by `explore_second_mechanism.py`
- `hts_final_candidate.json` the frozen candidate (C2) and the parameters of every model tried
- `hts_locked_results.json`, `hts_locked_scores.csv`, `hts_locked_done.json` the single locked test (E17). **Do not modify or regenerate.**
- `hts_p5_diagnostic.json` post hoc 20-seed shuffled-label diagnostic for gate P.5 (E17)
- `hts_explore/` descriptive exploration on dev rows (E18-E22): descriptors, substructures, second-mechanism test, reactive-group check
- `test_fold_access.log` every access to locked rows (ChEMBL folds 0-2 and the HTS locked rows)

## ChEMBL / docking track (closed)
- `baseline_*`, `decoy_quality*.json`, `docking_eval_pore_7CR2.json`, `receptor_checks.csv`, `redocking_results*.csv`, `pose_analysis_pore_7CR2.json`, `bias_checks/`, `locked_test_*` evidence for gates 2.x and M.x
- `archive_negative_results/` metrics, summaries and READMEs of the model G, ML and pose-feature experiments that did not work (see its README)

## Biology
- `expression_*` Phase 1 expression evidence (gates 1.1-1.3)

## Status
- `gate_status.csv/.md` written by `scripts/check_all_gates.py`; rerun it after any change.
- `CLEANUP_MANIFEST.csv` what happened to each of the 358 original files.
