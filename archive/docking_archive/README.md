# docking archive
`poses_and_closed_experiments.zip` holds the docked poses (pore_7CR2, pore_7CR7, vsd_7CR1), the test3 TRP236 flexible-docking run,
the native-retigabine (FBX) pose-feature files, and receptors of closed experiments (7CR0, TRP236flex, debug/test pdbqts).
Paths inside the zip are relative to `docking/`; extract into `docking/` to restore them exactly.
`docking_cleanup_manifest.csv` lists every original file with its action (keep / archive / delete / replace) and the reason.

Score files: `results/pore_7CR2_scores.csv` is now the complete 1,098-row table (it was `pore_7CR2_scores_backup.csv`, identical to `_previous`).
The old `pore_7CR2_scores.csv` held only the 546 fold-3 rows (all contained in the complete file) and was replaced.
