# Model G and receptor-experiment archive (record only, not meant to be run)

Closed negative results: model G variants, structural-interaction and pose-feature experiments, aromatic/hydrophobic geometry audits,
flexible-Trp236 docking (test 3), native-retigabine validation. Their outputs are summarised in `reports/archive_negative_results/`.
Poses are archived in `docking/` (see the docking cleanup).

* `scripts/`  - 47 scripts (the 7 `_v4` / aggregate / ABCDG scripts, the model-G scripts, the 15 pharmacophore / native-redocking / model K-L scripts, and four one-off helpers:
  `compare_ligands`, `convert_poses`, `inspect_meeko_mapping`, `inspect_polar_atoms`).
  Several still `import common` / `dock_utils`; to rerun one, copy it to `scripts/` and add `scripts/chembl_track` to the path.
* `Audit/`    - 15 files from the audit folder.
* `7CR7/`     - 6 files. * `7CR0/` - 14 files.
