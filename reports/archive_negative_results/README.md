# archive_negative_results

Experiments on the ChEMBL benchmark and docking features (model G and variants, AttentiveFP, ChemBERTa, GNN, MIL, PU, pairwise ranking, lambdarank,
pharmacophore, aromatic, hydrogen-bond and residue pose features). None of them produced a usable model; the track is closed
(see `docs/experiment_log.md`, E8-E13, and `docs/gates.md`).

Only metrics, summaries, READMEs, audit text and JSON files are kept as a record of what was tried and that it failed.
Per-compound predictions, bootstraps, datasets and pose-level tables were removed (they can be regenerated from the docking poses in `data/` if ever needed).
`experimental_shortlist/` holds the model G shortlist and plan. The decoys in it are synthetic and were never tested; do not describe them as inactive compounds.
`hts_early/` holds the E19 combination results (script removed).
