# Architecture

How the pipeline is put together: data, models, filters, CRO selection and the rules that keep the evidence honest. Script-level detail is in [SCRIPTS.md](SCRIPTS.md); the run order is in [RUNNING.md](RUNNING.md).

## 1. Aim

Rank commercially available compounds (vendor catalogue) for the chance of opening Kv7.2 (KCNQ2), to propose candidates for drug-resistant focal epilepsy, and test the ranking in a blinded wet-lab round. The computational claim is deliberately modest: the models are **not confirmed**; the CRO round is the first prospective test.

## 2. Data flow

```
 ChEMBL / PubChem HTS / BindingDB / papers and patents (hand-extracted tables)
        |
        v
 benchmark + frozen HTS split  ->  plain model C2 (frozen, locked test used once)
        |
        v
 training pool (medchem series, extractions)  ->  e194 / e196 (frozen tests, LOFO caches)
        |
        v
 e212_retrain_pool  ->  production W (8-member bagged) + C (meta-model)  ->  phase3_table_newC2.csv
        |
        v
 vendor catalogue -> score_new_library -> ADMET / safety / practical filters -> flags
        |
        v
 e229e package (model arm + matched controls) -> pre-CRO calls (e229c/d/f/g)
        |
        v
 blinded order sheet -> CRO -> Post_CRO readouts and hit follow-up
```

## 3. The models

**Plain model C2 (frozen).** Built on the PubChem HTS benchmark with a single frozen split; the locked test was run once (`locked_hts_test`). Applicability domain thresholds come from `applicability_domain` (IN / BORDER / OUT).

**W (production).** Per `e212_production_info.json` (`w_ranking: bag8`, `w_for_C: single`, `u_bag: false`, feature variant `s`): the W used for ranking (`rank_W` in the vendor table) is an 8-member bagged model (`bagged_c2`, stratified bootstrap, seeds `SEED+700+i`), while the **single** (unbagged) W supplies the inputs to C, because E196 did not accept the bagged W under C. Trained on the pool by `e212_retrain_pool`; output `models\w_production_v3.joblib`.

**C (production).** A logistic meta-model against 3,000 MLSMR decoys, trained on `[logit W, logit GF, maxsim_HTS, maxsim_lit, u, logit W x maxsim_lit, logit GF x (maxsim_HTS - maxsim_lit)]` (fitted coefficients 0.43, 0.75, -0.60, 0.92, -0.18, 0.65, 0.10), with W the single model and `u` not bagged. GF is a chemprop network initialised from CheMeleon (called as an external program; checkpoints in `reports\e69_work`). Feature set from `e196_result.json`. Output: `models\c_production_v2.joblib`.

**Combination.** `phase3_table_newC2.csv` holds `rank_W`, `rank_C`, percentiles and `rank_best = min(rank_W, rank_C)`. CRO selection uses `rank_best`; `e229g_per_model_scores` adds the per-model view without changing the selection.

**Status.** W is evaluated by nested leave-one-family-out; C was confirmed only partly (the frozen test e194 gave the reading **NOT CONFIRMED**) and stays so until prospective data exist. `final_model_evaluation.py` records Layer A (60/40 split under the E179 rule) and Layer B (leave-one-family-out) for both, plus the 55-compound drug panel.

## 4. Filters and flags

`score_new_library` -> `predict_admet`, `predict_safety`, `practical_filters`, `check_availability`, `e229f_flag_report`: BBB, efflux, hERG, PAINS/reactivity, synthetic accessibility, DILI, CYP, availability. Flags are shown, not used to move rank, except the counted flags in the four-point pre-CRO call.

## 5. Pre-CRO call (frozen before the lab)

Four points: `rank <= 500`, logP in 4.0-5.45, applicability domain IN/BORDER, no counted flags. 4 points = PREDICTED-ACTIVE, <=1 = PREDICTED-INACTIVE, otherwise UNCERTAIN. logP bands (WINDOW / LOW / MID / ABOVE-CAP) carry a borderline margin of 0.5. The calls were found to be almost identical whether ranked by `rank_best`, `rank_W` or `rank_C` (`e229g_overlap_check`), so the per-model comparison is mostly about which compounds enter the package.

## 6. CRO package and readout

`e229e_top100_package build` selects the model arm and a matched control arm (same property ranges, not selected by the models), writes a **private master** (identities, never sent), a **blinded order sheet** and an assay spec. Hit rule: EC50 <= 10 uM in both runs, parental cell line inactive, purity >= 85 %, ligand efficiency >= 0.30. Model arm vs control arm is compared with a one-sided Fisher test (alpha 0.10) and Wilson intervals. Post-lab tools live in `Post_CRO\`.

## 6b. Evaluation discipline

* Every experiment is declared in `docs/experiment_log.md` **before** it runs, with blind predictions; results are logged with the declared reading as written. No gate moves afterwards.
* Retrospective results are never logged as prospective hits.
* Production models and the vendor table are not modified by evaluation scripts.
* Single-use scripts refuse to rerun; reruns need a logged reason.
* Master files, `*_PRIVATE.*` and lab files are never committed or sent.
* `final_model_evaluation.py` is a record of the current models, not an experiment, and is not declared.

## 7. Folder layout

```
run_pipeline.py     step driver (project root)
main.py             older docking-track entry point (project root)
scripts/            core scripts and run.py (runner)
scripts/chembl_track/   benchmark build and the closed docking track
scripts/archive/00..09/ finished experiments (indexed in ARCHIVE.md)
Post_CRO/           tools used only after the lab returns data
reports/ data/ models/  generated outputs (not in the repo)
docs/               this documentation, experiment_log.md, literature_registry
```

## 8. Libraries

scikit-learn (logistic regression, ridge, histogram gradient boosting, random forest, SVR, PLS, grouped CV), RDKit, pandas, numpy, scipy, joblib, requests; chemprop (external program, CheMeleon initialisation); AutoDock Vina for the closed docking track.
