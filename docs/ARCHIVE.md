# Archive index

The folder `scripts\archive\` holds the experiments that are finished and no longer part of the pipeline. They are kept so every logged result can be reproduced, and are run with `python scripts\run.py <script_name>` (see [RUNNING.md](RUNNING.md)). Each row gives the experiment number, the `experiment_log.md` line where it is declared and a one-line summary taken from the script. Many are *burned* (single-use): they refuse to rerun or must not be rerun, because a rerun would not be a fresh test.

216 archived scripts in 10 folders.


## 01 Early HTS work and Phase 3 filters

`scripts/archive/01_early_hts_and_phase3_filters/` — 22 scripts

| Script | Exp. | Log line | Summary |
|---|---|---|---|
| `ad_followup.py` | E23 | 199 | Follow-up to the applicability-domain flag (docs/experiment_log.md, E23 follow-up; POST HOC and descriptive, not a gate). |
| `alert_audit.py` | E37 | 436 | Audit of the E37 nuisance-alert patterns against the measured data (descriptive; rules declared before the run, nothing is changed by this script). |
| `analog_search.py` | E38 | 451 | E38: find purchasable analogues of the best-supported measured actives in a vendor catalogue (declared in the log first). |
| `annotate_shortlist.py` |  |  | Add what is ALREADY KNOWN about each shortlisted compound: its HTS label and the confirmatory results (conf_* columns of data/processed/hts_split.csv, |
| `apply_counterscreen.py` | E24 | 206 | Use the wild-type counter-screen results (docs/wt_counterscreen_plan.md, E24/E25). Run it only AFTER the wet-lab results exist. |
| `bbb_b3db.py` | E42 | 538 | E42: retrain the BBB model on B3DB and judge it on a FRESH validation set that the old model never saw (rules declared in the log before any real run). |
| `chemotype_summary.py` | E37 | 436 | E37: collapse the best-supported HTS actives (reports/evidence_ranked_actives.csv, tiers 1-2, no counted flag) into chemotypes, and add shown-not-counted |
| `evidence_ranked_actives.py` | E36 | 421 | E36: rank the HTS-confirmed KCNQ2 actives by the strength of their MEASURED evidence (no model score), and run the Phase 3 filters on them. |
| `explore_counterscreens.py` | E40 | 481 | E40 (exploratory, declared in the log first): are the cross-active HTS positives (active in AID 1511 or 2648) KCNQ-independent flux enhancers or channel-dependent? |
| `explore_cross_assay_posthoc.py` | E32 | 334 | EXPLORATORY and POST HOC (declared as such in E32 before the run): the pre-declared cross-assay check found nothing, so this looks at each assay on its own. |
| `explore_hts_features.py` |  |  | Descriptive feature exploration on the HTS DEV rows only (split == 'dev'). Locked rows are never loaded. NO models are fitted. |
| `explore_hts_substructures.py` |  |  | Targeted, DEV-ONLY substructure check on the HTS data (follow-up to explore_hts_features.py). No model is fitted; locked rows are never loaded. |
| `explore_second_mechanism.py` | E20 | 161 | DEV-ONLY test of the "second mechanism class" hypothesis (docs/experiment_log.md E20, declared BEFORE running). Replaces combine_and_site_models.py. |
| `external_filter_check.py` | E43 | 557 | E43: train a safety filter on ONE data source and judge it on a DIFFERENT source (source-disjoint validation). Used for the filters that failed or were never validated: |
| `find_related_aids.py` | E32 | 334 | Step 2a of the quality plan (E32): find PubChem assays that could tell us whether a KCNQ2 flux 'hit' is real or a flux artefact. |
| `gate_filter_clusters.py` | E53 | 723 | E53c: apply the E53 gate outcome to the worklist and count independent series. |
| `gold_set_inventory.py` | E32 | 334 | Step 1 of the quality plan (E32): INVENTORY what we have for a gold test set. Counts only; nothing is trained or scored, no locked row is read for any |
| `label_cleaned_c2.py` | E39 | 472 | E39: does removing the cross-active positives (active in AID 1511 / 2648) from C2's training improve the ranking of real openers? Declared in the log first. |
| `label_cleaned_control.py` | E39 | 472 | E39b: random-removal controls for the label-cleaned C2 (declared in the log first). |
| `pgp_applicability.py` | E43 | 557 | E43 follow-up (descriptive, no gate changed): is the P-gp SUBSTRATE model (PGPSUB, trained on NCI-60 compounds) applicable to our chemistry? |
| `series_catalog_search.py` | E46 | 607 | E46: substructure search of the Enamine catalogue files for the sulfonylpyrimidine-carboxamide / aminothiadiazole-amide series (declared before the real run; descriptive). |
| `series_sar.py` | E45 | 592 | E45: is the 2-sulfonylpyrimidine-4-carboxamide series (13 of the 33 patch-clamp-active positives, 17 of 18 carriers W236L-active, 0 % cross-active) a real SAR series? |

## 02 Data sources and decoys

`scripts/archive/02_data_sources_and_decoys/` — 9 scripts

| Script | Exp. | Log line | Summary |
|---|---|---|---|
| `chembl_assay_lookup.py` | E44 | 579 | E44 D3 extension (descriptive, no verdict, no model): look up the ChEMBL assay ids used by the benchmark file to answer "which channel and which assay type?". |
| `chembl_diag.py` | E44 | 579 | E44 diagnostics 1-3 (no model change, nothing retrained, plain C2 fitted once on dev HTS as in E33 BASE). |
| `chembl_diag2.py` | E44 | 579 | E44b diagnostics (declared in docs/experiment_log.md BEFORE this script was run; declared after seeing the first chembl_diag.py output, see the disclosure there). |
| `gb_hard_negatives.py` | E50 | 654 | E50: do the 'failed confirmation' primary hits (G-B, 384) help C2 as hard negatives? (declared before the real run; one new fork) |
| `gc_v3_matched.py` | E49 | 647 | E49: G-C against PROPERTY-MATCHED unused-MLSMR decoys (G-C3), and a re-read of the E47 'fewer negatives' trend on it. Declared AFTER the E48 result (post hoc, flagged). |
| `icagen_zinc.py` | E53 | 723 | E53e: the same 80 verified Icagen positives scored by plain C2 against the ZINC decoys used in G-C (data/processed/kv7_decoys.csv). |
| `learning_curve_negatives.py` | E47 | 624 | E47: would MORE HTS negatives help C2? (declared before the real run; no download, no new data) |
| `make_verification_sample.py` | E53 | 723 | E53: draw the spot-check sample for the BindingDB rows (declared in docs/experiment_log.md before the sample is drawn). |
| `negative_subsampling_test.py` | E51 | 666 | E51: acceptance test of training C2 on a SUBSAMPLE of the HTS negatives (declared before the real run; one new fork family). |

## 03 External validity and label cleaning

`scripts/archive/03_external_validity_and_label_cleaning/` — 16 scripts

| Script | Exp. | Log line | Summary |
|---|---|---|---|
| `angelini_eval.py` | E54 | 778 | E54d: Angelini-internal test. Does plain C2 rank the novel positives of the NEW Angelini patents above property-matched decoys? |
| `bagged_c2_eval.py` | E68 | 1341 | E68: bagged C2. Declared in docs/experiment_log.md BEFORE this script was run. |
| `chem_matched_eval.py` | E60 | 1134 | E60 (declared in docs/experiment_log.md BEFORE this script is run): do the C2 results on patent positives survive decoys that are matched on CHEMISTRY as well as on the 8 properties? |
| `chembl_mutant_detail.py` | E55 | 1020 | E55c (descriptive): the E55b table showed that most mutant records carry no numeric value in the standardised columns (W236L and F168L assays CHEMBL4403821/22: value empty). |
| `chembl_mutant_lookup.py` | E55 | 1020 | E55 (descriptive, no model, no verdict): do the benchmark's ChEMBL compounds have mutant / site-relevant records in ChEMBL? |
| `chembl_site_table.py` | E55 | 1020 | E55b (descriptive; applies the E55 rule exactly as declared): which compounds have BOTH a wild-type potency (benchmark median_pEC50) and a QUANTITATIVE mutant record? |
| `chemistry_coverage.py` | E59 | 1111 | E59 (declared in docs/experiment_log.md BEFORE this script is run): is the plain C2 model's performance on external positives a function of CHEMICAL COVERAGE, |
| `label_clean_patent_eval.py` | E64 | 1208 | E64: label-cleaned C2 (D2 of E39) re-tested on the patent sets, with composition-matched random-removal controls. Declared in docs/experiment_log.md BEFORE this script was run. |
| `loco_similarity_ladder.py` | E66 | 1263 | E66b: similarity ladder for the E66 result. Declared in docs/experiment_log.md BEFORE this script was run. |
| `motif_stratified_eval.py` | E61 | 1157 | E61 (declared in docs/experiment_log.md BEFORE this script is run): does C2 depend on a carbonyl-amide MOTIF (amide / urea / carbamate), and does that explain the difference between the patents and Ch |
| `propensity_matched_eval.py` | E71 | 1413 | E71: the parked yardstick step. Propensity-matched decoys from the UNION of the MLSMR and MEDCHEM pools, matched on the cross-fitted style score P1 (Morgan-bit logistic regression, MEDCHEM vs MLSMR) a |
| `pubchem_aid_names.py` | E56 | 1025 | E56b (descriptive): prints the title, source and the start of the description of the PubChem assays that E56 flagged (1942, 493009, 1946), so that they can be read |
| `pubchem_kcnq_assays.py` | E56 | 1025 | E56 (descriptive, DEV rows only, no model): discover PubChem assays annotated to KCNQ1-5 and ask which of them separate HTS positives from negatives, |
| `ref_similarity_eval.py` | E70 | 1394 | E70 (route 5): 3D shape + pharmacophore similarity to known Kv7 openers (retigabine, ICA-069673, ML213) as extra features for the frozen C2 recipe. |
| `removal_dose_response.py` | E65 | 1243 | E65: dose-response of random positive removal on Icagen (mechanism test, no adoption). Declared in docs/experiment_log.md BEFORE this script was run. |
| `view_ensemble_eval.py` | E67 | 1309 | E67 (route 4): ensemble of C2 with models on other RDKit-computable representations. Declared in docs/experiment_log.md BEFORE this script was run. |

## 04 Docking and structure

`scripts/archive/04_docking_and_structure/` — 10 scripts

| Script | Exp. | Log line | Summary |
|---|---|---|---|
| `ablate_structural_features_v4.py` |  |  |  |
| `aggregate_validated_aromatic_features.py` |  |  |  |
| `audit_aromatic_interactions_v4.py` |  |  |  |
| `compare_model_G_hydrophobic_aromatic_v4.py` |  |  |  |
| `compare_models_ABCDG_VSD.py` |  |  | Compare the existing pore models A-D with VSD-augmented models E-G. |
| `e57_followup.py` | E57 | 1051 | E57 follow-ups (POST HOC: asked for after the E57 result; gates written in docs/experiment_log.md before any of this is run). Descriptive, no model, no HTS use. |
| `explore_structural_features_v4.py` |  |  | Model G structural-interaction feature exploration. |
| `extract_structural_interaction_fingerprints.py` |  |  |  |
| `find_docking_setup.py` | E57 | 1051 | E57 stage 1 (READ-ONLY, changes nothing): finds what the earlier docking work left in this project so the voltage-sensor-site docking can be re-run on the |
| `vsd_dock_icagen.py` | E57 | 1051 | E57 stage 2 (declared in docs/experiment_log.md before any run): does Vina docking into the voltage-sensor receptor (vsd_7CR1) rank the 80 Icagen positives above |

## 05 SAR, series, artefacts, potency

`scripts/archive/05_sar_series_artefacts_potency/` — 34 scripts

| Script | Exp. | Log line | Summary |
|---|---|---|---|
| `artefact_alternatives_eval.py` | E102 | 2088 | E102: four different routes on the artefact problem in one script (parts 1-4). Declared in docs/experiment_log.md BEFORE it is run. |
| `artefact_bag8_eval.py` | E92 | 1896 | E92: is the dev-trained BAG8 score (C2, B0, NN for comparison) a usable signal for recognising parental-cell artefacts (H_art) among retested hits, beyond properties and beyond simple activity strengt |
| `artefact_filter_eval.py` | E79 | 1614 | E79: artefact filter trained on the KCNQ2 screen's counter-screen labels (P real vs H_art parental-cell artefacts). Declared in docs/experiment_log.md BEFORE any artefact model was trained. |
| `artefact_lead_eval.py` | E106 | 2183 | E106: does the E102 part-4 lead replicate? The dev-trained structure model of the artefact (logistic, C 0.1, log1p Morgan counts, trained on the dev retested hits) reached P vs H_art AUC 0.602 on the  |
| `artefact_recon_eval.py` | E91 | 1877 | E91: (B) member-by-member reconciliation of the E80 sulfonylpyrimidine series with the E78 group labels and the counter-screens (AID 2282 parental, 2283 KCNQ1, 2558 W236L patch clamp); |
| `artefact_signals_eval.py` | E90 | 1846 | E90: four routes to recognise parental-cell artefacts (H_art) against confirmed clean openers (P) among the compounds retested in AID 2287/2282. Declared in docs/experiment_log.md BEFORE it is run. |
| `badapple_eval.py` | E99 | 2033 | E99: external frequent-hitter score (Badapple 2.0) as a predictor of parental-cell artefacts. Declared in docs/experiment_log.md BEFORE it is run. |
| `badapple_fetch.py` | E99 | 2033 | E99 helper: query the public Badapple 2.0 API for the 795 P / H_art structures and write reports/badapple_output.csv for scripts/badapple_eval.py. |
| `build_e81_musella.py` | E81 | 1664 | E81: build the Musella 2022 (J Med Chem 65:11340) retigabine-analogue set from Tables 1 and 2 (flux slope at 10 uM). Structures from the printed R-group tables and the experimental names. |
| `chembl_sar_inventory.py` | E74 | 1458 | E74 stage 1, CORRECTED RUN (E74b; the first run is chembl_sar_inventory_v1.py): the first run fetched only 80 rows and recovered 61 of the 242 benchmark opener_potent compounds although both benchmark |
| `chemotype_census.py` | E111 | 2283 | E111a (descriptive census, no gate): which known Kv7 opener chemotypes are present in the training data? Declared in docs/experiment_log.md BEFORE it is run. No model is trained or scored. |
| `clean_label_eval.py` | E95 | 1956 | E95: clean-label retraining. The dev HTS positives (476) include 189 parental-cell artefacts (E93). Does retraining BAG8 without them (V1) or with them as explicit negatives (V2) separate clean opener |
| `consensus_eval.py` | E105 | 2171 | E105: does AGREEMENT of BAG8 and GF rank positives better than either score alone? Declared in docs/experiment_log.md BEFORE it is run. |
| `dedup_recheck_eval.py` | E109 | 2253 | E109: do the headline screen-side numbers survive de-duplication of structures? Declared in docs/experiment_log.md BEFORE it is run. Label-free re-scoring: nothing is trained; uses reports/e78_scores. |
| `domain_validity_eval.py` | E111 | 2283 | E111b: is similarity to the training positives a valid reliability indicator, and how much of the external literature chemistry lies inside the domain? Declared in docs/experiment_log.md BEFORE it is  |
| `e102_leak_check.py` | E110 | 2268 | E110 (reconciliation, no gate): why does the E102 part-4 AUC (0.602, test rows = e78_scores P / H_art) differ from the E106 forward AUC (0.571, test = unique non-dev structures of the E102 pool)? Decl |
| `f0_hypothesis_eval.py` | E107 | 2213 | E107: is part of the AID 2239 hit signal an F0 (baseline fluorescence) effect, and do F0-dependent hits carry more parental artefacts? Declared in docs/experiment_log.md BEFORE it is run. Label-free a |
| `hard_negatives_eval.py` | E78 | 1572 | E78 step 2: score the KCNQ2-screen groups (reports/e78_pubchem_groups.csv from pubchem_kcnq2_fetch.py). Declared in docs/experiment_log.md BEFORE any data was downloaded. |
| `inventory_coverage_check.py` | E74 | 1458 | E74a (diagnostic, counts only, no gate): does the stage 1 inventory (chembl_sar_inventory.py) cover what the ChEMBL benchmark already holds? |
| `multi_source_rescore.py` | E76 | 1538 | E76 amendment A2 re-score: reads reports/multi_source_sar_scores.csv (per-compound scores from multi_source_sar_eval.py); no model is refitted. |
| `multi_source_sar_eval.py` | E76 | 1538 | E76: multi-source SAR panel. Declared in docs/experiment_log.md BEFORE the ML213 and Hernandez compounds were scored. |
| `musella_sar_eval.py` | E81 | 1664 | E81: Musella 2022 retigabine-analogue series (reports/e81_musella_compounds.csv). Declared in docs/experiment_log.md BEFORE scoring. |
| `musella_training_eval.py` | E83 | 1706 | E83: does adding the Musella 2022 retigabine-analogue series (26 labelled compounds, reports/e81_musella_compounds.csv) to the training data help or harm BAG8? |
| `oof_series_check_eval.py` | E104 | 2131 | E104: does series leakage explain why E101 (dev, out-of-fold) did not reproduce E100? Declared in docs/experiment_log.md BEFORE it is run. Reads only reports/e101_oof_scores.csv (cid, artefact, BAG8,  |
| `potency_blend_eval.py` | E97 | 2005 | E97: does a score-level blend of BAG8 (HTS-trained hit model) and a potency model (PROPCH or PROPSTRUCT, trained on ChEMBL potencies) give better quality than either alone? Declared in docs/experiment |
| `restricted_2287_eval.py` | E98 | 2024 | E98: restricted AID 2287 comparison. E90 stage 3 found 2287 'Percentage' separating P from H_art (AUC 0.661) but P is active in 2287 by definition while H_art is not required to be, so the groups diff |
| `retigabine_pharmacophore_census.py` | E85 | 1754 | E85a: census of retigabine-site pharmacophore classes in the full PubChem KCNQ2 screen (AID 2239 / 2287 / 2282), no wet lab, nothing trained on PubChem. |
| `sar_panel_eval.py` | E75 | 1502 | E75: SAR sanity panel (descriptive). Declared in docs/experiment_log.md BEFORE any scoring. Nothing is trained on the panel. |
| `screen_series_eval_e89.py` | E89 | 1824 | E89 (stratified rerun of E86; declared in docs/experiment_log.md BEFORE it is run). Same series, labels and models as E86; adds per-series alert flags and strata. See E89 declaration. |
| `sulfonyl_series_split.py` | E82 | 1674 | E82: the 18 sulfone + thiadiazole-amide compounds of E80, split into parental-cell-active (AID 2282) vs clean. Declared in docs/experiment_log.md BEFORE it is run. |
| `sulfonylpyrimidine_pairs.py` | E80 | 1637 | E80: sulfonylpyrimidine matched pairs from existing PubChem data (no wet lab). Declared in docs/experiment_log.md BEFORE it is run. |
| `topn_oof_eval.py` | E101 | 2067 | E101: independent replication of E100 (top-N purity) on the DEV retested hits, using out-of-fold scores. Declared in docs/experiment_log.md BEFORE it is run. |
| `topn_purity_eval.py` | E100 | 2041 | E100: top-N purity. The E92 operating point (keep 90 % of clean, remove 19 % of artefacts) is a threshold view. A shortlist takes the top of a ranking. Among retested hits ranked by a dev-trained scor |
| `tox21_overlap_eval.py` | E108 | 2225 | E108 (feasibility only): how many of our P / H_art structures are in the Tox21 library files that carry the autofluorescence profiling data? Declared in docs/experiment_log.md BEFORE it is run. |

## 06 Chemotype transfer, reactivity, W236L

`scripts/archive/06_chemotype_transfer_reactivity_w236l/` — 63 scripts

| Script | Exp. | Log line | Summary |
|---|---|---|---|
| `chemotype_loco_eval.py` | E112 | 2314 | E112: leave-one-chemotype-group-out training with ChEMBL-benchmark literature openers (item 3, transfer). Declared in docs/experiment_log.md BEFORE this script was run. |
| `e112b_transfer_eval.py` | E112 | 2314 | E112b: same machinery as E112 (chemotype_loco_eval.py, gates unchanged) with JOURNAL-LITERATURE openers from reports\e112b_trainable.csv (built by e112b_readerB_and_final.py; labelling v1 frozen in do |
| `e112c_tight_eval.py` | E112 | 2314 | E112c: E112/E112b machinery with TIGHT DECOY MATCHING so the matching check can pass. Declared in docs/experiment_log.md BEFORE this script was run. |
| `e112d_robust_eval.py` | E112 | 2314 | E112d: robustness test of the E112c ChEMBL result (gate (a) passed, gate (b) missed on its lower bound by 0.001). Declared in docs/experiment_log.md BEFORE this script was run. |
| `e113_snar_desc.py` | E113 | 2486 | SNAr descriptors by GFN2-xTB (tblite): for ArSO2R, truncate R to methyl; dE_sub = E(ArSMe) - E(ArSO2Me) (more negative = easier substitution, gas phase, relative only); LUMO energy (eV) of the sulfone |
| `e113_snar_reactivity.py` | E113 | 2486 | E113: is activity in the 2-sulfonylpyrimidine carboxamide series explained by intrinsic SNAr (cysteine) reactivity? Declared in docs/experiment_log.md BEFORE the real run. No lab, no model training. |
| `e113b_lumo_noise.py` | E113 | 2486 | E113b: two checks on E113 (declared in docs/experiment_log.md BEFORE this script is run). No lab, no model training. |
| `e113c_snar_robust.py` | E113 | 2486 | E113c: noise-cancelled re-run of E113 plus a direct test of the E113b 'hint' (the thiadiazole amide makes the pyrimidine ring more electron-poor). Declared in docs/experiment_log.md BEFORE the real ru |
| `e114_retigabine_strata.py` | E114 | 2549 | E114: does literature training (E112d L2) reduce the blindness to retigabine-type chemotypes? Declared in docs/experiment_log.md BEFORE E112d is run and BEFORE this script is run. Reads E112d output o |
| `e115_cys_site_check.py` | E115 | 2528 | E115: where is Kv7.2 cysteine C242 (the S5 residue whose mutation reduces the NEM effect, Roche 2002) relative to the retigabine pocket (W236) and is it conserved across KCNQ1-5? Declared in docs/expe |
| `e116_second_scorer_eval.py` | E116 | 2555 | E116: (declared in docs/experiment_log.md BEFORE any run) four ways to use the ChEMBL positives without paying the HTS cost seen in E112d: W (literature rows down-weighted to 0.3), S25 / S50 (HTS mode |
| `e117_promiscuity.py` | E117 | 2581 | E117 (declared in docs/experiment_log.md BEFORE it is run): issue 5, is the 2-sulfonyl-5-chloropyrimidine-4-carboxamide series a general thiol-reactive frequent hitter, and does the thiadiazole amide  |
| `e117b_cellfree.py` | E117 | 2581 | E117b (declared in docs/experiment_log.md BEFORE it is run): are the sulfonylpyrimidine sulfones frequent hitters in CELL-FREE (biochemical) PubChem assays, or only in cell-based ones? Re-uses the E11 |
| `e118_reactive_flag.py` | E118 | 2636 | E118 (declared in docs/experiment_log.md BEFORE it is run): does a reactivity flag (2-sulfonyl azine/azole = SNAr-capable heteroaryl sulfone) generalise beyond the sulfonylpyrimidine series, and is a  |
| `e119_activated_sulfonylpyrimidines.py` | E119 | 2671 | E119 (declared in docs/experiment_log.md BEFORE it is run): does a NARROWER 'activated 2-sulfonylpyrimidine' definition (Pichon 2023 SAR) generalise beyond the series, and does the Pichon SAR order th |
| `e119b_list_sulfones.py` | E119 | 2671 | E119b (descriptive audit, no gates, no decision; declared in the log with the E119 result): lists the 44 non-series, non-fused 2-sulfonylpyrimidines of E119 with their structures, their maximum Tanimo |
| `e120_assay_history_reranker.py` | E120 | 2739 | E120 (declared in docs/experiment_log.md BEFORE it is run): is a compound's PubChem assay history (how often it is active in OTHER assays) a usable signal for separating confirmed Kv7.2 openers (P) fr |
| `e121_reactive_negatives.py` | E121 | 2753 | E121 (declared in docs/experiment_log.md BEFORE it is run): do the HTS models over-score reactive sulfonylpyrimidines that are Kv7.2-INACTIVE, and if so, do those compounds work as hard negatives? |
| `e122_pichon_calibration.py` | E122 | 2725 | E122 (declared in docs/experiment_log.md BEFORE it is run): calibrate our GFN2-xTB reactivity descriptors against the GSH rate constants MEASURED by Pichon et al. 2023 (Bioconjugate Chem 34:1679), the |
| `e123_thiol_assay_names.py` | E123 | 2774 | E123 (declared in docs/experiment_log.md BEFORE it is run): did any PubChem assay that is explicitly about thiol reactivity / redox / covalent behaviour test the sulfonylpyrimidine sulfones? No intern |
| `e124_chembl_cysteine_search.py` | E124 | 2831 | E124 (declared in docs/experiment_log.md BEFORE it is run): is there ANY ChEMBL record that bears on a cysteine / thiol / covalent mechanism at Kv7.2, or any 2-sulfonylpyrimidine with a KCNQ record? N |
| `e124b_chembl_assay_provenance.py` | E124 | 2831 | E124b (declared in docs/experiment_log.md BEFORE it is run): what is ChEMBL assay CHEMBL1614242 (14 compounds with a 2-(methylsulfonyl)pyrimidine core and a KCNQ2 EC50 in E124), and does it contaminat |
| `e125_selectivity_pattern.py` | E125 | 2785 | E125 (declared in docs/experiment_log.md BEFORE it is run): does the sulfonylpyrimidine series' counter-screen pattern (KCNQ1 AID 2283, W236L patch clamp AID 2558, parental AID 2282) differ from other |
| `e126_oth_hard_negatives.py` | E126 | 2767 | E126 (declared in docs/experiment_log.md BEFORE it is run): are the other-amide members of the sulfonylpyrimidine series (Kv7.2-inactive, over-scored in E121: BAG8 median percentile 0.93) usable as ha |
| `e126b_oth_random_fold.py` | E126 | 2767 | E126b (declared in docs/experiment_log.md BEFORE it is run): follow-up to E126, whose 2-fold Butina split was degenerate (the 28 other-amide compounds form ~1 cluster). Question: if some other-amide a |
| `e127_thiol_assay_split.py` | E127 | 2796 | E127 (declared in docs/experiment_log.md BEFORE it is run): in the two thiol/selenol-enzyme assays that flagged the sulfones in E123 (AID 485364 peroxiredoxin, AID 588453 TrxR1), is the activity speci |
| `e128_w236l_stratum.py` | E128 | 2851 | E128 (declared in docs/experiment_log.md BEFORE it is run): does the HTS model rank W236L-RETAINED confirmed Kv7.2 hits (activity kept in the W236L mutant, i.e. not acting at the retigabine site) as w |
| `e128b_strength_matched.py` | E128 | 2851 | E128b (declared in docs/experiment_log.md BEFORE it is run): does the E128 gap (BAG8 ranks W236L-RETAINED confirmed hits 0.12 AUC below W236L-LOST ones) survive when retained and lost hits are matched |
| `e128c_oof_w236l.py` | E128 | 2851 | E128c (declared in docs/experiment_log.md BEFORE it is run): E128 (GAP -0.123 [-0.256, -0.013], 18 retained) and E128b (matched GAP -0.118 [-0.261, +0.021], 17 retained) leave the W236L gap unresolved |
| `e128d_parental_active_stratum.py` | E128 | 2851 | E128d (declared in docs/experiment_log.md BEFORE it is run): does the W236L-retained gap of E128c (-0.091 [-0.183, -0.011], 39 retained) replicate in the compounds the E128 rules EXCLUDED because they |
| `e129_chembl_potency_assay_check.py` | E129 | 2857 | E129 (declared in docs/experiment_log.md BEFORE it is run): are the EC50 values of ChEMBL assay CHEMBL1614242 (36 compounds; PubChem mode-of-action electrophysiology; cell type labelled W236L by ChEMB |
| `e130_strength_recovery.py` | E130 | 2874 | E130 (declared in docs/experiment_log.md BEFORE it is run): does the HTS model recover STRONG confirmed Kv7.2 hits better than WEAK confirmed hits? Evaluation only, nothing is trained beyond the exist |
| `e131_strength_weighting.py` | E131 | 2905 | E131 (declared in docs/experiment_log.md BEFORE it is run): does weighting the dev positives by confirmation strength make C2 order strength better without hurting hit recognition? |
| `e132a_family_fetch.py` | E132 | 2920 | E132a (declared in docs/experiment_log.md together with E132b, BEFORE either is run): fetch potassium-channel potency data from ChEMBL for a family-specific profile-QSAR (Martin et al. 2019, J Chem In |
| `e132b_family_pqsar_eval.py` | E132 | 2920 | E132b (declared in docs/experiment_log.md BEFORE it is run; needs e132a first): does a FAMILY-SPECIFIC profile-QSAR (Martin et al. 2019) rank Kv7 opener potency better than the property model PROPCH? |
| `e134_family_stratification.py` | E134 | 2966 | E134 (declared in docs/experiment_log.md BEFORE it is run): is the W236L gap (issue 9, E128c pooled -0.091 [-0.183, -0.011]) carried by one chemotype family or spread over several, and does BAG8 rank  |
| `e135_matched_agreement.py` | E135 | 2975 | E135 (declared in docs/experiment_log.md BEFORE it is run): size-matched test of the BAG8 + GF agreement tier. E105 G3 reported that the positive (P) rate in the top 10 % of BOTH scores (0.622, n 98)  |
| `e136_other_family_coverage.py` | E136 | 2982 | E136 (declared in docs/experiment_log.md BEFORE it is run): E134 put the W236L gap in the OTHER family (265 compounds, 21 RETAINED; within-family gap -0.182 [-0.323, -0.051]). Hypothesis D (domain cov |
| `e137_electrophile_flag.py` | E137 | 2997 | E137 (declared in docs/experiment_log.md BEFORE it is run): E136 left the W236L gap in the OTHER family unexplained by coverage; by eye 7 of the 21 retained OTHER compounds that C2 ranks below the 40t |
| `e138_blockwise_redo.py` | E138 | 3007 | E138 (declared in docs/experiment_log.md BEFORE it is run): E133 found that 13 % of the E78 P rows, 12 % of H_sel, 3.6 % of H_art and 2.5 % of R share an InChIKey block with the dev HTS (the training  |
| `e139_blend_icagen_replication.py` | E139 | 3026 | E139 (declared in docs/experiment_log.md BEFORE it is run): replication attempt of the E138 B1 lead (rank/z average of BAG8 and GF beats BAG8 at the top of a ranking: +0.078 [+0.008, +0.165] at the to |
| `e140_retsite_smarts_strata.py` | E140 | 3029 | E140 (declared in docs/experiment_log.md BEFORE it is run): issue 4, retigabine-site blindness, with a SMARTS chemotype-family stratification instead of the E114 similarity proxy (E114: only 8 positiv |
| `e141_few_shot_series.py` | E141 | 3071 | E141 (declared in docs/experiment_log.md BEFORE it is run): issue 7, within-series ranking. E86/E89 showed BAG8 ranks members of the 35 screen-derived series with mean AUC 0.755 but unevenly (AUC < 0. |
| `e142_two_stage_triage.py` | E142 | 3037 | E142 (declared in docs/experiment_log.md BEFORE it is run): does a two-stage triage (stage 1 BAG8 picks the likely actives, stage 2 re-ranks that tier with a property-based potency score) put stronger |
| `e143_style_routing.py` | E143 | 3057 | E143 (declared in docs/experiment_log.md BEFORE it is run): library-style routing between BAG8 and GF. E139 showed that on the screen's own library (E78 P+R) BAG8 and GF are similar and the blend is a |
| `e144_tabpfn_few_shot.py` | E144 | 3078 | E144 (declared in docs/experiment_log.md BEFORE it is run): E141 (BROAD, 17 series, 2 + 2 revealed members, 20 draws) gave BAG8 0.760, LOCAL (BAG8 + read-across, fixed recipe) 0.804 (+0.044 [-0.028, + |
| `e145_admet_ai_panel.py` | E145 | 3092 | E145 (declared in docs/experiment_log.md BEFORE it is run): face-validity panel for ADMET-AI (Chemprop-RDKit, TDC endpoints) as a possible stand-in for the parked safety filters (BBB retrain not accep |
| `e146_abstain_flag.py` | E146 | 3095 | E146 (declared in docs/experiment_log.md BEFORE it is run): does a per-compound ABSTAIN flag built from BAG8/GF disagreement mark scores that are less reliable? Evaluation only; BAG8, GF and CONS are  |
| `e147a_export_v.py` | E147 | 3130 | E147 step A (declared in docs/experiment_log.md BEFORE it is run). Run in the kcnq2_project environment from the project folder. |
| `e147b_admet_ai_on_v.py` | E147 | 3130 | E147 step B (declared in docs/experiment_log.md BEFORE it is run). STANDALONE; run in the 'admet' environment after step A: |
| `e148_brain_exposure_check.py` | E148 | 3120 | E148 (declared in docs/experiment_log.md BEFORE it is run): what predicts measured brain exposure in Table S5 (85 compounds with Kp,uu,brain) of the 2025 ABC-transporter paper (Mol Pharm, mp5c01065_si |
| `e149_descriptors_on_v.py` | E149 | 3158 | E149 (declared in docs/experiment_log.md BEFORE it is run): polarity-descriptor baseline for BBB on the E42 fresh set V (reports/e147_v_set.csv from e147a_export_v.py). |
| `e150_kv7_brain_exposure.py` | E150 | 3174 | E150 (declared in docs/experiment_log.md BEFORE it is run): is there MEASURED brain exposure for known Kv7.2 openers in ChEMBL? Descriptive inventory; no model, nothing trained. |
| `e151a_dili_names_to_smiles.py` | E151 | 3180 | E151 step A (declared in docs/experiment_log.md BEFORE it is run). Run in the kcnq2_project env from the project folder; needs internet (PubChem PUG REST, public; about 1,500 names, a few minutes, cac |
| `e151b_dili_eval.py` | E151 | 3180 | E151 step B (declared in docs/experiment_log.md BEFORE it is run). Run in the kcnq2_project env after steps A and C: |
| `e151c_admet_ai_dili.py` | E151 | 3180 | E151 step C (declared in docs/experiment_log.md BEFORE it is run). STANDALONE, run in the 'admet' environment after step A: |
| `e152_overlap_audit_sets.py` | E152 | 3219 | E152 (declared in docs/experiment_log.md BEFORE it is run): structure-key overlap audit of the remaining evaluation sets against the dev HTS structures (BAG8/C2/GF training data). E133 audited the E78 |
| `e153_strong_electrophile_flag.py` | E153 | 3242 | E153 (declared in docs/experiment_log.md BEFORE it is run): issue 9 / W236L question, second pass with a TIGHTER electrophile flag. E137 (14 coarse SMARTS) gave PARTLY: retained (W236L-independent) hi |
| `e154_retained_funnel.py` | E154 | 3255 | E154 (declared in docs/experiment_log.md BEFORE it is run): where do the W236L-RETAINED compounds go between the screen and the 39 of E128c, and can any be recovered? Descriptive counting; no model, n |
| `e155_retsite_w_arm.py` | E155 | 3281 | E155 (declared in docs/experiment_log.md BEFORE it is run): issue 4 follow-up after E116. E140 (E112d rows) asked whether the HTS-only model BASE is blind to retigabine-type chemotypes (NOT BLIND, BAS |
| `e156_reverse_overlap.py` | E156 | 3303 | E156 (declared in docs/experiment_log.md BEFORE it is run): frozen-role review of arm W, item (ii): do the evaluation sets that W must not train on (Icagen, the four Angelini files, Biohaven) overlap  |
| `e157_chembl_confirmatory.py` | E157 | 3316 | E157 (declared in docs/experiment_log.md BEFORE it is run): the three ChEMBL confirmatory follow-ups logged after E116, run on ONE scoring pass of the 238 ChEMBL literature positives (reports/e116_row |
| `e158_style_matched_blend.py` | E158 | 3325 | E158 (declared in docs/experiment_log.md BEFORE it is run): is the E157 blend lead (CONS - BAG8 = +0.058 [+0.018, +0.098] on the 238 ChEMBL positives) still there when the decoys have the same med-che |

## 07 Production W/C development

`scripts/archive/07_production_W_C_development/` — 27 scripts

| Script | Exp. | Log line | Summary |
|---|---|---|---|
| `diag_e189_zero_rows.py` | E188 | 3759 | Why did E188 report 0 new rows for LOCKED_Zhimeng2022?  Run from the project root:  python scripts\diag_e189_zero_rows.py |
| `e159_w_gf_combination.py` | E159 | 3339 | E159 (declared in docs/experiment_log.md BEFORE it is run): do W (BAG8-type base model + literature rows at weight 0.3, the only arm that passed E116) and GF carry complementary information? W adds li |
| `e160_bagged_w.py` | E160 |  | E160 (declared in docs/experiment_log.md BEFORE it is run): does an 8-member bag of W beat or at least equal the single W model? (user item 5 of the post-adoption brainstorm.) The default HTS recipe w |
| `e161_w_weight_scan.py` | E161 |  | E161 (declared in docs/experiment_log.md BEFORE it is run): is the literature-row weight 0.3 of W (fixed before E116, never tuned) the right one? (user item 6.) L2 (weight 1.0) gained +0.028 more tran |
| `e162_aux_stack_multitask.py` | E162 |  | E162 (declared in docs/experiment_log.md BEFORE it is run): does multi-task information from the counter-screen labels help? (user item 7.) Related tests already done and not repeated: E95 (dropping o |
| `e163_active_learning_series.py` | E163 |  | E163 (declared in docs/experiment_log.md BEFORE it is run): retrospective ACTIVE-LEARNING simulation for within-series ranking (user item 9, computational part). E141 revealed 2 actives + 2 inactives  |
| `e164_weight_hts_cost.py` | E164 |  | E164 (declared in docs/experiment_log.md BEFORE it is run): dev-HTS cost of the literature weight, on 10 FRESH group-fold assignments (user item 1; remember-list 14 for the L2 = weight 1.0 arm). E161  |
| `e165_chemotype_weighting.py` | E165 |  | E165 (declared in docs/experiment_log.md BEFORE it is run): per-chemotype weighting of the literature rows of W (user item 2). In W every literature positive (and its 20 matched negatives) has weight  |
| `e168_fresh_positive_weight_test.py` | E168 |  | E168 (declared in docs/experiment_log.md BEFORE it is run): PRE-REGISTERED test of literature weight 1.0 vs 0.3 on FRESH positives (remember-list 19), and a fresh-positive check of W vs BASE. |
| `e169_production_gate_c.py` | E169 |  | E169 (declared in docs/experiment_log.md BEFORE it is run): gate (c), the dev-HTS cost, of the PRODUCTION recipe after the weight decision of 2026-11-21 (user adopted literature weight 1.0 after E168) |
| `e170_qualitative_positives_test.py` | E170 |  | E170 (declared in docs/experiment_log.md BEFORE it is run): do the weaker ChEMBL benchmark openers help as extra W training positives? (user item 2 of the goal list, 2026-11-21.) |
| `e173_qualitative_sensitivity.py` | E173 |  | E173 (declared in docs/experiment_log.md BEFORE it is run): DESCRIPTIVE sensitivity of E170 evaluation (B). Same 58 fresh actives, same arms (W1, WQ3 = + Q rows at 0.3, WQ1 = + Q rows at 1.0), but Q r |
| `e174_idea4_inactives_test.py` | E174 |  | E174 (declared in docs/experiment_log.md BEFORE it is run): idea 4 revisited. Do the MEASURED inactives from the papers (hand-extracted files e75, e75b, e75c, e77a, e77b, e81, e112b_trainable, e166, e |
| `e175_production_w.py` | E175 |  | E175 (declared in docs/experiment_log.md BEFORE it is run): PRODUCTION FIT and rescoring of the vendor candidate table; optional ONE-TIME locked-set scoring. |
| `e177_knopp_diagnosis.py` | E177 | 3583 | E177 (declared in docs/experiment_log.md BEFORE it is run): DESCRIPTIVE diagnosis of the E175 locked-set failure (Knopp cw-AUC: BASE 0.236, PRODUCTION 0.428). No gate, no model change, no refit; nothi |
| `e178_applicability_flag.py` | E178 | 3586 | E178 (declared in docs/experiment_log.md BEFORE it is run): "know what the model does not know" (improvement item 3). Does distance to the training positives tell how far to trust a score, and can the |
| `e179_lofo_all.py` | E179 | 3593 | E179 (declared in docs/experiment_log.md BEFORE it is run): multiple evaluation procedures on ALL available positives: layer A grouped 60/40 split, layer B leave-one-family-out (LOFO). Layer C (new lo |
| `e180_within_series_site.py` | E180 | 3620 | E180 (declared in docs/experiment_log.md BEFORE it is run): within-series ranking once the site is known. |
| `e181_band_ranking.py` | E181 | 3627 | E181 (declared in docs/experiment_log.md BEFORE it is run): can the applicability band (IN >= 0.50 / BORDER 0.35-0.50 / OUT < 0.35 max Tanimoto to the training positives) improve RANKING and not only  |
| `e182_hard_families_band.py` | E182 | 3663 | E182 (declared in docs/experiment_log.md BEFORE it is run): band-as-ranking (E181 arms) restricted to the HARD families, so that W is not at the ceiling. |
| `e183_gf_mix_confirm.py` | E183 | 3685 | E183 (declared in docs/experiment_log.md BEFORE it is run): confirmatory test of the W/GF mix for OUT-band compounds on per-family property-matched cw-AUC under leave-one-family-out (hypothesis from E |
| `e184_adaptive_weighting.py` | E184 | 3691 | E184 (declared in docs/experiment_log.md BEFORE it is run): per-series weighting - lean on revealed data when W is weak (hypothesis from E180: revealed members helped where W was weak and hurt where W |
| `e188_band_router_locked.py` | E188 | 3759 | E188 (declared in docs/experiment_log.md BEFORE it is run): BAND ROUTER between recipe W and the graph model GF, scored ONCE on locked external families. |
| `e193_router_dev.py` | E193 | 3824 | E193 (development, descriptive; NOT a locked test): three label-free routers between W and GF, evaluated by leave-one-family-out on the 22-family pool |
| `e195_weak_and_simcere.py` | E195 | 3860 | E195 (declared in docs/experiment_log.md BEFORE it is run): two tests of the E193 arm C where W is weak. |
| `e197_production_wc.py` | E197 | 3897 | E197 (declared in docs/experiment_log.md BEFORE it is run): PRODUCTION RETRAIN of W on the pool plus ALL burned families, and the PRODUCTION version of the meta-model C. No performance claim is made a |
| `e198_known_drug_panel.py` | E198 | 3908 | E198 (declared in docs/experiment_log.md BEFORE it is run): KNOWN-DRUG PANEL. Does the production scorer rank known Kv7 openers high, and approved drugs / antiseizure drugs / Kv7 blockers low? |

## 08 Burned sets and pool checks

`scripts/archive/08_burned_sets_and_pool_checks/` — 7 scripts

| Script | Exp. | Log line | Summary |
|---|---|---|---|
| `e204_prescreen_new_sets.py` | E204 | 3980 | E204 (declared in docs/experiment_log.md BEFORE it is run): SIMILARITY PRE-SCREEN of the newly extracted sets against the E197 training pool. Trains nothing, scores nothing with W or C; it only measur |
| `e205_score_lundbeck.py` | E205 | 3996 | E205 (declared in docs/experiment_log.md BEFORE it is run): ONE-TIME SCORING of the Lundbeck US10590067 extraction (E199, 21 compounds, all labelled A) with the E197 production scorers. Nothing is tra |
| `e206_e200_pool_check.py` | E206 | 4004 | E206 (declared in docs/experiment_log.md BEFORE it is run): WHERE ARE THE E200 COMPOUNDS IN THE POOL? E204 found all 29 compounds of E200 (Icagen/Roche US20240316020) at max similarity 1.000 to the E1 |
| `e209_e208_pool_check.py` | E209 | 4030 | E209 (declared in docs/experiment_log.md BEFORE it is run): WHERE ARE THE E208 COMPOUNDS IN THE POOL? E204 found E208 (Biohaven US12351559, 145 rows) at median max-similarity 1.000 to the E197 pool (9 |
| `e210_score_ono.py` | E210 | 4033 | E210 (declared in docs/experiment_log.md BEFORE it is run): ONE-TIME SCORING of the Ono US10196358 extraction (E207, 53 compounds labelled A; the single I is not scored) with the E197 production score |
| `e211_negatives_e208.py` | E211 | 4051 | E211 (declared in docs/experiment_log.md BEFORE it is run): NEGATIVES CHECK on the new inactive analogues of E208 (Biohaven US12351559 benzimidazoles, label I = +/- in Table 2) that are NOT flat-ident |
| `e213_within_series_e201.py` | E213 | 4088 | E213 (declared in docs/experiment_log.md BEFORE it is run): WITHIN-SERIES DISCRIMINATION on E201 (Biohaven WO2023164536, labels A / G / I) with the E197 v1 production models (models\c_production.jobli |

## 09 Within-series and logP programme

`scripts/archive/09_within_series_logp_programme/` — 8 scripts

| Script | Exp. | Log line | Summary |
|---|---|---|---|
| `e215_series_program.py` | E215 | 4127 | E215 (declared in docs/experiment_log.md BEFORE it is run): COMPUTATIONAL PROGRAMME FOR WITHIN-SERIES RANKING after E213/E214 (no CRO data assumed). Production models untouched; no gate moves; nothing |
| `e216_property_trend_across_series.py` | E216 | 4144 | E216 (declared in docs/experiment_log.md BEFORE it is run): IS THE SERIES-AGNOSTIC PROPERTY TREND REAL ACROSS COMPANIES AND CHEMOTYPES, and can it rank the vendor shortlist inside its own chemotype cl |
| `e217_trend_shape_and_selection_rule.py` | E217 | 4162 | E217 (declared in docs/experiment_log.md BEFORE it is run): SHAPE OF THE LIPOPHILICITY TREND, ITS CONFLICT WITH THE SAFETY FLAGS, AND A FIXED, FULLY COMPUTATIONAL SELECTION RULE FOR THE CRO TEST. Prod |
| `e218_gate_and_encoding.py` | E218 | 4183 | E218 (declared in docs/experiment_log.md BEFORE it is run): IS THE LIPOPHILICITY EFFECT A GATE, WHERE DOES THE VENDOR SHORTLIST SIT RELATIVE TO IT, DO W AND C ALREADY ENCODE IT, AND WHAT DOES A GATE-A |
| `e221_actives_as_decoys.py` | E221 | 4227 | E221 (declared in docs/experiment_log.md BEFORE it is run): ACTIVES AS DECOYS (Chen et al., PLoS One 2019): does the production scoring recognise KCNQ2-type chemistry, or any lipophilic ion-channel-li |
| `e223_new_family_hunt.py` | E223 | 4277 | E223 stage 1 (declared in docs/experiment_log.md BEFORE it is run): FIND UNSEEN KV7.2 SERIES that can serve as a prospective test of the within-series ranking (logP, specialists, production W/C), with |
| `e224_docking_within_series.py` | E224 | 4261 | E224 (declared in docs/experiment_log.md BEFORE any docking or evaluation is run): DOES A POCKET-SPECIFIC DOCKING SIGNAL ADD TO LOGP INSIDE A SERIES (active vs inactive)? Nothing enters production; no |
| `e225_similarity_vs_gain.py` | E225 | 4306 | E225 (declared in docs/experiment_log.md BEFORE it is run): DOES THE GAIN OF A LEARNED MODEL OVER LOGP DEPEND ON HOW CLOSE A SERIES IS TO THE TRAINING CHEMISTRY? Existing numbers only: no new docking, |

## de deleted

`scripts/archive/deleted/` — 20 scripts

| Script | Exp. | Log line | Summary |
|---|---|---|---|
| `analyze_poses.py` |  |  | Step-3 pose analysis on ALREADY DOCKED poses (no new docking): six checks, with the decision rules written in advance. |
| `apply_assay_labels.py` |  |  | Create data/processed/kv7_assay_labels.csv from the assay review template. |
| `bias_checks.py` |  |  | Benchmark-bias and model-validity checks on the DEV folds (3 and 4). Read-only on your data; writes reports/bias_checks/. |
| `build_benchmark.py` |  |  | Phase 2 groundwork: turn the labeled ChEMBL data into a clean compound table for benchmarking. |
| `debug_vendors.py` |  |  | Diagnostic for check_availability.py --pubchem. In the last run the aspirin control returned only "1 vendor sources", but aspirin has many vendors, |
| `diagnose_baseline.py` |  |  | Download the PubChem KCNQ2 potentiator HTS data for the HTS validation (docs/experiment_log.md, "FROZEN HTS plan"). |
| `dock_benchmark.py` |  |  | Dock benchmark compounds into one site and save Vina scores (gates 2.2 / 2.3 / 2.4 need these). |
| `dock_utils.py` |  |  | Shared docking helpers: ligand preparation (RDKit + Meeko), the Vina runner, and pose RMSD. |
| `download_chembl.py` |  |  | Download human KCNQ1-KCNQ5 targets and their bioactivity records from ChEMBL. |
| `download_pdb.py` |  |  | Download KCNQ2 cryo-EM structures from the RCSB PDB and record what each entry is. |
| `evaluate_baseline.py` |  |  | Gates 2.3 / 2.6 / 2.8 groundwork: the similarity baseline docking has to beat, a leakage report, and uncertainty. |
| `evaluate_docking.py` |  |  | Score docking against the similarity baseline on exactly the same compounds (gates 2.2, 2.3, 2.8). |
| `inspect_chembl.py` |  |  | Inspect the raw ChEMBL Kv7 download and prepare files for Phase 2 labeling. |
| `labeling.py` |  |  | Keyword helpers that PROPOSE opener/blocker labels for ChEMBL assay descriptions. |
| `locked_test.py` |  |  | SINGLE-USE test of the two FROZEN candidates on the locked folds (0, 1, 2). Definitions are fixed in docs/experiment_log.md. |
| `make_decoys.py` |  |  | Gate 2.7: build property-matched decoys for the potent actives. |
| `prepare_receptors_pdbqt.py` |  |  | Convert the protonated receptors (docking/receptors/<site>_receptor_H.pdb) to Vina PDBQT with Meeko. |
| `protonate_receptors.py` |  |  | Add missing atoms and hydrogens to the trimmed receptors with PDBFixer (needs pdbfixer + openmm). |
| `redock.py` |  |  | Gate 2.1: redocking. Dock each co-crystal ligand back into its own receptor and compare with the crystal pose. |
| `trim_receptors.py` |  |  | Phase 2 groundwork: build clean docking receptors and search boxes from the co-crystal structures. |