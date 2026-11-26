# Log extract: 01_early_hts_and_phase3_filters

E11-E43: first HTS exploration, applicability domain, counter-screens, Phase 3 filter checks

Sections copied verbatim from docs\experiment_log.md (the full log stays the authoritative record). Line numbers refer to the full log as of 2026-11-25.

Contents:
- line 47: E11: bias checks on dev folds 3+4 (`bias_checks.py`, 12 models) [added later]
- line 70: E12: locked test of M2 and baseline diagnosis [added later]
- line 95: E13: HTS validation, run once (`evaluate_hts.py`) [added later]
- line 108: E14: HTS split built and FROZEN (`build_hts_benchmark.py`) [added later]
- line 117: E15: HTS dev-fold results (`train_hts_models.py`) [added later]
- line 134: E16 variants V1 and V2 declared (BEFORE they were run) [added later]
- line 139: E17 locked HTS test of C2 and the P.5 diagnostic [added later]
- line 144: E18 feature exploration on dev (descriptive) and the targeted substructure check [added later]
- line 149: E19 targeted substructures (results) and two model-improvement ideas, declared BEFORE running [added later]
- line 154: E19 result: neither idea beats C2 (dev, post hoc) [added later]
- line 161: E20 second-mechanism hypothesis, declared BEFORE running `explore_second_mechanism.py` (replaces combine_and_site_models.py) [added later]
- line 167: E20 result: second-class hypothesis NOT supported (dev) [added later]
- line 175: E21 reactive-group / artefact check, declared BEFORE it was run (section 9 of `explore_second_mechanism.py`) [added later]
- line 181: E21 addendum: what AID 2603 is (from the PubChem reagent list and scoring text) [added later]
- line 187: E22 AID 2603 mini-test, declared BEFORE it was run (section 10 of `explore_second_mechanism.py`) [added later]
- line 191: E21 result: reactive-group check (dev, descriptive) [added later]
- line 195: E22 result: AID 2603 mini-test (dev, hint only) [added later]
- line 199: E23 applicability-domain flag for C2, declared BEFORE `scripts/applicability_domain.py` was run [Phase 3 prep]
- line 206: E24 wild-type counter-screen for sulfur-containing positives, plan declared [Phase 3 prep]
- line 211: E23 result: applicability-domain flag (dev, full run) [added later]
- line 218: E23 follow-up and E24 compound selection: scripts declared BEFORE they were run on real data [added later]
- line 223: E25 - Use of the wild-type counter-screen results, and tier reporting (declared BEFORE any counter-screen data exist)
- line 237: E26 - Phase 3 declared (filters and their validation), before any filter model is run
- line 245: E27 - Steps 3.2 (BBB) and 3.6 (CYP) declared before any real-data run
- line 256: E27 result - BBB and CYP on real data (run on the user's machine, TDC data)
- line 264: E27 follow-up - filter pipeline run on the top 500 C2 compounds (descriptive, no gate)
- line 268: E28 - Steps 3.3 (P-gp/BCRP), 3.4 (hERG), 3.5 (DILI), 3.7 (availability) declared before any real-data run
- line 277: E28 result - P-gp/BCRP, hERG, DILI, availability on real data (run on the user's machine)
- line 287: E29 - amendment to the combination rule (made AFTER seeing the E28 results; declared as post hoc)
- line 295: E29 result - amended combination run on the top 500 (descriptive)
- line 301: E30 - shortlist rule declared before it is applied to real data
- line 309: E30 result - shortlist (run on the user's machine) and its annotation (descriptive)
- line 316: E31 - scoring a new (vendor) library, declared before any real run
- line 326: E31 result - first run on the Enamine catalogue (first 20,000 rows, run on the user's machine; descriptive)
- line 334: E32 - quality plan, steps 1-2: gold-set inventory and cross-assay label evidence (declared before any real run)
- line 344: E32 result (step 1) and E32 amendment (step 2 roles), run on the user's machine
- line 352: E32 result (step 2): cross-assay check, run on the user's machine (descriptive; hypotheses as declared)
- line 361: E32 addendum - post hoc single-assay look (declared before running)
- line 365: E33 - ChEMBL transfer test for C2, declared before any real run
- line 373: E33 result - ChEMBL transfer test (run on the user's machine)
- line 380: E32 post hoc result - single-assay look (run on the user's machine; EXPLORATORY, post hoc)
- line 390: E34 - cross-activity ("non-selective flux enhancer") model, declared before the real run
- line 399: E34 result - cross-activity model (run on the user's machine)
- line 407: E35 - measured cross-activity becomes a counted flag for HTS-library compounds (declared before the re-run)
- line 414: E35 result - HTS top-500 re-run with the measured cross-activity flag (run on the user's machine; descriptive)
- line 421: E36 - evidence-ranked list of HTS-confirmed actives, declared before the real run
- line 429: E36 result - evidence-ranked HTS-confirmed actives (run on the user's machine; descriptive)
- line 436: E37 - chemotype summary of the best-supported actives, declared before the real run
- line 444: E37 result - chemotype summary (run on the user's machine; descriptive)
- line 451: E38 - analogue search of the Enamine catalogue anchored to measured actives, declared before the real run
- line 460: E38 result - analogue search of the Enamine catalogue (run on the user's machine; descriptive)
- line 472: E39 - label-cleaned C2, declared before the real run
- line 481: E40 - are the cross-active positives KCNQ-independent? Counter-screen look (exploratory, declared before the run)
- line 487: E40 result - counter-screen look (run on the user's machine; EXPLORATORY)
- line 494: E39 result - label-cleaned C2 (run on the user's machine)
- line 500: E39b - random-removal controls for the label-cleaned C2, declared before the real run
- line 508: E39b result (random-removal control)
- line 513: E38b result (Enamine Ion Channel / CNS / Allosteric analogue searches)
- line 521: E41 declaration (reference-selection change for analogue search; no model retraining)
- line 526: E41 first run: prediction failed, cause found (amendment)
- line 531: E41 result (CNS library; Ion Channel / Allosteric E41 runs not done)
- line 538: E42 declaration - BBB retrained on B3DB, judged on a fresh validation set (declared before any real run)
- line 549: E42 result - BBB on B3DB: NOT ACCEPTED
- line 557: E43 declaration - source-disjoint check for P-gp substrate, DILI and BCRP substrate filters (declared before any data are seen)
- line 563: E43 amendment and first result - P-gp substrate (Levatic et al., J Med Chem 2013, SI Table S6)
- line 569: E43 follow-up: applicability of PGPSUB (script pgp_applicability.py; rules declared in its header before the run)
- line 574: E43 result - P-gp substrate model: OUT OF DOMAIN (confirmed on the project machine)

---

## E11: bias checks on dev folds 3+4 (`bias_checks.py`, 12 models) [added later]
| Finding | Number |
|---|---|
| Ligand-only `L_ALL_DESC` (15 descriptors, no docking, no similarity) vs decoys | 0.849 (fold 3 0.832, fold 4 0.866); G = 0.733; similarity alone 0.663 |
| G + ALL_DESC vs G | 0.919 vs 0.733, gain +0.186 [-0.054, +0.326] (unresolved) |
| `L_ALL_DESC` vs the 31 real negatives | 0.811 [0.596, 0.903] (only model with SUPPORTED reading; n is small) |
| G vs real negatives | NOT SCORED: the 31 real negatives have no voltage-sensor docking |
| Matching check | INSUFFICIENT: ligand-only model still 0.876 on matched decoys (should fall to about 0.5), so decoy matching does not remove the descriptor signal |
| Processing parity | stereo flag real: unassigned stereocentres 15.5% actives, 16.1% real negatives, 1.8% decoys (affects docking: a random enantiomer is docked) |
| Fork count | 12 variants; heuristic optimism allowance about 0.16 AUC |
Reading: the best predictor so far is ligand-based. Whether it reflects chemistry or library style is the question the locked test (and the PubChem HTS data, item 3) must settle. Gate 2.3 (docking beats baseline) remains FAIL on dev folds.


## E12: locked test of M2 and baseline diagnosis [added later]
- M2 (L_ALL_DESC) locked folds 0-2: vs decoys 0.637 [0.443, 0.835] (per fold 0.431 / 0.787 / 0.699); vs real negatives 0.678 [0.382, 0.832] (71 negatives: 15 opener_inactive, 54 blocker, no opener_weak). Dev AUC was 0.849 (feature set chosen while looking at dev folds). Gates M.1 FAIL, M.3 FAIL; library-style rule not triggered (0.678 > 0.55), so the result is "not validated", not "library style".
- Access note: M2 was tested once at 21:33 and re-run with `--force-rerun` afterwards (training is deterministic; a forced rerun adds no information). `analyze_poses.py --unlock-test-folds` was invoked on folds 0-2 and failed (not docked; no data read). `diagnose_baseline.py` read all five folds (diagnostic only).
- Baseline A: the 0.928 on locked folds is NOT comparable to the dev 0.663. Two causes (diagnose_baseline.py): (1) reference pool size (97 reference actives for test folds vs 48 for dev folds in `locked_test.py`'s clean similarity), worth about 0.04-0.14 AUC; (2) the folds differ: with equal pools (48) A scores 0.77 / 0.86 / 0.86 on folds 0-2 but 0.65 / 0.59 on folds 3-4; median active max-similarity 0.27-0.32 (dev) vs 0.30-0.36 (test), decoys about 0.24-0.25 everywhere. Dev folds 3-4 are the hardest folds for similarity, so dev-based rankings of models were made on unrepresentative folds.
- Decoy AUC mainly measures "resembles a known opener" (decoys are far from every active). Real negatives are the informative set; per-fold real-negative AUC of A is 0.25-0.74 with 14-15 negatives per fold (very noisy).
- Decision: M1 (docking) NOT tested for now (dev docking AUC 0.529, M1 contains similarity). It stays frozen and untested. New independent test set: PubChem HTS data (item 3), definitions to be frozen before scoring.


## E13: HTS validation, run once (`evaluate_hts.py`) [added later]
Data: 793 T2 positives (active in AID 2239 and AID 2287, after removing 7 ChEMBL overlaps and 1 set-aside) vs 9,993 sampled AID 2239 inactives (true prevalence about 0.26%). Median max-similarity to ChEMBL potent actives: positives 0.253, negatives 0.240.
| Model | AUC [95% CI] | AP (reweighted; chance about 0.0026) | EF1% | EF5% |
|---|---|---|---|---|
| A_full (max Tanimoto to 242 ChEMBL actives) | 0.559 [0.507, 0.604] | 0.0069 | 6.9 | 3.0 |
| M2_dev | 0.503 [0.458, 0.547] | 0.0026 | 0.8 | 0.8 |
| M2_all | 0.532 [0.495, 0.567] | 0.0029 | 1.4 | 1.2 |
Paired: M2_all - A_full -0.027 [-0.089, +0.039]; M2_dev - A_full -0.056 [-0.125, +0.016]. Removing compounds >= 0.7 similar to a ChEMBL active changes nothing (A_full 0.558, M2_all 0.532).
Library-style test: M2_dev AUC for ChEMBL actives (folds 0-2) vs HTS inactives 0.584 [0.412, 0.772]; ZINC decoys vs HTS inactives 0.451 [0.411, 0.481].
Verdicts: H.2 NO; "library style" NO (M2_dev does not separate ChEMBL actives from MLSMR inactives with a CI above 0.5); H.3 NO.
Reading: (1) the descriptor model has no transferable signal (AP at chance); its dev-fold 0.849 was selection on two folds, not chemistry; the frozen dichotomy "real vs library style" missed the third outcome, noise. (2) Similarity to known ChEMBL openers is barely above chance on HTS hits (AUC 0.56) but gives EF1% 6.9, i.e. it finds analogs of known series and nothing else. (3) HTS hits are mostly different chemotypes from the ChEMBL potent actives (median similarity 0.25), so the benchmark measures analog recognition, not novel-chemotype discovery. (4) ZINC decoys score below MLSMR inactives (0.451): some of M2's dev-fold decoy advantage was probably a ChEMBL-vs-ZINC difference. Caveats: T2 favours strong primary hits; HTS actives include artefacts and may act outside the retigabine pocket (AID 2558 split not yet available in the CSV).
Status: gates H.2 NO, H.3 NO. Combined with 2.2/2.3 FAIL and M.1/M.3 FAIL, no model built so far is validated for ranking novel openers.


## E14: HTS split built and FROZEN (`build_hts_benchmark.py`) [added later]
- File `data/processed/hts_split.csv`, sha256 **1a11f967d787746f80a3abfca2d7ead921cd189b2192330cfe879da7404752e6**, seed 2026, Butina cutoff 0.6, dev 60% / locked 40%, 5 grouped dev folds. Do not regenerate without `--overwrite` and a logged reason.
- Kept 60,709 compounds: 793 positives, 59,916 negatives. Excluded: 461 not retested, 384 failed confirmation, 80 duplicate structures, 9 in the ChEMBL benchmark, 1 primary-inactive-but-confirmed.
- Positive clusters: 365 (242 singletons, largest 23 = 2.9%). 9,932 negatives joined a positive cluster (Tanimoto >= 0.4).
- Dev folds 95/95/95/95/96 positives, 7,190 negatives each. Locked: 317 positives in 177 clusters, 23,966 negatives. Locked novel stratum (max Tanimoto to dev positives < 0.3): 97; analog stratum: 220. Share of locked positives with Tanimoto >= 0.7 to a dev positive: 4.4%. All four checks PASS. Chance average precision (reweighted prevalence): 0.261%.
- PAINS flags: positives 9.6%, negatives 5.7% (gate P.4 will check that this does not drive performance).
- AID 2558 (W236L patch clamp): 788 of 793 positives were tested; 82 active on the mutant, 706 inactive, 5 untested. So about 90% of confirmed HTS openers lose activity on the retigabine-insensitive mutant, i.e. depend on W236. Evidence (not proof) that most HTS hits act through the retigabine pocket or a W236-dependent mechanism, unlike the ChEMBL benchmark where 90 of 97 dev actives had similarity < 0.2 to retigabine.
- Declared now, before any HTS model is trained (completes plan section 9, step 4): hyperparameters of C1 and C2 are chosen by the mean per-fold AUC on the dev folds; C3 is built on whichever of C1/C2 has the higher pooled out-of-fold AUC on the dev novel stratum; the final candidate for the locked test is the one of C1, C2, C3 with the highest pooled out-of-fold AUC on the dev novel stratum, and if candidates are within 0.01 the higher reweighted average precision wins, then the simpler model (C1 < C2 < C3). Novel stratum in dev = positives whose maximum Tanimoto to the training positives of their fold is < 0.3.


## E15: HTS dev-fold results (`train_hts_models.py`) [added later]
Leave-one-dev-fold-out on 36,426 dev rows (476 positives; chance AUC 0.5; chance average precision 0.0026). Features: Morgan counts (2,048 bits) and 217 RDKit descriptors; no docking, no pharmacophore, no ChEMBL-derived feature except in C3.
| Model | mean fold AUC (SD) | pooled rank AUC | novel-stratum AUC | AP (reweighted) | EF1% |
|---|---|---|---|---|---|
| NN (similarity to training positives) | 0.667 (0.050) | 0.667 | 0.267 (meaningless: the stratum is defined by this score) | 0.086 | 19.2 |
| D15 (15 descriptors) | 0.714 (0.076) | 0.713 | 0.716 | 0.0099 | 4.6 |
| C1 (logistic, Morgan counts; C = 0.01) | 0.793 (0.035) | 0.793 | 0.685 | 0.0223 | 14.2 |
| C2 (boosting; lr 0.05, 15 leaves, 300 iterations) | 0.841 (0.034) | 0.841 | 0.750 | 0.0563 | 20.5 |
| C3 (C2 + 242 ChEMBL actives) | 0.839 (0.028) | 0.839 | 0.744 | 0.0538 | 20.0 |
By the declared rule the final candidate is C2 (within 0.01 of C3 on the novel stratum, higher AP). C2 minus NN +0.174 [+0.130, +0.228]. Shuffled-label control 0.481. PAINS removed: 0.843 vs 0.841. By W236L status: positives inactive on W236L (n = 422) AUC 0.852; active (n = 49) 0.743. ChEMBL data adds nothing (C3 vs C2). Descriptors alone have signal on HTS (D15 0.714) although they had none when trained on ChEMBL: could be real structure-activity relationships or assay behaviour (lipophilic compounds in thallium-flux assays).
Status: dev result only. The candidate is NOT frozen yet; the locked rows have not been touched.


## E16 variants V1 and V2 declared (BEFORE they were run) [added later]
- V1 = C2 + hashed atom-pair counts (2048, kept if in >= 10 dev compounds) + 167 MACCS keys. V2 = C2 + Gobbi Pharm2D bits (kept if in >= 20 dev compounds, top 2000). Filters use dev bit frequency only, no labels.
- Both use the best C2 hyperparameters (no extra tuning) and enter the declared E14 selection rule together with C1-C3 (dev novel-stratum AUC, ties within 0.01 -> weighted AP, then the simpler model; order C1, C2, C3, V1, V2).
- Forks: 2 (V1, V2). The summary prints V1 minus C2 and V2 minus C2 with cluster-bootstrap CIs. Nothing is promoted unless it wins by the rule. Run: `python scripts\train_hts_models.py --variants`.


## E17 locked HTS test of C2 and the P.5 diagnostic [added later]
- Locked result (C2, split sha 1a11f967...): AUC 0.843 [0.815, 0.870]; novel stratum 0.754 [0.699, 0.805]; C2 minus NN +0.165 [+0.122, +0.215]; no-PAINS AUC 0.842. P.1-P.4 PASS, **P.5 FAIL as written** (one shuffled model: AUC 0.571 [0.529, 0.612]). The verdict stays FAIL.
- Critique of P.5 (post hoc): its interval bootstraps test clusters only, so it ignores the randomness of the shuffle. A post hoc diagnostic (`locked_hts_test.py --p5-diagnostic 20`) trains 20 shuffled models. It does not change the recorded verdict; a corrected gate P.5b (mean shuffled AUC within 0.03 of 0.5) is proposed for FUTURE tests only.
- C2 was frozen and tested without V1, V2 or the exploration having been run. They are post hoc relative to this test.


## E18 feature exploration on dev (descriptive) and the targeted substructure check [added later]
- Exploration (`explore_hts_features.py`, dev only, no models): 54 descriptors separate positives from negatives consistently (>= 4 of 5 folds, still >= 0.05 with one positive per cluster), led by lower TPSA, fewer N+O, fewer acceptors and rotatable bonds, higher logP and SlogP_VSA12. Positives that lose activity on W236L (n=422, pore-site dependent) are less polar (TPSA 55) than those that keep it (n=49, TPSA 80). Enriched bits include C=S, thiourea, thiazole-type and aryl halides; depleted bits are lone O and N. Caveats: hashed bits collide (printed fragments unreliable), q-values treat analogs as independent, generic-scaffold hit rates with one cluster are not evidence.
- Pre-declared pattern list for `explore_hts_substructures.py` (declared BEFORE it was run, 25 SMARTS): thiocarbonyl, thiourea, thioamide, thiazole, aminothiazole, 1,3,4-thiadiazole, anilide, aryl urea, carbamate, N-benzylaniline, chloropyridyl amide, cinnamamide, diarylamine, carboxylic acid, sulfonamide, sulfone, aryl Cl/Br/F, CF3, nitrile, nitro, ether, alcohol, primary amine. "Supported" = cluster-bootstrap CI lower > 1, >= 5 positive clusters, enriched in >= 4 of 5 dev folds.
- Status: hypothesis generation. The locked rows were already used for C2 (E17), so no feature found here can be validated on this HTS set. Any model using them is a declared fork (see E19 when written) and needs fresh data.


## E19 targeted substructures (results) and two model-improvement ideas, declared BEFORE running [added later]
- Targeted SMARTS check (dev, 25 pre-declared patterns, cluster-bootstrap CI): supported = thiocarbonyl_any 4.19x [2.81, 5.45] (120 positives, 38 clusters, 5/5 folds), thiourea 3.73x [1.78, 5.50] (19 clusters), aryl bromide 2.20x [1.51, 2.98], aryl chloride 1.75x [1.27, 2.31]. Thiourea is a subset of thiocarbonyl and Br/Cl overlap, so there are about two independent signals (sulfur C=S, aryl halogen). Depleted: ether 0.60, sulfonamide 0.19, alcohol 0.33, nitro 0.52, carboxylic acid 0.53. Carbamate (retigabine type) 2 positives and chloropyridyl amide (ICA-27243 type) 0 compounds: the library lacks the known opener chemotypes, so the HTS positives are mostly new chemotypes (and the ChEMBL-trained models had little to transfer).
- W236L caution: AID 2558 is patch clamp and tests W236L only. A positive that is "inactive on W236L" may depend on W236, or may be a thallium-flux artefact that does not reproduce in electrophysiology. The two cannot be separated without a wild-type patch-clamp counter-screen, so the thiocarbonyl result (96.6% inactive on W236L) does not rule out an artefact. Sulfone positives (23, 6 clusters) mostly keep activity on W236L (83%); thiadiazole (17 positives, ONE cluster) all keep it: possible W236L-independent chemotype, small n.
- Ideas declared before running `combine_and_site_models.py` (post hoc, dev only, no fresh data): (1) rank-average C2 with NN, primary weight 0.5 (0.25, 0.75 sensitivity only); (2) pore-site model = C2 learner trained on W236L-inactive positives vs all negatives; plus the exploratory three-way average. Forks counted: 5. "Promising" = paired AUC CI lower > 0 vs C2 and AP and EF1% not lower. A promising result is a hypothesis for a fresh validation set, not a validated gain.


## E19 result: neither idea beats C2 (dev, post hoc) [added later]
- Rule (fixed before the run): paired AUC CI lower bound > 0 vs C2 AND AP and EF1% not lower. **No variant passed.** C2 stays the candidate.
- C2 0.841 mean fold AUC. C2+NN (w_C2 = 0.5): -0.050 [-0.079, -0.022]; 0.25: -0.113 [-0.153, -0.079]; 0.75: -0.008 [-0.019, +0.004]. Pore-site model: -0.012 [-0.040, +0.008] with lower AP (0.037 vs 0.056). Three-way average: -0.018 [-0.035, +0.001].
- Blending NN raises reweighted AP (0.056 -> 0.078-0.092) but lowers AUC and leaves EF1% about unchanged (19-22). AP at 0.26% prevalence rests on a few top-ranked compounds, so it is a noisy basis for a choice.
- Pore-site model: training on the 422 pore-dependent positives only did not help, and it scored the 49 W236L-keeping positives about as well as C2 did (AUC 0.726 vs 0.742), so the learner does not separate the two groups. NN is below chance on the W236L-keeping positives (pooled AUC 0.42): they resemble neither each other nor the other positives.
- Conclusion: with this data C2 is near its ceiling; more gain is more likely from new positives or fresh validation data than from model changes. No variant is promoted. Forks tried in E16 and E19: 7 (V1, V2, three NN weights, Pore, three-way).


## E20 second-mechanism hypothesis, declared BEFORE running `explore_second_mechanism.py` (replaces combine_and_site_models.py) [added later]
- Hypothesis: positives that keep activity on W236L (group K, 49 dev / 33 locked) are a chemically distinct, coherent class compared with positives that lose it (group P, 422 dev). Candidate chemistry from E18/E19: sulfone (83% keep activity, 6 clusters), thiadiazole (all keep activity but ONE cluster), more polar (TPSA about 80 vs 55), NN below chance on K.
- Rules (dev, fixed before the run, applied to all K and to K without its largest cluster): R1 >= 3 of 9 declared descriptors with cluster-bootstrap 95% CI for AUC(K vs P) excluding 0.5 and |AUC - 0.5| >= 0.1 (added after the smoke test, before any real run); R2 K compounds more similar to other-cluster K compounds than to size-matched P subsets (p < 0.05); R3 grouped-CV logistic regression on 217 descriptors, K vs P out-of-fold AUC CI lower bound > 0.5. Supported only if all three pass in both runs.
- Caveats: "inactive on W236L" may be a flux artefact that patch clamp does not reproduce, so P is not proof of pore binding; n(K) is small; the thiadiazole group is one cluster.
- If supported: ONE confirmation on the locked rows (33 K positives) with the same rules, declared and logged first. If not: the K group is treated as unresolved and no site-specific model is built.


## E20 result: second-class hypothesis NOT supported (dev) [added later]
- Rules (fixed beforehand): all K: R1 FAIL (0 of 9 descriptors; AUCs 0.56-0.71 but cluster-bootstrap CIs include 0.5), R2 FAIL (p = 0.126), R3 FAIL (AUC 0.551 [0.459, 0.640]). K without its largest cluster: R1 FAIL (0 of 9), R2 PASS (K->K similarity 0.266 vs 0.236, p = 0.006; absolute similarity is low), R3 PASS (0.639 [0.537, 0.750]). Needs all three in both runs -> **not supported / inconclusive**. Under E20 no locked-row confirmation is run.
- K (49) sits in 32 clusters; ONE cluster (P2, 17 compounds, 35%) is a 2-(alkylsulfonyl)pyrimidine-carboxamide of an aminothiadiazole series. The earlier impressions that K is "more polar" (TPSA 80 vs 55) and "sulfone/thiadiazole-rich" come almost entirely from this series: without it the descriptor differences vanish (AUCs 0.44-0.55). A 2-sulfonylpyrimidine is a known cysteine-reactive group; whether these compounds act by reactivity is a hypothesis, untested.
- 20 of the 32 K clusters also contain P compounds: close analogs differ in W236L response, so the response is not cleanly tied to chemotype (noise, partial dependence, or artefact).
- A dedicated K-only model is far worse than C2 on K (AUC 0.546 vs 0.743, difference -0.197 [-0.340, -0.126]); K positives look like the other positives to the learner. Thiocarbonyl compounds are depleted in K (8% vs 27%, CI excludes 0), so the sulfur positives lose activity on W236L (pore dependence or flux artefact, not separable here). Aryl fluoride (20% vs 8.5%) is borderline among 25 patterns and not trusted.
- AID 2603 (56 compounds) covers 30 K positives but only 4 P: it was run on compounds that kept W236L activity, so it cannot be used as an unbiased comparison. Its assay description must be re-read on PubChem before any use.
- Decision: no site-specific model. Open follow-ups: reactive-group / frequent-hitter filter check (Brenk, NIH) on positives vs negatives; PubChem check of AID 2603.


## E21 reactive-group / artefact check, declared BEFORE it was run (section 9 of `explore_second_mechanism.py`) [added later]
- Motivation: the largest W236L-keeping cluster (17 compounds) is a 2-(alkylsulfonyl)pyrimidine, a known cysteine-reactive (SNAr) motif that PAINS did not flag. Question: are the HTS positives enriched in reactive / frequent-hitter chemistry, and does C2 lean on it?
- Declared alerts: 18 hand-written SMARTS (heteroaryl sulfone, halo-diazine, Michael acceptor, vinyl sulfone, cyanoacrylate, nitroalkene, maleimide, quinone-like, alpha-haloketone, alkyl halide, isothiocyanate, aldehyde, acyl halide, sulfonyl halide, epoxide/aziridine, thiol, disulfide, sulfonate ester) and the RDKit Brenk and NIH catalogs, over all dev rows.
- Fixed reading: (a) positives enriched in reactive chemistry if the custom-set enrichment >= 1.5 with cluster-bootstrap CI lower > 1; (b) C2 leans on alerts if its out-of-fold AUC drops by >= 0.05 on alert-free subsets. Descriptive; no model is changed. An alert is a warning, not proof of artefact.
- AID 2603 scoring text (from PubChem): active = potentiation of the KCNQ2 current at -35 mV at ANY tested concentration, inactive = no potentiation, scores 100/0. Electrophysiology, orthogonal to thallium flux. The text does not state the channel (wild type or W236L): to be confirmed from the AID header. Its 56 compounds are 30 K, 4 P positives and others, so it is a selected set.


## E21 addendum: what AID 2603 is (from the PubChem reagent list and scoring text) [added later]
- Reagents: KCNQ2-CHO cells, amphotericin B (perforated patch), internal and external buffers; scoring: active = potentiation of the KCNQ2 current at -35 mV at any tested concentration. No mutation is named, so it appears to be wild-type KCNQ2 manual or perforated-patch electrophysiology, orthogonal to thallium flux. Still to be confirmed from the AID title/target.
- Dev positives tested in 2603: 21 of 30 W236L-keeping (K) are active, 9 inactive; 4 of 4 pore-dependent (P) are active; 418 of 422 P are untested. So electrophysiology confirmation exists for about 5% of the labelled positives and the set is selected (mostly K).
- Reading (to be re-checked once the channel is confirmed): the 21 K compounds active in 2603 potentiate wild-type KCNQ2 and keep activity on W236L, which makes a thallium-flux artefact unlikely for them. The 4 P compounds active in 2603 but inactive on W236L are the only direct evidence for W236 dependence. For the other 418 P compounds, artefact versus pore dependence remains unresolved.
- Section 9 (reactive-group check) was NOT run in the 02:35 run (`--skip-reactive` was used); its result is pending.


## E22 AID 2603 mini-test, declared BEFORE it was run (section 10 of `explore_second_mechanism.py`) [added later]
- Question: among dev positives tested in AID 2603 (about 34: 25 active, 9 inactive on KCNQ2 electrophysiology), do the out-of-fold scores of C2 (and D15, NN for reference) rank the active ones above the inactive ones?
- Metric: cluster-bootstrap AUC (active vs inactive) on within-fold rank percentiles, run on all tested and on the set without the largest K cluster. "Hint supported" = C2 CI lower bound > 0.5 in both runs. The tested set is selected and tiny, so it validates nothing; no model is changed.


## E21 result: reactive-group check (dev, descriptive) [added later]
- Custom reactive set: 10.9% of positives vs 8.2% of reweighted negatives; enrichment 1.33 [0.56, 2.32] -> reading (a) NO (positives are not broadly enriched in reactive chemistry). Michael acceptors 1.04, PAINS 1.31 [0.77, 1.94]. Catalogs: Brenk any 1.35 [1.07, 1.59], NIH any 2.28 [1.06, 3.73], any alert 1.36 [1.09, 1.57] (mild; includes the thiocarbonyl signal, Brenk Thiocarbonyl_group 4.19x).
- Concentrated in one series: heteroaryl-sulfone (SNAr) alerts flag 18 positives (17 in K, the largest K cluster) among 81 dev compounds with the motif (enrichment 20.5x, CI lower 0 because it is one cluster). K 46.9% vs P 6.6% custom-alert share is entirely this series. Brenk N-hydroxyl_pyridine (15 positives, 12% hit rate) and NIH alpha_dicarbonyl (18 positives, 6x) are further series-level hits, descriptive.
- C2 out-of-fold AUC: 0.841 all, 0.851 without custom reactive alerts, 0.810 without any Brenk/NIH/custom alert (212 positives left) -> reading (b) NO (drop 0.03 < 0.05). The model does not depend on reactive chemistry.

## E22 result: AID 2603 mini-test (dev, hint only) [added later]
- 25 active vs 9 inactive in AID 2603 (KCNQ2 electrophysiology; positives only). C2: AUC 0.547 [0.288, 0.902], median rank percentile 0.68 vs 0.68. Without the largest K cluster (12 active vs 9 inactive): 0.741 [0.523, 0.951], 0.86 vs 0.68. D15 0.636 / 0.546, NN 0.458 / 0.620, all with wide intervals. "Hint supported" = NO / inconclusive.
- The largest K cluster (the 2-sulfonylpyrimidine series) supplies 13 of the 25 electrophysiology-active compounds: that series is confirmed in patch clamp (not a thallium-flux artefact) and keeps activity on W236L. It is one reactive-motif series, not evidence for a general second class; whether it acts by reactivity is untested.


## E23 applicability-domain flag for C2, declared BEFORE `scripts/applicability_domain.py` was run [Phase 3 prep]
- Motivation: the locked novel stratum (positives with max Tanimoto to dev positives < 0.3) scored lower than the analogue stratum (AUC 0.754 vs 0.882). That stratum is defined with the label, so it cannot be used to flag new compounds; a label-free flag is needed.
- Disclosure (not blind): before writing this declaration I tabulated dev out-of-fold C2 AUC by max-similarity-to-training-positives bin with negatives binned the same way. It was roughly flat (0.78-0.84 across bins; 0.84 below 0.2 on only 6 positives). So the lower novel-stratum number may be largely an effect of defining the stratum on positives only. The flag may therefore fail validation, and that is an acceptable outcome. The locked file has no similarity values for negatives, so no locked check is possible without loading locked rows.
- Flag (frozen constants in the script): sim_k5 = mean of the 5 highest Tanimoto similarities (Morgan r2, 2048 bits) to ALL reference compounds; n_out = number of the 15 frozen descriptors outside the reference 1st-99th percentile; LESS_RELIABLE if sim_k5 < T_SIM (20th percentile of dev out-of-fold sim_k5, learned once, then frozen) or n_out >= 3; ANALOG_SUPPORTED if not less reliable and max similarity to positives >= 0.5; otherwise IN_DOMAIN.
- Validation (dev only, folds as in training, no locked rows): C2 within-fold rank AUC per tier with cluster-bootstrap CIs. Pre-declared verdict: VALIDATED if AUC(not LESS_RELIABLE) - AUC(LESS_RELIABLE) >= 0.03, CI lower > 0, and >= 20 positives in LESS_RELIABLE. Otherwise "NOT VALIDATED: informational only", and the flag is used only as a visible caution column, with no performance claim.
- Forks: none (C2 untouched). Library mode applies the frozen thresholds to any compound list.


## E24 wild-type counter-screen for sulfur-containing positives, plan declared [Phase 3 prep]
- Full plan: `docs/wt_counterscreen_plan.md`. Question: are the W236L-inactive thiocarbonyl/sulfur positives real WT KCNQ2 openers (real W236 dependence) or thallium-flux artefacts? AID 2558 tests W236L only, so WT patch clamp is the missing measurement.
- Decision rules are fixed in the plan (WT-active = >= 30% current rise at -35 mV, <= 10 uM, >= 4 cells, XE991-blocked, absent in parental cells; group verdict mostly real >= 60%, mostly artefact <= 25%). No compound has been chosen yet; the dev-only selection script comes after approval.
- Reminder recorded for honesty: E22 found C2 does not separate the small AID 2603 patch-clamp subset (AUC 0.547 [0.288, 0.902], 25 active vs 9 inactive, hint only). That is a reason to run this counter-screen, not a result about it.


## E23 result: applicability-domain flag (dev, full run) [added later]
- T_SIM = 0.397 (20th percentile of dev out-of-fold sim_k5), N_OUT >= 3. Tiers: ANALOG_SUPPORTED 189 compounds (68 positives, AUC 0.815 [0.715, 0.894]); IN_DOMAIN 28,409 (130 positives, AUC 0.870 [0.829, 0.902]); LESS_RELIABLE 7,828 (278 positives, AUC 0.779 [0.729, 0.824]).
- Pre-declared contrast: AUC(not LESS_RELIABLE) - AUC(LESS_RELIABLE) = +0.120 [+0.068, +0.175]; 278 positives flagged -> VALIDATED by the declared rule. This contradicts my stated expectation (flat AUC by similarity to positives); the flat result still holds for sim_pos bins (0.78-0.84), so the effect comes from sim_k5 and/or descriptor outliers, not from similarity to positives. Which of the two components drives it was not tested.
- Caveats: (1) LESS_RELIABLE holds 58% of all positives (278/476) and has a 3.5% positive share vs 0.46% in IN_DOMAIN, so it marks atypical chemistry that is also hit-rich. It is a caution label, NOT an exclusion filter. Part of the AUC gap may come from atypical negatives looking like positives, which is a real limit on C2 there, but the composition differs between tiers. (2) T_SIM was learned on the same dev data (one percentile, fixed beforehand), so the contrast is mildly optimistic. (3) Reweighted EF1% is not comparable across tiers (prevalence differs). (4) ANALOG_SUPPORTED is small (189).
- Use: show ad_tier next to every C2 score in the shortlist; never drop a compound only because of it. Frozen thresholds are in reports/hts_ad_thresholds.json.
- Not yet done: post hoc confirmation on the locked rows (test already consumed, so descriptive only, not a gate).


## E23 follow-up and E24 compound selection: scripts declared BEFORE they were run on real data [added later]
- `scripts/ad_followup.py` (POST HOC, descriptive, not a gate): (1) dev component split of the AD flag into sim_k5-only, n_out-only, both, neither, with cluster-bootstrap AUCs and differences against `neither`; (2) with `--locked-confirm`, the frozen thresholds are applied to the locked rows against a dev-only reference and the AUC gap is reported next to the dev gap. The locked test is already consumed, so this is confirmation or non-confirmation, not evidence of a gate. The script refuses without `hts_locked_done.json` and appends a line to `test_fold_access.log` ("HTS locked rows ... post hoc AD confirmation").
- `scripts/select_counterscreen.py` (dev rows only): fixed rules before any output was seen: G1 12 thiocarbonyl-type positives that are W236L-inactive, G2 6 other-sulfur positives that are W236L-inactive, G3 6 matched HTS-inactive negatives, G4 controls (retigabine, ICA-27243, ICA-069673, one sulfonylpyrimidine-series control if available). At most 2 per cluster, highest C2 out-of-fold rank first, non-PAINS first, strong-electrophile alerts excluded from G1-G3, no silent relaxation if a group cannot be filled. Control SMILES must be verified against PubChem before ordering. Availability is not checked here.
- Both scripts were smoke-tested on synthetic data only (guards, logging, pool rules); no real result yet.


## E25 - Use of the wild-type counter-screen results, and tier reporting (declared BEFORE any counter-screen data exist)

Scripts: `apply_counterscreen.py`, `report_scores_with_tier.py` (tested on synthetic data only; no real results exist).

Declared rules (frozen now):
1. Compound classes, group verdicts and the assay-validity condition exactly as in E24 / `wt_counterscreen_plan.md` (30 % rise, <= 10 uM, >= 4 cells, XE991, parental). If the retigabine/ICA controls are not REAL_WT_ACTIVE, nothing is used.
2. Corrected labels: tested artefacts are dropped from training and evaluation (default) or set to 0. Confirmed real compounds stay positive.
3. Class-level adjustment only if the G1 verdict is "mostly artefact" (real share <= 25 %, >= 8 decided): untested dev positives with a thiocarbonyl pattern get training weight W (declared W = 0.5, no tuning). Otherwise no class-level change.
4. Retrain = C2 parameters unchanged, dev only, same folds. It is a new fork and is counted in the fork accounting. The locked rows are not used; any later locked look needs a logged access and is post hoc.
5. Success criterion: AUC (within-fold ranks) on dev rows whose labels did not change drops by no more than 0.01, AND the confirmed-compound AUC does not fall. The confirmed set is small, so a pass is "no harm shown", not "improved". No comparison on the old HTS labels of tested rows.
6. A failed criterion means the corrected model is not adopted; the counter-screen result is still used for the shortlist (artefact classes flagged), not for the model.
7. Tier reporting: score + tier shown side by side; ranking by score only; tiers never exclude. The tier is not a gate.
Limits stated in advance: ~30 tested compounds cannot move overall AUC; G1 is top-of-C2 so it is not a random sample of the class; the tier prior does not transfer to a purchasable library.


## E26 - Phase 3 declared (filters and their validation), before any filter model is run

Plan: `phase3_plan.md`. Reference set: `data/reference/asd_reference.csv` (26 marketed anti-seizure drugs, SMILES checked by molecular weight against the known values).
Frozen now: SA cut-offs (<= 4.5 PASS, 4.5-6 CAUTION, > 6 FAIL); self-check requires >= 90 % of ASDs <= 4.5. Result of the self-check (run on the reference set only): 26 of 26 PASS (max 4.49, topiramate).
Per-filter validation criteria as in the plan table; they are written before the models exist. A model that fails its criterion is reported as failed and not used as a filter.
Stated in advance: P-gp inhibitor labels are not substrate labels; shared TDC sources reduce the independence of the predictors; the topiramate SA score sits right at the cut-off, so the cut-off is not tight.
No wet-lab step is part of Phase 3. The wild-type counter-screen (E24/E25) stays on hold; its in-silico replacement is a "flux-artefact risk" note for sulfur-class compounds and a PubChem cross-assay lookup.


## E27 - Steps 3.2 (BBB) and 3.6 (CYP) declared before any real-data run

Scripts: `fetch_admet_data.py`, `admet_common.py`, `train_admet.py`, `predict_admet.py` (pipeline tested on synthetic data only; the real TDC data have not been touched).
Data: TDC BBB_Martins and CYP1A2/2C9/2C19/2D6/3A4_Veith. Model: gradient boosting, C2 settings, no tuning.
Frozen gates: scaffold-grouped 5-fold pooled out-of-fold AUC >= 0.85 (BBB) and >= 0.80 (each CYP); a task below its gate is not used.
Validation drugs (26 anti-seizure drugs + 5 CYP panel inhibitors) are removed from training by InChIKey connectivity block.
BBB check: recall on the 26 anti-seizure drugs >= 85 % (probability >= 0.5), reported per predictor (own model, simple TPSA/MW/HBD/acid rule, optional ADMET-AI), misses listed; gabapentin, pregabalin and vigabatrin are known transporter-mediated cases and are named, not excluded.
CYP check: >= 4 of 5 classic inhibitors called for their own isoform. ASD CYP notes are from memory and report-only.
Stated in advance: ADMET-AI shares TDC training data and has likely seen the validation drugs, so it is not an independent or clean test; CYP induction is not modelled; far_<task> (max Tanimoto to training < 0.40) is a caution flag, not a gate; predictions are flags and never silent exclusions.
Synthetic test result (pipeline only, meaningless as science): BBB failed its gate and was skipped; the CYP spot check failed (1/5) on random labels, which confirms the gates can fail.


## E27 result - BBB and CYP on real data (run on the user's machine, TDC data)

Training gates (scaffold-grouped 5-fold pooled out-of-fold AUC): BBB 0.920 (gate 0.85) PASS; CYP1A2 0.930, CYP2C9 0.896, CYP2C19 0.895, CYP2D6 0.872, CYP3A4 0.903 (gate 0.80 each) ALL PASS. 24 validation drugs removed from the BBB training set, 8-11 from each CYP set.
BBB validation on 26 anti-seizure drugs (declared gate: recall >= 85 %): own model 22/26 = 84.6 % FAIL (one drug short); simple rule 17/26 = 65.4 % FAIL. Own-model misses: valproic acid (p 0.32), topiramate (0.29), gabapentin (0.45), pregabalin (0.34). Rule misses: valproic acid, lamotrigine, topiramate, gabapentin, pregabalin, felbamate, vigabatrin, cenobamate, tiagabine. ADMET-AI was not run.
Decision (written after seeing the result; the gate is NOT moved): the BBB model did not pass its pre-declared validation, so it is reported as a caution flag only and is never used to exclude a compound. Post hoc and not a gate: without the two LAT1 transporter drugs the own model would be 22/24 = 91.7 %; the 26-drug set is small (Wilson 95 % interval for 22/26 is roughly 0.66-0.94), so one drug moves recall by 3.8 points.
CYP spot check: 5/5 classic inhibitors called (gate 4): fluvoxamine 0.56, sulfaphenazole 0.64, ticlopidine 0.85, quinidine 0.80, ketoconazole 0.94. PASS.
Observation (not a gate): the models flag 10 of 26 marketed anti-seizure drugs (38 %) as inhibitor of at least one CYP (p >= 0.5), including retigabine (CYP1A2 0.96, CYP2C19 0.88) and lamotrigine (CYP1A2 0.92), while they miss the small polar drugs with literature inhibition (valproic acid CYP2C9 0.07, felbamate CYP2C19 0.10). The models describe in-vitro qHTS inhibition of lipophilic aromatic compounds, not clinical interaction risk; a CYP flag is therefore informative about assay-level liability only and must not be used as an exclusion.


## E27 follow-up - filter pipeline run on the top 500 C2 compounds (descriptive, no gate)

Command results: tiers in the top 500 - IN_DOMAIN 325, LESS_RELIABLE 128, ANALOG_SUPPORTED 47. BBB votes (own model + rule): 2/2 474, 1/2 19, 0/2 7. SA: 498 PASS, 2 CAUTION. These are dev out-of-fold scores of known HTS-library compounds, so this tests the filter pipeline on realistic chemistry; it is not a screen of new compounds.


## E28 - Steps 3.3 (P-gp/BCRP), 3.4 (hERG), 3.5 (DILI), 3.7 (availability) declared before any real-data run

Scripts: `fetch_admet_data.py --set safety`, `fetch_efflux_chembl.py`, `train_admet.py --set safety`, `predict_safety.py`, `check_availability.py`, `build_phase3_table.py` (pipeline tested on synthetic data only).
Data: TDC Pgp_Broccatelli (P-gp INHIBITORS), hERG_Karim, DILI; ChEMBL IC50 for ABCB1 (CHEMBL4302) and ABCG2 (CHEMBL5393): active <= 10 uM, inactive >= 30 uM, band between dropped. Target ids are name-checked at run time.
Frozen gates (scaffold-grouped 5-fold pooled out-of-fold AUC, same model settings as C2): PGP 0.80, HERG 0.80, DILI 0.75, ABCB1 0.75, ABCG2 0.75. A model below its gate is not used.
Frozen validation: hERG - at least 4 of 5 known blockers (terfenadine, astemizole, cisapride, dofetilide, haloperidol) called at p >= 0.5, blockers removed from training. DILI - mean p of valproic acid, felbamate, carbamazepine (removed from training) must exceed the mean p of the other 23 anti-seizure drugs (3 drugs: very weak, stated). P-gp (11 compounds) and BCRP (9) probe panels are below the 15-compound minimum, so they are reported (AUC, calls) and never judged pass or fail.
Stated in advance: (1) none of the efflux models is a substrate model - TDC has no P-gp or BCRP substrate set, so P-gp/BCRP output is an INTERACTION PROXY and is labelled that way; (2) ChEMBL potency data are skewed to designed inhibitors, so the inactive class is small and biased; (3) the three efflux models are not independent of each other where they share compounds; (4) availability is a lookup (catalogue match by InChIKey connectivity block, or PubChem vendor sources with an aspirin control) and a vendor listing is not a guarantee of stock; (5) CYP output is shown but not counted in n_flags (E27).
Combination: `build_phase3_table.py` makes one table in C2 order with flag columns and n_flags (tier LESS_RELIABLE, BBB not 2/2, hERG, DILI, >= 2 efflux votes, SA CAUTION/FAIL, PAINS, availability NOT_FOUND). No compound is removed. A shortlist rule will be declared (E29) after the flag counts are seen but before it is applied.


## E28 result - P-gp/BCRP, hERG, DILI, availability on real data (run on the user's machine)

Data: PGP 1,218 (positive share 0.53), HERG 13,445 (0.50), DILI 475 (0.50) from TDC; ChEMBL ABCB1 1,225 labelled compounds (active share 0.81), ABCG2 947 (0.91). ChEMBL target names matched (ABCB1; ABCG2).
Training gates (scaffold-grouped CV AUC): PGP 0.933 (0.80), HERG 0.852 (0.80), DILI 0.868 (0.75), ABCB1 0.837 (0.75), ABCG2 0.895 (0.75): all PASS. The ChEMBL sets are heavily skewed to actives, so their AUCs separate a small, biased inactive class.
hERG validation: 5/5 known blockers called (gate 4) PASS; 0/26 anti-seizure drugs called blockers (report only).
DILI validation: mean p of valproic acid, felbamate, carbamazepine 0.35 vs 0.59 for the other 23 -> FAIL (declared rule). Valproic acid 0.02 and felbamate 0.02 were missed; the model gives p > 0.9 to 14 of 26 anti-seizure drugs, i.e. it mostly encodes "lipophilic aromatic drug". Structure-only DILI cannot see metabolite- or mitochondria-driven injury. DILI flagged 421 of the top 500 (84 %).
P-gp panel (n = 11, reported only): PGP AUC 0.93 (quinidine 0.02 missed by the inhibitor model; fexofenadine 0.39), ABCB1 AUC 1.00. BCRP panel (n = 9, reported only): AUC 0.89; substrates methotrexate 0.16 and nitrofurantoin 0.003 missed, as expected from an inhibitor-trained proxy.
Library (top 500 C2 compounds): flags PGP 63, HERG 67, DILI 421, ABCB1 67, ABCG2 421; efflux_votes 0/3 64, 1/3 354, 2/3 49, 3/3 33. Availability (PubChem): 486 AVAILABLE, 14 NOT_FOUND, but the aspirin control returned only 1 vendor source, so the counting route is suspect and the result is unverified (debug_vendors.py written to inspect the raw response).
Observation: 10 of the 15 top-ranked compounds are acylthioureas (N-C(=S)-N-C(=O)), the thiocarbonyl class of E24; compound 4563 (a hydroxylated tetrabromodiphenyl ether) passes SA and sits at rank 14, so the filters do not remove non-drug-like chemistry.


## E29 - amendment to the combination rule (made AFTER seeing the E28 results; declared as post hoc)

1. DILI failed its declared validation, so it is shown but not counted. BBB (E27) likewise.
2. ABCG2 flags 84 % of the library because its training set is 91 % positive, so p >= 0.5 carries no information; shown, not counted. The P-gp flag becomes "both PGP and ABCB1 flag" (two models trained on different data) instead of "2 of 3 votes", which with ABCG2 almost always on was effectively "either P-gp model".
3. Availability is not counted until the vendor route is verified.
4. n_flags counts only: tier LESS_RELIABLE, hERG, P-gp (both), SA CAUTION/FAIL, PAINS. A column `flux_artefact_risk` (thiocarbonyl present) is added as a project note, not counted.
5. The shortlist rule itself is still undeclared and no compound is removed.


## E29 result - amended combination run on the top 500 (descriptive)

Counted flags: LESS_RELIABLE tier 128, hERG 67, P-gp both models 36, SA 2, PAINS 21. n_flags: 0 -> 302, 1 -> 147, 2 -> 46, 3 -> 5. Shown, not counted: BBB caution 26, DILI 421, ABCG2 421, availability NOT_FOUND 14, flux_artefact_risk (thiocarbonyl present) 216 of 500 (43 %).
Vendor diagnostic: for aspirin (CID 2244) and for the first library compound the PubChem 'Chemical Vendors' response is one Reference ('PubChem') and one Information item with no URL, identical for both, so the route does not give a vendor count. The earlier 486 AVAILABLE / 14 NOT_FOUND result distinguishes only 'has a vendor section' from 'has none' and is not evidence of purchasability. Availability stays uncounted and unverified; the raw JSON is in reports/_vendors_<cid>.json.
Reading note: n_flags = 0 is not 'clean': 8 of the 15 top-ranked compounds have n_flags 0 and are acylthioureas.


## E30 - shortlist rule declared before it is applied to real data

Script: `make_shortlist.py` (tested on synthetic data only). Universe: reports/phase3_table.csv.
List A: n_flags == 0 and no thiocarbonyl. List B: n_flags == 0 with a thiocarbonyl (sulfur class; flux-artefact question E24 open; a hypothesis group, not confirmed openers).
Order by C2 score (tier shown, never used to reorder). Diversity: skip a compound with Morgan r2 2048-bit Tanimoto >= 0.70 to an already chosen compound of the same list. At most 50 per list.
Not used: BBB, DILI, BCRP, CYP, availability (failed validation, uninformative or unverified; E27-E29).
Stated limits: the shortlist says which compounds survive the filters we trust, not that they open Kv7.2; the C2 gap on novel chemistry (E22) still applies; a chemist should read the final lists, since the filters did not remove a polybrominated diphenyl ether (cid 4563) earlier in the ranking.


## E30 result - shortlist (run on the user's machine) and its annotation (descriptive)

make_shortlist.py: List A 166 eligible -> 50, List B 136 eligible -> 50.
annotate_shortlist.py: List A - HTS-positive 10, HTS-inactive 40; AID 2558 (W236L): 9 inactive, 1 active among the 10 positives, 40 untested; AID 2603: all 50 untested. List B - HTS-positive 15, HTS-inactive 35; AID 2558: 14 inactive, 1 active; AID 2603: all 50 untested.
Reading: 25 of the 100 shortlisted compounds are HTS positives (25 %, against a dev base rate of about 1.3 %, 476 positives in about 36,400), so the rest are compounds C2 ranks high that the screen called inactive (model false positives or screen false negatives; not resolvable here). 23 of the 25 positives that have an AID 2558 result lose activity on W236L, the signature of pore-site (retigabine-type) dependence, but for List B that is also what a flux artefact would look like (E24). No shortlisted compound has an AID 2603 patch-clamp result, so the patch-clamp check could not be done on them.
Decision recorded: the BBB and DILI models that failed validation are NOT being retrained now. Any retraining would be a new declared fork evaluated on data not used to judge the first version (the 26-drug set has been looked at once and cannot validate a tuned version).


## E31 - scoring a new (vendor) library, declared before any real run

Script: `score_new_library.py` (plus `--tag new` on build_phase3_table.py and make_shortlist.py). Tested end to end on synthetic data only.
Model: the final candidate in reports/hts_final_candidate.json, which the script requires to be plain C2 (it stops otherwise), parameters unchanged, trained once on all HTS compounds (dev + locked, allowed because the single locked test is done; no locked row is evaluated here), saved as models/c2_final.joblib. Bit filter (>= 10 compounds) decided on all training rows. This is a new model fit and counts as a fork in the accounting; the locked set cannot validate it.
Library handling (frozen): standardise; drop failures and duplicates (InChIKey connectivity block); keep 12-40 heavy atoms (relevance/speed filter, count reported); drop compounds already in the HTS (they have labels); keep the top 2,000 by score. Applicability tier with the frozen thresholds, reference = dev + locked HTS compounds. est_precision_hts = share of HTS dev positives among HTS compounds whose out-of-fold C2 score was >= this score (NaN below 20 such compounds); it describes the HTS library, not the vendor library.
Availability: IN_CATALOGUE by construction (a vendor catalogue was the input); stock and price are not checked.
Filters and shortlist: same scripts and the same E30 rule (lists A and B, diversity 0.70, max 50 each), flags counted as in E29. BBB, DILI, BCRP, CYP stay shown-not-counted.
Sanity print, not a gate: retigabine, ICA-27243 and ICA-069673 (SMILES unverified) are scored and their position among HTS out-of-fold scores printed. C2 saw HTS data only, so a low score for a known opener is information about C2, not a failure of the script.
Success criteria: none. Without wet-lab data nothing in this run can be validated; the output is a ranked list of hypotheses. Stated limits: C2 AUC on chemically novel compounds was about 0.55 on the AID 2603 subset (E22); the tier gap was 0.06-0.07 AUC; a vendor library differs from the HTS library in chemistry and in hit rate; the sulfur class (E24) is still unresolved and appears as List B.


## E31 result - first run on the Enamine catalogue (first 20,000 rows, run on the user's machine; descriptive)

Final C2 fitted earlier on all HTS data (60,709 compounds, 793 positives, locked rows included). 20,000 rows read, 19,941 scored; 16 duplicates, 43 already in the HTS (0.2 %), none dropped for size. Score quantiles: median 0.064, 90 % 0.307, 99 % 0.673, 99.9 % 0.825.
Literature controls (C2 trained on HTS only): retigabine 0.216 (above 76.0 % of HTS dev out-of-fold scores, i.e. NOT near the top), ICA-27243 0.761 (99.0 %), ICA-069673 0.575 (96.0 %; SMILES unverified). C2 does not recognise the retigabine chemotype; this is a known gap of an HTS-only model, and the HTS-based evaluation cannot reward literature knowledge.
Top 2,000: tiers IN_DOMAIN 1,137, LESS_RELIABLE 805, ANALOG_SUPPORTED 58. est_precision_hts for ranks 2-12 about 0.5, computed from only 33-70 HTS compounds and with final-model scores compared with out-of-fold scores; it is rough and says nothing about the vendor library.
Filters: BBB votes 2/2 1,729, 1/2 169, 0/2 102; hERG 273, P-gp (both models) 287, DILI 1,420, ABCG2 1,705 (the last two are uncounted, E29); SA 1,987 PASS / 13 CAUTION; PAINS alerts 0; thiocarbonyl compounds 0 (so List B is empty and the E24 sulfur question does not touch this list). n_flags: 0 -> 915, 1 -> 840, 2 -> 200, 3 -> 42, 4 -> 3. Shortlist: List A 915 eligible -> 50 after the diversity rule.
Reading: many top compounds are aryl amides/ureas of lipophilic groups, the HTS chemotype C2 learned (some resemble ML213, an opener reported from this screen: from memory, verify). Nothing here is validated; 40 % of the top 2,000 are in the LESS_RELIABLE tier.


## E32 - quality plan, steps 1-2: gold-set inventory and cross-assay label evidence (declared before any real run)

Context: no wet lab, locked HTS test consumed (hts_locked_done.json). Every new model version is a fork and can be judged only on dev out-of-fold results or on the gold sets below, never on the locked rows. Reading locked labels for any new evaluation is not allowed; fetch_cross_assay.py's sanity check uses dev rows only.
Step 1 (`gold_set_inventory.py`, counts only): G-A patch-clamp set (dev rows with an AID 2603 result), G-B failed-confirmation hits (hts_excluded.csv, label 0, source of non-reproducible 'hits'), G-C novel ChEMBL potent openers (max Tanimoto < 0.40 to every HTS positive and Murcko scaffold absent from the HTS) against kv7_decoys.csv (ChEMBL-vs-ZINC source bias: meaningful only as a model-vs-model comparison).
Usability rule (frozen): an AUC comparison needs >= 30 positives, >= 30 negatives and >= 15 positive clusters; otherwise the set is descriptive only. If no set is usable, step 3 is descriptive and the log says so.
Step 2 (`find_related_aids.py`, `fetch_cross_assay.py`): the same NIH library was run in other thallium-flux / ion-channel assays on PubChem. Roles are assigned by hand in data/processed/cross_assay_aids.csv before any outcome is seen: unrelated (counts towards artefact/frequent-hitter), kcnq_family (never held against a compound), ignore. Features: tested_unrel, active_unrel, promisc_unrel (NaN if tested < 3), artefact_flag (active in >= 2 unrelated assays), tested_kcnq, active_kcnq.
Hypotheses written down now: H1 among dev flux-confirmed positives, those that PASS patch clamp (AID 2603 active) have a lower artefact_flag rate than those that FAIL it; H2 thiocarbonyl positives have a higher rate than other positives. These are descriptive checks (Fisher test shown, no gate). If neither shows, cross-assay evidence is not used as a training signal.
Step 3 plan (to be run only after the above is read, separate declaration): evidence-weighted labels or cross-assay features in C2, scored by scaffold-grouped dev OOF AUC and on the usable gold sets; minimum gain +0.02 AUC with the paired bootstrap CI above zero versus plain C2, otherwise the new version is rejected. Each variant tried is counted as a fork.
Not done here: no model is trained, no compound removed, nothing from this step changes the shortlist.


## E32 result (step 1) and E32 amendment (step 2 roles), run on the user's machine

gold_set_inventory.py (after fixing a bug that counted G-C clusters as 0 because the benchmark file has no cluster column; clusters are now generic Murcko scaffolds, a conservative proxy): dev 36,426 compounds, 476 positives. Evidence ladder among dev positives: W236L active 49 (patch clamp active 21, inactive 9, untested 19), W236L inactive 422 (patch clamp active 4, untested 418), W236L untested 5. No dev negative has a patch-clamp result.
G-A: 25 positives, 9 negatives (the flux-confirmed hits that failed patch clamp), 12 clusters: DESCRIPTIVE ONLY (AUC half-width about 0.19). G-B: 384 failed-confirmation compounds (plus 461 not_retested, 80 duplicates, 9 in ChEMBL benchmark, 1 primary_inactive_but_confirmed). G-C: 46 novel potent openers (of 242; 147 have max Tanimoto < 0.40, 64 a new scaffold), 15 scaffold clusters, 2,420 decoys: USABLE under the frozen rule, AUC half-width about 0.085. G-C carries the source bias (ChEMBL vs ZINC), so it is valid only for comparing two models, never as an absolute performance.
Consequence: step 3 may judge a new C2 variant only on G-C and on dev out-of-fold AUC; G-A is reported descriptively.
Step 2 roles (declared from assay names, before fetch_cross_assay.py was run): unrelated = 1511 (hERG protect-from-block, signal-increasing mode), 1672 (Kir2.1 inhibitors), 602410 (KCNK3 inhibitors), 488922 (KCNK9 inhibitors), 720551 (hERG qHTS wild type); kcnq_family = 2648 (KCNQ1 potentiators), 2156 (KCNQ2 inhibitors), 2642 (KCNQ1 inhibitors); ignore = 2239 (label source), 720553 (same screen as 720551) and every assay that tested only a few thousand compounds (they covered mostly hits, which would bias a frequent-hitter signal).
Caveats written down: four of the five unrelated assays are inhibitor-mode, a different artefact mechanism (signal decrease, cytotoxicity, quenching) from a potentiator readout (signal increase, fluorescence); only 1511 is signal-increasing. artefact_flag (active in >= 2 of the 5) therefore measures general promiscuity in thallium-flux assays, which is related to but not the same as potentiator artefacts. H1 and H2 stand as declared; a null result will not be explained away afterwards.


## E32 result (step 2): cross-assay check, run on the user's machine (descriptive; hypotheses as declared)

All 8 assays loaded; coverage complete (60,709 compounds tested in >= 3 unrelated assays). Active counts among our compounds: 720551 248, 602410 502, 1511 455, 1672 497, 488922 797 (unrelated); 2648 383, 2156 687, 2642 799 (kcnq_family).
artefact_flag (active in >= 2 unrelated assays): flux-confirmed dev positives 2.1 % (10 of 476) vs negatives 0.4 %.
H1 (patch-clamp passers have a lower rate than failers): 0 of 25 vs 0 of 9. No flagged compound in either group, so H1 is untestable, not supported.
H2 (thiocarbonyl positives have a higher rate): 5 of 120 (4 %) vs 5 of 356 (1 %), Fisher p = 0.131. Direction as predicted, not significant; with 10 flagged compounds in total it cannot be called a finding.
Decision by the rule declared in E32: neither hypothesis is supported, so the cross-assay features are NOT used as a training signal or weight, and no compound is flagged or removed on this basis. The sulfur-class question (E24) stays open: 96 % of thiocarbonyl positives are not frequent hitters in these (mostly inhibitor-mode) assays, which does not exclude a signal-increasing artefact that these assays would not show (only AID 1511 is in that mode).
Any further look at single assays (e.g. AID 1511 alone, or activity in KCNQ1/KCNQ2 inhibitor assays) would be post hoc and exploratory, to be labelled as such and not used as a gate.


## E32 addendum - post hoc single-assay look (declared before running)

Script `explore_cross_assay_posthoc.py`. The pre-declared check (E32) found nothing, so each of the 8 assays is now examined alone, in three comparisons (dev positives vs negatives; patch-clamp passers vs failers; thiocarbonyl vs other positives): 24 tests, Bonferroni threshold p < 0.002. This is exploratory and post hoc: a result below the threshold is a hint to be written up as such; nothing here is a gate or a training signal.


## E33 - ChEMBL transfer test for C2, declared before any real run

Script `transfer_chembl_test.py` (smoke-tested on synthetic data only). Question: does adding the ChEMBL Kv7 opener data to C2 improve the ranking of chemically novel openers without hurting the HTS ranking?
Variants (HistGradientBoosting, C2 parameters frozen from hts_final_candidate.json, same Morgan-count + RDKit descriptor features, bit filter >= 10 compounds on dev HTS): BASE = plain C2 on dev HTS; T = dev HTS + ChEMBL rows (opener_potent as positives, opener_inactive as negatives) + a source column (0 HTS, 1 ChEMBL), all compounds scored with source = 0; CTRL = as T but the ChEMBL positives are the KCNQ blockers (same literature-source effect, no opener knowledge).
G-C evaluation: 46 novel potent openers (inventory definition, 15 scaffold clusters) vs 2,420 decoys; positives split into 5 scaffold folds; in each fold the held-out positives and every ChEMBL training row with Tanimoto >= 0.60 to any of them are removed from training; AUC = mean over positives of the share of decoys they outscore; paired cluster bootstrap (2,000 resamples) over scaffold clusters. HTS evaluation: 5-fold scaffold-cluster out-of-fold AUC on dev rows only, ChEMBL rows always in training; locked rows are never used.
Acceptance (all required): (a) T - BASE on G-C >= +0.02, 95 % CI above 0; (b) T - CTRL on G-C >= +0.02, CI above 0; (c) T - BASE on dev HTS OOF >= -0.01. Otherwise T is rejected and plain C2 remains the model. Fork accounting: T and CTRL are two new forks; no hyper-parameter is tuned.
Stated limits: G-C positives come from ChEMBL and decoys from ZINC, so a gain could partly reflect literature-likeness; CTRL is the control for that but cannot remove it fully. Training rows at 0.60 Tanimoto from a held-out positive are removed, but other training openers of related chemistry at lower similarity remain, so the test measures transfer across moderately related chemotypes, not across wholly new ones. Even an ACCEPT is a computational result: nothing here has been tested in a lab.


## E33 result - ChEMBL transfer test (run on the user's machine)

Dev HTS 36,426 compounds (476 positives), 2,048 bits kept, C2 parameters lr 0.05 / 15 leaves / 300 iterations. G-C: 46 novel potent openers in 15 scaffold clusters vs 2,420 decoys. Folds: T had 176-213 ChEMBL positives and 19-22 negatives in training, CTRL 64 positives (blockers) and the same negatives.
G-C AUC: BASE 0.540, T 0.541, CTRL 0.487. T - BASE +0.001 [-0.051, +0.038]; T - CTRL +0.054 [+0.010, +0.089]. Retigabine-like aryl carbamates among G-C positives: only 2 (mean percentile BASE 0.72, T 0.72, CTRL 0.82), too few to read.
Dev HTS out-of-fold pooled-rank AUC: BASE 0.805, T 0.817; T - BASE +0.012 [-0.008, +0.027].
Verdict by the declared rule: (a) NO, (b) YES, (c) YES -> REJECT T; plain C2 stays the model. Reading: the ChEMBL openers add nothing measurable for novel chemistry (BASE itself is close to chance on G-C, 0.54); T beating CTRL only shows that adding blockers as positives hurts (CTRL 0.487 < BASE), not that openers help. The HTS-side gain of +0.012 is inside its confidence interval. A stacked or two-branch variant would use the same features and the same data and is not expected to change this; it is not pursued unless new data (not new architecture) is available.


## E32 post hoc result - single-assay look (run on the user's machine; EXPLORATORY, post hoc)

24 tests, Bonferroni p < 0.0021, 4 hits, all in two assays:
AID 2648 (KCNQ1 potentiators, role kcnq_family): active in 169 of 476 dev positives (35.5 %) vs 74 of 35,950 negatives (0.2 %); thiocarbonyl positives 94/120 (78 %) vs other positives 75/356 (21 %).
AID 1511 (hERG, compounds that protect from block, role unrelated): active in 152 of 476 positives (31.9 %) vs 146 of 35,950 negatives (0.4 %); thiocarbonyl positives 85/120 (71 %) vs other positives 67/356 (19 %).
No other assay passed (inhibitor-mode assays 720551, 602410, 1672, 488922 and KCNQ inhibitors 2156, 2642: rates 0-4 % in positives; 720551 positives vs negatives p = 0.005 and thiocarbonyl p = 0.013, not significant after correction). AID 2156 (KCNQ2 inhibitors): 0 of 476 positives vs 362 negatives, as expected for openers (internal sanity check).
Patch-clamp passers vs failers: 2648 1/25 vs 1/9; 1511 2/25 vs 0/9. Uninformative and probably selection-biased: the compounds taken to patch clamp were chosen after earlier counter-screens, so both groups are low. The patch clamp set must not be read as evidence that passers are selective.
Why the pre-declared check missed this: its artefact_flag required activity in >= 2 of the unrelated assays, and only AID 1511 is in a potentiator-like mode, so the rule could not fire. The 1511 and 2648 signals were not predicted; they come from a post hoc look and are hypotheses, not findings.
Interpretation (hypothesis): about one third of the flux-confirmed HTS positives are also active in another potentiator-mode thallium-flux assay on a different channel (hERG) and in KCNQ1. A KCNQ2-selective pore-site opener (retigabine-type, ML213-type) would not be expected to do this, so this subgroup is suspect for non-selective flux enhancement or assay artefact, and the sulfur class (E24) is strongly enriched in it. Assay mode is inferred from the assay names only; the assay protocols have not been read. Not proof of artefact: some of these could be genuine pan-KCNQ openers.


## E34 - cross-activity ("non-selective flux enhancer") model, declared before the real run

Motivation: E32 post hoc (32 % of dev positives are active in AID 1511, 36 % in AID 2648, thiocarbonyls 71-78 %). This is the desk replacement for the parked wet-lab counter-screen, built from public data. Hypothesis-driven but post hoc in origin; the gate below is declared now.
Labels (frozen): primary = active in AID 1511 (hERG, a different channel, so cross-activity is hard to explain by KCNQ pharmacology); AID 2648 (KCNQ1 potentiators, could be genuine pan-KCNQ opening) and the union are reported separately and not gated.
Model: HistGradientBoosting (lr 0.05, 8 leaves, 150 iterations, min_samples_leaf 10, class_weight balanced, seed 2026), same features and bit filter as C2, trained ONLY on flux-confirmed positives to separate cross-active from not cross-active. Evaluated on the 476 dev positives only, 5-fold scaffold-cluster out-of-fold, cluster bootstrap CI (2,000 resamples). Locked rows are used only to fit the final model if the gate is passed.
Gate (declared): pooled out-of-fold rank AUC >= 0.70 with the 95 % CI lower bound > 0.5, and >= 30 positives in each class. Reported alongside: a one-feature baseline (thiocarbonyl present) and the paired difference model - baseline. If the model does not beat the baseline (CI includes 0) the simple thiocarbonyl flag is the tool and the model adds nothing.
Use if the gate is passed: shown-not-counted caution column `cross_p` / `cross_flag` on the shortlists (flag threshold = Youden-optimal cut on the dev out-of-fold scores, sensitivity and specificity reported); where a compound is in the HTS its real 1511/2648 result is shown next to it. Enamine compounds have no PubChem history, so for them the flag is a prediction and an extrapolation (the model saw only HTS-library chemistry); it is a caution, never a filter, and not counted in n_flags.
Not claimed: that cross-active compounds are artefacts. That stays a hypothesis; the model predicts a data pattern.


## E34 result - cross-activity model (run on the user's machine)

Labels: AID 1511 active 455 of 60,709 HTS compounds, AID 2648 active 383. Among the 476 dev positives: 1511-active 152, 2648-active 169, both 134, either 187 (39 %). The two assays flag almost the same compounds (88 % of the 1511-active positives are also 2648-active), so they describe one group, not two.
Primary label (AID 1511): model OOF AUC 0.827 [0.760, 0.884]; thiocarbonyl-only baseline 0.770 [0.686, 0.829]; model - baseline +0.058 [-0.028, +0.137]. Reported only: AID 2648 model 0.854 vs baseline 0.778; either 0.850 vs 0.772. Youden threshold 0.324 (sensitivity 0.73, specificity 0.81).
Gate: PASSED (AUC >= 0.70, CI lower bound > 0.5, >= 30 per class). Declared secondary rule: the model does NOT beat the one-feature baseline (CI of the difference includes 0), so by the declared reading the simple thiocarbonyl flag does about as well and the model adds nothing over it. Consequence: the thiocarbonyl `flux_artefact_risk` column from E29 is now supported by data (71-78 % of thiocarbonyl positives are also active in AID 1511 / 2648 vs about 20 % of the other positives); `cross_p` / `cross_flag` are produced but are not counted and not relied on.
HTS shortlist: all 100 shortlisted compounds are in the HTS; 20 are active in AID 1511 and 16 in AID 2648 (measured); cross_flag (in-sample for HTS compounds, so uninformative there) on 58.
Run issue: the annotation step crashed on the Enamine shortlist because its cid column holds vendor ids (Z...); fixed (numeric cid or exact smiles match only). The model and the HTS shortlist file were written before the crash. A descriptive line was added: model OOF AUC among positives without a thiocarbonyl (where the baseline is constant), to judge whether the model says anything for libraries without thiocarbonyls such as the Enamine run. Post hoc and descriptive, not a gate.


## E35 - measured cross-activity becomes a counted flag for HTS-library compounds (declared before the re-run)

Decision (after E32 post hoc and E34): `cross_active_1511` = measured active in PubChem AID 1511 (hERG, potentiator-mode thallium flux) is added to the counted flags (tier LESS_RELIABLE, hERG, P-gp both, SA, PAINS) for compounds that are in the HTS library, i.e. the HTS top-500 run. AID 2648 (KCNQ1 potentiators) is shown, not counted, because it could reflect real pan-KCNQ pharmacology. The flag is a measurement, not a prediction; the E34 model is not used for it (it did not beat the thiocarbonyl baseline).
Not counted for a new library (--tag new): no vendor compound has PubChem history, and the model prediction (`cross_flag`) is an extrapolation shown only in reports/shortlist_new_xact.csv.
Shortlist rule (E30) otherwise unchanged: n_flags == 0, lists A/B by thiocarbonyl, C2 order, Tanimoto 0.70 diversity, at most 50 per list. This is a post hoc amendment made after seeing that 20 of the 100 shortlisted compounds are 1511-active, and is logged as such; the earlier shortlist stays on record as the E30 result. Expected effect, stated in advance: List B shrinks strongly (71 % of thiocarbonyl positives are 1511-active), List A shrinks less. The re-run is descriptive; nothing about it validates an opener.
Run order (HTS top-500): build_phase3_table.py -> make_shortlist.py -> annotate_shortlist.py. The Enamine tables are unchanged.


## E35 result - HTS top-500 re-run with the measured cross-activity flag (run on the user's machine; descriptive)

Counted flags (top 500): LESS_RELIABLE tier 128, hERG 67, P-gp both 36, SA 2, PAINS 21, cross_active_1511 68. Shown, not counted: BBB caution 26, DILI 421, ABCG2 421, not found 14, thiocarbonyl 216, cross_active_2648 63. n_flags: 0 -> 263 (was 302), 1 -> 164, 2 -> 61, 3 -> 12.
Shortlist: List A 158 eligible (was 166) -> 50; List B 105 eligible (was 136) -> 50. Annotation: List A HTS-positive 7 (was 10), HTS-inactive 43; List B HTS-positive 3 (was 15), HTS-inactive 47. AID 2558: List A 6 inactive and 1 active among its 7 positives, List B 3 inactive among 3. AID 2603: all 100 untested.
Prediction check: E35 predicted that List B would shrink strongly and List A less. List B shrank 23 % and List A 5 %: 'strongly' was an overstatement, because the 71 % cross-activity applies to thiocarbonyl HTS positives, and most of the top-500 compounds are not HTS positives (only 68 of 500 are 1511-active).
Consequence to record: cross-activity is measured almost only in HTS positives (1511-active: 152 of 476 positives vs 0.4 % of negatives), so counting it removes mostly HTS-positive compounds. The HTS positives in the two shortlists fell from 25 to 10, so 90 of the 100 shortlisted HTS-library compounds are compounds the primary screen called inactive. For HTS-library compounds the measured screen result carries more evidence than the model score; the E30/E35 shortlist of the HTS library is therefore a calibration exercise, and the HTS-confirmed, not cross-active, W236L-sensitive positives (7 in List A, 3 in List B) are the better-supported compounds. New (unscreened) libraries remain the place where the model score is the only evidence.


## E36 - evidence-ranked list of HTS-confirmed actives, declared before the real run

Why: E35 showed that for HTS-library compounds the measured screen result is stronger evidence than the model score. This list ranks the compounds that have the best measured evidence, with no model score involved.
Script `evidence_ranked_actives.py`. Universe: all 793 flux-confirmed HTS positives (dev and locked). Locked rows are read here for labels only, to LIST known actives; nothing is trained or evaluated, so the locked test is not touched (logged as a locked-row access).
Evidence tiers (frozen): TIER 1 = patch clamp (AID 2603) active and not active in AID 1511. TIER 2 = no patch-clamp result, inactive on W236L (AID 2558, i.e. pore-site dependent, the retigabine-type signature), and not active in AID 1511 or AID 2648. TIER 3 = not 1511-active, patch clamp not inactive, but not Tier 1 or 2 (for example W236L active, untested, or 2648-active). TIER 4 = patch clamp inactive or 1511-active (contradicted or cross-active), listed for completeness.
Phase 3 filters run on the actives themselves with the existing predictors; counted flags as in E29/E35 except the model-tier flag (not applicable): hERG, P-gp (both models), SA CAUTION/FAIL, PAINS, plus measured cross_active_1511 (already used in the tiers). Shown, not counted: BBB, DILI, ABCG2, CYP, AID 2648 activity, thiocarbonyl. Ordering inside a tier: n_flags (fewer first), thiocarbonyl absent first, W236L-inactive first, then cid.
Not claimed: that Tier 1/2 compounds are drug candidates or KCNQ2-selective; they are the compounds with the best measured evidence in this data set. Patch-clamp compounds were selected for follow-up after earlier counter-screens, so their low cross-activity is partly selection (E32 post hoc note).


## E36 result - evidence-ranked HTS-confirmed actives (run on the user's machine; descriptive)

First run reported PAINS on all 793 compounds: a script bug (hts_split.csv already had a `pains` column and the merge kept it); fixed, re-run below.
793 positives (dev 476, locked 317; labels listed only). Tiers: 1 = 29, 2 = 432, 3 = 87, 4 = 245. Compounds with no counted flag: tier 1 22 of 29, tier 2 261 of 432, tier 3 58 of 87, tier 4 193 of 245. Thiocarbonyl: tier 1 1, tier 2 27, tier 3 28, tier 4 130 (of 189 thiocarbonyl positives, 69 % are in tier 4). AID 2648-active: tier 1 1, tier 2 0, tier 3 55, tier 4 207. Counted flags over all 793: hERG 136, P-gp both 109, SA 4, PAINS 76. Tiers 1-2 with no flag: 283 compounds.
Reading (chemist's reading of the printed structures, not yet confirmed by a chemist): (1) 14 of the 22 flag-free tier-1 compounds are one chemotype, 5-chloro-2-(benzylsulfonyl)pyrimidine-4-carboxamides of 1,3,4-thiadiazol-2-amines; they are patch-clamp active and still active on W236L (not pore-site dependent). 2-Sulfonylpyrimidines are known cysteine-reactive electrophiles, so this series may act by covalent modification; the PAINS filter does not catch it. They count as one chemotype, not 14 pieces of evidence. (2) Only two flag-free tier-1 compounds are patch-clamp active AND inactive on W236L (pore-site signature): cid 16445308 (a 4-butylcyclohexane carboxamide) and cid 17266820 (an aryl urea of alpha-methyl-piperonylamine); these are the best-supported compounds in the data. (3) Several tier-1/2 compounds carry features that suggest assay interference or non-specific action and pass every counted flag: a salicylaldimine Schiff base (cid 135512343, 1159184), a dinitro-hydroxybenzofuran (1415822, a protonophore-like phenol), 1-hydroxyphenazine (135412648, redox-active and likely fluorescent), nitro-aromatics, acyl hydrazones. 'No counted flag' therefore does not mean clean. These are hypotheses from reading structures.
Patch-clamp selection caveat from E36 stands: the 29 tier-1 compounds were selected for follow-up after earlier counter-screens.


## E37 - chemotype summary of the best-supported actives, declared before the real run

Script `chemotype_summary.py`. Universe (frozen): tiers 1-2 of reports/evidence_ranked_actives.csv with n_flags == 0 (283 compounds in the E36 run); option --all-tiers is for looking only.
Clustering: Butina on Morgan (r2, 2048 bit) Tanimoto, a compound joins a cluster at similarity >= 0.50 to the cluster centre; each cluster counts as ONE chemotype. Representative of a cluster: lowest (tier, n_flags, number of nuisance alerts, thiocarbonyl, W236L-inactive first, E36 order).
Nuisance alerts (shown, NOT counted, NOT a filter; substructure patterns for reactivity, redox/chelation, fluorescence or assay-interference risk): heteroaryl sulfone on a carbon between two ring heteroatoms (SNAr-reactive, e.g. 2-sulfonylpyrimidine); non-ring aldimine / Schiff base; acyl hydrazone; nitro-aromatic; catechol or hydroquinone-type diphenol; phenol with an ortho/para heteroatom-bearing ring (chelator, protonophore-like when dinitro); Michael acceptor (non-aromatic C=C-C=O); thioester; alkyl halide; 1,3-dicarbonyl (chelator); phenazine / acridine / coumarin or any fused aromatic system of >= 3 rings (fluorescence risk). The list is fixed now; patterns are crude and a chemist should review hits.
Ordering of chemotypes in the summary: tier of the representative, then fewer alerts, then larger cluster (more analogues measured = SAR support), then E36 order. Clusters that contain a patch-clamp-active, W236L-inactive compound are marked.
Not claimed: that a chemotype without alerts is a real opener or that one with alerts is an artefact; the alerts are prompts for expert review. Cluster size can reflect library composition (combinatorial series), not mechanism.


## E37 result - chemotype summary (run on the user's machine; descriptive)

283 compounds (tiers 1-2, no counted flag) -> 192 chemotypes at Tanimoto >= 0.50; cluster sizes: 154 singletons, 20 of size 2, 8 of 3, 4 of 4, 1 of 5, 3 of 6, 2 of 13. Nuisance alerts on 78 of 283 compounds (28 %): Michael acceptor 20 (crude; includes unreactive vinylogous carbamates), nitro-aromatic 14, 2-sulfonyl azine (SNAr) 13, phenol chelator 12, acyl hydrazone 8, Schiff base 5, thioester 5, alkyl halide 5, 1,3-dicarbonyl 4, fused aromatic >= 3 rings 2, phenazine/acridine 1.
Chemotypes with a patch-clamp-active AND W236L-inactive compound: 2, each of size 2 (a W236L-inactive, patch-clamp-untested analogue supports each): cid 16445308 (4-butylcyclohexane carboxamide) and cid 17266820 (aryl urea of alpha-methyl-piperonylamine). Both have no alerts.
Other notable chemotypes: cluster of 6 around cid 2932429 (cyclopropane carboxanilide with a nitro group; 1 patch-clamp active, 5 W236L-inactive; nitro-aromatic alert); the 13-member 2-sulfonylpyrimidine series (12 patch-clamp active, SNAr alert); a 13-member series around cid 5310181 (pyrimidopyrimidine-dione thioether acetamides; all 13 W236L-inactive, patch clamp untested, no alert; likely a combinatorial library series); and several tier-2 amide chemotypes without alerts (cid 1246747, 1245270, 2673423, 2918848, 2912233, 2192547): lipophilic aryl/benzyl amides, the kind of amide-NH-between-lipophilic-groups pharmacophore known for retigabine/ML213-type openers (from memory; to be verified).
Cluster size can reflect library composition (combinatorial series) and is read as SAR support only where analogues were independently measured. Alerts are prompts for expert review. Nothing here shows selectivity or in-vivo relevance.


## E38 - analogue search of the Enamine catalogue anchored to measured actives, declared before the real run

Library: Enamine_Catalogue.csv, 100,162 lines (about 100,160 compounds; equals the size of the Enamine Hit Locator HLL-100 sublibrary; not verified which library it is). The E31 run scored only the first 20,000 rows; this search covers all rows.
Reference set (frozen): members of reports/chemotype_members.csv (E37) in tiers 1-2 with no counted flag, NO nuisance alert, and inactive on W236L (AID 2558, the pore-site signature). Patch-clamp-active references are marked and ranked first.
Search: same library handling as E31 (standardise, drop failures, drop duplicates by InChIKey connectivity block, keep 12-40 heavy atoms, drop compounds already in the HTS and report how many). Morgan r2 2048-bit Tanimoto to every reference; a catalogue compound is an analogue if its maximum similarity is >= 0.50. Counts at >= 0.4 / 0.5 / 0.6 / 0.7 are printed. At most the 1,500 most similar analogues are carried forward.
For carried-forward analogues: C2 score (final model; NOT independent evidence here, since C2 was trained on the reference compounds), the E29/E35 counted filters that apply to a new compound (hERG, P-gp both, SA, PAINS; no tier flag, no measured cross-activity), and the E37 nuisance alerts, shown not counted.
Shortlist rule (frozen): no counted flag and no nuisance alert; order by reference tier (1 before 2), reference patch-clamp-active first, similarity (highest first); at most 5 analogues per reference chemotype; skip an analogue with Tanimoto >= 0.80 to one already chosen. No cap on the total; the size is reported.
Not claimed: that an analogue shares the activity of its reference (activity cliffs exist; 0.5 Morgan similarity is a loose relationship); that the references are true selective openers (E36/E37 caveats stand); that anything here is validated.


## E38 result - analogue search of the Enamine catalogue (run on the user's machine; descriptive)

Catalogue 100,160 compounds read in 258 s; 317 duplicates, 312 already in the HTS (dropped), none removed for size. References: 203 compounds in 145 chemotypes (2 patch-clamp active). Analogues by maximum Tanimoto to any reference: >= 0.4 2,856; >= 0.5 442; >= 0.6 44; >= 0.7 8. Carried forward 442: hERG 23, P-gp both 47, SA 0, PAINS 0, nuisance alert 10. Shortlist: 186 analogues of 60 reference chemotypes.
Reading: (1) the catalogue holds only distant analogues of the two best-supported chemotypes (best similarity 0.54 to cid 16445308 and 0.52 to cid 17266820), so those two are not well covered by this library. (2) The closest analogues (>= 0.6, 44 compounds) are mostly aryl/benzyl amides and ureas of lipophilic groups. Examples from memory, to be verified: the mesityl amide Z28130850 and its reference cid 897458, and the norbornane carboxanilide reference cid 3111209 with analogue Z164775488, resemble ML213 (N-mesityl-bicyclo[2.2.1]heptane-2-carboxamide); Z44585197 is an aryl urea of alpha-methylbenzylamine, the family of reference 17266820. (3) C2 and similarity disagree widely (C2 0.04-0.91 across the shortlist; analogues of the top patch-clamp reference score about 0.06), so the ranking by similarity to measured actives is the transparent one and C2 is shown only as context. (4) 186 analogues are too many for any experiment: a cut at similarity >= 0.6 gives 44. DILI flags (not counted) are on most; BBB votes mostly 2/2 (BBB failed its own validation, E27). Nothing is validated.


## E39 - label-cleaned C2, declared before the real run

Idea: about 39 % of positives are active in other potentiator-mode flux assays (E32 post hoc) and may teach C2 non-selective flux-enhancer chemistry. Script `label_cleaned_c2.py`.
Variants (HistGradientBoosting, frozen C2 parameters and features, trained on dev HTS only; no ChEMBL data): BASE = plain C2. D1 = positives active in AID 1511 are REMOVED from training (neither positive nor negative). D2 = positives active in AID 1511 or AID 2648 are removed. Two new forks.
Evaluation 1 (HTS, dev only): 5-fold scaffold-cluster out-of-fold. The test set is the same for all variants: all dev negatives plus the positives NOT active in 1511 or 2648 ("selective positives", 289 of 476); ranks within fold; paired cluster bootstrap CI (2,000 resamples, clusters from hts_split). Descriptive extras: AUC on all positives and on the cross-active positives (expected to fall for D1/D2), and on the patch-clamp-active selective positives.
Evaluation 2 (external): G-C (46 novel ChEMBL openers vs 2,420 decoys; same definition as E33); models fitted once on the full cleaned dev set, no ChEMBL data seen, so there is no leakage; AUC = mean over positives of the share of decoys outscored; paired cluster bootstrap over scaffold clusters.
Acceptance (all required): (a) variant - BASE on G-C >= +0.02 with 95 % CI above 0; (b) variant - BASE on the HTS selective-positive AUC >= -0.01 (point estimate). Otherwise the variant is rejected and plain C2 stays. A gain on the HTS side alone does not count: removing noisy positives can make the test easier without making the model better on new chemistry.
Stated limits: G-C is source-biased (ChEMBL vs ZINC), so only a comparison between models is meaningful; the selective-positive test set is defined with the same labels that define the cleaning, which favours the cleaned model on that side; locked rows are not used.


## E40 - are the cross-active positives KCNQ-independent? Counter-screen look (exploratory, declared before the run)

Script `explore_counterscreens.py`. From the AID list printed on 2026-11-15, the assays that bear on potentiator-mode artefacts: AID 493006 (counter screen on PARENTAL CHO cells for KCNQ1 potentiators: active = flux increase without KCNQ1), AID 1839 (counter screen for hERG 'protect from block'; cell type not stated in the name), AID 493007 (validation of KCNQ1 potentiators), AID 1835 (confirmation of hERG 'protect from block'), AID 493009 (KCNQ1-potentiator hits re-tested against KCNQ2). Inhibitor-mode and KCNK/Kir assays are not used.
These assays tested only a few thousand compounds each (follow-up sets), so coverage of our positives is part of the result. For dev positives, split into cross-active (active in 1511 or 2648) and not, and into thiocarbonyl and other, the script prints: tested, active, share active among tested, Fisher p between the groups.
Declared reading (before seeing numbers): if >= 50 % of the TESTED cross-active positives are active in a parental/counter-screen assay (493006, 1839), the cross-activity is mostly KCNQ-independent flux enhancement (artefact or non-specific); if <= 20 %, it is mostly channel-dependent (possible pan-KCNQ opening); between 20 and 50 %, mixed. If fewer than 30 cross-active positives were tested in an assay, that assay is descriptive only. Exploratory and post hoc in origin: no gate, no training use.


## E40 result - counter-screen look (run on the user's machine; EXPLORATORY)

Dev positives only. Coverage is heavily unequal: 160 of 187 cross-active positives were tested in the KCNQ1-potentiator follow-up assays but only 13 of 289 other positives, so these assays followed up the KCNQ1-potentiator hits, not a random sample.
AID 493006 (parental CHO cells, potentiator counter screen): active in 145 of 160 tested cross-active positives (90.6 %), 5 of 13 other positives (38.5 %), 48 of 246 tested negatives (19.5 %). AID 1839 (hERG 'protect from block' counter screen): 91 of 158 (57.6 %) cross-active, 1 of 20 (5 %) other, 5 of 241 negatives (2.1 %). Validation/confirmation assays: AID 493007 91.9 %, AID 1835 90.5 %, AID 493009 90.6 % of the tested cross-active positives. Thiocarbonyl and non-thiocarbonyl cross-active positives behave alike (493006: 88.7 % without thiocarbonyl).
Declared reading: >= 50 % in a counter screen -> mostly KCNQ-independent flux enhancement. Both counter screens exceed 50 %. Interpretation and limits: the cross-active positives raise thallium flux in cells that do not express KCNQ1 (and in the hERG counter screen), so for most of them the flux signal does not depend on the KCNQ channel; this supports the artefact / non-specific hypothesis for about 39 % of the HTS positives, including the sulfur class. It is not proof for any single compound, parental CHO cells are not necessarily identical to the KCNQ2 host cells, and the selection of tested compounds limits comparisons with the other positives.
Correction recorded (affects E36-E38): AID 2558 and AID 2603 are automated patch-clamp assays. A flux artefact is invisible in patch clamp on either wild type or the W236L mutant, so 'inactive on W236L' does not separate a pore-site opener from an artefact; it separates them only for compounds that are patch-clamp active on wild type (tier 1). Compounds ACTIVE on W236L in patch clamp (49 dev positives) have direct electrophysiological evidence of acting on the channel, by a mechanism not dependent on W236. The 'W236L-inactive = pore-site signature' wording in E30, E36 and E37 and the reference criterion of E38 (W236L-inactive) are therefore weaker than stated. Tier 2 (E36) in particular is flux-confirmed, not cross-active, and without wild-type patch-clamp support. A cross-tabulation of W236L result against cross-activity and wild-type patch clamp is requested to see which groups contain the artefact-type compounds.


## E39 result - label-cleaned C2 (run on the user's machine)

Dev 36,426 compounds, 476 positives; cross-active positives 152 (1511) and 187 (1511 or 2648). Evaluation 1 (dev out-of-fold, test = negatives + selective positives): selective-positive AUC BASE 0.747, D1 0.734, D2 0.740; D1 - BASE -0.013 [-0.042, +0.014], D2 - BASE -0.007 [-0.039, +0.021]. Descriptive: all positives BASE 0.805, D1 0.736, D2 0.725; cross-active positives 0.893, 0.738, 0.701 (the cleaned models rank cross-active compounds lower, as intended); patch-clamp-active selective (22): 0.677, 0.645, 0.769.
Evaluation 2 (G-C, 46 openers, 15 clusters): BASE 0.540, D1 0.441, D2 0.615; D1 - BASE -0.099 [-0.157, -0.016]; D2 - BASE +0.075 [+0.010, +0.148].
Verdict by the declared rule: D1 REJECT; D2 ACCEPT (G-C gain >= +0.02 with CI above 0; HTS selective AUC loss within 0.01). Confidence is low and the result is not adopted yet: D1 and D2 move in opposite directions on G-C although D2 removes a superset of D1's positives, which points to instability; D2's CI lower bound (+0.010) is close to zero before any correction for testing two variants; G-C is source-biased and removing HTS-typical compounds could change how ZINC decoys score without adding opener knowledge. Required before adoption (to be declared as E39b): a random-removal control (the same number of randomly chosen positives removed, repeated with several seeds); D2 is kept only if D2 - random-removal on G-C is >= +0.02 with CI above 0.


## E39b - random-removal controls for the label-cleaned C2, declared before the real run

Why: E39 accepted D2 on G-C (+0.075) while D1, which removes a subset of D2's positives, lost 0.099; the result may reflect removing training data of a certain kind, not removing cross-active positives. Script `label_cleaned_control.py`.
Controls (HistGradientBoosting, frozen C2 parameters, dev HTS only, 5 random draws each, seeds 2026-2030): R = remove the same number of positives as D2 (187) chosen at random from all dev positives; RT = remove random positives matched to D2 on the thiocarbonyl composition (the same number with and without a thiocarbonyl as D2 removes), which separates 'remove cross-active compounds' from 'remove the sulfur class'. BASE and D2 are refitted for the paired comparison.
Evaluation: G-C only (46 novel openers, 15 scaffold clusters, 2,420 decoys; no ChEMBL data seen by any model); AUC per variant; D2 minus the mean of each control's per-positive percentiles, paired cluster bootstrap over scaffold clusters (2,000 resamples).
Acceptance (all required): D2 - R >= +0.02 with 95 % CI above 0, D2 - RT >= +0.02 with CI above 0, and D2's G-C AUC above the largest AUC among the five draws of each control. Otherwise D2 is rejected and plain C2 stays the model (E39's ACCEPT is overturned). If D2 passes, it is still a computational result judged on a source-biased external set; no wet-lab validation.
Not done here: the HTS-side comparison (E39 already showed D2 - BASE -0.007 on selective positives).


## E39b result (random-removal control)
G-C AUC: BASE 0.540, D2 0.615. Random removal of 187 positives (R) gave 0.504-0.717 (mean 0.601); thiocarbonyl-matched random (RT) gave 0.505-0.596 (mean 0.543).
D2 - R = +0.015 [-0.025, +0.065], D2 not above every draw -> FAILS. D2 - RT = +0.072 [-0.012, +0.141], above every draw but CI includes 0 -> FAILS.
Pre-declared verdict: E39 ACCEPT overturned; plain C2 stays. Reading: draw-to-draw noise of G-C (about +/-0.1) is as large as the D2 effect, so G-C cannot detect label-cleaning gains of this size. RT hints that removing the thiocarbonyl class may matter, but this is not established (not a pre-declared test).


## E38b result (Enamine Ion Channel / CNS / Allosteric analogue searches)
Ion Channel (36,800): 74 analogues >=0.5 (74 already in HTS), shortlist 45 of 24 reference chemotypes. CNS (47,360): 76 analogues, shortlist 59 of 25 chemotypes. Allosteric (2,080): 1 analogue.
Only one shortlisted analogue derives from a patch-clamp-active (tier 1) reference: Z494443452 (CNS, sim 0.536 to cid 17266820), C2 score 0.108. All others derive from tier 2 references. Analogues are hypotheses; C2 is not independent evidence.


## E41 declaration (reference-selection change for analogue search; no model retraining)
Change: analog_search.py --refs e41. References = HTS positives that are W236L-ACTIVE, not active in 1511 or 2648, patch-clamp not inactive, no counted flag, no nuisance alert. E41 tier 1 = patch-clamp active, tier 2 = W236L-active only. Everything else (threshold 0.50, <=5 per chemotype, diversity 0.80, flag/alert exclusion) unchanged; output tagged *_e41.
Not a model fork, so no G-C test is needed. Success criteria (descriptive only, no efficacy claim): number of references, how many chemotypes, how many analogues, share of shortlist from tier-1 references. Analogues remain hypotheses.
Prediction: fewer references (~60), so fewer analogues than E38b (45/59), but a larger share from patch-clamp-supported references.


## E41 first run: prediction failed, cause found (amendment)
Result: 2 references (the 2 patch-clamp-active ones, one chemotype), 0 analogues in Ion Channel and Allosteric, 2 in CNS. Prediction of ~60 references was WRONG.
Cause: reports/chemotype_members.csv (E37) only holds tiers 1-2 with no counted flag (283 compounds). Among them only 20 are W236L-active (all tier 1 patch-clamp), and 18 of those 20 carry a nuisance alert. W236L-active compounds without patch clamp are tier 3 and were never in that file.
Amendment (made after seeing the failure, so flagged as such): E41 references are rebuilt from evidence_ranked_actives.csv (all tiers): W236L-active, not 1511/2648-active, patch-clamp not inactive, no counted flag. Primary = also no nuisance alert (--ref-alerts exclude, as originally declared). Sensitivity = nuisance alerts allowed on references (--ref-alerts allow); analogues must always be alert-free. The reference funnel is printed. Both runs are reported; neither is cherry-picked.


## E41 result (CNS library; Ion Channel / Allosteric E41 runs not done)
Reference funnel: W236L-active 82 -> not 1511/2648-active 67 -> patch-clamp not inactive and no counted flag 41 -> 25 of these carry a nuisance alert.
Primary (alert-free references): 16 references, 15 chemotypes (2 patch-clamp active); 2 analogues >=0.5 (both of one patch-clamp-active reference, cid 556143, a 2-aminopyridyl-thiazole), shortlist 2.
Sensitivity (alerts allowed): 41 references, 25 chemotypes (19 patch-clamp active); 3 analogues >=0.5, shortlist 3 (adds Z119815512 from patch-clamp reference 16014365).
Prediction (~60 references, more analogues than E38b) was wrong twice: references 16/41, analogues 2/3 vs 59 in E38b.
Reading: tighter, better-supported references find almost no >=0.5 neighbours in the Enamine CNS subset (drug-like, diverse). The three analogues have low C2 scores (0.08, 0.34, 0.14), fail the shown-not-counted BBB/DILI checks (DILI flagged) and are small fragment-like thiazole/thiadiazole amides; they are not leads. 25 of 41 well-supported references carry a nuisance alert, which suggests the alert patterns over-flag and need chemist review (open item). Conclusion: catalogue subsets are too small for this search; a larger space (REAL) would be needed. E41 is closed as a descriptive result, no efficacy claim.


## E42 declaration - BBB retrained on B3DB, judged on a fresh validation set (declared before any real run)
Why: BBB is a deciding property for an epilepsy drug, and the E27 model failed its ASD gate by one drug (22/26 vs 85 %). The 26 drugs have been looked at, so a retrained model must be judged on data the old model never saw.
Data: B3DB classification (theochem/B3DB on GitHub; 7,807 rows, 3,887 unique after connectivity-key de-duplication in the smoke test). Old model: BBB_Martins (E27).
Fresh set V: scaffold groups drawn at random (seed 2026) from B3DB compounds not in BBB_Martins until ~40 % of them are held out; every compound sharing a scaffold with V is removed from the new model's training set. Panel drugs (26 ASDs, CYP/P-gp/BCRP/hERG panel drugs) are removed from all training. V must hold >= 300 compounds with >= 100 of each class, else NOT USABLE.
Model: C2 settings, no tuning. Final model is fit on all non-panel B3DB compounds only after the verdict is fixed from V.
Gates (all must hold for ACCEPT): G1 scaffold-grouped 5-fold OOF AUC on the new training set >= 0.85; G2 AUC on V >= 0.85; G3 AUC(new) - AUC(old) on V >= +0.02 with paired scaffold-group bootstrap CI above 0; G4 sensitivity on V at p >= 0.5 >= 0.85 (a counted "p < 0.5" flag may remove at most 15 % of true BBB+).
Descriptive only: AUC by B3DB quality group, specificity, ASD-26 recall (old vs new), old-model numbers on the same V.
Consequence: ACCEPT only replaces the BBB predictor; counting it as a flag is a separate declared step (E43). Without ACCEPT BBB stays shown-not-counted.
Caveats declared now: B3DB merges many literature sources, labels near the logBB threshold are noisy, and V comes from the same pool as the training data (scaffold-disjoint, not source-disjoint), so a pass is evidence for chemistry-level generalisation within B3DB, not for our HTS chemotypes. Synthetic smoke test (1,500-row subsample, not a result): pipeline ran end to end and all four gates failed on the small subsample, which shows they can fail.
Not done here: P-gp substrate status (no public substrate set found yet), DILI and BCRP (cannot be repaired with current data; stay shown-not-counted).


## E42 result - BBB on B3DB: NOT ACCEPTED
V: 842 compounds (418 BBB+, 424 BBB-), 551 scaffold groups; new training set 2,678. Usable.
G1 scaffold-grouped CV AUC 0.892 PASS. G2 AUC on V 0.807 (gate 0.85) FAIL. G3 old model on the same V 0.744; new - old +0.063 [+0.036, +0.090] PASS. G4 sensitivity at p>=0.5 0.737 (gate 0.85) FAIL; specificity 0.684.
Descriptive: V AUC by B3DB quality group A 0.727, B 0.745, C 0.793, D 0.952. ASD-26 (seen in E27): new 23/26 (missed topiramate, zonisamide, perampanel), old 22/26.
Verdict (pre-declared): NOT ACCEPTED. The old model stays in place; BBB stays shown-not-counted. Gates are not moved.
Reading: the new model is clearly better than the old one on unseen compounds, but both are mediocre there. The scaffold-grouped CV (0.89) is optimistic against the fresh set (0.81): near-analogues across scaffold groups and noisy B3DB labels inflate it. A lower probability cut-off might fix G4, but choosing it on V would be tuning on the validation set, and V is now used; any such change needs new data.
Decision: no BBB flag is counted. BBB_b3db.joblib is saved but not installed. For the shortlist, BBB remains a shown caution and a chemist/CRO question (brain-penetration measurement for the final 20-30 compounds).


## E43 declaration - source-disjoint check for P-gp substrate, DILI and BCRP substrate filters (declared before any data are seen)
Script: external_filter_check.py. Train on one public source, judge on a different one; validation compounds that also occur in the training file are removed from validation. Usable only with >= 100 validation compounds and >= 30 per class. Gates: scaffold-grouped CV AUC on the training source >= gate AND AUC on the other source >= gate (PGPSUB 0.80, DILI2 0.75, BCRPSUB 0.75), bootstrap interval reported. PASS = usable as a SHOWN prediction only; counting is a separate declared step. FAIL = not used. Model: C2 settings, no tuning; panel drugs removed everywhere.
BBB note: --install in bbb_b3db.py only acts on ACCEPT, so with the E42 verdict it would have done nothing; BBB_b3db.joblib is saved, not installed. Pooling B3DB with BBB_Martins adds little (B3DB already merges many literature sets, Martins overlap removed by connectivity key); an ensemble of the two would be a new fork needing fresh data, none left.
Smoke test (B3DB split into two halves as pseudo-sources, not a result): pipeline ran end to end; CV 0.918 vs other-source 0.732 -> FAIL at gate 0.80, showing that the cross-source gap is real and the gate can fail.
Data not obtained by me (sandbox could not reach figshare, FDA or Hugging Face): P-gp substrate set (Levatic et al. 2013, figshare; also Broccatelli-type sets are INHIBITOR labels and must not be used), DILIrank (FDA; lists drug NAMES, SMILES must be looked up), no BCRP substrate set located.


## E43 amendment and first result - P-gp substrate (Levatic et al., J Med Chem 2013, SI Table S6)
Data: Table S6 extracted from the SI PDF with extract_s6.py (pdfplumber): 934 compounds (448 substrates, 486 non-substrates; 814 'training' and 120 'validation' in the paper's own split; 4 organometallic SMILES RDKit cannot parse, dropped). These are NCI-60 cytotoxic compounds identified by NSC code, labelled by a cell-line cytotoxicity screen, i.e. a different chemical domain from our drug-like HTS library.
No second independent source was found, so the paper's own train/validation split is used with the new flag --same-source (declared now, before the result): a pass is reported as SAME-SOURCE PASS, is weaker evidence, and can never be enough to count a flag.
Result (run in the sandbox on the extracted table; the user repeats it on the project machine): train 808, validation 119 (54 substrates). G1 CV AUC 0.953; G2 AUC on the paper's validation compounds 0.972 [0.943, 0.994]; both above the 0.80 gate -> SAME-SOURCE PASS.
Reading: the model learns the paper's labels very well inside its own domain. That says nothing yet about drug-like compounds: the NCI-60 set is dominated by cations, natural products and cytotoxic scaffolds, and the AUC is probably inflated by chemistry that separates the two classes trivially (cationic dyes and large natural products are substrates). Required before any use: an applicability check (max Tanimoto of our HTS positives and the 26 ASDs to this set; the E27/E28 'far from training' rule) and the known-drug panel (verapamil, loperamide, quinidine, colchicine, fexofenadine, talinolol, domperidone vs caffeine, antipyrine, theophylline, propranolol) as a descriptive check. Not wired into predict_safety.py; shown only, not counted.


## E43 follow-up: applicability of PGPSUB (script pgp_applicability.py; rules declared in its header before the run)
Known-drug panel (never in training; sandbox run with the same data and model): substrates called (p>=0.5) 2/7 (verapamil 0.58, colchicine 0.95; missed loperamide 0.00, quinidine 0.00, fexofenadine 0.01, talinolol 0.39, domperidone 0.04); non-substrates called 0/4. Panel too small for a claim (n=11 < 15), reported as counts. Max Tanimoto of panel drugs to the training set mostly 0.21-0.37 (colchicine 0.84).
26 anti-seizure drugs: median max Tanimoto 0.26; 0/26 called substrate (retigabine 0.48 highest).
Reading: the 0.97 same-source AUC does not transfer to drug-like compounds; the model misses most classic drug substrates because it learned NCI-60 chemistry. Conclusion (provisional until the HTS-positive line is run on the project machine): PGPSUB is out of domain, not used as a filter, not wired into predict_safety.py. P-gp substrate status stays unrepaired; the inhibitor-model P-gp flag remains the counted one, with the known caveat that it predicts inhibitors.


## E43 result - P-gp substrate model: OUT OF DOMAIN (confirmed on the project machine)
Panel and ASD numbers reproduced exactly. Our 793 HTS positives: median max Tanimoto to the PGPSUB training set 0.27, 93 % below 0.40; only 18 (2 %) called substrate.
Declared reading: OUT OF DOMAIN, PGPSUB is not used as a filter and is not wired into predict_safety.py. The same-source AUC of 0.97 does not transfer. P-gp substrate status stays unrepaired; the counted P-gp flag remains the inhibitor-model flag with its known caveat.
Status of the safety-filter work (E27-E43): BBB retrained (better than the old model, still fails its gates, shown only); P-gp substrate tried (out of domain); DILI and BCRP cannot be repaired with available public data (no second source / no substrate set located). Final shortlist must state these limits; brain penetration, efflux and liver safety are CRO questions.


