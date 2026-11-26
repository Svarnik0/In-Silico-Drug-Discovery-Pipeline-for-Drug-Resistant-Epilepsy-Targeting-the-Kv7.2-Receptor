# Log extract: 02_data_sources_and_decoys

E44-E53: ChEMBL/BindingDB diagnostics, decoy variants, negatives, Icagen ZINC

Sections copied verbatim from docs\experiment_log.md (the full log stays the authoritative record). Line numbers refer to the full log as of 2026-11-25.

Contents:
- line 579: E44 declaration - audit of the nuisance-alert patterns against measured data (declared before the real run; descriptive, changes nothing by itself)
- line 585: E44 result - alert audit (run on the user's machine)
- line 592: E45 declaration - is the sulfonylpyrimidine carboxamide series real SAR? (declared before the real run)
- line 596: E45 result - sulfonylpyrimidine carboxamide series (run on the user's machine; descriptive)
- line 604: E45 addendum - the inactive sulfonyl members
- line 607: E46 declaration - catalogue substructure search for the series (declared before the real run; descriptive)
- line 611: E46 result - catalogue substructure search (run on the user's machine; descriptive)
- line 624: E47 declaration - learning curve on the number of HTS negatives (declared before the real run)
- line 629: E48 declaration - G-C with unused-MLSMR decoys (declared before the real run; no model change)
- line 635: E47 result - learning curve on the number of HTS negatives (run on the user's machine)
- line 641: E48 result - G-C with random unused-MLSMR decoys (run on the user's machine)
- line 647: E49 declaration (post hoc, after the E48 result) - property-matched MLSMR decoys and a re-read of the E47 trend
- line 650: E49 first run: matching check FAILED (no verdict) and amendment
- line 654: E50 declaration - G-B (failed-confirmation primary hits) as hard negatives (declared before the real run; item 2 of the dataset-improvement list)
- line 660: E50 note (numbering) and E49 result - matched decoys (run on the user's machine)
- line 666: E51 declaration - acceptance test of negative subsampling (declared before the real run)
- line 670: E51 result - negative subsampling acceptance test (run on the user's machine): REJECTED
- line 676: E50 result - G-B (failed-confirmation primary hits) as hard negatives (run on the user's machine): REJECTED
- line 702: E52 declaration - what is new in the BindingDB extract (declared before the run; descriptive)
- line 711: E52 result - BindingDB KCNQ extract, first worklist (run on the user's machine; descriptive, unverified)
- line 723: E53 result: verification spot check (AI model, 39 rows), gate applied as declared
- line 732: E53b: structure check for the two Icagen patents (declared before run: "pass if every sampled row's BindingDB SMILES equals the OPSIN structure of the
- line 738: E53b result (redo CSV from the AI model) and E53c declaration
- line 746: E53c result
- line 751: E53d declaration (evaluation on the Icagen positives; declared before it is built or run)
- line 756: E53d script
- line 759: E53d result (run as declared; sanity line matched: 80 positives, 8 series)
- line 767: E53e declaration (same 80 Icagen positives vs the ZINC decoys of G-C; declared before the run)
- line 772: E53e result: NO VERDICT (validity check failed, as declared)
- line 968: E44 - ChEMBL troubleshooting, declared before any run
- line 978: E44 D3 audit (first output; the run stopped at a pandas error before D1/D2, fixed: boolean mask wrapped in numpy arrays)
- line 987: E44 D3 audit, second output (the run stopped again before D1/D2: pd.factorize needs a Series; fixed)
- line 991: E44 first run (chembl_diag.py) - result and amendment E44b (declared AFTER seeing this output)
- line 1002: E44b first output: G-C not reproduced yet (near miss) and assay lookup (D3, descriptive)
- line 1012: E44b result: D1b and D2b (chembl_diag2.py, patched run)

---

## E44 declaration - audit of the nuisance-alert patterns against measured data (declared before the real run; descriptive, changes nothing by itself)
Why: E41 showed 25 of 41 well-supported references and 18 of 20 patch-clamp-active tier-1 members carry a nuisance alert, so the crude SMARTS (E37) decide which references are used.
Script alert_audit.py: for the 793 HTS positives, per alert compare carriers vs non-carriers on cross-activity (1511 or 2648), W236L-active share and patch-clamp-active share. Fisher exact test, Bonferroni over the alerts tested; < 10 carriers = too few to judge. SUPPORTED = higher cross-active rate in carriers with corrected p < 0.05; otherwise UNSUPPORTED (prior-only, over-flagging risk). Also lists the patch-clamp-active positives with their alerts and 3 example structures per alert for chemist review.
Consequence rule (declared now): an UNSUPPORTED alert is no longer used by itself to remove a reference in analogue searches; SUPPORTED alerts stay. Applying that is a new declared run (E45), not part of this script.
Smoke test on random labels (not a result): runs end to end; on random data no alert is SUPPORTED, as expected.


## E44 result - alert audit (run on the user's machine)
793 positives, 194 with >= 1 alert, baseline cross-active rate 0.362. No alert is SUPPORTED (higher cross-active rate, corrected p < 0.05). michael_acceptor 56 carriers (cross 0.32), phenol_chelator 43 (0.44), acyl_hydrazone 31 (0.39), nitro_aromatic 27 (0.30), fused_aromatic_3plus 19 (0.47), schiff_base 15 (0.60, p_bonf 0.49), alkyl_halide 12 (0.33): all UNSUPPORTED. dicarbonyl_13, thioester, phenazine_acridine: too few.
sulfonyl_azine_SNAr: 18 carriers, cross-active 0 % (others 37 %), p_bonf 0.0026 (carriers have a LOWER cross rate); 17 of 18 W236L-active, 13 of 18 patch-clamp-active. All are 2-(arylmethylsulfonyl)-5-chloropyrimidine-4-carboxamides of 5-substituted 2-amino-1,3,4-thiadiazoles. 21 of the 33 patch-clamp-active positives carry an alert, 13 of them this one series.
Corrections to earlier work (mine): (1) the E37 alert rule removed this series, the best direct-evidence chemotype in the data, from the references and shortlist; the 'reactive' prior was applied without data. (2) The 33 patch-clamp-active positives are not 33 independent pieces of evidence: 13 are one series. (3) michael_acceptor also matches dihydropyrimidinones (vinylogous carbamates), e.g. cid 2854424 (patch-clamp active): a false positive.
Rule applied (declared in E44): unsupported alerts no longer remove a reference by themselves. The sulfonyl_azine_SNAr alert is a genuine reactivity concern (2-sulfonylpyrimidines are cysteine-reactive SNAr electrophiles), so it stays as a SHOWN caution on the compounds but is not a removal reason.
Caveat: the possible link between cysteine-modifying agents and KCNQ activation (N-ethylmaleimide is reported to enhance Kv7 currents) is from memory and must be verified before it is cited.


## E45 declaration - is the sulfonylpyrimidine carboxamide series real SAR? (declared before the real run)
Script series_sar.py: SMARTS groups A sulfonyl (warhead), B thioether (same scaffold, not reactive), C other 2-substituted, D sulfonylpyrimidine without carboxamide, E aminothiadiazole amide; per group n, HTS-active rate vs base rate (Fisher), cross-active share and W236L / patch-clamp status of actives; lists inactive group-A members.
Declared reading: A enriched and B not = consistent with a covalent mechanism, reported as 'reactive but evidence-supported' (not dropped, not called a lead). A and B both enriched = scaffold matters. A with many inactive members = the series is only as good as its hit rate. Descriptive; no model, no tuning; the locked set is not used for any claim.


## E45 result - sulfonylpyrimidine carboxamide series (run on the user's machine; descriptive)
Library 60,709, 793 HTS-active, base rate 1.31 %.
A sulfonyl pyrimidine carboxamide: 28 compounds, 18 active (64 %, 49x, p 1e-27), 0 cross-active, 17 W236L-active, 13 patch-clamp-active.
B thioether twin (same scaffold, no leaving group): 6 compounds, 0 active. C other 2-substituted pyrimidine carboxamides: 17 compounds, 0 active. D sulfonylpyrimidine without carboxamide: 36, 18 active.
Partner side: A with the aminothiadiazole amide 17/17 active; A without it 1/11 active. E aminothiadiazole amide alone: 685 compounds, 18 active (2.6 %).
Reading (pre-declared rule): the sulfonyl group is necessary (thioether 0/6, other 2-substituents 0/17) AND the aminothiadiazole amide is necessary (17/17 vs 1/11). A generic reactive-compound artefact would not need the thiadiazole amide, so this looks like specific recognition plus reactivity, or a very selective chemotype, not random electrophile flux. 'Reactive but evidence-supported': kept, not dropped, not called a lead. Not established: the mechanism (covalent or not), the target site (17/18 are W236L-active, so not the retigabine pocket), activity in native KCNQ2/3 (the HTS is homomeric KCNQ2), liver/reactivity safety (a 2-sulfonylpyrimidine is a cysteine-reactive electrophile; PubChem promiscuity of the members has not been checked).
Caveat: all members are one commercial combinatorial series, so the 17/17 is one SAR series, not 17 independent findings. Bug fixed in series_sar.py (column name) after the first run crashed at the output step; the counts above were printed before the crash.


## E45 addendum - the inactive sulfonyl members
The 10 listed inactive group-A members (11 without the thiadiazole amide, 1 of which is active) are anilides and a benzylamide carrying methyl-, ethyl- or benzylsulfonyl pyrimidines. The same electrophile with other amide partners is inactive, including the methylsulfonyl compounds (the most reactive leaving group). This argues against generic thiol reactivity as the explanation and for a partner-dependent effect. Still one commercial series.


## E46 declaration - catalogue substructure search for the series (declared before the real run; descriptive)
Script series_catalog_search.py. Groups: S1 exact series (sulfonylpyrimidine carboxamide of an aminothiadiazole), S2 thiadiazole amide of a 2-substituted pyrimidine-4-carboxylic acid without the sulfonyl (negative-control direction), S3 warhead with other amides (E45: 1/11 active), S4 other 2-sulfonyl azines in molecules that also carry a thiadiazole amide (new-chemistry hypotheses). Reports counts per library, similarity to the 18 HTS-active series members, and the matched-pair candidates (S1 with S2/S3 partners). Hits are hypotheses; C2 is not used.
Test-design note (not yet a plan): a CRO panel built from S1 compounds plus S2/S3 matched controls would test the SAR hypothesis directly. To be declared with pass criteria before any order.


## E46 result - catalogue substructure search (run on the user's machine; descriptive)
Libraries: HLL catalogue 100,160, Ion Channel 36,800, CNS 47,360, Allosteric 2,080.
S1 (exact series): 0 compounds in all four. S3 (warhead with other amide): 0. S2 (thiadiazole amide of a 2-substituted pyrimidine, no sulfonyl): 4, all in the HLL catalogue, all 2-alkylthio/benzylthio-5-chloropyrimidine-4-carboxamides of 5-alkyl-2-amino-1,3,4-thiadiazoles (Z57907213, Z1213673850, Z1213673826, Z1213678573; similarity 0.52-0.58 to the active series). These are the thioether twins of the active sulfones.
S4: 7 compounds in HLL (2 in Ion Channel overlap), all 5-(alkyl/benzylsulfonyl)-1,3,4-thiadiazol-2-yl amides (Z1213679282, Z1213679272, Z1213679262, Z1213679270, Z1213700122, Z1213700019, Z1213700018; similarity 0.32-0.49). The sulfone sits on the thiadiazole ring, not on a pyrimidine, so they are a different electrophile and geometry. 2-Sulfonyl-1,3,4-thiadiazoles are, from memory (to be verified), strongly thiol-reactive; treat as high reactivity risk and as a test of 'electrophile plus thiadiazole amide', not as analogues.
Reading: the active series is NOT purchasable from these catalogues. What is purchasable are the inactive-type thioether twins (S2). Routes to the actives: (a) Enamine REAL space search (cannot be run from here), (b) the original MLSMR vendor of cids 16014xxx (PubChem substance depositor), (c) a CRO oxidises the S2 thioethers to the sulfones (a standard transformation; chemist to confirm) which would give matched pairs from purchasable material.


## E47 declaration - learning curve on the number of HTS negatives (declared before the real run)
Script learning_curve_negatives.py. Question: does C2 still improve as training negatives grow, i.e. is it worth downloading the unused ~244k inactives? Dev only; training negatives at 25 %, 50 % (3 draws each) and 100 %; positives never subsampled; test folds keep all negatives; 5 grouped dev folds OOF AUC plus G-C.
Reading rule: gain = AUC(100 %) - mean AUC(50 %) on dev OOF; >= +0.010 still climbing (a declared fork E48 to use the remaining negatives would be justified), 0.005-0.010 marginal, < 0.005 flat (stop). G-C is reported only (noise about +/-0.1). Smoke test on synthetic labels (not a result): ran end to end; random data gave noisy AUCs around 0.52-0.56.
Idea for E48 if justified (not declared): hard negatives, i.e. only the unused inactives that are close analogues (Tanimoto >= 0.5) of a positive, because SAR contrast (E45: thioether twins inactive) is where extra negatives carry information.


## E48 declaration - G-C with unused-MLSMR decoys (declared before the real run; no model change)
Why: G-C's ZINC decoys scored below MLSMR inactives in an earlier test (0.451), so part of the G-C AUC may reflect ChEMBL-like versus ZINC-like chemistry.
Step 1 fetch_unused_inactives.py: random 5,000 AID 2239 primary inactives never used (not in hts_split, hts_excluded, pubchem_hts_compounds); SMILES from PubChem; frozen files untouched; the sample may contain a few false negatives (primary-screen hit rate 0.54 %).
Step 2 gc_v2_decoys.py: C2 (dev-trained, C2 settings) and B0 (8-property logistic baseline) scored on G-C positives against ZINC (Z) and unused-MLSMR (M) decoys; paired cluster-bootstrap CIs for C2(M) - C2(Z), C2 - B0 on M, C2 - B0 on Z. Rule: |C2(M) - C2(Z)| >= 0.05 with CI excluding 0 -> ZINC biases G-C and the M AUC becomes the primary novelty metric (G-C2); B0(Z) >= 0.60 with B0(M) within 0.05 of 0.5 -> the ZINC set rewards library style. M needs >= 2,000 valid compounds.
Order of work: step 1 needs only the network and can run while learning_curve_negatives.py (E47) uses the CPU; step 2 after E47 finishes. Smoke test on synthetic data (not a result): ran end to end.


## E47 result - learning curve on the number of HTS negatives (run on the user's machine)
Dev 36,426 rows (476 positives, 35,950 negatives). Dev OOF AUC: 25 % negatives 0.8342 (draws 0.8375, 0.8317, 0.8334; SD 0.0030), 50 % 0.8275 (0.8305, 0.8254, 0.8266; SD 0.0027), 100 % 0.8354 (one draw). G-C AUC: 25 % 0.618 (0.638, 0.622, 0.594), 50 % 0.553 (0.554, 0.577, 0.528), 100 % 0.540.
Declared gain (50 % -> 100 %) = +0.0079: by the declared rule 'marginal, the full set would add little; optional'. Reading: the curve is not monotone (25 % = 0.8342 vs 100 % = 0.8354, a difference of +0.001, inside the draw-to-draw SD of about 0.003), so more negatives do not improve dev AUC. The ~244k unused inactives are NOT worth downloading for C2. Decision: not downloaded.
Unexpected, descriptive only: G-C AUC FALLS as negatives are added (0.618 -> 0.553 -> 0.540); the three 25 % draws (0.594-0.638) all lie above the three 50 % draws (0.528-0.577) and the single 100 % value. Possible reasons (not tested): fewer MLSMR-style negatives make the model rely less on 'looks like our library'; or chance (G-C has 46 positives, 15 clusters); or the ZINC-decoy bias that E48 checks. This is a hypothesis, not a result; a counted fork if followed up.
Follow-up is conditional on E48: if the ZINC decoys do not bias G-C, a declared negative-subsampling test (fractions 5/10/25 %, 5 draws each, paired cluster bootstrap against plain C2, gain >= +0.02 with CI > 0 and dev OOF not worse than -0.01) would be justified; if they do, the trend must be re-read on the MLSMR-decoy G-C2 first.


## E48 result - G-C with random unused-MLSMR decoys (run on the user's machine)
5,000 unused AID 2239 inactives fetched (303,956 inactives; 61,644 already in our files; 243,956 unused). G-C: 46 positives, 15 clusters; ZINC decoys 2,420; MLSMR decoys 5,000.
Property means (heavy atoms / logP / TPSA): positives 28.7 / 4.02 / 62; ZINC 25.2 / 4.04 / 57; MLSMR-unused 25.0 / 2.93 / 75.
AUC: C2 vs ZINC 0.540, vs MLSMR 0.736; B0 (8-property baseline) vs ZINC 0.406, vs MLSMR 0.679. C2(M) - C2(Z) +0.196 [+0.131, +0.245]; C2 - B0 on M +0.057 [+0.005, +0.089]; on Z +0.133 [+0.057, +0.176].
The declared rule fired ('ZINC decoys bias G-C, M becomes the primary metric'). I WITHDRAW that reading: the ZINC decoys are property-matched to the positives (logP 4.04 vs 4.02; B0 below 0.5), whereas the random MLSMR decoys differ in logP and TPSA, and B0 alone reaches 0.679 on them. The 0.736 is therefore mostly size/polarity and library style, and C2 adds only +0.057 over properties there (lower CI barely above 0). The E48 rule treated 'different from ZINC' as 'ZINC is biased', which the data do not support. G-C (ZINC) stays the primary novelty metric. Lesson recorded: a decoy set must be property-matched before its AUC means anything.


## E49 declaration (post hoc, after the E48 result) - property-matched MLSMR decoys and a re-read of the E47 trend
Script gc_v3_matched.py: each G-C positive gets its 50 nearest unused-MLSMR inactives in z-scored property space (8 properties, no decoy reused) = G-C3. Matching check: B0 AUC on matched decoys <= 0.58, else no verdict. C2_100 and C2_25 (25 % of negatives, 5 draws) scored on G-C3 and on ZINC; paired cluster-bootstrap CIs for C2_100 - B0 and C2_25 - C2_100. The E47 trend is 'reproduced' only if C2_25 - C2_100 >= +0.02 with CI > 0 on BOTH decoy sets; then (and only then) an acceptance test (E50) is justified. Nothing is accepted here. Smoke test on synthetic data (not a result): ran end to end (the matching check cannot pass on a 258-compound pool, as expected).


## E49 first run: matching check FAILED (no verdict) and amendment
Pool of 5,000 unused inactives, 50 per positive (2,300 decoys): property means positives / matched / ZINC / random pool: heavy atoms 28.7 / 26.7 / 25.2 / 25.0; logP 4.02 / 3.56 / 4.04 / 2.93; TPSA 61.8 / 68.8 / 57.0 / 74.5. B0 AUC on the matched set 0.617 (declared limit 0.58): matching inadequate, the script stopped with no verdict, as declared. Cause: the random inactive pool has few high-logP compounds, so the positives cannot be matched on logP.
Amendment (procedural, made after seeing the failure; the 0.58 limit is NOT moved): enlarge the pool with the locked-split negatives (about 24,000 AID 2239 inactives never seen by dev-trained models; no download) and match hardest-to-match positives first. If the check still fails, the finding is that MLSMR-style negatives cannot be property-matched to the ChEMBL openers and the E47 trend cannot be re-read on them; E47 then stays an unexplained observation and no subsampling fork is run.


## E50 declaration - G-B (failed-confirmation primary hits) as hard negatives (declared before the real run; item 2 of the dataset-improvement list)
Item 3 of that list (more HTS negatives) is closed by E47: not worth downloading. Item 2 (HTS positive labels): label cleaning by cross-activity failed (E39/E39b: D2 +0.075 on G-C but not above random removal; selective-positive AUC fell), so the remaining untried use of HTS information is the 384 compounds that were primary hits but failed confirmation (G-B, currently excluded).
Script gb_hard_negatives.py. BASE (plain C2) vs GB (C2 plus the other folds' G-B rows labelled 0). G-B rows are assigned to the 5 dev folds by scaffold. Metrics, out-of-fold pooled: dev AUC; artefact discrimination (dev positives vs held-out G-B, the metric this idea targets); G-C (guard only, noisy). Paired bootstrap CIs.
Acceptance (all required): (a) GB - BASE artefact discrimination >= +0.03 with CI above 0; (b) dev AUC not worse by more than 0.01; (c) G-C not worse by more than 0.03. ACCEPT = candidate for a fresh test only. One new fork. Smoke test on synthetic data (not a result): ran end to end, the verdict logic can reject.
Caveat declared now: G-B compounds failed a single confirmatory flux assay, so some are real but weak openers; labelling them 0 adds label noise as well as signal.


## E50 note (numbering) and E49 result - matched decoys (run on the user's machine)
Numbering: the subsampling acceptance test is E51 (E50 is the G-B hard-negative test above).
E49 (enlarged pool: 5,000 unused + 23,966 locked-split negatives = 28,965 unique; 50 matched decoys per positive, 2,300): property means positives / matched / ZINC / random pool: logP 4.02 / 3.78 / 4.04 / 2.97, TPSA 61.8 / 66.4 / 57.0 / 75.5, heavy atoms 28.7 / 27.6 / 25.2 / 25.5. Matching check B0 AUC on matched 0.557 (limit 0.58) PASSED; on ZINC 0.406.
G-C AUC: C2_100 ZINC 0.540, matched (G-C3) 0.634; C2_25 (mean score of five 25 % models) ZINC 0.609, G-C3 0.676; B0 0.406 / 0.557. C2_100 - B0: ZINC +0.133 [+0.063, +0.177], G-C3 +0.078 [+0.015, +0.110]. C2_25 - C2_100: ZINC +0.069 [+0.033, +0.107], G-C3 +0.042 [+0.006, +0.080].
Declared reading: E47 trend REPRODUCED on both decoy sets. Caveats (declared before E51): the C2_25 score is an ENSEMBLE of five models, so it mixes subsampling with ensembling; G-C and G-C3 share the same 46 positives (and the same 15 clusters), so this is not an independent confirmation; the idea arose from looking at G-C (a forking-paths risk, as with E39 D2). Not adopted.


## E51 declaration - acceptance test of negative subsampling (declared before the real run)
Script negative_subsampling_test.py. Variants BASE (100 %), S25 (25 % negatives, 5 draws, each ONE model = the candidate), S10 (10 %, 3 draws, descriptive), E25 (ensemble of the five S25 models, descriptive). Metrics: dev OOF AUC, dev OOF NOVEL-STRATUM AUC (positives with max Tanimoto < 0.3 to the training-fold positives; independent of G-C, 476-positive data), G-C (ZINC), G-C3 (matched).
Acceptance for S25 (mean over draws) - BASE, all required: novel-stratum AUC >= +0.02 with paired dev-cluster bootstrap CI above 0; dev AUC not worse by more than 0.01; G-C and G-C3 each >= +0.02 with CI above 0. ACCEPT = candidate to be re-tested on NEW G-C positives (item 1 of the dataset list), not adopted. Otherwise plain C2 stays. Counted as a fork family (S25, S10, E25). Smoke test on synthetic data: ran end to end and rejects.


## E51 result - negative subsampling acceptance test (run on the user's machine): REJECTED
Dev 36,426 rows, 476 positives; novel stratum 160 positives. Means over draws (dev AUC / novel-stratum AUC / G-C / G-C3): BASE 0.8354 / 0.7487 / 0.540 / 0.634; S25 (5 single models) 0.8377 / 0.7287 / 0.608 / 0.674; S10 (3 models) 0.8347 / 0.7316 / 0.585 / 0.655; E25 (ensemble of the five S25) 0.8458 / 0.7398 / 0.609 / 0.676.
S25 - BASE: novel stratum -0.0197 [-0.0407, +0.0014]; dev AUC +0.0025 [-0.0103, +0.0173]; G-C +0.069 [+0.033, +0.109]; G-C3 +0.039 [+0.002, +0.078]. Ensemble effect (E25 - mean S25): G-C +0.001, G-C3 +0.002, novel stratum +0.0111.
Verdict (pre-declared): a_novel FAIL, b_dev PASS, c_gc PASS, c_gc3 PASS -> REJECT, plain C2 stays.
Reading: (1) the G-C gain is real for those 46 positives and is a subsampling effect, not an ensembling effect (ensemble adds +0.001). (2) It does not carry over to the 160 HTS novel-stratum positives, where it is slightly worse (-0.020, CI touches 0). (3) The most consistent explanation (untested): fewer MLSMR-style negatives make the model less strongly 'MLSMR-like = negative', which lifts out-of-library (ChEMBL) compounds in G-C but gives nothing for new chemistry inside the HTS library. If so, subsampling could matter for scoring NON-MLSMR vendor libraries (Enamine), but that needs new positives from non-MLSMR chemistry to test, which is item 1 of the dataset list (new G-C positives from patents/literature). Not adopted; E47-E51 count as one fork family (BASE, S25, S10, E25 plus the learning curve).


## E50 result - G-B (failed-confirmation primary hits) as hard negatives (run on the user's machine): REJECTED
Dev 36,426 rows (476 positives); G-B 384 compounds in 301 scaffolds. BASE vs GB (dev AUC / positives vs held-out G-B / G-C): BASE 0.8354 / 0.6265 / 0.540; GB 0.8224 / 0.6061 / 0.482.
GB - BASE: artefact discrimination -0.0202 [-0.0390, -0.0013]; dev AUC -0.0130 [-0.0248, -0.0010]; G-C -0.057 (point). All three declared gates failed -> REJECT, plain C2 stays.
Reading: labelling failed-confirmation hits as negatives made C2 worse on exactly the metric it targeted (CI excludes 0), and also on dev AUC. Consistent with the declared caveat: many of these compounds are probably weak real openers, so the label adds noise. Not tried (and not declared): soft weights for these rows.
Status of the model-side fork family (E33, E34/E35, E39/E39b, E47-E51): every variant rejected on a fair test; plain C2 stays. The repeat runs of negative_subsampling_test.py and gc_v3_matched.py pasted on 2026-11-16 reproduce the E51 and E49 results exactly.


## E52 declaration - what is new in the BindingDB extract (declared before the run; descriptive)
Script bindingdb_worklist.py. Per patent: rows, compounds, EC50 <= 10 uM (candidate positives), EC50 > 30 uM or '>' qualifier with value >= 30 uM (candidate inactives), and NEW candidate positives = not in our ChEMBL Kv7 benchmark (connectivity key, all classes) AND novel against the HTS positives (max Morgan-r2 Tanimoto < 0.40 and Murcko scaffold absent from the HTS set). Independent series = Butina clusters at Tanimoto >= 0.50 (Morgan r2, 2048 bits) of the new candidate positives; Murcko scaffold counts reported beside it. Species and KCNQ2-vs-KCNQ2/3 are not separated in the first pass (columns printed). BindingDB values are NOT verified data: a sample must be checked against the cited patent before use.
Acceptance tiers (adopted from the external harvest's preregistered table, which matches ours; fixed now, before any cluster count; unit = independent series, patent continuations and national phases of one priority family count once): 2-5 series = descriptive new-series check (C2 vs matched decoys); 6-9 = intermediate exploratory, no stronger claim; 10-20 = modest independent second test, wide intervals; 21-29 = expanded exploratory, not a G-C replacement; >= 30 = candidate replacement for G-C. Accepted compounds and a held/rejected log are kept separately.
Amendment to the harvest brief (declared before any compound-level data are used): accepted assay types are patch clamp, thallium flux and rubidium flux, recorded in an assay column; all results are reported with and without the rubidium-flux rows (sensitivity). Reason: the HTS itself is a flux assay and excluding Rb flux (e.g. Xenon WO2025038933, 12 examples) is an arbitrary line; the assay column keeps it visible.


## E52 result - BindingDB KCNQ extract, first worklist (run on the user's machine; descriptive, unverified)
561 rows (all Homo sapiens). Target names: KQT member 2/3 384 (+ 14 duplicated-name and 43 'KCNQ2(Kv7.2)/KCNQ3(Kv7.3)' rows), KQT member 2 111, KQT member 3/5 9. Reference sets: 502 ChEMBL Kv7 compounds, 793 HTS positives.
Per source (rows / compounds / EC50 <= 10 uM / > 30 uM / already in our ChEMBL set / NEW positives / Murcko scaffolds / clusters at 0.5): US20240101531 Xenon 427 / 419 / 210 / 13 / 0 / 210 / 110 / 12; US20240336571 Icagen 53 / 49 / 49 / 0 / 0 / 49 / 22 / 6; US20240316020 Icagen 50 / 31 / 31 / 8 / 0 / 31 / 16 / 2; US11365181 Zhimeng 17 / 17 / 15 / 1 / 17 / 0 / 0 / 0; US20240366536 BSense 14 / 14 / 0 / 0 / 0 / 0 / 0 / 0.
Funnel: 530 compound-source pairs; 339 with a numeric EC50; 305 <= 10 uM; 15 already in our ChEMBL set; 290 novel against the HTS; NEW candidate positives 290, Murcko scaffolds 148, independent series (Butina 0.5) 20, candidate inactives (> 30 uM) 22.
Reading, with caveats: (1) By the declared tiers 20 series = the top of '10-20, modest independent second test', but the 20 come from THREE source families (Xenon 12 clusters = 72 % of the new positives; the two Icagen patents 8, possibly one priority family), so the honest claim is 'a second test from three companies, one of which dominates', not 20 independent programmes. (2) Nothing is verified: assay type (patch clamp vs flux) is unknown for every source in this extract; the extract does not carry it. (3) 9 rows are KCNQ3/5 only and the first script version did not drop them (fixed below; counts will change slightly). (4) BSense: BindingDB stored its potencies as IC50 (14 rows), so the EC50 column is empty; the patent text calls them EC50 for Kv7.2/3 activation; held until checked. (5) Zhimeng US11365181: all 17 compounds are already in our ChEMBL set, so my earlier statement that ChEMBL curates patents 'late or never' is wrong for at least this patent; no new positives from it. (6) Repeated measurements: 561 rows are 530 compound-source pairs.


## E53 result: verification spot check (AI model, 39 rows), gate applied as declared
Strict reading of the declared gate: every row has structure_matches = "partial" (the checker states it matched name/example but did not complete an atom-by-atom comparison against the patent drawing). "Partial" is not "yes", so no source PASSES. Gate not moved.
- Icagen US20240336571 (10/10) and US20240316020 (10/10): value matches, SyncroPatch 384 patch clamp, CHO human Kv7.2, openers, Table 1 EC50 printed. Fails ONLY on the structure criterion (not completed). Counts as ONE priority family each (2021-12-22 and 2021-11-19), so TWO families, not one.
- Xenon US20240101531 (13 rows, 72 % of candidates): HELD. EC50 not located in patent text, assay is a flux dye (IPG-2 AM, not patch clamp / Tl / Rb), cell line not found, direction unclear. BindingDB 5.50 uM not confirmed.
- BSense US20240366536 (5 IC50-only rows): HELD. In 4 of 5 rows the BindingDB value equals the TRPV1 IC50 column, not the Kv7.2/7.3 column (the Kv7 value differs: 7, 2.2, 12, 1.5 uM). BindingDB mis-assigned the target; BindingDB values for this patent are not trustworthy.
- Zhimeng US11365181 (1 inactive, >100 uM, FluxOR Tl flux CHO-KCNQ2): value matches; no positives to gate.
Consequence: nothing enters G-C yet. Lesson recorded: BindingDB values can be wrong (BSense), so every source needs a check against the patent table, and the checking brief must require an explicit atom-level structure verdict (yes/no), not "partial".
Next (not yet run): structure check for the two Icagen patents done by us (name to structure with OPSIN, compare with BindingDB SMILES) or by a re-briefed AI model.


## E53b: structure check for the two Icagen patents (declared before run: "pass if every sampled row's BindingDB SMILES equals the OPSIN structure of the BindingDB/patent compound name, as InChIKey")
Method: py2opsin (OPSIN) converted the BindingDB ligand name of the 20 Icagen rows (10 per patent) to a structure; compared by full InChIKey (stereo included) with the BindingDB SMILES. Whitespace inside names was removed first.
Result: 20/20 identical (19 directly; 1 row, US20240336571-26, had a typo in the name, a missing opening bracket, repaired by hand and then identical). Caveats: (a) the names are BindingDB's, so this proves the stored SMILES matches the stored name, not the patent drawing; the link to the patent is the AI model's statement that name and example number agree; (b) the sample is 10 rows per patent.
Reading: structure criterion for the two Icagen patents is met as a two-step chain (patent name = BindingDB name by the AI check, name = SMILES by OPSIN). Both patents now PASS the E53 gate (value 10/10, patch clamp, opener, structure 10/10 on the chain), flagged "chain not direct". Xenon and BSense stay HELD. TWO source families behind any G-C addition (Icagen 2021-11-19 and 2021-12-22 priorities), which is below the 3-family level wanted for any statement above exploratory; this is reported with every later result.
Re-briefing for the AI model (verification_rebrief.md) covers Xenon, BSense and a direct name comparison for 10 Icagen rows.


## E53b result (redo CSV from the AI model) and E53c declaration
- Icagen US20240316020 and US20240336571: patent names quoted verbatim for 5 rows each, 10/10 "yes" against the BindingDB names (direct check). Together with value 10/10 + 10/10, patch clamp, CHO human Kv7.2, opener, and OPSIN 20/20: both PASS the E53 gate. (One BindingDB name has a bracket typo; the SMILES is right.)
- Xenon US20240101531: HELD and EXCLUDED. The patent has no Kv7 potency table (Table 1 = structures and names only; [0991]-[0993] generic assay discussion). BindingDB's 5.5 uM / >30 uM values cannot be traced to the patent. 72 % of the candidate positives and its 3 sampled inactives are removed.
- BSense US20240366536: HELD and EXCLUDED. Table 1 gives Kv7.2/7.3 values (7, 2.2, 12, 1.5, 4.7 uM, headed IC50; text calls it activation) while BindingDB stored the TRPV1 column; channel is Kv7.2/7.3 not Kv7.2; structures are drawings only (FIG. 1), not checkable. Not used.
- Zhimeng: unchanged (inactive only).
- Lesson: BindingDB patent values can be traced to the wrong column or to no table at all; only sources with a verified table survive.
E53c (declared before running): filter the worklist to the two passed Icagen patents, new positives only, cluster at 0.50 (gate_filter_clusters.py). Prediction: 2-5 independent series, because both patents are pyridinylmethyl-urea series. Reading per the pre-declared tiers: descriptive only, no evaluation against C2 (2 source families). If >= 6 series, intermediate tier applies; thresholds unchanged.


## E53c result
Passed sources, new positives only: 80 (US20240336571: 49, US20240316020: 31). Butina 0.50: 8 independent series, sizes [55, 9, 8, 3, 2, 1, 1, 1]. Tier by the pre-declared rule: INTERMEDIATE (6-9). Source families behind it: 2.
My prediction (2-5 series, descriptive) was WRONG; the tier is one step higher. Recorded, no rule changed.
Reading limits (stated before any evaluation): one series holds 55 of 80 compounds (69 %), three series are singletons, and all compounds come from one medicinal-chemistry programme (pyridinylmethyl ureas) in two patents of one company. The 8 series are therefore less independent than the count suggests. Any statement is "intermediate tier, 2 source families, dominated by one series".


## E53d declaration (evaluation on the Icagen positives; declared before it is built or run)
Data: the 80 positives above (kept out of every training set; they are G-C-style test data only). Decoys: property-matched from the unused MLSMR / locked-negative pool exactly as in E49 (hardest positives matched first); the matching check must pass unchanged: B0 (8-property logistic) AUC on the new set <= 0.58, otherwise enlarge the pool, not the limit.
Metrics: C2 AUC (share of decoys outscored), cluster-weighted (each series counts equally) with a series-level bootstrap; reported (a) all 8 series, (b) with the 55-compound series removed (7 series, 25 compounds), (c) per patent. B0 reported next to every number.
Gates (same noise level as G-C, +/-0.1): C2 is said to "generalise to the new chemotype" only if cluster-weighted C2 AUC >= 0.65 AND the bootstrap lower bound > 0.5 AND (b) also > 0.5 AND C2 - B0 >= 0.10. C2 is said to "fail on the new chemotype" if cluster-weighted AUC < 0.55. In between: inconclusive. Any statement carries "2 source families, 1 programme". Nothing is retrained and no model is changed on the basis of this set (it would then stop being a test set).


## E53d script
icagen_eval.py written from gc_v3_matched.py (same matching, same B0 limit 0.58, same pool). Implements exactly the E53d declaration; own cluster-weighted bootstrap (series resampled, 5000 draws). Prints a sanity line: positives 80 and series 8 as declared; a different number means the candidates file changed and the run is not valid. Not yet run.


## E53d result (run as declared; sanity line matched: 80 positives, 8 series)
Matching check passed (B0 0.527 plain mean; limit 0.58). Cluster-weighted C2 AUC vs property-matched MLSMR-style decoys (4000):
(a) all 8 series 0.678 [0.580, 0.792], B0 0.571, C2-B0 +0.107; (b) without the 55-compound series (7 series, 25 cpds) 0.675 [0.561, 0.803], B0 0.581, +0.094; (c) US20240336571 (6 series) 0.688 [0.561, 0.833]; US20240316020 (3 series) 0.664 [0.572, 0.720], +0.132.
Pre-declared reading: GENERALISES (0.678 >= 0.65; lower bounds 0.580 and 0.561 > 0.5; C2-B0 +0.107 >= 0.10). Nothing in the declaration was moved.
Reading limits, stated with the result: (1) the C2-B0 margin passes by 0.007 and is +0.094 without the largest series; (2) the decoys are MLSMR-style (the library C2 was trained on), whereas the G-C figure of about 0.54 used ZINC decoys; E48 showed C2 scores 0.74 vs random MLSMR decoys and 0.54 vs ZINC, so the two numbers are NOT comparable and the decoy type may explain part of the difference; (3) 2 source families, one programme, one series = 69 % of the compounds; (4) an AUC of 0.68 is modest in absolute terms. Allowed statement: "C2 ranks the Icagen urea series above property-matched MLSMR-style decoys (cluster-weighted AUC 0.68), declared threshold met; 2 source families, one programme." Not allowed: "C2 solves novel chemistry".
Per the plan: the positives are not added to training (verdict is GENERALISES). They stay a test set; they can serve as reference ligands for analogue search.
Open follow-up (not yet declared or run): the same 80 positives against ZINC decoys, to separate decoy type from chemistry.


## E53e declaration (same 80 Icagen positives vs the ZINC decoys of G-C; declared before the run)
Question: is the gap between E53d (0.678, matched MLSMR-style decoys) and G-C (about 0.54, ZINC decoys, other positives) caused by the decoy type or by the chemistry?
Validity check: B0 cluster-weighted AUC on ZINC must be within 0.42-0.58 (ZINC decoys property-matched to THESE positives), else no verdict.
Reading (cluster-weighted C2 AUC vs ZINC, all 8 series): C2 <= 0.60 -> DECOY TYPE explains the gap; C2 >= 0.65 AND bootstrap lower bound > 0.5 AND C2 - B0 >= 0.10 -> CHEMISTRY explains it; otherwise UNRESOLVED. Also reported without the largest series and per patent. Script icagen_zinc.py (imports helpers from icagen_eval.py, so both must be in scripts\). Nothing retrained. Not yet run.


## E53e result: NO VERDICT (validity check failed, as declared)
Sanity line matched (80 positives, 8 series). The ZINC decoys are not property-matched to the Icagen positives: logP 4.04 vs 2.89, MolWt 364 vs 337, aromatic rings 2.40 vs 1.54, HBD 1.10 vs 2.06, TPSA 57 vs 68 (they were matched to the G-C positives, not these). B0 cluster-weighted AUC on ZINC 0.291 (required 0.42-0.58), i.e. properties alone rank these positives BELOW the ZINC decoys.
Numbers shown for the record only, no reading allowed: C2 cw-AUC 0.512 [0.375, 0.671] (all), 0.509 without the largest series, 0.532 / 0.476 per patent; C2 - B0 +0.22.
What this does and does not say: the raw 0.51 is not interpretable because C2 also carries a property/library-style component (E48), which the mismatched decoys push the wrong way. The decoy-type-versus-chemistry question stays UNRESOLVED; the gap between E53d (0.678) and G-C (about 0.54) is still not explained and the two numbers must not be compared. The E53d result stands as declared, with its limits.
Not run: a ZINC set re-matched to the Icagen positives (the existing 2,420-decoy pool is unlikely to cover logP 2.9 / 24 heavy atoms; a new ZINC draw would be needed).


## E44 - ChEMBL troubleshooting, declared before any run
Why: ChEMBL openers added nothing to C2 (E33: T - BASE +0.001 [-0.051, +0.038] on G-C; CTRL 0.487), plain C2 scores 0.540 on G-C, and G-C is a weak instrument (46 compounds, 15 clusters, ZINC decoys = source bias, only usable for model-vs-model comparison). The ChEMBL openers are also chemically far from the HTS positives (median max Tanimoto 0.25; ~90 % of HTS openers depend on W236). The user asked to check four hypotheses cheapest first, with no model change.
Diagnostics (script scripts/chembl_diag.py; plain C2 and B0 fitted once on dev HTS; nothing trained on ChEMBL; locked rows not evaluated; the unused inactives and locked NEGATIVES are used only as a decoy pool, as in E53/E54):
- D1 (decoy artefact?): C2 on G-C (46, inventory definition) vs property-matched MLSMR-style decoys (50 nearest per positive on 8 z-scored properties, hardest first). Matching check: B0 plain AUC on matched decoys <= 0.58, else no verdict. Reading: cluster-weighted C2 >= 0.65 with bootstrap lower bound > 0.5 -> "G-C was misleading, rerun E33 against matched decoys (E44b)"; C2 < 0.60 -> "0.54 is not a decoy artefact"; otherwise inconclusive. Sanity: C2 vs ZINC must reproduce ~0.54.
- D2 (source bias): B0 (8-property logistic, dev HTS) on G-C vs the ZINC decoys. B0 >= 0.65 with lower bound > 0.5 -> LARGE source bias (G-C partly measures literature style); B0 <= 0.58 -> small; otherwise inconclusive. Also medians of the 8 properties per group.
- D3 (label audit, descriptive, no verdict): columns, class counts, assay/channel/units/relation/source breakdowns where the columns exist, duplicates (14-char InChIKey), structures in more than one class, independent series (Butina 0.50) and generic scaffolds among opener_potent.
- D4 (does ChEMBL help where it can be tested fairly): declared here, to be run only after D1-D3 are read, in a separate script. Variant T and control CTRL exactly as E33, judged on patent sets with property-matched decoys and series-level bootstrap. ROLE FREEZE (user-requested, so that the patent sets stay a fair final test): DEVELOPMENT = Icagen (80 positives, 8 series) + G-C; every variant is chosen and judged there. FINAL CONFIRMATION = all Angelini sets (S2 amides, S3 ureas, S5a, S5b), used ONCE per variant that survives development. Biohaven descriptive only. Patent positives are never trained on. Limit stated in advance: Angelini sets are close analogues of one another (117 of 128 newer positives >= 0.5 similar to an S2 amide), so a pass says little about other companies' chemistry.
Gates for D4 (declared now): accept a ChEMBL variant only if (a) variant - plain C2 >= +0.03 cluster-weighted on the development patent set (Icagen) with the paired series bootstrap lower bound > 0, (b) variant - CTRL >= +0.02 on the same set, (c) HTS dev out-of-fold AUC drop <= 0.01, and (d) the single confirmation on the Angelini sets does not contradict (variant - plain C2 > 0 on the pooled Angelini sets). Otherwise rejected and plain C2 stays.
Not decided yet: what to do if D3 finds mixed channels or assays (a cleaned ChEMBL subset would be a new fork, declared separately, and counted).


## E44 D3 audit (first output; the run stopped at a pandas error before D1/D2, fixed: boolean mask wrapped in numpy arrays)
File kv7_benchmark_compounds.csv: 510 rows, columns inchikey, n_measurements, median_pEC50, spread_log, n_assays, assays, from_medium_conf_assay, class, smiles, sim_to_retigabine, site_hint, descriptors, murcko_scaffold, cluster_id, fold. There is NO channel, assay-type, units or relation column: only ChEMBL assay ids.
Classes: opener_potent 242 (238 unique structures, 4 duplicates), opener_qualitative 165 (2 duplicates, no numbers), blocker 64 (1 duplicate), opener_inactive 22, opener_weak 16, conflict 1; 1 structure sits in more than one class.
opener_potent: median pEC50 6.58 (about 0.26 uM), minimum 5.0 (= 10 uM threshold); 238 of 242 have 1 or 2 measurements (median n = 1; 230 from a single assay); 227 of 242 come from assays NOT flagged from_medium_conf_assay (15 are). Six assay ids hold most rows (CHEMBL2050726 41, CHEMBL6113788 29, CHEMBL1070909 28, CHEMBL4354740 20, CHEMBL3624288 17, CHEMBL1693395 17 = 152 of 242), the rest are spread thinly. Independent series among opener_potent: 37 (Butina 0.50); generic Murcko scaffolds 66. G-C (46, 15 clusters) is a much narrower slice of a 37-series set.
sim_to_retigabine does not separate classes: opener_potent median 0.175 (max 0.68), blocker 0.182, opener_inactive 0.185. The single 'conflict' compound has similarity 1.0 to retigabine (it is retigabine: 11 assays, spread 1.5 log units) and is excluded from every class.
Not answerable from this file: channel (Kv7.2, Kv7.2/7.3, Kv7.1) and assay type (electrophysiology vs flux vs binding): they need the ChEMBL assay ids looked up. opener_qualitative (165) is an unused pool with no numbers.

D3 extension (descriptive): scripts/chembl_assay_lookup.py looks up the ChEMBL assay ids (target, assay type, organism, cell type, confidence) so that the channel/assay-type question can be answered; no verdict, no model.


## E44 D3 audit, second output (the run stopped again before D1/D2: pd.factorize needs a Series; fixed)
Assays used by opener_potent: 28 distinct ids; top 8 (rows): CHEMBL2050726 43, CHEMBL6113788 31, CHEMBL1070909 28, CHEMBL4354740 21, CHEMBL3624288 17, CHEMBL1693395 17, CHEMBL2169532 16, CHEMBL4260479 15; the top 6 hold 61 % of the rows. opener_weak: 12 of 16 from one assay (CHEMBL6093970). blocker, opener_inactive and opener_qualitative rows carry no assay ids in this file.
site_hint is almost empty: opener_potent unassigned 233, pore-like 9; opener_qualitative unassigned 142, pore-like 23. It cannot be used to split by binding site.


## E44 first run (chembl_diag.py) - result and amendment E44b (declared AFTER seeing this output)
Output: G-C came out as 95 compounds / 42 generic-scaffold clusters, NOT the inventory's 46 / 15: my reconstruction of the G-C novelty rule differs from the one used in E33 (the scaffold reference was probably wider than the 60,709 kept HTS compounds). Everything below is therefore NOT a reproduction of E33.
 C2 vs ZINC decoys 0.576 [0.479, 0.668] (E33 BASE 0.540 on the true G-C); B0 vs ZINC 0.468 [0.369, 0.569]; C2 vs matched MLSMR-style decoys 0.684 [0.615, 0.750]; B0 vs matched 0.720 [0.669, 0.770] (match check FAILED, limit 0.58).
 Declared readings: D1 = no verdict (matching inadequate); D2 = "small source bias" by the declared rule, but this D2 is WEAK BY CONSTRUCTION: the ZINC decoys were property-matched to the ChEMBL compounds (decoy file has decoy_for and property columns), so B0, which sees only the 8 properties, cannot separate them; it says nothing about structural style. Not a clean "small source bias".
 Disclosure: the point estimates above (C2 0.684 vs B0 0.720 on matched decoys, i.e. C2 - B0 about -0.04) were seen before E44b was declared. They come from a G-C that is not the inventory G-C, so the new run is a different set, but the direction is known.
E44b (script scripts/chembl_diag2.py; nothing trained on ChEMBL except the D2b detector, which is a diagnostic and is never used to score anything):
 A. Reproduce G-C by trying scaffold-reference variants (kept HTS vs kept + unused inactives + excluded; plain vs generic Murcko); use the first variant giving exactly 46 compounds and 15 generic clusters; if none, no verdict and the earlier inventory file must be named.
 B/C. D1b: plain C2 vs matched MLSMR-style decoys with a ladder of k = 50, 20, 10 decoys per positive; the first rung with B0 plain AUC <= 0.58 is used (limit unchanged); none -> no verdict. Reading (patent rule): C2 RANKS if cw-C2 >= 0.65 AND bootstrap lower bound > 0.5 AND lower bound without the largest cluster > 0.5 AND C2 - B0 >= 0.10; FAILS if C2 < 0.55; otherwise INCONCLUSIVE.
 D. D2b: out-of-fold AUC of a fingerprint + descriptor model (HistGradientBoosting, 5 grouped folds: positives by generic scaffold, decoys by index) separating all ChEMBL potent openers from the ZINC decoys; STRONG >= 0.90, MODERATE 0.75-0.90, WEAK < 0.75; plus a properties-only version, and the AUC of plain C2 separating ZINC decoys from matched MLSMR decoys (|AUC - 0.5| >= 0.10 = library-style effect on the decoy side).
 The assay lookup (chembl_assay_lookup.py) is still to be run by the user; it is the only way to settle channel and assay type.


## E44b first output: G-C not reproduced yet (near miss) and assay lookup (D3, descriptive)
G-C reproduction (chembl_diag2.py): of 238 unique opener_potent structures 143 have max Tanimoto < 0.40 to the HTS positives (inventory 147 on 242 ROWS: the 4-row difference equals the 4 duplicate rows). Plain Murcko variants give 95 compounds / 42 clusters (not G-C); GENERIC Murcko variants give 43 unique compounds / 15 clusters, the same with or without the extra scaffold reference (kept vs kept + unused inactives + excluded). Reading: the inventory G-C is "max Tanimoto < 0.40 AND GENERIC Murcko scaffold absent from the HTS", counted on rows, so 46 rows = 43 unique structures + 3 duplicate rows; the 15 clusters match exactly. Script amended (counts rows as the inventory did, generic variants first match at 46 rows / 15 clusters, duplicates removed for scoring); no gate or reading changed. My first guess (plain Murcko) was wrong.
Assay lookup (chembl_assay_lookup.py; 28 distinct assay ids; opener_potent compound-assay pairs):
- Target: Kv7.2/Kv7.3 heteromer 190, Kv7.2 homomer 58 (potent); no Kv7.1. Organism human; cells CHO 130, HEK293 61, CHO-K1 17; confidence scores 6-9 (7: 103, 6: 88, 9: 42, 8: 16).
- ChEMBL assay_type letters are unreliable here (B 185, F 59): the descriptions show the technology. Top assays: 86Rb+ efflux (CHEMBL2050726 43, CHEMBL1070909 28, CHEMBL1693395 17, CHEMBL4235019 12), FLIPR potassium/thallium flux (CHEMBL6113788 31, CHEMBL4354740 21, CHEMBL6093970 6), automated patch clamp on KCNQ2 homomer (CHEMBL2169532 16), CHOK1 unspecified (CHEMBL3624288 17), single-concentration "activation at 10 uM" (CHEMBL4122315 4), whole-cell patch clamp (CHEMBL4434267 2).
- So the ChEMBL potencies are mostly FLUX EC50s (Rb+ efflux and Tl+/FLIPR), not patch clamp; the HTS is a Tl+ flux screen; the patents (Angelini, Sophion Qube) are automated patch clamp.
- opener_weak (16): 13 Kv7.2/7.3, 12 from HEK293 FLIPR.
- Blockers (64) and opener_inactive (22) carry NO assay ids in the benchmark file, so their channel and assay are unauditable.
Reading (descriptive): the label set is not grossly mixed in channel (all Kv7.2-containing, heteromer majority, no Kv7.1) and not dominated by patch clamp; label noise comes from single measurements across several flux technologies. This does not explain the lack of gain by itself; chemistry and binding-site difference remain the better candidates. Open point: CHEMBL4122315 is a single-concentration assay (4 rows): check that those pEC50 values are real EC50s.


## E44b result: D1b and D2b (chembl_diag2.py, patched run)
G-C reproduced: kept / generic Murcko, 46 rows = 43 unique structures, 15 generic clusters (plain Murcko gives 98 rows / 42 clusters, so it is not G-C). Scored on the 43 unique.
D1b ladder (decoys per positive, B0 plain AUC must be <= 0.58): k=50 B0 0.658, k=20 0.633, k=10 0.595. No rung reached the match check, so by the declared rule D1b has NO VERDICT. Gate not moved.
Descriptive only (not a verdict): C2 cw-AUC 0.615 [0.492, 0.728] / 0.633 [0.513, 0.747] / 0.617 [0.500, 0.732]; C2-B0 -0.058 [-0.148, +0.020] / -0.017 [-0.094, +0.048] / +0.003 [-0.077, +0.079]; lower bound without the largest cluster 0.483 / 0.508 / 0.495. C2 does not reach the 0.65 level at any rung and no C2-B0 interval excludes zero. C2 is flat across rungs while B0 falls as matching tightens. The pool (28,965) cannot match these ChEMBL openers on the 8 properties (G-C minus decoys standardised differences up to 0.33 at k=50).
D2b: fingerprints + descriptors separate ChEMBL potent openers from ZINC decoys out-of-fold at AUC 0.968; properties only 0.486 (expected, decoys are property-matched). Plain C2 separating ZINC from matched MLSMR decoys 0.575 (< 0.10 from 0.5). Verdict D2b: STRONG style signal; no decoy-side library-style effect for plain C2.
Consequence (analysis consequence, no gate changed): ChEMBL-vs-ZINC is trivially separable by structure, so any ChEMBL-trained variant can score G-C positives high by learning ChEMBL style. For D4, G-C is reported but cannot carry a conclusion for T/CTRL variants. D4 gate (a) is on Icagen only, so the declared gates stand.
Status D1-D3: no hypothesis tested gives a fixable defect; labels not grossly mixed (D3), G-C unmatched (D1b no verdict), G-C source-biased (D2b). Remaining candidates for the lack of ChEMBL gain: chemistry/site difference. D4 next, role freeze unchanged (dev: Icagen + G-C descriptive; confirmation: Angelini once per variant; Biohaven descriptive).


