# Literature registry (Kv7.2 opener project)

Updated 2026-11-25 (previous update 2026-11-21; sections F-H and revised statuses added from log entries E186-E229). CSV twin: reports\literature_registry.csv. Every new source needs a declared role before use.

Rules: patent positives are never trained on (role freeze; decision pending at the end); dedup by InChIKey block 1 (key14); literature rows >= 0.70 Tanimoto to Icagen/Angelini/Biohaven are removed from W's training; 'NOT OBTAINED' / 'NOT VERIFIED' = surfaced in a search or a reference list, not opened.

## A. Paper SAR tables (extracted, labelled)

| key | reference | id | used for | role | status |
|---|---|---|---|---|---|
| Wu2004 | Wu et al. 2004 J Med Chem 47:2887 (acrylamide / S1 series) | 10.1021/jm0305826 | E112b table (22 rows, 15 inactives) | literature positives + inactives (W, E116 transfer set via E112b; E112c) | used |
| Hernandez2022 | Hernandez et al. 2022 Bioorg Med Chem Lett (PM/RL/ZK/CH series) | 10.1016/j.bmcl.2022.128841; PMC9469649 | E112b (19 rows), E75c (18: 6 A, 12 I) | literature positives + inactives | used; author manuscript read, RL-15/25/56/71 structures not in paper |
| Liu2019 | Liu, Tzounopoulos, Wipf 2019 ACS Med Chem Lett 10:929 (RL series) | 10.1021/acsmedchemlett.9b00097 | E112b (16), E77a (19: 16 A, 3 I) | positives + inactives; EC2x <=3 uM opener, >10 uM inactive | used; structures validated vs Kumar 2016 InChIKeys |
| Kumar2016 | Kumar et al. 2016 Mol Pharmacol 89:667 (RL648_81 etc.) | 10.1124/mol.115.103200 | E112b (13) | literature positives | used; volume/pages unverified |
| Peretz2007 | Peretz et al. 2007 PLoS ONE 2:e1332 (NH29/diclofenac-type) | 10.1371/journal.pone.0001332 | E112b (9) | literature positives | used |
| Li2013 | Li et al. 2013 Cell Res 23:1106 | 10.1038/cr.2013.82 | E112b (9) | literature positives (structural/pharmacology source) | used |
| Hewawasam2004 | Hewawasam et al. 2004 Bioorg Med Chem Lett 14:1615 (oxindoles) | 10.1016/j.bmcl.2004.01.073 | E112b (9) | literature rows | used; maxi-K origin flagged, Kv7 data only where reported |
| Gao2010 | Gao et al. 2010 J Biol Chem 285:28322 | 10.1074/jbc.M110.116392 | E112b (8) | literature positives | used |
| Du2011 | Du et al. 2011 Br J Pharmacol 164:1722 | 10.1111/j.1476-5381.2011.01483.x | E112b (2) | literature positives | used |
| Peretz2005 | Peretz et al. 2005 Mol Pharmacol 67:1053 | 10.1124/mol.104.007112 | E112b (2) | literature positives | used |
| Mi2013 | Mi et al. 2013 PLoS ONE 8:e54797 | 10.1371/journal.pone.0054797 | E112b (1) | literature positive | used |
| Greifswald_ArchPharm2022 | Greifswald nicotinamide series, Arch Pharm 2022 | 10.1002/ardp.202200473 | E75 (ARDP2022 Table 1: 24 rows) | positives + inactives (inactive = no opening up to 20 uM) | used; PDFs supplied by user |
| Greifswald_ChemMedChem2022 | Greifswald, ChemMedChem 2022 Table 1 | not recorded in log | E75 (14 rows) | positives + inactives | used; PDF supplied by user; DOI to add |
| Greifswald_ACSOmega2022 | Greifswald (Wurm et al. 2022), ACS Omega Table 2 | not recorded in log | E75 (11 rows; inactive up to 10 uM) | positives + inactives | used; PDF supplied by user; DOI to add |
| Greifswald_Dissertation | Greifswald dissertation (UB), Tabelle 1 | n/a | cross-check only (every row matched the three papers) | no new data | checked |
| ML213_2011 | ML213 SAR paper, ACS Chem Neurosci 2011 | PMID 22125664 | E75b (20: 14 A, 6 I; inactive <30% at 30 uM) | positives + inactives | used; user-supplied |
| Amato2011 | Amato et al. 2011 ACS Med Chem Lett (N-pyridyl and pyrimidine benzamides) | 10.1021/ml200053x | E77b (51: 43 A, 8 I) | positives + inactives | used |
| Musella2022 | Musella et al. 2022 J Med Chem 65:11340 (Beyond Retigabine, compound 60) | 10.1021/acs.jmedchem.2c00911; PMID 35972998 | E81 (28: 16 A, 10 I, 2 X) | positives + inactives | used; tables are images in the web version |
| Roche2002 | Roche et al. 2002 Br J Pharmacol 137:1173 (NEM on KCNQ2) | 10.1038/sj.bjp.0704989; PMC1573614 | mechanism reference (C242T) | method/mechanism | cited |

## B. Patents (evaluation / guard only)

| key | reference | id | used for | role | status |
|---|---|---|---|---|---|
| US20250002452A1 | Icagen/Roche US20250002452A1 (bicyclopentane), Table 1: 58 cpds | US20250002452A1 | E54 source1; frozen Icagen evaluation set | evaluation only (never trained on); also overlap guard | used |
| WO2024121046 | Angelini WO2024121046 (amide series; related US20260226007A1) | WO2024121046A1 | E54 source2 (99 rows) | evaluation only (Angelini, once per variant); overlap guard | used |
| WO2024121048 | Angelini WO2024121048 (ureas) | WO2024121048A1 | E54 s3 (61 rows) | evaluation only; guard | used |
| WO2025252599 | Angelini WO2025252599 | WO2025252599A1 | E54 s5a (25 rows) | evaluation only; guard | used |
| WO2025252600 | Angelini WO2025252600 | WO2025252600A1 | E54 s5b (93 rows) | evaluation only; guard | used |
| WO2023133256 | Biohaven WO2023133256 (pyrazolo[1,5-a]pyridinyl amides) | WO2023133256A1 | E54 s4 (14 rows) | descriptive only; guard | used |
| BindingDB_2026-11 | BindingDB patents file 202611: 561 KCNQ2/3 rows from 5 patents; articles file 0 | BindingDB_Patents_202611_tsv.zip | worklist / candidate sources | source discovery | used |

## C. Datasets

| key | reference | id | used for | role | status |
|---|---|---|---|---|---|
| AID2239 | PubChem AID 2239 primary KCNQ2 potentiator screen (JHICC), 305,600 compounds, 1,644 active | AID 2239 | dev HTS training data | training (dev); locked split | used |
| AID2287 | PubChem AID 2287 confirmatory (1,193 tested, 804 active) | AID 2287 | clean-label / confirmed positives | labels | used |
| AID2282 | PubChem AID 2282 parental-cell counter-screen (513 active) | AID 2282 | artefact labels (E84-E95, E128d, E162) | labels / artefact analysis | used |
| AID2283 | PubChem AID 2283 (331 active of 1,193) | AID 2283 | loaded in E162 setup | descriptive | used |
| AID2558 | PubChem AID 2558 W236L patch clamp (940 tested, 91 active) | AID 2558 | retained-after-W236L labels (E128c/d) | labels | used |
| AID2603 | PubChem AID 2603 automated electrophysiology mode-of-action (56 cpds) | AID 2603 | dropped as a tier; check pending (remember-list 7) | descriptive | partly used |
| ChEMBL_benchmark | ChEMBL Kv7.2/Kv7.3 (UniProt O43526) benchmark: 510 rows (opener_potent 242, qualitative 165, blocker 64, inactive 22, weak 16) | kv7_benchmark_compounds.csv | literature positives for W (238 unique) | training of W (opener_potent); the 165 qualitative openers and 16 weak are NOT used | used |

## D. Method and mechanism references

| key | reference | id | used for | role | status |
|---|---|---|---|---|---|
| Pichon2023 | Pichon et al. 2023 Bioconjugate Chem 34:1679 (2-sulfonylpyrimidine GSH reactivity) | 10.1021/acs.bioconjchem.3c00322 | E113/E122 reactivity calibration | method | cited |
| Manville_Dryad | Manville et al., Dryad dataset (carnosic acid / retigabine on mutants) | 10.5061/dryad.xsj3tx9xf | checked, only 2 compounds | not usable | checked |
| HitDexter2 | Stork 2019 J Chem Inf Model (Hit Dexter 2.0) | not recorded | external frequent-hitter score; E84b pending | method | planned |
| Badapple | Yang 2016 (Badapple) | not recorded | external promiscuity score; E84b pending | method | planned |
| Kim2015_NatCommun | Kim et al. 2015 Nat Commun 6:8116, atomic basis for therapeutic activation of neuronal potassium channels | 10.1038/ncomms9116 | mutational basis of retigabine site (W236) | method/mechanism | cited in Zhang 2025; not used |
| Li2021_CellRes | Li et al. 2021 Cell Res 31:52, molecular basis for ligand activation of KCNQ2 (PDB 7CR2) | 10.1038/s41422-020-00410-8 | structure of retigabine site | structure-based hypotheses (remember-list 8) | cited in Zhang 2025; not used |
| Zheng2022_Neuron | Zheng et al. 2022 Neuron 110:237, lipid and ligand regulation of KCNQ | 10.1016/j.neuron.2021.10.029 | structure | structure-based hypotheses (remember-list 8) | cited in Zhang 2025; not used |

## E. Candidate sources for idea 5 (not yet used in any model)

| key | reference | id | used for | role | status |
|---|---|---|---|---|---|
| EJMC2025_benzothiazole | Zhang et al. 2025 Eur J Med Chem 292:117660 (5,7-dimethylbenzo[d]thiazoles) | 10.1016/j.ejmech.2025.117660 | E166 file: 7 EC50 positives (2a, 2b, 2c, 2d, 2k, 5b, 8b); 9h omitted | candidate positives (+ inactives if SAR table prints them) | READ (PDF supplied); SI (names, HRMS, Table S1) not obtainable by the user: structures from schemes only, unverified; audit E166 pending |
| QO58_EJMC2011 | Qi et al. 2011 Eur J Med Chem 46:934 (pyrazolo[1,5-a]pyrimidin-7(4H)-ones) | 10.1016/j.ejmech.2011.01.010 | E166 file: 25 rows (17 A, 7 I, 1 grey) | candidate positives | READ (PDF supplied); 18 formulas match printed HRMS; audit E166 pending |
| SCR2682_FASEB2019 | Zhang et al. 2019 FASEB J 33:9154 (SCR2682) | 10.1096/fj.201802848RR | E166 file: 1 positive | candidate positive(s) | READ (PDF supplied); audit E166 pending; compound disclosed in patent WO2014048165A1 (Simcere) |
| US7144881_BMS | Wu et al., Bristol-Myers Squibb, US7144881 B2 (2006), arylcyclopropylcarboxylic amides | US7144881 | E186 file: 9 actives (ex 9, 11, 13, 14, 15, 32, 34 EC50 0.001-2.21 uM; Neurosearch US20090291973 B16, B20) | burned set; in the E197/E212 pool (E186) | PARTLY EXTRACTED (E186, 2026-11-22); remaining 38 BMS examples have no printed activity |
| US7135472 | Wu et al., Bristol-Myers Squibb, US7135472 B2 (2006), 3-heterocyclic benzylamides | US7135472 | E203 note: Table 1 lists ex 2, 4, 17, 31 (EC50 0.327, 0.123, 0.0007, 1.24 uM) but example structures for 2-46 are not in the PDF text | NOT added to any pool | NOT EXTRACTED (mapping names to values would be a guess; 4 compounds) |
| US8765815_anthranilic | Attali, Peretz; Ramot at Tel-Aviv University, US8765815 B2 (2014), N-phenyl anthranilic acid derivatives | US8765815; US9403756 | fenamate-like openers (NH29/diclofenac type) | candidate positives | READ front pages only (PDF supplied); same group as Peretz2007 (in E112b); actives only; extraction not started; evaluation-only |
| US9481653_benzimidazole | Resnick et al., Knopp Biosciences, US9481653 B2 (2016), benzoimidazol-1,2-yl amides (family also US9914708, US10385025, US11834418) | US9481653 etc. | E172 file: 145 examples (A 101 = +/++/+++ at 3 uM, 44 +/- grey; no clean inactives); family US9914708, US10385025, US11834418 | burned locked family; in the E197/E212 pool (Knopp) | EXTRACTED 2026-11-21 (E172); audit E166 done |
| US8178544_quinazolinone | Jessen et al., Neurosearch, US8178544 B2 (2012), 2,3-diaminoquinazolinones | US8178544 | E203: only C1 (150 %) and D2 (290 %) of 7 tabulated compounds have names in the text; both A | in all_extractions_combined (2 compounds) | EXTRACTED (2 of 7; E203) |
| CN112771039A | Knopp Biosciences CN112771039A (= WO2019/183148), benzimidazol-2-yl amides, 183 pp description | CN112771039A | unknown series | candidate | READ front pages only (PDF supplied, 200 pp, Chinese); actives only; claim 2 lists specific compounds; extraction not started; evaluation-only |
| Lundbeck_AA41178 | Lu AA41178 (pan Kv7 activator) | PMC6858848 (possible) | pyridinyl butyramides | candidate | NOT VERIFIED; PMC blocked |
| ML252_2012 | Cheung et al. J Med Chem 2012 55:6975 (ML252 mode-switch SAR; PMC3530927) | 10.1021/jm300700v | E230 extraction: 16 activators with numeric EC50 (Tables 2-4); 3 remain after pool-overlap removal and are the E230 actives | held-out actives (E230, retrospective) | EXTRACTED 2026-11-25; structures written from substituent names (spot-check advised) |
| AbbVie_BMCL2019 | Osuma et al., AbbVie, Bioorg Med Chem Lett 2019 29:126603 (pyrazolo[1,5-a]pyrimidines) | 10.1016/j.bmcl.2019.08.007 | E230 extraction: 24 SDF structures + printed EC50; 20 numeric (all <= 6.8 uM); 19, 20, 31 inactive (dash); 24 > 32 uM | held-out actives (E230); all 20 already in a training pool | EXTRACTED 2026-11-25 |
| EJMC2024_cpd16 | Eur J Med Chem 2024 Kv7.2/7.3 agonist (compound 16, 1.03 uM) | 10.1016/j.ejmech.2024.116953 | E223b: Qian et al., Eur J Med Chem 280 (2024) 116953; 24 new compounds (15-38) with KCNQ2/3 EC50, A 5 / I 19 by the <=10 uM rule | evaluation series for the within-series ranking (E223b); not in training of S_A/S_ORD | READ (PDF supplied 2026-11-25); same paper as the earlier 'EJMC2024_cpd16' lead; 7 compounds incl. actives were already in pool/extraction/dev HTS (E223 stage 1); values of 36 and 37 identical to 23 and 24 (possible copy error) |
| Fluoxakalner_2026 | Retigabine-derived fluoxakalner, Bioorg Chem 2026 | 10.1016/j.bioorg.2026.110099 | Xiang et al., Bioorg Chem 180 (2026) 110099, fluoxakalner: one compound, EC50 0.36 uM Kv7.2/7.3, 0.83 uM Kv7.2 (retigabine 2.65 uM same assay) | descriptive only (one compound, not a series); printed logP 2.54 vs Crippen 5.20 | READ (PDF supplied 2026-11-25); not used in any model |
| Patents_E69 | Icagen WO2023091461, WO2023121992 (US20240336571A1), WO2023158584; Xenon WO2025038933; Healzen/Zhimeng US11365181B2 etc.; Hansoh CN119948023A; BSense US20240366536A1; SIMM pynegabine series; Ebio1-3 (Nat Chem Biol 2024) | various | E69/E73 harvest report | candidate positives | Zhimeng US11365181 now extracted (E189) and Hansoh WO2024067819 (E190); Xenon WO2025038933 = E54 S8 (12 examples, category bins only, excluded); others still named only, not verified; Icagen/Biohaven/Angelini families were guard/evaluation sets until the E197/E212 pool decisions |
| Benchmark_qualitative | 165 opener_qualitative + 16 opener_weak compounds already in kv7_benchmark_compounds.csv | in-house file | already in hand; no extraction needed | candidate weak positives (needs a declared label rule) | available now |
| HN37_JMC2021 | Zhang YM et al. 2021 J Med Chem 64:5816, Discovery of HN37 (pynegabine) as a potent and chemically stable antiepileptic drug candidate | 10.1021/acs.jmedchem.0c02252 | retigabine-site chemotype (the blind-spot family); SAR with EC50 | candidate positives (+ inactives if tabulated) | NOT OBTAINED yet; DOI from the Zhang 2025 reference list [15]/[41] |
| Ostacolo_JMC2020 | Ostacolo et al. 2020 J Med Chem 63:163, conformationally restricted retigabine analogues | 10.1021/acs.jmedchem.9b00796 | retigabine-site chemotype; Taglialatela group; SAR with EC50 | candidate positives (+ inactives) | NOT OBTAINED yet; DOI from reference [37] |
| Yang_BMCL2018 | Yang, Lu, Ouyang 2018 Bioorg Med Chem Lett 28:3004, N-phenylbutanamide derivatives as KCNQ openers | 10.1016/j.bmcl.2018.05.019 | ML-213/SCR2682-like amide chemotype; SAR | candidate positives | NOT OBTAINED yet; reference [23] |
| Bock_CMC2019 | Bock et al. 2019 ChemMedChem 14:952, sulfide analogues of flupirtine and retigabine (nM Kv7.2/7.3 activity) | 10.1002/cmdc.201900112 | retigabine-site chemotype; Greifswald; same group as the 2022 papers already used | candidate positives | NOT OBTAINED yet; reference [17]; check overlap with the Greifswald files first |
| Wang_Epilepsia2024 | Wang et al. 2024 Epilepsia 65:2923, retigabine derivative with improved photostability | 10.1111/epi.18092 | E171 file: 1 row (compound 1025c, EC50 0.91 uM Kv7.2/7.3) | literature positive (1 row); in the E175/E197 literature block | READ (full text supplied 2026-11-21); overlap with HN37/Bock not audited at registry time |
| GRTX_NP2022 | Bloms-Funke et al. 2022 Neuropharmacology 203:108884, GRT-X dual Kv7/TSPO activator | 10.1016/j.neuropharm.2021.108884 | pharmacology; one compound | candidate positive (1) | NOT OBTAINED yet; reference [40] |


## F. Patent extractions E186-E208 (all labelled by rules fixed before use; patent positives are in the E197/E212 pool, so these families are no longer unseen)

Role note: the 'never train on patents' freeze of the early registry was superseded by the pooled production retrains (E197, E212); the Knopp, Biohaven, Zhimeng, Hansoh, Valeant, Simcere, Lundbeck, Ono and Icagen/Roche families are therefore burned for any future locked test.

| key | reference | id | used for | role | status |
|---|---|---|---|---|---|
| WO2023133256_E187 | Biohaven WO2023133256A1 (pyrazolo[1,5-a]pyridin-2,3-yl amides), 98 examples | WO2023133256A1 | E187: 97 compounds, 68 A (62 unique), 10 I, 19 grey (QPatch fold at 3 uM: <1.2 I, 1.2-1.99 grey, >=2 A; thallium *** A) | burned locked family; in the E197/E212 pool | EXTRACTED 2026-11-22 (supersedes the 14-row E54 s4 count) |
| US11365181_Zhimeng_E189 | Zhimeng (Healzen) US11365181B2, p-phenylenediamine derivatives, Table 1 numeric EC50 | US11365181B2 | E189: 17 rows = 12 A, 1 grey (03029, 14.72 uM), 1 I (03060), 3 reference (ZTZ240, comparators A = WO2014048165 cpd, B = azetukalner) | burned locked family; in the E197/E212 pool | EXTRACTED 2026-11-22 |
| WO2024067819_Hansoh_E190 | Hansoh WO2024067819 = CN119948023A, piperidine-containing polycyclic derivatives (Chinese) | WO2024067819; CN119948023A | E190: 17 rows, all A (EC50 4 nM-0.46 uM; retigabine 2.6 uM in same table) | burned set; in the E197/E212 pool | EXTRACTED 2026-11-22; 11 masses checked |
| US8293911_Valeant_E191 | Valeant US8293911B2 (= WO2008024398 / US20080139610A1), 4-(N-azacycloalkyl) anilides | US8293911B2 | E191: 31 rows, all A (categories A-D <= 500 nM); includes azetukalner (row06) | burned set; in the E197/E212 pool | EXTRACTED 2026-11-22; lowest-confidence extraction (structures from drawings by eye) |
| WO2023164537_E192 | Biohaven WO2023164537A1 (N-pyrazol-3-yl amides/carbamates/ureas); same family EP4482486 | WO2023164537A1 | E192: 288 rows: ++ A 177 (154 unique), + grey 73, - I 38 (single concentration 10 uM vs retigabine 30 uM) | burned set; in the E197/E212 pool | EXTRACTED 2026-11-22 |
| WO2014048165_Simcere_E195 | Simcere WO2014048165A1 (2-aza-bicyclic / N-aryl 3,3-dimethylbutanamides; Chinese image PDF); SCR2682 family | WO2014048165A1 | E195: 41 rows (39 unique), all A (thallium mean A/B or Rb+ EC50 A/B); no inactives | burned set; in the E197/E212 pool | EXTRACTED 2026-11-23 |
| US10590067_Lundbeck_E199 | H. Lundbeck A/S US10590067B2 = US12508239 family (3-hydroxy carboxamides; US11434199 duplicate table, US12258305 image-only not extracted) | US10590067B2; US12508239 | E199: 21 examples, all A (best EC50 220-3,500 nM; thallium influx HEK Kv7.2/7.3); no inactives | scored once in E205; in the E212 pool | EXTRACTED 2026-11-23 |
| US20240316020A1_E200 | US20240316020A1 'Novel Pyridine Compounds' (N-(pyridin-4-ylmethyl) spiro-alkyl ureas); subject matches EP4433472 (Icagen/Roche), identity inferred not verified | US20240316020A1 | E200: 32 examples, 29 flat structures, all A (EC50 0.02-8.43 uM); no inactives | already in the pool (E206) | EXTRACTED 2026-11-23 |
| WO2023164536_E201 | Biohaven WO2023164536A1 (pyrazolyl amides/ureas/carbamates) | WO2023164536A1 | E201: 553 compounds, A 336, G 170, I 47 (481 unique); ++ A / + grey / - I | A rows added to the pool in E212; I labels not yet used (a retrain adding them would need a declaration) | EXTRACTED 2026-11-23 (image PDF, OCR) |
| WO2023164538_E202 | Biohaven WO2023164538A1 (N-H pyrazolyl amides/carbamate) | WO2023164538A1 | E202: 7 compounds (A 5, grey 1, I 1) | A rows added to the pool in E212 | EXTRACTED 2026-11-23 |
| US10196358_Ono_E207 | Ono US10196358 (aryl ureas/amides; KCNQ2/3 thallium flux CHO; ECrtg50) | US10196358 | E207: 54 rows, 47 unique; A 53, I 1 (Comparative Example 1 > 10 uM) | scored once in E210; A rows in the E212 pool | EXTRACTED 2026-11-24 |
| US12351559_Biohaven_E208 | Biohaven US12351559 (N-(1-substituted-benzimidazol-2-yl) amides; QPatch fold at 3 uM) | US12351559 | E208: 145 examples, 127 unique; A (+++/++) 25, G (+) 76, I (+/-) 44 (label rule mine, legend gives no numeric cut-offs for the middle bins) | actives already in the pool (E209); 35 inactives not in the pool used as negatives: 23 trained, 12 held out (E211/E212) | EXTRACTED 2026-11-24; sibling of Knopp US9481653 |

## G. Leads surfaced or named, not obtained or not used

| key | reference | id | used for | role | status |
|---|---|---|---|---|---|
| JNJ37822681_BJP2025 | Carotenuto et al., Br J Pharmacol 2025, JNJ-37822681 (D2 antagonist found to be a neuronal Kv7 opener) | BJP 2025 | single compound | none | SURFACED in the E223 web search 2026-11-25; not opened |
| EP4414029_A2 | EP4414029 A2 'Methods of use for Kv7 channel activators' (2024) | EP4414029 | method-of-use filing, no SAR | none | SURFACED 2026-11-25; not opened |
| Xyzagen_EP4308545 | Xyzagen EP4308545 | EP4308545 | unknown series | none | NAMED only; text not supplied (held) |
| Humanwell_WO2025198930 | Humanwell patent family: WO2025198930 (named) and US 2026/0049061 A1 (the text supplied); identity of the two not verified | WO2025198930; US 2026/0049061 A1 | E230b binned variant: 27 structures (+ 10, ++ 9, +++ 8), fold increase at 1 uM, Kv7.2/7.3 QPatch | held-out actives (top bin) for E230b only; not in any training pool | EXTRACTED 2026-11-25 (page images; all 24 checkable m/z match) |
| Kerui_Mingde | Kerui and Mingde patents | not recorded | unknown series | none | NAMED only; texts not supplied (held) |
| CHEMBL6109149_JMC2025 | J Med Chem 2025, 'Lead optimization of positive allosteric Kv7.2/3 channel modulators' (ChEMBL CHEMBL6109149; 28 numeric potencies) | ChEMBL doc CHEMBL6109149 | E223 stage 1: 0 new compounds (all already in pool, extraction or dev HTS) | none new | CHECKED via ChEMBL cache; paper not read |

## H. Datasets and caches added since the last update

| key | reference | id | used for | role | status |
|---|---|---|---|---|---|
| ChEMBL_KCNQ2_E74b_cache | ChEMBL KCNQ2 targets CHEMBL2476, CHEMBL2221348, CHEMBL2362996, CHEMBL2363063 (E74b cache: 394, 481, 38, 0 rows) | ChEMBL | E223 stage 1 hunt: 302 usable rows over 26 documents; 0 candidate unseen series (>=5 new A, >=5 new I, range >=1.0) | document-level novelty audit | used |

## I. Internal tools added 2026-11-25 (no literature)

| key | reference | id | used for | role | status |
|---|---|---|---|---|---|
| Post_CRO_folder | Post_CRO folder: e229e / e229c / e229d / e229f / e229_round1_package / e231 / e228 copies, 00_check_lab_file.py, hit_followup.py, HOW_TO_RUN_POST_CRO.md | internal | after the lab results | none (descriptive) | DECLARED 2026-11-25 |

## Open items
- Paper candidates: HN37 (J Med Chem 2021), Ostacolo 2020, Yang BMCL 2018 and Bock 2019 were READ 2026-11-21 and are in the pool (e167_new_paper_compounds_2.csv): NOT held out. Still not obtained: GRT-X Neuropharmacology 2022 (1 compound), ML252 J Med Chem 2012 (DOI 10.1021/jm300700v, verified 2026-11-25, numeric IC50/EC50 in Tables 2-4), AbbVie BMCL 2019 (DOI 10.1016/j.bmcl.2019.08.007, title not re-verified). Correction 2026-11-25: an earlier version of this line listed the first four as not obtained.
- Held patents: Xenon, Kerui, Mingde, Xyzagen EP4308545 (texts needed). Humanwell US 2026/0049061 A1 was supplied and extracted 2026-11-25 (binned; E230b only).
- BMS US7135472: 4 compounds, mapping not possible from the PDF text.
- E208 I labels (35 not in pool) and E201/E202 I labels could be added as W negatives in a later retrain: declare first.
- Registry rows for the A/B/C/D/E sections were carried over from 2026-11-21 except the status updates listed above.
- Registry update 2026-11-25: Cheung 2012, AbbVie 2019 and Humanwell US 2026/0049061 A1 moved from candidate/held to EXTRACTED (E230); Qian EJMC 2024 was not re-extracted. Held-out status: these rows are used only in E230/E230b (retrospective), never as training rows without a declared retrain.
