# Log extract: 08_burned_sets_and_pool_checks

E199-E213: scoring of newly burned sets, negatives checks, pool retrain checks

Sections copied verbatim from docs\experiment_log.md (the full log stays the authoritative record). Line numbers refer to the full log as of 2026-11-25.

Contents:
- line 3916: E199 extraction (2026-11-23; H. Lundbeck A/S, US10590067B2 = US12508239 family, 3-hydroxy carboxamides, Kv7.2/7.3 openers; extraction only)
- line 3923: E200 extraction (2026-11-23; US20240316020A1 'Novel Pyridine Compounds', N-(pyridin-4-ylmethyl) spiro-alkyl ureas, Kv7.2 enhancers; extraction only)
- line 3932: E201 — extraction: Biohaven WO2023164536A1 (pyrazolyl amides/ureas/carbamates), 2026-11-23
- line 3941: E202 / E203 — extraction of the sparse PDFs added to the pool of extractions, 2026-11-23
- line 3963: E203 amendment (2026-11-24)
- line 3980: E204 declaration (2026-11-24, BEFORE it is run; scripts\e204_prescreen_new_sets.py)
- line 3988: E204 result (user run, 2026-11-24; descriptive)
- line 3996: E205 declaration (2026-11-24, BEFORE it is run; scripts\e205_score_lundbeck.py)
- line 4004: E206 declaration (2026-11-24, BEFORE it is run; scripts\e206_e200_pool_check.py)
- line 4007: E205 result (user run, 2026-11-24; reading applied as declared)
- line 4014: E206 result (user run, 2026-11-24)
- line 4018: E207 / E208 — extraction of two new families (user's "start with 1": find a new locked family), 2026-11-24
- line 4025: E204 rerun result (user run, 2026-11-24; E207 and E208 added; descriptive)
- line 4030: E209 declaration (2026-11-24, BEFORE it is run; scripts\e209_e208_pool_check.py)
- line 4033: E210 declaration (2026-11-24, BEFORE it is run; scripts\e210_score_ono.py)
- line 4038: E209 result (user run, 2026-11-24; reading applied as declared)
- line 4043: E210 result (user run, 2026-11-24; reading applied as declared)
- line 4051: E211 declaration (2026-11-24, BEFORE it is run; scripts\e211_negatives_e208.py)
- line 4058: E211 result (user run, 2026-11-24; reading applied as declared)
- line 4066: E212 declaration (2026-11-24, BEFORE it is run; scripts\e212_retrain_pool.py) — retrain pool change
- line 4080: E212 result (user run, 2026-11-24; reading applied as declared)
- line 4088: E213 declaration (2026-11-24, BEFORE it is run; scripts\e213_within_series_e201.py) — within-series discrimination
- line 4097: E213 result (user run, 2026-11-24; reading applied as declared)

---

## E199 extraction (2026-11-23; H. Lundbeck A/S, US10590067B2 = US12508239 family, 3-hydroxy carboxamides, Kv7.2/7.3 openers; extraction only)
Source: the activity table of US10590067B2 (read through Google Patents) and of US12508239 (Justia); the two tables are identical (same 21 examples, 38 EC50 values), so the continuations US11434199B2, US12258305B2 and US12508239 are treated as ONE family (their pages were not all reachable; the US11434199 and US12258305 pages were not read, so any extra examples they might add are not included). Assay: thallium influx in HEK cells expressing human Kv7.2/Kv7.3 (P2A construct), AUC normalised to a plate reference compound that the text does not name; column 'EC50, nM'.
Structures: chemical names printed in the patent (examples 1 to 21) -> OPSIN; formula and InChIKey by RDKit; all 21 parsed. The a/b isomer pairs share the name text (they differ at the carbinol), so the carbinol stereocentre is left unassigned and ONE row is kept per example (flat structure) with both EC50 values in value_printed; example 22 (a/b, 3-hydroxy-N-[(1R)-2-methoxy-1-[3-(trifluoromethoxy)phenyl]ethyl]-4,4-dimethylpentanamide) has a name but no EC50 in the table read, so it is excluded. The name text of 5 compounds is ambiguous on the amine stereodescriptor (5, 6) and was entered as in the patent text. No printed masses were available for a mass check; formula/structure checks were by name only (lower confidence than the Simcere and Biohaven extractions).
Label rule (fixed here BEFORE any model use): ACTIVE (A) if the more potent isomer has EC50 <= 10,000 nM (the general project rule); all 21 examples qualify (best EC50 220 to 3,500 nM), so the set has no inactives and cannot test negatives. A stricter secondary tier (best EC50 <= 1,000 nM) holds 7 compounds (ex 1, 2, 7, 8, 9, 10, 21) and is for reporting only.
Overlap: 0 of the 21 flat structures are in the existing extractions (InChIKey block 1, sandbox copy). The overlap with the ChEMBL block cannot be checked in the sandbox; the scoring script reports max Tanimoto to the pool. The chemotype (N-(1-arylethyl) amide of a 3-hydroxy acid with OCF3 or OCH2CF3 aryl) is related to the (S)-1/(S)-2 acrylamides and to Lu AA41178-type amides, so it is probably not fully unseen.
Combined table now: 1,364 rows, 1,205 unique structures (sandbox copy). The family is NOT in any locked list and has not been scored; whether it is W-weak is unknown until a similarity/band check or a declared run.


## E200 extraction (2026-11-23; US20240316020A1 'Novel Pyridine Compounds', N-(pyridin-4-ylmethyl) spiro-alkyl ureas, Kv7.2 enhancers; extraction only)
Source: Table 1 of US20240316020A1 (Justia text): 32 numbered examples with the compound name and 'Kv7.2 EC50 (uM)', no qualifiers. The page text does not describe the assay (cell line, readout, reference compound) and the applicant is not shown on the page; the subject matches EP4433472 'Pyridine compounds as Kv7.2 enhancers' (Icagen LLC and F. Hoffmann-La Roche AG, priority 19.11.2021), but the identity of the two is an inference, not verified. The stated preferred thresholds are EC50 < 1 uM and < 3 uM. Tables A to C (selectivity, microsomal clearance, Kv7.4) were not extracted.
Structures: names printed in Table 1 -> OPSIN; all 32 parsed; flat structures: 29 (ex 17 = 27, and ex 25 = 26 = 28 are the same flat structure; they were merged, keeping the best EC50 and listing every value). No masses are printed, so the check is by name only.
Label rule (fixed here BEFORE any model use, same as E199): ACTIVE if the best EC50 <= 10 uM; all 29 qualify (best EC50 0.02 to 8.43 uM), so there are no inactives. Secondary tier for reporting: best EC50 <= 1 uM (23 of 29), and <= 0.1 uM (ex 4, 5, 7, 11, 13, 29 and 6).
Chemotype: urea of a (2-substituted pyridin-4-yl)methylamine with a spirocyclic alkyl or oxa-spiro amine; no amide-NH-aryl pharmacophore of the retigabine, ICA or XEN1101 type is present, so this is the best candidate for a genuinely W-weak family found so far (prediction: IN-band share low, below 30 %; not verified, the pool comparison is done by the user's scripts).
Overlap: 0 of 29 flat structures are in the existing extractions (sandbox copy; the ChEMBL block cannot be checked here).
Biohaven pyrazolyl siblings: WO2023164538A1 and WO2023164536A1 (pyrazolylacetamides, same date as WO2023164537 = E192) have the example list (Table 1) and the activity table (Table 2, legend: No activity < 0.15, + 0.15 to 0.7, ++ > 0.7 of retigabine at 10 uM, same as E192) only as IMAGES; they cannot be read from the page text. Examples 1 to 7 appear in the text with LC-MS only. To extract them the PDFs are needed (as for E192). Caveat: they are siblings of E192 (already burned and in the pool), so they are not unseen chemotypes.
Combined table now: 1,393 rows, 1,234 unique structures (sandbox copy). Not in any locked list; not scored.


## E201 — extraction: Biohaven WO2023164536A1 (pyrazolyl amides/ureas/carbamates), 2026-11-23
Source: attached image-only PDF. Table 1 (name, printed mass) → OCR (tesseract, grid crops) → OPSIN → RDKit formula/InChIKey, mass check (within 1.2–1.6 of printed MW/[M+H]); Table 2 activity symbols joined by example number.
Label rule (same as E192): "++" (>0.7 of retigabine 30 µM at 10 µM) = A, "+" (0.15–0.7) = G, "−" (<0.15) = I.
Result: 553 compounds written (A 336, G 170, I 47; 481 unique flat structures). Excluded: examples 330, 331, 346, 347, 472 (blank in Table 2), 497 (absent), compounds ≥ 560 (untested). 566/568 names verified by mass; 249 and 250 differ by +14 Da from the printed mass but name and drawing agree on the page image (patent mass error), kept and flagged. A few OCR name errors repaired by hand or by mass-guided parenthesis repair; unresolved stereo descriptors were dropped (flat structure).
Status: SIBLING of E192 (same Biohaven pyrazole scaffold), not a clean unseen family. Not scored. Use only after the E197 pool decision; if scored it is declared first.


## E202 / E203 — extraction of the sparse PDFs added to the pool of extractions, 2026-11-23
E202 Biohaven WO2023164538 (N-H pyrazolyl amides/carbamate): 7 compounds, names from the examples text -> OPSIN; Table 2 activity ++ A (1, 2, 4, 6, 7), + G (5), − I (3). Example 1 is printed as 3,3-difluorocyclobutyl while its synthesis text says tetrafluoro; the printed name was used. Sibling of E187/E192/E201, not a new family.
E203 NeuroSearch US8178544 (2,3-diamino-quinazolinones): only C1 (150 %) and D2 (290 %) of the 7 tabulated compounds (C1, C3, C5, C11, C19, D2, F1) have names in the text; all labelled A (current increase). The other five are not extractable from the text layer.
US7135472 (BMS): NOT added. Table 1 lists examples 2, 4, 17, 31 (EC50 0.327, 0.123, 0.0007, 1.24 uM) but the example names/structures for 2–46 are not in the PDF text; mapping them would be a guess. The patent's claimed names (without example numbers) are not tied to the values.
E202 mass check (printed M+H): examples 1–5 agree with the structures; example 6 prints 362 while the named structure gives 350 (likely a patent typo, name and route text agree), kept and flagged.


## E203 amendment (2026-11-24)
Added F1 (N-(2-diethylamino-6-hydroxy-4-oxo-4H-quinazolin-3-yl)-2-(3,5-difluorophenyl)acetamide, 110 % of baseline) labelled G (barely above baseline). The name was read from the two-column PDF text (position next to its code); the layout makes this a reading, not a printed link: flagged. E203 now has 3 compounds (C1 A, D2 A, F1 G); C3, C5, C11, C19 remain unrecoverable (no names in the patent text; checked the Google Patents text too). US7135472 (BMS) judged not worth extracting: the (S)-1 acrylamide family is already in the pool; example numbers 2/4/17/31 cannot be tied to structures.


## E204 declaration (2026-11-24, BEFORE it is run; scripts\e204_prescreen_new_sets.py)
Question: which of the newly extracted sets lie far from the E197 training pool, i.e. which could be W-weak unseen families? Trains and scores nothing with W or C; the pool is unchanged. Needs models\c_production.joblib (E197) and the e199–e203 rows csv files.
Measure: max Morgan Tanimoto (the E198 fingerprint) of each compound to the whole pool; median and quartiles; shares IN (>= 0.55), BORDER (0.40–0.55), OUT (< 0.40), >= 0.70; the same to the dev HTS positives; Butina 0.60 group counts. Bands are declared here for the first time (thresholds chosen before seeing any number).
Reference: each of the 23 E196 families against the REST of the pool, with the logged E196 Wb; Spearman(median similarity, Wb) printed (descriptive).
Declared reading: a CANDIDATE set (E199 Lundbeck, E200 Icagen/Roche) is a W-WEAK CANDIDATE if (a) its median max-similarity to the pool <= the median of the medians of the 8 informative E196 families (Wb < 0.90) AND (b) BORDER+OUT share >= 0.50. Both qualify → both get a scoring run; one → that one; neither → no W-weakness test is declared (recall check only). E201/E202 (siblings of E192) and E203 (3 compounds) are shown for context and are not candidates.
Prediction (mine, before the run): E200 Icagen/Roche has the larger distance (pyridine-urea, no aryl-amide pharmacophore): median 0.30–0.45, W-WEAK CANDIDATE true; E199 Lundbeck median 0.35–0.55 (hydroxy-amides near the acrylamide families), borderline on condition (a); E201 median above 0.60 (sibling of E192, mostly IN); E202 mixed; Spearman(median similarity, Wb) positive, 0.3–0.6. If similarity does not predict Wb (rho < 0.2), distance to the pool is a weak guide and I will say so.
Limits: similarity to the pool is a proxy for W's difficulty, not W's score; Lundbeck and Icagen/Roche are all-active sets, so any later scoring run tests recall and ranking against decoys only, not discrimination.


## E204 result (user run, 2026-11-24; descriptive)
Pool 1,030 compounds in 24 families; threshold (a) = 0.406 (median of the 8 informative families' median similarities). Spearman(family median similarity to the rest of the pool, E196 Wb) = +0.725 over 23 families: distance from the pool goes with a weaker W, so this pre-screen is a useful guide.
E199 Lundbeck: 21 compounds, 3 groups, median max-sim 0.357 (q25 0.342, q75 0.366), IN 0, BORDER 0.095, OUT 0.905, none >= 0.70 → W-WEAK CANDIDATE (a and b true). E200 Icagen/Roche: all 29 compounds have max-sim 1.000 to the pool (>= 0.70: 100 %) → already in the pool, NOT an unseen set, not a candidate. E201 Biohaven 164536: median 0.514 (IN 0.40, BORDER 0.41, OUT 0.20), 481 unique structures; E202: median 0.633; E203: median 0.412 (3 compounds).
READING (as declared): scoring run to be declared for E199 only.
Prediction check (mine): E200 median 0.30–0.45 and W-weak → WRONG (it is already in the pool; likely the same series as the Icagen family of 76, not verified); E199 median 0.35–0.55 and borderline → median in range, qualifies; E201 median above 0.60 → WRONG (0.514); E202 mixed → right; Spearman 0.3–0.6 → 0.725 (stronger than predicted).
Disclosure: E196 used the bands IN >= 0.50 / BORDER 0.35–0.50 / OUT < 0.35; E204 declared 0.55 / 0.40 instead (my choice, made without checking E196). For E199 the conclusion is unchanged: its third quartile is 0.366, so IN is 0 under both definitions and BORDER+OUT stays 1.0; condition (a) does not use the bands. E200's IN share is 100 % under both.
Consequence: E200 is not a test set. Because its compounds are already in the pool, its presence in the Icagen data is another reminder that every set must be checked against the pool before it is called unseen (E204 does that).


## E205 declaration (2026-11-24, BEFORE it is run; scripts\e205_score_lundbeck.py)
One-time scoring of E199 (Lundbeck US10590067, 21 compounds, all A, not in the pool, none >= 0.70 to it) with the E197 production scorers (bagged production W, the single W that feeds C, C, GF). Nothing is trained; no gate moves.
Metric: cw-AUC against 50 property-matched MLSMR decoys per compound (as E196: caliper 0.10 x std of the B0 score, nearest 50 in the standardised property space, ties half, cluster-weighted over Butina-0.60 groups of the positives); evaluable if >= 70 % of the positives have 50 decoys and the plain B0 check is within [0.42, 0.58]. Also: percentile of each compound against the whole MLSMR reference, shares >= 0.90 and >= 0.95, per-group values, the lowest-ranked compounds.
Deviation from E196 (declared): the matching scaler is fitted on the pool plus the MLSMR set (E196 also included the MEDCHEM pool).
Declared reading: not evaluable → percentiles only. Evaluable: W cw-AUC >= 0.90 → UNINFORMATIVE; W < 0.90 → INFORMATIVE, and C is SUPPORTED on this set only if C − W >= +0.05, else NOT SUPPORTED. 3 groups: no bootstrap interval; this is one descriptive read of a small all-active set, not a proof of generalization and not a discrimination test (no negatives).
Prediction (mine, before the run): evaluable; W cw-AUC 0.75–0.90 (similarity 0.357 sits with Knopp, Biohaven2023b and OSTACOLO, whose Wb are 0.64–0.80), about 65 % chance informative; C − W between 0.00 and +0.08 (the E196 informative-set mean was +0.108); the lowest-percentile compounds are the non-acrylamide-like hydroxy-amides.
Limits: single company, one patent, 21 compounds, 3 groups; Lundbeck's chemistry is related to the acrylamide families in the pool, so a high W would not show generalization to a truly new chemotype.


## E206 declaration (2026-11-24, BEFORE it is run; scripts\e206_e200_pool_check.py)
Descriptive check, nothing trained or scored: for the 29 E200 compounds, nearest pool compound, its family, similarity, flat-structure identity (InChIKey first block). Reading: if >= 90 % are flat-identical to pool compounds and >= 90 % have the same nearest family, E200 duplicates that family's source and is closed as a test set; otherwise the compounds with similarity < 0.99 are listed. Prediction (mine): the nearest family is Icagen (76 compounds) for most; >= 90 % identical (US20240316020 is the US filing of the series already in the Icagen set).


## E205 result (user run, 2026-11-24; reading applied as declared)
E199 Lundbeck: 21 unique actives, max similarity to the pool median 0.357, max 0.469 (none near 0.70). Butina-0.60 groups: 1 (all 21 in one group; the project's butina() takes 0.60 as a distance cutoff, E204 used similarity 0.60 and found 3: a convention difference, no consequence here except that the cw mean equals the plain mean and there is no group structure to read). 21 of 21 compounds have 50 matched decoys; plain B0 check 0.524; EVALUABLE.
cw-AUC vs 50 matched MLSMR decoys: W bagged 0.997, W single 0.997, C 0.957, GF 0.825. Percentile vs the whole MLSMR set: W median 0.999, >= 0.90 for 21/21, >= 0.95 for 21/21; C median 0.994, >= 0.90 21/21, >= 0.95 20/21. Lowest W percentile 0.980 (COC-F2 hydroxy-amide).
READING (as declared): UNINFORMATIVE (W 0.997 >= 0.90): W already ranks this family; C is not supported here (C − W = −0.040).
Prediction check (mine): evaluable ✓; W cw-AUC 0.75–0.90 ✗ (0.997); informative ✗; C − W 0 to +0.08 ✗ (−0.040).
Interpretation limits: one chemotype (N-(1-arylethyl) 3-hydroxy-amides, the same aryl-ethyl-amide pharmacophore as the BMS/acrylamide families in the pool), actives only, library-style decoys: this is a recall result on a new company's series, not a discrimination test. The pre-screen similarity (E204) flagged it as far from the pool while W scored it 0.997, so max Tanimoto did not predict W here (the across-family Spearman +0.725 is a family-level trend, not a per-set rule). Together with E198 (W AUC 0.982 vs C 0.977, fewer non-opener false positives) this is a second descriptive result with W >= C; E196 (dev, informative families) still favours C over W; the two are not reconciled by any of these runs. C stays NOT CONFIRMED.


## E206 result (user run, 2026-11-24)
All 29 E200 compounds (Icagen/Roche US20240316020) are flat-identical to pool compounds of the Icagen family (29/29, similarity 1.0). READING (as declared): E200 DUPLICATES the pool family Icagen: closed as a test set. Prediction check: right (nearest family Icagen, >= 90 % identical). It is the US filing of the series already in the pool.
Consequence: of the E199–E203 extractions, only E199 was unseen and it is now scored once (E205); E201/E202 are siblings of E192 (pool at the next retrain), E203 is too small.


## E207 / E208 — extraction of two new families (user's "start with 1": find a new locked family), 2026-11-24
E207 Ono US10196358 (aryl ureas/amides, KCNQ2/3 thallium flux in CHO, ECrtg50 = EC50 relative to retigabine 10 uM): 54 rows, 47 unique flat structures. Names printed in the examples -> OPSIN (OCR text layer with column crops; hyphen/bracket repairs; no printed masses, so structures are checked by name only). Table 1 values read from the page images. Label rule (declared before any use): EC50 <= 10 uM = A; Comparative Example 1 (> 10 uM) = I. 53 A, 1 I. Comparative Example 2 (0.2 uM) is included as A. Very few inactives: this is an actives-only set for practical purposes.
E208 Biohaven US12351559 (N-(1-substituted-benzimidazol-2-yl) amides, Kv7.2/7.3 QPatch fold increase at 3 uM): 145 examples, 127 unique flat structures. Names from Table 1 re-OCRed at 400 dpi in column crops -> OPSIN (38 names repaired by hand from the page image; 3 isoxazole examples 45/47/48 read as 3-methylisoxazol-5-yl, the OCR printed '@'); mass check against printed LCMS m/z (loose, within -0.8/+2.2 of MW); examples 91-94 and 101 print an m/z that differs from the named structure, name and printed formula agree on the page image, kept and flagged; m/z not read for 105, 110, 139. Activity (Table 2) read by ink width of the symbol (clean at 400 dpi): +++ 4, ++ 21, + 74, +/- 44, example 104 '+ (at 1 uM)'. Legend: '-' < 1.2-fold, '+++' > 6-fold over baseline; the cut-offs of the middle bins are not printed.
Label rule for E208 (declared here, before any scoring): +++ and ++ = A, + (including example 104) = G, +/- = I. This is my choice (the legend gives no numeric cut-offs for + / ++); it is stricter than counting all pluses as active and it puts 44 compounds in I, so the set has real negatives. Result: A 25, G 76, I 44. Nothing is scored.
Status: E208 is probably a sibling of the Knopp US9481653 benzimidazole family already in the pool; the pre-screen decides (E204 with both sets added). E207 chemotype (aryl urea/amide with trifluoromethyl carbinol) is unlike the pool in my expectation, so it is the better W-weak candidate. Neither is scored or added to the pool yet; a scoring run is declared before it is run.
Prediction (mine, before the E204 rerun): E207 median max-sim 0.30-0.45, W-weak candidate true; E208 median max-sim 0.45-0.65 (sibling), not a candidate.


## E204 rerun result (user run, 2026-11-24; E207 and E208 added; descriptive)
E207 Ono: 54 rows, 47 unique, 15 groups, median max-sim 0.336 (q25 0.301, q75 0.380), IN 0, BORDER 0.093, OUT 0.907, none >= 0.70 -> W-WEAK CANDIDATE (a and b true). E208 Biohaven benzimidazole: 145 rows, 127 unique, median 1.000 (q25 0.860), 95.9 % >= 0.70 -> NOT a candidate; it is largely already in the pool.
READING (as declared): scoring run to be declared for E199 (done, E205) and E207.
Prediction check (mine): E207 median 0.30-0.45 and candidate -> right (0.336). E208 median 0.45-0.65 sibling -> WRONG (1.000): it is not a sibling but mostly a duplicate of pool compounds (the pool family is presumably built from the same compounds via ChEMBL or the Knopp patent). Same lesson as E200: check the pool before calling a set unseen.


## E209 declaration (2026-11-24, BEFORE it is run; scripts\e209_e208_pool_check.py)
Descriptive check, nothing trained or scored: for the E208 compounds, nearest pool compound, its family, similarity, flat identity (InChIKey first block). Reading: if >= 90 % are flat-identical to pool compounds and >= 90 % share one nearest family, E208 DUPLICATES that family and is closed as a test set; otherwise the non-identical compounds (similarity < 0.99) are listed and only those could count as unseen. Prediction (mine): ~90 % identical, nearest family Knopp; the other ~10 % (R3 variants, 5-methyl, 7-fluoro) are the new part, too few to score.


## E210 declaration (2026-11-24, BEFORE it is run; scripts\e210_score_ono.py)
One-time scoring of E207 (Ono US10196358, 53 A, the single I not scored, 47 unique, 15 Butina groups, not in the pool, none >= 0.70) with the E197 production scorers, exactly as E205 (cw-AUC vs 50 property-matched MLSMR decoys, caliper 0.10 x std B0, same evaluability rule, same scaler deviation). Nothing is trained; no gate moves; refuses a second run without --force-rescore.
Declared reading (as E205): not evaluable -> percentiles only. Evaluable: W cw-AUC >= 0.90 -> UNINFORMATIVE; W < 0.90 -> INFORMATIVE, and C is SUPPORTED on this set only if C - W >= +0.05, else NOT SUPPORTED. With 15 groups a bootstrap interval over groups is not computed; descriptive.
Prediction (mine): evaluable; W cw-AUC 0.70-0.90 (similarity 0.336 is the lowest of any set yet and Ono's aryl-urea/trifluoro-carbinol chemotype is far from the pool; ~70 % informative); C - W between -0.05 and +0.10; lowest percentiles on the ureas without the carbinol. This is the first set that tests W on a chemotype the pool does not contain, so a W >= 0.90 here would be the strongest evidence yet, but still actives-only against library decoys, and it does not replace a prospective CRO test.


## E209 result (user run, 2026-11-24; reading applied as declared)
All 145 E208 rows have the Knopp family as nearest family. 105 of 145 (72 %) are flat-identical to pool compounds; 40 are not (similarity 0.59-0.96, mostly 0.69-0.88). READING (as declared): NOT a clean duplicate (72 % < 90 %). Prediction check (mine): ~90 % identical -> WRONG (72 %); nearest family Knopp -> right.
Added after the run (descriptive, from the label column): the 40 non-identical rows (36 unique structures) are 39 I and 1 A; the 105 identical rows are 76 G, 24 A, 5 I. So the pool already holds essentially every compound of this patent that is active or G, and what is new is almost only the +/- (inactive) analogues. Consequence: E208 gives no new positives (one A), so no AUC can be built on it; the only possible use is a negatives check: how many of the 36 new inactives the production W/C score high (false-positive rate against the family it knows). Not declared; if wanted it is a new declaration.
Also: 105 pool compounds being identical to a patent whose examples were not in my extractions before means the Knopp/ChEMBL source and this Biohaven patent share their active compounds (the patent is the source of the pool's Knopp family). E208 is therefore not added to the pool as new data except for the 40 inactives, at the next retrain (pool change declared first).


## E210 result (user run, 2026-11-24; reading applied as declared)
E207 Ono: 46 unique actives, max similarity to the pool median 0.338 (max 0.508). Butina groups (project convention, 0.60 as distance): 3, sizes 44/1/1, i.e. effectively one chemotype (E204 found 15 with similarity 0.60: convention difference again; the 15 in my declaration should have read "1 effective group").
Only 14 of 46 positives have 50 matched decoys and the plain B0 check is 0.583 -> NOT EVALUABLE (declared reading): percentiles only, no cw-AUC reading. (The printed cw values, W 0.782, W single 0.800, C 0.772, GF 0.479, are descriptive on 14 compounds and one group; they are not a result.)
Percentile vs the whole MLSMR set (not property-matched): W bag median 0.974, >= 0.90 for 91 %, >= 0.95 for 76 %; C median 0.993, >= 0.90 100 %, >= 0.95 87 %. Lowest W percentiles 0.46-0.92 (imidazolylmethyl, isoxazolylmethyl, THF-methyl ureas with the carbinol aryl).
Prediction check (mine): evaluable -> WRONG; W 0.70-0.90 -> not testable; C-W -> not testable; lowest percentiles on ureas without the carbinol -> wrong (all but one have it).
Reading: W and C rank an unseen urea chemotype mostly in the top few percent of the MLSMR library (recall), with a weaker tail (W 9 % below 0.90) and C above W on percentile. This is a recall observation on one chemotype against unmatched decoys, not a discrimination test and not evidence for or against C under the declared rule (the rule needed an evaluable cw-AUC).
Housekeeping: the output file is named reports\e210_lundbeck_scores.csv (a leftover name in my script); contents are Ono. e210_result.json is correct.


## E211 declaration (2026-11-24, BEFORE it is run; scripts\e211_negatives_e208.py)
Negatives check, nothing trained, no gate moves. Set: the unique E208 compounds labelled I (+/- in Table 2) that are NOT flat-identical to a pool compound (E209: 36 unique structures). Scorers as E210 (bagged production W, single W, C, GF) from models\c_production.joblib.
Metric: share of these inactives whose percentile against the whole MLSMR set is >= 0.90 and >= 0.95 (an MLSMR random compound gives 10 % / 5 %), W bag, C, GF. Context rows (in the training pool, therefore leaky and only for comparison): E208 compounds flat-identical to the pool, split A / G / I.
Declared reading: a scorer DISCRIMINATES if its share >= 0.90 is <= 25 %, is FALSE-POSITIVE-PRONE if >= 50 %, MIXED between. C is BETTER than W on this check only if its share >= 0.90 is lower by >= 10 percentage points. Nothing here can confirm C.
Prediction (mine): W share >= 0.90 about 60-85 % (close analogues of training actives, similarity 0.6-0.96 to Knopp), i.e. FALSE-POSITIVE-PRONE; C within 10 points of W (NOT BETTER); the in-pool A/G context shares above 95 %. If W is clearly lower (<= 25 %) the model is selective inside a family and that is genuinely informative.
Caveats (declared): "+/-" is not necessarily inactive (it lies between the < 1.2-fold bin and +), so some of these may be weak actives; one non-identical compound is A and is not in this set; compounds are near training actives, so a similarity-based model is expected to score them high. This is a within-family selectivity stress test, not a generalization test.


## E211 result (user run, 2026-11-24; reading applied as declared)
Sets after flat-structure dedup: new inactives 35 (not 36: one pair collapses), in-pool context A 23, G 66, I 2.
New inactives (E208 "+/-", not in the pool): W bag share >= 0.90 = 1.00, >= 0.95 = 1.00, median percentile 1.000; C 1.00 / 1.00 / 1.000; GF share >= 0.90 = 0.11. In-pool context A and G: W and C 1.00 / 1.00 (median 1.000), GF 0.30 / 0.29; in-pool I (2): W and C 1.00.
READING (as declared): W FALSE-POSITIVE-PRONE (1.00), C FALSE-POSITIVE-PRONE (1.00), C NOT BETTER than W.
Prediction check (mine): false-positive-prone -> right in direction but the share was 1.00, above my 60-85 %; C not better -> right; in-pool context > 95 % -> right.
Interpretation: W and C are saturated (percentile 1.000) for every compound of this chemotype, whether the patent calls it ++ or +/-; they recognise the benzimidazole amide scaffold and carry no information about potency or activity inside it. Percentiles of 1.000 also mean the tie/saturation limits resolution: any within-series ranking from W or C on this chemotype is noise. GF (HTS-only chemprop) puts only 11 % of the new inactives above 0.90 against 29-30 % of in-pool A/G, a small but opposite-direction selectivity (it has not seen the family); it is not a proof (one family, +/- may not be inert, no matched design).
Consequence: (1) "W recalls an unseen chemotype" (E205, E210) and "W cannot rank inside a chemotype" (E211) are the same fact: the models are chemotype recognisers. (2) The CRO test must therefore be designed on chemotypes (which series to order from), and within-series choice must not rely on W/C ranking. (3) The 35 inactives are the first measured negatives for the Knopp-type family; at the retrain they are added as negatives, declared first, and whether W then separates them (the real test of within-family learning) needs a held-out part of this set, so split them before the retrain (declare which). No gate moved; C remains NOT CONFIRMED.


## E212 declaration (2026-11-24, BEFORE it is run; scripts\e212_retrain_pool.py) — retrain pool change
Why: the reminder for the retrain fired (E201/E202 to be added); E199 (Lundbeck, scored once in E205) and E207 (Ono, scored once in E210) are burned as tests (their one-time reads are logged; both are descriptive and neither changed a gate); E208/E211 produced the first measured negatives of the Knopp-type family.
Recipe: unchanged E197 (patched copy). Pool additions, label A only, flat dedup after everything already in the pool, appended after E185_ALL: Biohaven2023c = E201 + E202 (grouped with the other Biohaven families for the leave-one-family-out similarity exclusion); Lundbeck = E199; Ono = E207. Not added: E200 (already in the pool, E206), E203 (3 compounds, would join SMALL_POOLED and break the cached family), E208 actives (already in the pool, E209), the G and I labels of E201/E202 (A only, as Knopp), PDFs not extracted (BMS US7135472 five compounds, Xenon, Kerui, Humanwell, Mingde, Xyzagen).
Explicit negatives (new, declared): the E208 inactives not in the pool (35) sorted by InChIKey first block; every third (positions 0, 3, 6, ...) = 12 HELD OUT; the other 23 enter the W training block as label-0 rows (literature indicator = 1, weight 1, not replicated, on top of the 20 matched MEDCHEM negatives per positive). Not used by C. The 2 E208 I that are flat-identical to pool positives are skipped. The 23 are 0.5 % of the training negatives, so I expect little effect: that is a property of the design, not a tuned choice.
Pass 1 (LOFO) is computed for E185_ALL and the three new families; the other 23 families reuse the E196 cache (their out-of-family W did not see the new families: disclosed). C is refitted on all families (27 expected). Outputs go to new names (c_production_v2.joblib, w_production_v3.joblib, phase3_table_newC2.csv, e212_production_info.json, e212_heldout_negatives.csv); the E197 production files stay as the previous version.
Declared reading (held-out negatives, descriptive): within-family learning if the share of the 12 held-out inactives at W-bag percentile >= 0.90 is <= 0.50; otherwise NOT LEARNED. E211 before the retrain: 1.00. Also reported: C share, GF, the 23 trained inactives (in-sample), previous-vs-new W Spearman on the vendor table, top-50/top-100 overlap, C coefficients (a sign flip of a large coefficient is a warning, not a gate).
Prediction (mine): families in the meta-model 27 (pool grows by about 336 + 21 + 46 minus dedup); held-out W share >= 0.90 stays 0.83-1.00 -> NOT LEARNED (23 negatives among tens of thousands cannot teach a chemotype boundary); new-vs-old W Spearman on the vendor table 0.90-0.97 (the Biohaven pyrazole block is the largest addition); C coefficients keep their signs (logitW and maxsim_lit positive, maxsim_HTS negative).
Consequence declared: after this run NO locked family remains. E185_ALL, E187-E192, E195, E199, E207 are all development. Any further claim of generalization needs a NEW unseen family (checked against the pool with E204 first) or the prospective CRO test; the CRO selection rule (option 2) is the next step.
Backward note: E205 (Lundbeck), E210 (Ono), E211 are in-sample for the v2 models; their results stand only as the one-time reads already logged.


## E212 result (user run, 2026-11-24; reading applied as declared)
Pool additions: Biohaven2023c 317 new rows (E201+E202 A, after dedup), Lundbeck 21, Ono 46; pool 1030 -> 1414 positives in 27 families (largest Biohaven2023c 317, Angelini 200). Meta-model families 27 (as predicted). Pass 1 computed for Biohaven2023c, E185_ALL, Lundbeck, Ono. E196 reading carried over: W input single for C, u from 5 subsample members, variant s. MEDCHEM negatives kept 36,031 of 36,037.
C coefficients (new vs E197): logitW +0.426 (+0.378), logitGF +0.751 (+0.767), maxsim_HTS -0.604 (-0.466), maxsim_lit +0.922 (+0.934), u -0.177 (-0.180), logitW*maxsim_lit +0.653 (+0.600), interaction +0.100 (+0.070). No sign flip; prediction right.
Held-out inactives (12): W bag share >= 0.90 = 1.00 (median 1.000), C 1.00 (median 1.000); E211 before: 1.00/1.00. READING (as declared): NOT LEARNED. In-sample trained inactives (23): W 1.00, C 1.00, i.e. even the 23 negatives W was trained on stay at percentile 1.000 against the MLSMR set. Prediction (NOT LEARNED, share 0.83-1.00) right.
Vendor table (2000): new vs previous production W Spearman 0.960 (predicted 0.90-0.97, right), top-50 overlap 34, top-100 overlap 73. Spearman(W, C) 0.757, top-50 overlap 17, top-100 overlap 46 (the two rankings disagree on more than half of their top-100, which is why both are kept for any selection).
Interpretation: 23 negatives among ~36,000 MEDCHEM negatives and ~1,400 positives cannot move W inside a chemotype that the pool covers with 400+ positives; the explicit negatives did not even bring the trained inactives below the top percentiles. Within-family discrimination needs either many more measured negatives of the family, or a weighting of them (not declared, not tuned), or a different model; it is a known limit and relevant for the CRO plan (select across chemotypes, not within a series by W/C).
Status: c_production_v2.joblib and w_production_v3.joblib are the current production models; the E197 files remain as v1. No locked family remains. C NOT CONFIRMED. phase3_table_newC2.csv is the current ranked vendor table.


## E213 declaration (2026-11-24, BEFORE it is run; scripts\e213_within_series_e201.py) — within-series discrimination
Question (from E211/E212): do the production scores separate actives from inactives INSIDE a series? E211/E212 showed both at percentile 1.000, but the percentile saturates and only inactives were scored; raw scores were never compared and the actives were in training.
Set: E201 (Biohaven WO2023164536; labels A 336, G 170, I 47 before dedup), unique structures not flat-identical to a pool compound of the E197 v1 production models (models\c_production.joblib, trained before E201 entered the pool; the sibling family E192 is in training, so this is not a clean new-family test: disclosed). Nothing trained, no gate moved.
Metrics: AUC A vs I (primary), A vs G, G vs I for raw W bag logit, W percentile (tied at the top), raw C score, C percentile, GF percentile, and the baseline maxsim_lit (nearest-neighbour similarity to the v1 pool); Butina-0.60 group bootstrap 95 % interval (2000 group resamples, seed 213); the same AUCs on the subset with maxsim_lit < 0.70.
Declared reading (A vs I, raw W): PRESENT if AUC >= 0.70 and lower bound > 0.50; WEAK if the point is 0.60-0.70 (or point >= 0.60 with lower bound <= 0.50); ABSENT if < 0.60. W ADDS BEYOND SIMILARITY if W AUC exceeds the maxsim_lit AUC by >= 0.05. C BETTER than W if +0.05 (WORSE if -0.05, else C ~ W).
Prediction (mine): A vs I raw W AUC 0.60-0.75 (WEAK, possibly PRESENT with a wide interval, only 47 I); the maxsim_lit baseline similar (0.60-0.75), so W does not add beyond similarity; C ~ W; percentile-W AUC lower than raw-W AUC because of ties; GF near 0.5; A vs G lower than A vs I.
Caveats (declared): one family with a sibling in training; I is the "-" bin and G the middle bin of the Biohaven symbols (G and I may be weak actives); A includes compounds close to training actives. Descriptive. C stays NOT CONFIRMED whatever the result; this does not replace the prospective CRO test.
Note: E213 uses the v1 models, which stay on disk; do not delete models\c_production.joblib before it runs (the v2 retrain E212 already contains E201).


## E213 result (user run, 2026-11-24; reading applied as declared)
E201 not in the v1 pool: A 302, G 135, I 44 (unique), 15 Butina groups (project convention), maxsim_lit < 0.70 for 286/107/40.
A vs I: W raw 0.470 [0.257, 0.605] (subset < 0.70: 0.475); W pct 0.479; C raw 0.495 [0.348, 0.635]; C pct 0.492; GF 0.445 [0.076, 0.557]; maxsim_lit 0.508 [0.397, 0.730].
A vs G: W raw 0.485 [0.347, 0.533]; C raw 0.435; GF 0.493; maxsim_lit 0.442. G vs I: W raw 0.489; C raw 0.557 [0.434, 0.766]; GF 0.449; maxsim_lit 0.562.
READING (as declared): within-series discrimination ABSENT (A vs I raw W AUC 0.470); W DOES NOT ADD BEYOND SIMILARITY (baseline 0.508); C ~ W (0.495).
Prediction check (mine): W 0.60-0.75 (WEAK) -> WRONG, it is at chance (0.47) and below the prediction's lower end; baseline similar -> right (0.51); C ~ W -> right; percentile below raw -> not observed (0.479 vs 0.470, tie effect negligible here); GF near 0.5 -> right (0.445); A vs G lower than A vs I -> not observed (all at chance).
Interpretation: on 481 E201 compounds the production scores, the GF score and the nearest-neighbour similarity all sit at AUC 0.43-0.56 for every pairing (A/G/I): none of them carries within-series information. Every interval includes 0.5 for W and C. Caveats as declared: one family with a sibling in training, 15 groups (wide intervals), G/I are Biohaven's symbol bins (labels may be noisy near the boundaries, the '+' bin spans more than a threshold step); a failure of all three scorers equally also says that nothing about overall chemotype resemblance orders potency inside this scaffold.
Consequence: the E211/E212 saturation is not an artefact of the percentile cap: the raw scores do not separate A from I either. W and C are chemotype recognisers with no within-series potency signal; they must not be used to choose compounds inside a series (CRO selection: choose chemotypes with both rankings, within-series choice by medicinal-chemistry SAR or a separate potency model). A potency/SAR model trained on the extracted numeric patent values (Ono ECrtg50, Knopp EC50, Biohaven symbols, NeuroSearch %, E208 symbols) would be a different, separately declared model; none exists yet. C stays NOT CONFIRMED.


