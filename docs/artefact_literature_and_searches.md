# Artefact removal in the Kv7.2 (KCNQ2) project: literature and search list

Prepared 2026-11-18. **This is a reading and search list, not an experiment.** It is deliberately kept out of `docs\experiment_log.md`: nothing here has gates, nothing has been run, and nothing is adopted. If an item below is ever turned into an analysis (for example the Tox21 autofluorescence idea in section 5), it gets its own declaration in the log with numeric gates BEFORE it is run.

**Verification status.** Items marked VERIFIED were seen in a web search or fetch this session. Items marked RECALLED are from memory (title, year and journal may be wrong) and must be checked before anything is cited or relied on. No PubChem AID in this file has been checked against PubChem.

---

## 1. Why this list exists

- About 40 % of the dev HTS positives (189 of 476) are parental-cell artefacts (active in AID 2282, the parental-cell counter-screen).
- Every computational route tried so far failed to separate artefacts from clean openers or failed to replicate (structure, properties, assay history, fingerprint bits, scaffolds, the 2287 response, Badapple, top-N purity, an artefact-trained model; E84a to E106).
- Remaining open routes: external data on optical interference and cell-background Tl+ flux, other labs' knowledge about this assay type, and the reliable but out-of-scope route (a parental-cell counter-screen of the top shortlist).

## 2. Search strings

### 2.1 Assay interference in general
- `"assay interference" compounds high-throughput screening review`
- `"pan-assay interference" OR PAINS "limitations" OR "context dependent"`
- `"frequent hitters" "promiscuous compounds" prediction machine learning`
- `"false positives" HTS "hit triage" "counter screen" cheminformatics`
- `"nuisance compounds" OR "assay artifacts" drug discovery`

### 2.2 Fluorescence and Tl+-flux-specific problems
- `thallium flux assay potassium channel "false positives" OR artifacts OR interference`
- `FluxOR OR "thallium-sensitive dye" potassium channel screening parental cells`
- `"fluorescence interference" compounds "autofluorescence" cell-based assay`
- `Tox21 autofluorescence HEK293 HepG2 profiling`
- `"membrane potential dye" screening artifacts ion channel`

### 2.3 Cell-line background and endogenous channels
- `CHO cells endogenous potassium channels OR transporters background thallium flux`
- `HEK293 endogenous channels "background currents" screening counter-screen`
- `"parental cell line" counter-screen ion channel screening hit validation`

### 2.4 Computational approaches to interference and promiscuity
- `"Hit Dexter" frequent hitter prediction`
- `Badapple promiscuity scaffold`
- `"dark chemical matter"`
- `"aggregation advisor" OR "colloidal aggregators" prediction`
- `"luciferase inhibitors" OR "AlphaScreen interference" prediction models`
- `"machine learning" "assay interference" "experimental labels" curated`
- `"liability predictor" assay interference`

### 2.5 Statistics and data side
- `"label noise" high-throughput screening machine learning`
- `"learning from noisy labels" bioactivity`
- `"hit confirmation" "false discovery" HTS confirmatory dose-response`
- `"conformal prediction" OR "applicability domain" screening hits`

### 2.6 Ion-channel and KCNQ context
- `KCNQ2 openers "thallium flux" screen probe report`
- `ML213 OR ML252 KCNQ2 probe report Johns Hopkins Ion Channel Center`
- `"KCNQ" opener "off-target" OR "selectivity" "W236" retigabine site`
- `2-sulfonylpyrimidine cysteine reactive electrophile OR "SNAr" covalent`

## 3. Papers to look up

| Topic | Paper | Status |
|---|---|---|
| Fluorescence profiling of a compound library | Simeonov et al., "Fluorescence spectroscopic profiling of compound libraries", J Med Chem 2008 ([PubMed 18363325](https://pubmed.ncbi.nlm.nih.gov/18363325)) | Existence VERIFIED by search; contents not read |
| PAINS | Baell and Holloway, J Med Chem 2010 | RECALLED |
| PAINS, follow-up | Baell and Nissink, ACS Chem Biol 2018 ("Seven year itch") | RECALLED |
| PAINS critiques | Dahlin et al., J Med Chem 2015; Capuzzi et al., J Chem Inf Model 2017 ("Phantom PAINS") | RECALLED |
| Frequent-hitter prediction | Stork et al., "Hit Dexter 2.0", J Med Chem 2019 | RECALLED |
| Promiscuity scaffolds | Yang et al., Badapple, J Cheminform 2016 | RECALLED |
| Dark chemical matter | Wassermann et al., Nat Chem Biol 2015 | RECALLED |
| Aggregation | Irwin et al., "An aggregation advisor for ligand discovery", J Med Chem 2015 | RECALLED |
| Luciferase inhibition in libraries | Auld et al., profiling of chemical libraries for luciferase inhibitory activity (a related page appears in the same search as Simeonov 2008) | Existence of a paper on this topic seen in search; authors and year RECALLED |
| Thallium flux | Weaver et al., J Biomol Screen 2004 | RECALLED |
| KCNQ probes | ML213 and ML252 probe reports and papers (Johns Hopkins Ion Channel Center) | RECALLED |
| David et al. 2019 (AstraZeneca interference models) | ChemMedChem 2019 | RECALLED; the AUC figure quoted earlier in the project is UNVERIFIED and must not be cited |

## 4. Where to search

- **Google Scholar and PubMed**: quoted phrases from section 2, then "Cited by" on the PAINS, Simeonov and Hit Dexter papers.
- **Europe PMC**: full text (PubMed Central pages were blocked from the analysis environment, so full text should be read from the user's own browser).
- **PubChem BioAssay**: search "counter screen" together with thallium, CHO or HEK; search "autofluorescence" and "spectroscopic profiling"; search the Tox21 assay list.
- **ChEMBL**: assay descriptions containing "parental", "counter-screen", "background".
- **ChemRxiv and bioRxiv**: recent machine-learning work on interference.
- **Semantic Scholar and Connected Papers**: citation neighbourhoods from one good paper.
- **NCATS Tox21 assay pages**: [Tox21 Assays](https://ncats.nih.gov/tox21/projects/assays) (listed in search; not read in detail).

## 5. Idea under consideration (not an experiment): Tox21 and NCATS autofluorescence profiling as an external signal for optical interference

**What was verified this session.** The Tox21 autofluorescence assay protocol document ([tox21-spec-hepg2-p1.pdf](https://opendata.ncats.nih.gov/public/tox21/assay/slp/tox21-spec-hepg2-p1.pdf)) describes measuring compound autofluorescence in HepG2 and HEK293 cells in 1536-well plates (cells incubated 18 h, compound added, 1 h, read), in three channels: green Ex/Em 485/535 nm (FITC-like; control fluorescein), blue 405/460 nm (control triamterene), red 540/590 nm (control Rose Bengal). Reported HepG2 performance: Z' 0.33 (blue), 0.77 (green), 0.65 (red). The compound number and the PubChem AID were not stated in that document. Compound sources were NTP, EPA and NCGC collections.

**Not verified (to check before any use).**
- Which fluorescent dye and wavelengths the KCNQ2 primary screen (AID 2239) used, from the AID 2239 description. If the dye is fluorescein-like (about 490 / 525 nm), the green channel would be the relevant one; this is an inference, not a fact.
- Whether the Tox21 library and the MLSMR library (the AID 2239 library) overlap enough to give labels for our 795 compounds. The Tox21 collection is largely environmental chemicals and drugs; the MLSMR is a diverse screening library. A small overlap is likely, which limits direct label transfer and would turn this into an applicability-domain question.
- The PubChem AIDs for the Tox21 autofluorescence data and for the older NCGC fluorescence spectroscopic profiling of about tens of thousands of library compounds (Simeonov 2008 context). AID numbers recalled from memory (the 580-600 range) are NOT reliable and are not listed here.

**What it could and could not show if later turned into an analysis.** It could test whether a compound's optical interference (green-channel autofluorescence) predicts parental-cell activity (AID 2282) for the overlap compounds, and, if the overlap is large enough, give a trainable optical-interference label. It cannot address Tl+ entry through endogenous channels, membrane effects or reactive chemistry, which are the other candidate mechanisms. Any such analysis would need a pre-declared gate, the overlap count first, and an applicability-domain statement.

## 6. Reading checklist (for each paper)

1. What assay technology and cell line? How close is it to a Tl+-flux assay in CHO or HEK cells?
2. How were artefact labels obtained (experimental counter-screen, or substructure alerts)?
3. Were models validated on compounds structurally unrelated to training (cluster-grouped or time split)?
4. What was the base rate of artefacts, and what was reported at a fixed clean-retention (for example 90 %)?
5. Is the data public, and does it overlap the MLSMR (PubChem) compounds used here?
