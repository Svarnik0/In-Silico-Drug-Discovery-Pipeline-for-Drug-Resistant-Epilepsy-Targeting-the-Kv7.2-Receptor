# E229 round-1 assay specification (send with e229e_order_sheet.csv; never send e229e_master.csv)

Purpose: confirm or reject Kv7.2 (KCNQ2) opener activity of 292 blinded compounds at EC50 <= 10 uM, reproducibly and specifically.

REQUIRED
1. Target: human KCNQ2 (Kv7.2) homomeric channel in a stable HEK293 or CHO line. KCNQ2/KCNQ3 heteromer data are welcome in addition, not instead.
2. Format (state which one in the quote): automated patch clamp (preferred) or Tl+ flux. For flux, a parental-line run at the same concentrations is mandatory.
3. Concentration-response: 8 points, 0.01-30 uM (half-log steps), DMSO <= 0.3 %, >= 3 wells (flux) or >= 4 cells (patch) per concentration. Report EC50, Hill slope and Emax relative to the reference opener.
4. Reference/positive control on every plate: retigabine (pore, W236-dependent) or ML213; ICA-069673 as VSD-site reference if available. Report the reference EC50 per run.
5. Two independent runs (separate days, fresh dilutions). A compound counts only if both runs give EC50 <= 10 uM.
6. Counter-screen: every compound in the parental/null line at the top concentration (30 uM) and, for compounds active in the target line, a full curve; report 'parental_active' 0/1 (active = >= 30 % of the reference response or a visible concentration-response).
7. Compound QC: identity (LC-MS) and purity >= 85 % reported per compound; precipitation or solubility problems flagged in notes.
8. Hits (both runs <= 10 uM, parental inactive) receive a W236L-mutant counter-test; reported, not scored.
9. Blinding: the lab sees only blind ids. Results are returned in e229e_results_TEMPLATE.csv format, unmodified, including the inactives and failures.
NOT NEEDED: any claim about mechanism, binding site, selectivity over other Kv7 channels (nice to have, outside the decision rules).
