# Post_CRO: how to run everything after the CRO results come back

Run every command from the PROJECT ROOT (`C:\Users\Nick\PycharmProjects\pythonProject5`), env `kcnq2_project`, e.g. `python Post_CRO\e229e_top100_package.py readout ...`.
These are COPIES of the scripts in `scripts\`; the shim at the top lets them import project modules. If you edit a script in `scripts\`, copy it here again (copies can drift). Production models are never touched.

## Which scripts are EXCLUSIVELY post-CRO
- `00_check_lab_file.py` (new, intake check of the lab file)
- `hit_followup.py` (new, prints hit flags + E228 commands)
- `e228_make_analogue_file.py` (needs a confirmed hit)
- `e228_followup_ranker.py` commands `rank` and `evaluate` (its `train`/`selftest` are pre-lab; those two are not needed again here)

Usable before AND after (only the post-CRO command is listed below): `e229e_top100_package.py` (build = pre, readout = post), `e229c_precro_calls.py` (call = pre, readout = post), `e229d_logp_predictions.py` (predict = pre, readout = post), `e229_round1_package.py` (original 20-pair package; readout = post), `e229f_flag_report.py` (flags; either time), `e231_logp_calibration.py` (retro = pre, fit = post).

## Lab file format (LAB.csv)
Required: `blind_id, ec50_uM_run1, ec50_uM_run2, parental_active` (0/1). Optional: `purity_pct, emax_pct_ref, w236l_ec50_uM, notes`. EC50 blank or `>30` = inactive/missing. Use the blind_id from the order sheet only.

## Order (package e229e; replace `FINAL` by one tag and use the SAME tag everywhere; never reuse a tag)
0. `python Post_CRO\00_check_lab_file.py --results LAB.csv --package e229e`  (fix FATAL items before going on)
1. `python Post_CRO\e229e_top100_package.py readout --results LAB.csv --tag FINAL`  -> `reports\e229e_readout_FINAL.json`, `reports\e229e_hits_FINAL.csv` (R1 model vs controls, R2 AUC of -rank, R3 logP>=4 vs <4)
2. `python Post_CRO\e229c_precro_calls.py readout --package e229e --results LAB.csv --tag FINAL`  (checks the 4-point calls)
3. `python Post_CRO\e229d_logp_predictions.py readout --package e229e --results LAB.csv --tag FINAL`  (logP band lifts, discordant pairs, AUC, borderline counts)
4. `python Post_CRO\e231_logp_calibration.py fit --results LAB.csv --tag FINAL --package e229e`  (refit of the logP zones; reported, nothing adopted)
5. `python Post_CRO\e229f_flag_report.py --package e229e`  (only if `reports\e229e_flags_PRIVATE.csv` does not exist yet)
6. `python Post_CRO\hit_followup.py --package e229e --tag FINAL`  (flags of each confirmed hit + ready E228 commands)
7. Per hit, run the printed E228 commands (`e228_make_analogue_file.py`, then `e228_followup_ranker.py rank`). Later, when analogue results exist: `python Post_CRO\e228_followup_ranker.py evaluate ...` (see `--help`). E228 is unvalidated; it needs >= 8 purchasable analogues per family.

For the original 20-pair package use `--package e229` in steps 0, 2, 3, 5, 6 and `python Post_CRO\e229_round1_package.py readout --results LAB.csv --tag FINAL` instead of step 1.

## Warnings
- Do not send the master or any `*_PRIVATE.csv` to the CRO or anyone else.
- Delete the `qian` row from `reports\e228_prospective_log.csv` before E228 round 2.
- Log every result in `experiment_log.md` with the readings exactly as declared; no gate moves; C stays NOT CONFIRMED unless the declared rule says otherwise. Retrospective numbers are never logged as prospective hits.
- Compounds with purity < 85 % are excluded from all denominators.
