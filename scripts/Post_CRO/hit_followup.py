#!/usr/bin/env python
"""
Post-CRO step 6 (EXCLUSIVELY post-CRO; descriptive helper, no model, no scoring; declared in docs/experiment_log.md): for each confirmed hit of a readout, print its arm, logP, flags (from reports\\<package>_flags_PRIVATE.csv, made by e229f_flag_report.py before or after the lab) and the ready-to-run E228 follow-up commands.
Usage (from the project root): python Post_CRO\\hit_followup.py --package e229e --tag FINAL
Needs reports\\<package>_hits_<tag>.csv (written by the readout; hits file columns include blind_id and smiles). Changes no file; the commands are only printed. E228 needs >= 8 purchasable analogues per hit family and is an UNVALIDATED tool; the per-hit warning is printed.
"""
import argparse
import pandas as pd
from pathlib import Path
R = Path("reports")
ap = argparse.ArgumentParser(); ap.add_argument("--package", default="e229e", choices=["e229", "e229e"]); ap.add_argument("--tag", required=True); a = ap.parse_args()
hf = R / f"{a.package}_hits_{a.tag}.csv"
if not hf.exists(): raise SystemExit(f"{hf} not found: run the readout of this package with --tag {a.tag} first")
h = pd.read_csv(hf, dtype={"blind_id": str})
ff = R / f"{a.package}_flags_PRIVATE.csv"
fl = pd.read_csv(ff, dtype={"blind_id": str}) if ff.exists() else None
if fl is None: print(f"NOTE: {ff} not found: run  python scripts\\e229f_flag_report.py --package {a.package}  to see the flags of the hits")
print(f"{len(h)} confirmed hit(s) in {hf}\n")
for k, r in enumerate(h.to_dict("records"), 1):
    print(f"HIT {k}: {r['blind_id']}  arm/stratum {r.get('arm', r.get('stratum', '?'))}  rank_best {r.get('rank_best', '?')}  logP {float(r.get('logP', float('nan'))):.2f}")
    if fl is not None:
        row = fl[fl["blind_id"] == r["blind_id"]]
        if len(row):
            row = row.iloc[0]
            cols = [c for c in ("n_flags", "herg_flag", "pgp_both", "pgp_flag", "abcb1_flag", "abcg2_flag", "pains", "sa_class", "bbb_caution", "dili_flag", "cyp_n_inhib", "flux_artefact_risk", "avail_status") if c in fl.columns]
            print("   flags: " + ", ".join(f"{c}={row[c]}" for c in cols))
            print("   (counted: n_flags, herg, pgp_both, sa_class, pains; shown not counted: bbb_caution, dili, abcg2, cyp, efflux)")
    print(f'   python scripts\\e228_make_analogue_file.py --hit-smiles "{r["smiles"]}" --out e228_files\\analogues_{a.tag}_hit{k}.csv')
    print(f"   python scripts\\e228_followup_ranker.py rank --analogues e228_files\\analogues_{a.tag}_hit{k}.csv --name {a.tag}_hit{k}")
    print()
print("E228 is an UNVALIDATED tool; run it only for hit families with >= 8 purchasable analogues; the verdict rule needs >= 3 evaluable families (>= 5 A and >= 5 I each).")
