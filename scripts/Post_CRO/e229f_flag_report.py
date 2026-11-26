#!/usr/bin/env python
"""
E229f (descriptive; declared in docs/experiment_log.md): FLAG REPORT for a built package. Joins every flag column of reports\\phase3_table_newC2.csv onto reports\\<package>_master.csv by canonical SMILES and writes reports\\<package>_flags_PRIVATE.csv (blind_id first) plus a summary by arm. No call is made and nothing is filtered; production untouched.
Usage: python scripts\\e229f_flag_report.py [--package e229|e229e]
COUNTED in n_flags (E28/E29/E35): tier_flag (tier LESS_RELIABLE), herg_flag, pgp_both (P-gp and ABCB1 models both flag), sa_class CAUTION/FAIL, pains, cross_active_1511.
SHOWN, NOT COUNTED, each for a stated reason (build_phase3_table.py): bbb_caution (BBB model failed its anti-seizure-drug validation, E27), dili_flag (failed validation, flags 84 % of the library), abcg2_flag (91 % positive training set: uninformative), cyp_n_inhib (screening inhibition, 38 % of marketed anti-seizure drugs flagged), efflux_votes, flux_artefact_risk (thiocarbonyl, E24), avail_status (not verified), cross_active_2648.
"""
import sys as _sys, pathlib as _pl  # Post_CRO: make the scripts\ modules importable from Post_CRO\
for _d in (_pl.Path(__file__).resolve().parent, _pl.Path(__file__).resolve().parent.parent / "scripts"):
    if _d.is_dir() and str(_d) not in _sys.path: _sys.path.insert(0, str(_d))
import argparse
import pandas as pd
from pathlib import Path
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
R = Path("reports")
COLS = ["n_flags", "tier", "herg_flag", "herg_p", "pgp_both", "pgp_flag", "abcb1_flag", "pgp_p", "abcg2_flag", "sa_class", "pains", "cross_active_1511", "cross_active_2648",
        "bbb_caution", "bbb_votes", "bbb_own_p", "dili_flag", "efflux_votes", "cyp_n_inhib", "flux_artefact_risk", "avail_status"]

def can(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return Chem.MolToSmiles(m) if m else None

ap = argparse.ArgumentParser(); ap.add_argument("--package", default="e229e", choices=["e229", "e229e"]); a = ap.parse_args()
mf = R / f"{a.package}_master.csv"
if not mf.exists(): raise SystemExit(f"{mf} not found")
m = pd.read_csv(mf, dtype={"blind_id": str}, keep_default_na=False)
if "status" in m.columns: m = m[m["status"] == "ACTIVE"].copy()
t = pd.read_csv(R / "phase3_table_newC2.csv"); t["can"] = t["smiles"].map(can)
have = [c for c in COLS if c in t.columns]; print("flag columns found in the vendor table:", have, "| not found:", [c for c in COLS if c not in t.columns])
m["can"] = m["smiles"].map(can)
j = m.merge(t[["can"] + have].drop_duplicates("can"), on="can", how="left", suffixes=("_m", ""))
first = [c for c in ("blind_id", "arm", "stratum", "pair", "rank_best", "logP") if c in j.columns]
out = R / f"{a.package}_flags_PRIVATE.csv"; j[first + have + ["smiles"]].to_csv(out, index=False)
arm = "arm" if "arm" in j.columns else "stratum"
print(f"matched {int(j[have[0]].notna().sum())} of {len(j)} compounds to the vendor table")
for c in have:
    if j[c].dtype == bool or set(j[c].dropna().astype(str).str.lower().unique()) <= {"true", "false"}:
        print(f"  {c:20s} flagged: " + ", ".join(f"{k} {int((g[c].astype(str).str.lower() == 'true').sum())}/{len(g)}" for k, g in j.groupby(arm)))
print(f"written {out} (KEEP PRIVATE)")
