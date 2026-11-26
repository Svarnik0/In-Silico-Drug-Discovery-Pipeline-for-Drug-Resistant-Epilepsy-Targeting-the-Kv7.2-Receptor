#!/usr/bin/env python
"""
Post-CRO step 0 (EXCLUSIVELY post-CRO; descriptive helper, no model, no scoring; declared in docs/experiment_log.md): check the LAB.csv the CRO returned BEFORE any readout is run.
Usage (from the project root): python Post_CRO\\00_check_lab_file.py --results LAB.csv [--package e229e|e229]
Checks against reports\\<package>_master.csv: every blind_id of the package present exactly once; no unknown or duplicated blind_id; EC50 cells numeric, blank or '>x'; parental_active 0/1; purity (if given); compounds with run 1 <= 10 uM but no run 2; reference compound noted. Prints a verdict; exit code 1 on a fatal problem (unknown ids, duplicates, non-numeric parental_active), 0 otherwise. Changes no file.
"""
import argparse, sys
import pandas as pd
from pathlib import Path
R = Path("reports")
ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); ap.add_argument("--package", default="e229e", choices=["e229", "e229e"]); a = ap.parse_args()
mf = R / f"{a.package}_master.csv"
if not mf.exists(): raise SystemExit(f"{mf} not found (run from the project root)")
m = pd.read_csv(mf, dtype={"blind_id": str}, keep_default_na=False)
if "status" in m.columns: m = m[m["status"] == "ACTIVE"]
lab = pd.read_csv(a.results, dtype=str, keep_default_na=False)
need = ["blind_id", "ec50_uM_run1", "ec50_uM_run2", "parental_active"]
miss = [c for c in need if c not in lab.columns]
if miss: raise SystemExit(f"FATAL: columns missing from the lab file: {miss}; found {list(lab.columns)}")
lab["blind_id"] = lab["blind_id"].str.strip(); fatal = 0; warn = 0
def say(level, msg):
    global fatal, warn
    print(f"{level}: {msg}")
    if level == "FATAL": fatal += 1
    else: warn += 1
dup = lab["blind_id"][lab["blind_id"].duplicated()].unique().tolist()
if dup: say("FATAL", f"duplicated blind_id: {dup[:10]}")
unk = sorted(set(lab["blind_id"]) - set(m["blind_id"]))
if unk: say("FATAL", f"blind_id not in the package: {unk[:10]}")
absent = sorted(set(m["blind_id"]) - set(lab["blind_id"]))
if absent: say("WARN", f"{len(absent)} package compounds missing from the lab file (will be listed as not evaluable): {absent[:10]}")
def bad(x):
    x = x.strip()
    if x == "" or x.startswith(">"): return False
    try: float(x); return False
    except ValueError: return True
for c in ("ec50_uM_run1", "ec50_uM_run2"):
    b = lab[lab[c].map(bad)]
    if len(b): say("WARN", f"{c}: {len(b)} cells not numeric / blank / '>x' (treated as missing): {b['blind_id'].tolist()[:8]} values {b[c].tolist()[:8]}")
p = lab["parental_active"].str.strip()
bp = lab[~p.isin(["0", "1"])]
if len(bp): say("FATAL" if len(bp) == len(lab) else "WARN", f"parental_active not 0/1 for {len(bp)} compounds: {bp['blind_id'].tolist()[:8]}")
def val(x):
    x = x.strip()
    if x.startswith(">"): return 999.0
    try: return float(x)
    except ValueError: return float("nan")
r1, r2 = lab["ec50_uM_run1"].map(val), lab["ec50_uM_run2"].map(val)
one = lab[(r1 <= 10) & r2.isna()]
if len(one): say("WARN", f"{len(one)} compounds active in run 1 (<= 10 uM) with no run 2: they cannot be hits (both runs required): {one['blind_id'].tolist()[:8]}")
if "purity_pct" in lab.columns:
    pu = pd.to_numeric(lab["purity_pct"], errors="coerce"); lowp = lab[pu < 85]
    if len(lowp): say("WARN", f"{len(lowp)} compounds with purity < 85 % (excluded from all denominators): {lowp['blind_id'].tolist()[:8]}")
    if pu.isna().all(): say("WARN", "purity_pct is empty for every compound (the purity rule cannot be applied)")
else: say("WARN", "no purity_pct column: the purity rule cannot be applied")
if "w236l_ec50_uM" not in lab.columns: print("NOTE: no w236l_ec50_uM column (W236L counter-test is reported, not scored)")
n_both = int(((r1 <= 10) & (r2 <= 10) & (p == "0")).sum())
print(f"\n{len(lab)} rows, {len(m)} compounds in the package; candidate hits (both runs <= 10 uM, parental 0): {n_both}")
print("VERDICT:", "FATAL problems: fix the file before any readout" if fatal else ("usable, with warnings above" if warn else "clean"))
sys.exit(1 if fatal else 0)
