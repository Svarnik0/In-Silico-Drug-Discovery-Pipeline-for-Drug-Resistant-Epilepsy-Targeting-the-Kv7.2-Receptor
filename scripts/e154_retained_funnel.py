#!/usr/bin/env python
"""
E154 (declared in docs/experiment_log.md BEFORE it is run): where do the W236L-RETAINED compounds go between the screen and the 39 of E128c, and can any be recovered? Descriptive counting; no model, no scores.
Start: every screen compound active in the W236L patch clamp (AID 2558, column r58 == 'active'; E128 text: 82 of 788 tested positives). Sequential stages, each counted as unique compounds: S0 r58 active; S1 standardisable and unique by standardised SMILES; S2 primary-active (out == 'active'); S3 confirmed (r87 == 'active'); S4 not parental-active (r82 != 'active'); S5 sulfonylpyrimidine series removed (E121 SMARTS); S6 split: with a dev row (DEV) / dev CID but no dev row (dropped in E128c) / NON-DEV. E128c's retained set = S5 minus the dropped ones (expected 39).
Also, for every compound that fails a stage, the single stage(s) it fails (reason columns), so that the effect of relaxing ONE filter alone can be counted. Descriptive extras: r83 status (the other counter-screen column the E128 population did not use) of the 39.
Fixed classification of filters (before seeing counts): QUALITY filters = S2 primary-active, S3 confirmed, S4 parental-clean, S5 series: relaxing them would admit unconfirmed, nonspecific or single-chemotype compounds and is NOT proposed. BOOKKEEPING filters = S1 (standardisation/duplicates) and the 'dev CID but no dev row' drop: relaxing these only recovers compounds lost to housekeeping.
Reading (fixed now): RECOVERABLE if bookkeeping alone accounts for >= 10 retained compounds that pass all four quality filters (a larger E128d is then declared); NOT RECOVERABLE otherwise (the 39 is the usable population under the E128 rules; more retained compounds need other data or measurements).
Predictions: NOT RECOVERABLE ~85 %; the 82 -> 39 gap is mostly S3/S4/S5 (confirmation, parental screen, series).
Outputs: reports/e154_retained_funnel.csv (one row per retained compound: cid, std, flags per stage, reason, stratum), counts printed. Usage: python scripts\\e154_retained_funnel.py [--workers 8]
"""
from __future__ import annotations

import argparse

import pandas as pd
from rdkit import Chem

STAGES = ["S1_std_unique", "S2_primary_active", "S3_confirmed", "S4_parental_clean", "S5_not_series"]
QUALITY = ["S2_primary_active", "S3_confirmed", "S4_parental_clean", "S5_not_series"]


def funnel(p):
    """p: one row per retained compound with boolean columns for each stage plus 'dev_row','is_dev'. Returns the sequential table and the single-filter counts."""
    seq, ok = [("S0 r58 active", len(p))], pd.Series(True, index=p.index)
    for s in STAGES:
        ok &= p[s]
        seq.append((s, int(ok.sum())))
    fails = {s: int((~p[s]).sum()) for s in STAGES}
    only = {s: int((~p[s] & p[[t for t in STAGES if t != s]].all(axis=1)).sum()) for s in STAGES}
    return seq, fails, only


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from common import DIRS, ensure_directories
    from e121_reactive_negatives import SERIES
    from e130_strength_recovery import setup, std
    ensure_directories()
    R, raw, smi_col, dev, devcids, devset, par = setup(a.workers, False)
    r = raw[raw["r58"].eq("active")].copy()
    print(f"screen rows with r58 == 'active': {len(r)}")
    r["std"] = [std(s) for s in r[smi_col]]
    first = {}
    for i, s in enumerate(dev["smiles_std"]):
        if isinstance(s, str) and s not in first:
            first[s] = i
    r["S1_std_unique"] = r["std"].notna() & ~r["std"].duplicated(keep="first")
    r["S2_primary_active"] = r["out"].eq("active")
    r["S3_confirmed"] = r["r87"].eq("active")
    r["S4_parental_clean"] = ~r["r82"].eq("active")
    r["S5_not_series"] = [not (Chem.MolFromSmiles(s) is not None and Chem.MolFromSmiles(s).HasSubstructMatch(SERIES)) if isinstance(s, str) else True for s in r[smi_col]]
    r["dev_row"] = [first.get(s, -1) for s in r["std"]]
    r["is_dev"] = (r["dev_row"] >= 0) | r["cid"].isin(devcids)
    seq, fails, only = funnel(r)
    print("\nSequential funnel (unique retained compounds):")
    prev = None
    for name, n in seq:
        print(f"   {name:22s} {n:5d}" + (f"   (-{prev - n})" if prev is not None else ""))
        prev = n
    print("\nPer filter: compounds failing it / failing it ALONE (all other filters passed):")
    for s in STAGES:
        print(f"   {s:22s} {fails[s]:5d} / {only[s]:5d}   [{'QUALITY' if s in QUALITY else 'BOOKKEEPING'}]")
    allok = r[STAGES].all(axis=1)
    f = r[allok]
    n_dev, n_nodev_row, n_non = int((f["dev_row"] >= 0).sum()), int(((f["dev_row"] < 0) & f["is_dev"]).sum()), int((~f["is_dev"]).sum())
    print(f"\nPassing S1-S5: {len(f)} = DEV with a dev row {n_dev} + dev CID without a dev row (dropped in E128c) {n_nodev_row} + NON-DEV {n_non}; E128c used {n_dev + n_non} (expected 39).")
    print(f"r83 status of those used in E128c (descriptive): " + str(f[(f['dev_row'] >= 0) | ~f['is_dev']]["r83"].fillna("untested").value_counts().to_dict()))
    qual_pass = r[QUALITY].all(axis=1)
    book = int((qual_pass & ~r["S1_std_unique"]).sum()) + n_nodev_row
    print(f"\nBookkeeping-only losses among compounds passing all four quality filters: not standardisable/duplicate {int((qual_pass & ~r['S1_std_unique']).sum())} + dev CID without dev row {n_nodev_row} = {book}")
    reason = []
    for _, x in r.iterrows():
        bad = [s for s in STAGES if not x[s]]
        reason.append(",".join(bad) if bad else ("dev_cid_no_row" if (x["dev_row"] < 0 and x["is_dev"]) else "USED"))
    out = r.assign(reason=reason)[["cid", "std", "out", "r87", "r82", "r83", "r58", *STAGES, "dev_row", "is_dev", "reason"]]
    out.to_csv(R / "e154_retained_funnel.csv", index=False)
    print(f"\nREADING (as declared): {'RECOVERABLE' if book >= 10 else 'NOT RECOVERABLE'} (bookkeeping-only losses {book}, threshold 10)")
    print("written reports/e154_retained_funnel.csv")


if __name__ == "__main__":
    main()
