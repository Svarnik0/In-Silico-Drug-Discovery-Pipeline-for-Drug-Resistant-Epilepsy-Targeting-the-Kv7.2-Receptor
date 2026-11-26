#!/usr/bin/env python
"""
E129 (declared in docs/experiment_log.md BEFORE it is run): are the EC50 values of ChEMBL assay CHEMBL1614242 (36 compounds; PubChem mode-of-action electrophysiology; cell type labelled W236L by ChEMBL; E124b) wild-type potencies that could supply extra potency labels (issue 1), or mutant-line values?
Reads reports\\e124b_assay_activities.csv (E124b output), the AID 2558 / 2287 tables, hts_split.csv, reports\\e91_series_members.csv. Optional best-effort online fetch of the PubChem AID 2603 description (printed, not gated).
Test: share of the matched compounds (standardised InChIKey first block) that are ACTIVE in AID 2558 (the W236L patch-clamp screen: 91 of 940 active). If the 36 EC50s were measured on the W236L line they should almost all be 2558-active; if on wild type, they are the confirmed hits in general and the share should be near the base rate of confirmed hits.
Reading (fixed now): MUTANT-LINE-LIKELY if share >= 0.80; WILD-TYPE-LIKELY if share <= 0.30; otherwise UNRESOLVED. Needs >= 20 of the 36 matched to AID 2558 results, else CANNOT BE RESOLVED. Also reported: share active in 2287 (all of them should be).
Decision (as declared): the EC50s are offered as extra potency labels for issue 1 ONLY under WILD-TYPE-LIKELY and with >= 15 compounds not in the dev HTS. Under MUTANT-LINE-LIKELY they are recorded as a small W236L-retained potency set (descriptive) and NOT used for potency. Under UNRESOLVED nothing is used.
Descriptive: EC50 median and range overall, series members versus others, number in the dev HTS.
Predictions: MUTANT-LINE-LIKELY ~60%; WILD-TYPE-LIKELY ~10%; UNRESOLVED ~30%; usable for potency ~8%.
Usage: python scripts\\e129_chembl_potency_assay_check.py [--no-net]
"""
import argparse
import re

import numpy as np
import pandas as pd
import requests
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey

from chem_utils import standardize
from common import DIRS
from e121_reactive_negatives import SERIES
from pubchem_kcnq2_fetch import table

RDLogger.DisableLog("rdApp.*")


def key(s):
    m = standardize(s) if isinstance(s, str) else None
    return MolToInchiKey(m)[:14] if m is not None else None


def outcomes(aid, ext):
    t = table(aid, ext)
    t["out"] = t["PUBCHEM_ACTIVITY_OUTCOME"].astype(str).str.lower()
    smi = [c for c in t.columns if "SMILES" in c.upper()][0]
    d = {}
    for s, o in zip(t[smi], t["out"]):
        k = key(s)
        if k and o in ("active", "inactive"):
            d[k] = "active" if (o == "active" or d.get(k) == "active") else "inactive"
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-net", action="store_true")
    a = ap.parse_args()
    R, P = DIRS["reports"], DIRS["processed"]
    ext = R.parent / "data" / "external" / "pubchem"
    act = pd.read_csv(R / "e124b_assay_activities.csv")
    act["ec50_uM"] = pd.to_numeric(act["value"], errors="coerce") / 1000.0
    act["ik"] = [key(s) for s in act["smi"]]
    act["series"] = [bool(Chem.MolFromSmiles(s) is not None and Chem.MolFromSmiles(s).HasSubstructMatch(SERIES)) if isinstance(s, str) else False for s in act["smi"]]
    sp = pd.read_csv(P / "hts_split.csv")
    dev_k = {key(s) for s in sp.loc[sp["split"] == "dev", "smiles_std"].dropna()}
    act["in_dev"] = act["ik"].isin(dev_k)
    o58, o87 = outcomes(2558, ext), outcomes(2287, ext)
    act["r2558"] = act["ik"].map(o58).fillna("untested")
    act["r2287"] = act["ik"].map(o87).fillna("untested")
    print(f"compounds {len(act)}; EC50 (uM) median {act['ec50_uM'].median():.1f}, range {act['ec50_uM'].min():.2f} to {act['ec50_uM'].max():.0f}; series members (SMARTS) {int(act['series'].sum())}; in dev HTS {int(act['in_dev'].sum())}")
    tested = act[act["r2558"] != "untested"]
    print(f"matched to AID 2558 results: {len(tested)} of {len(act)}")
    print(f"AID 2287 active: {int((act['r2287'] == 'active').sum())} of {int((act['r2287'] != 'untested').sum())} matched")
    if len(tested) < 20:
        print("READING: CANNOT BE RESOLVED (fewer than 20 matched to AID 2558)")
    else:
        share = float((tested["r2558"] == "active").mean())
        reading = "MUTANT-LINE-LIKELY" if share >= 0.80 else "WILD-TYPE-LIKELY" if share <= 0.30 else "UNRESOLVED"
        print(f"share active in AID 2558: {share:.2f} ({int((tested['r2558'] == 'active').sum())}/{len(tested)}); base rate among all 2558-tested compounds 91/940 = 0.10")
        print(f"READING (as declared): {reading}")
        nd = int((~act["in_dev"]).sum())
        if reading == "WILD-TYPE-LIKELY" and nd >= 15:
            print(f"DECISION: usable as extra potency labels ({nd} compounds outside the dev HTS)")
        elif reading == "MUTANT-LINE-LIKELY":
            print("DECISION: recorded as a small W236L-retained potency set (descriptive); NOT used for potency")
        else:
            print("DECISION: not used")
    for lab, m in (("series", act["series"]), ("others", ~act["series"])):
        if m.any():
            print(f"  EC50 uM, {lab}: n {int(m.sum())}, median {act.loc[m, 'ec50_uM'].median():.1f}")
    act.to_csv(R / "e129_potency_labels.csv", index=False)
    if not a.no_net:
        try:
            r = requests.get("https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/2603/description/JSON", timeout=60)
            if r.status_code == 200:
                d = r.json()["PC_AssayContainer"][0]["assay"]["descr"]
                print("\nPubChem AID 2603 (best effort, not gated): name:", d.get("name"))
                txt = " ".join(d.get("description", []) + d.get("protocol", []) + d.get("comment", []))
                for sent in re.split(r"(?<=[.;])\s+", txt):
                    if re.search(r"W236L|wild|mutant|CHO|cell line|KCNQ2", sent, re.I):
                        print("   -", sent[:240])
            else:
                print(f"PubChem description not fetched (http {r.status_code})")
        except Exception as e:
            print("PubChem description not fetched:", type(e).__name__)


if __name__ == "__main__":
    main()
