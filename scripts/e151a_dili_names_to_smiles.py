#!/usr/bin/env python
"""
E151 step A (declared in docs/experiment_log.md BEFORE it is run). Run in the kcnq2_project env from the project folder; needs internet (PubChem PUG REST, public; about 1,500 names, a few minutes, cached).
Reads the two FDA files (DILIst Supplementary Table; DILIrank 2.0, sheet 'version 2'), looks each drug NAME up in PubChem (retrying without salt words), standardises with admet_common.std_mol, drops biologics / unresolved names / > 100 heavy atoms, merges the two label sets by lower-case name, flags drugs already in the TDC DILI training file data/admet/DILI.csv (by connectivity key) and writes reports/e151_dili_drugs.csv.
Columns: name, smiles, key, dilist (1/0 or empty), rank_class (DILIrank 2.0 vDILI-Concern), rank_comment (New/Unchanged...), in_tdc.
Usage: python scripts\\e151a_dili_names_to_smiles.py --dilist <DILIst xlsx> --dilirank <DILIrank xlsx>
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
from pathlib import Path

import pandas as pd
import requests
from rdkit import Chem

from admet_common import connectivity_key, std_mol
from common import PROJECT_DIR

SALTS = re.compile(r"\b(hydrochloride|dihydrochloride|hydrobromide|sulfate|sulphate|phosphate|sodium|potassium|calcium|magnesium|mesylate|besylate|maleate|fumarate|tartrate|citrate|acetate|succinate|bromide|chloride|nitrate|tosylate|lactate|hydrate|monohydrate|dihydrate|disodium|dipropionate|propionate|valerate|hcl)\b", re.I)


def lookup(name, cache):
    key = name.lower()
    if key in cache:
        return cache[key]
    out = None
    for q in (name, SALTS.sub("", name).strip(" ,-")):
        if not q:
            continue
        url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/" + urllib.parse.quote(q) + "/property/CanonicalSMILES,IsomericSMILES/JSON"
        for _ in range(3):
            try:
                r = requests.get(url, timeout=30)
                if r.status_code == 200:
                    props = r.json()["PropertyTable"]["Properties"][0]
                    out = next((v for k, v in props.items() if "SMILES" in k and v), None)
                    break
                if r.status_code == 404:
                    break
            except (requests.RequestException, ValueError, KeyError, IndexError):
                pass
            time.sleep(2)
        time.sleep(0.25)
        if out:
            break
    cache[key] = out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dilist", required=True)
    ap.add_argument("--dilirank", required=True)
    a = ap.parse_args()
    R = PROJECT_DIR / "reports"
    R.mkdir(exist_ok=True)
    s = pd.read_excel(a.dilist)
    s.columns = [str(c).strip() for c in s.columns]
    s = s.rename(columns={"CompoundName": "name", "DILIst Classification": "dilist"})[["name", "dilist"]]
    k = pd.read_excel(a.dilirank, sheet_name="version 2", header=1)
    k = k.rename(columns={"CompoundName": "name", "vDILI-Concern": "rank_class", "Comment": "rank_comment"})[["name", "rank_class", "rank_comment"]]
    s["lname"], k["lname"] = s["name"].astype(str).str.lower().str.strip(), k["name"].astype(str).str.lower().str.strip()
    s, k = s.drop_duplicates("lname"), k.drop_duplicates("lname")
    both = s.merge(k.rename(columns={"name": "name_k"}), on="lname", how="outer")
    both["name"] = both["name"].fillna(both["name_k"])
    both = both.reset_index(drop=True)
    print(f"DILIst {len(s)} drugs, DILIrank 2.0 {len(k)} drugs, union {len(both)} names")
    cf = R / "e151_pubchem_cache.json"
    cache = json.loads(cf.read_text()) if cf.exists() else {}
    rows, miss = [], 0
    for i, r in both.iterrows():
        smi = lookup(str(r["name"]), cache)
        if i % 100 == 0:
            cf.write_text(json.dumps(cache))
            print(f"   {i}/{len(both)} names looked up")
        m = std_mol(smi) if smi else None
        if m is None or m.GetNumHeavyAtoms() > 100:
            miss += 1
            continue
        rows.append(dict(name=r["name"], smiles=Chem.MolToSmiles(m), key=connectivity_key(m), dilist=r["dilist"], rank_class=r["rank_class"], rank_comment=r["rank_comment"]))
    cf.write_text(json.dumps(cache))
    df = pd.DataFrame(rows).dropna(subset=["key"]).drop_duplicates("key")
    tdc = pd.read_csv(PROJECT_DIR / "data" / "admet" / "DILI.csv")
    sc = [c for c in tdc.columns if c.lower() in ("smiles", "drug", "smi")][0]
    tk = set()
    for x in tdc[sc]:
        mm = std_mol(x)
        kk = connectivity_key(mm) if mm is not None else None
        if kk:
            tk.add(kk)
    df["in_tdc"] = df["key"].isin(tk)
    df.to_csv(R / "e151_dili_drugs.csv", index=False)
    print(f"{len(df)} drugs with a usable structure ({miss} names unresolved, biologic or too large); in the TDC DILI training file: {int(df.in_tdc.sum())}; fresh: {int((~df.in_tdc).sum())}")
    print(f"DILIst labels among fresh: {df.loc[~df.in_tdc, 'dilist'].value_counts(dropna=False).to_dict()}")
    print("written reports/e151_dili_drugs.csv")


if __name__ == "__main__":
    main()
