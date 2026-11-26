#!/usr/bin/env python
"""
Phase 3 step 3.3: build the P-gp (ABCB1) and BCRP (ABCG2) INTERACTION datasets from ChEMBL IC50 data (declared in E28).

IMPORTANT: these are potency data on the transporter, mostly inhibition assays (calcein, ATPase, substrate-transport inhibition). They are NOT
substrate labels. The resulting models answer "does this chemistry interact with the transporter at <= 10 uM", a proxy for efflux liability.
Labels: per compound the median IC50 (nM, relation '=' or '<'); active if <= 10,000 nM; inactive if >= 30,000 nM (also '>' values >= 30,000);
the 10-30 uM band is dropped. ChEMBL compounds are mostly designed inhibitors, so the inactive class is small and biased; the CV gate is declared
at 0.75 for that reason.

The target ids are checked by name before use (the script stops if the name does not match). Needs internet (ChEMBL REST API).
Output: data/admet/ABCB1.csv and data/admet/ABCG2.csv (columns smiles, y).

Usage: python scripts/fetch_efflux_chembl.py
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import requests

from admet_common import EFFLUX_ACTIVE_NM, EFFLUX_INACTIVE_NM, SAFETY_TASKS
from common import PROJECT_DIR

BASE = "https://www.ebi.ac.uk/chembl/api/data"
NAME_HINTS = {"ABCB1": ["p-glycoprotein", "multidrug resistance", "abcb1"], "ABCG2": ["subfamily g member 2", "abcg2", "breast cancer resistance"]}


def get_json(url, params=None, tries=4):
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(2 * (i + 1))
    raise SystemExit(f"ChEMBL request failed after {tries} tries: {url}")


def fetch(key, chembl_id):
    info = get_json(f"{BASE}/target/{chembl_id}.json")
    name = (info.get("pref_name") or "").lower()
    if not any(h in name for h in NAME_HINTS[key]):
        raise SystemExit(f"{chembl_id} is '{info.get('pref_name')}', not {key}. Find the right target id on chembl and edit SAFETY_TASKS in admet_common.py.")
    print(f"{key}: target {chembl_id} = {info.get('pref_name')}")
    url, params, rows = f"{BASE}/activity.json", {"target_chembl_id": chembl_id, "standard_type": "IC50", "limit": 1000}, []
    while url:
        js = get_json(url, params)
        params = None
        for a in js["activities"]:
            if a.get("standard_units") == "nM" and a.get("standard_value") not in (None, "") and a.get("canonical_smiles"):
                rows.append((a["molecule_chembl_id"], a["canonical_smiles"], float(a["standard_value"]), a.get("standard_relation") or "="))
        nxt = js["page_meta"].get("next")
        url = ("https://www.ebi.ac.uk" + nxt) if nxt else None
        time.sleep(0.2)
    df = pd.DataFrame(rows, columns=["mol", "smiles", "value", "rel"])
    print(f"  {len(df)} IC50 records, {df['mol'].nunique()} compounds")
    out = []
    for mol, g in df.groupby("mol"):
        eq = g[g["rel"].isin(["=", "<", "<="])]["value"]
        gt = g[g["rel"].isin([">", ">="])]["value"]
        if len(eq):
            v = float(np.median(eq))
            y = 1 if v <= EFFLUX_ACTIVE_NM else (0 if v >= EFFLUX_INACTIVE_NM else None)
        elif len(gt) and float(gt.min()) >= EFFLUX_INACTIVE_NM:
            y = 0
        else:
            y = None
        if y is not None:
            out.append((g["smiles"].iloc[0], y))
    res = pd.DataFrame(out, columns=["smiles", "y"])
    d = PROJECT_DIR / "data" / "admet"
    d.mkdir(parents=True, exist_ok=True)
    res.to_csv(d / f"{key}.csv", index=False)
    print(f"  {len(res)} labelled compounds, active share {res['y'].mean():.2f} -> data/admet/{key}.csv")


def main():
    for key in ("ABCB1", "ABCG2"):
        fetch(key, SAFETY_TASKS[key][1])


if __name__ == "__main__":
    main()
