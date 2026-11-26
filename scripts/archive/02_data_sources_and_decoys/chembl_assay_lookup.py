#!/usr/bin/env python
"""
E44 D3 extension (descriptive, no verdict, no model): look up the ChEMBL assay ids used by the benchmark file to answer "which channel and which assay type?".
Input: reports/chembl_audit_rows.csv (written by chembl_diag.py). Output: reports/chembl_assays.csv and a summary of opener_potent rows by target, assay type, organism and cell type.
Needs internet on YOUR machine (ChEMBL REST API, public). Usage: python scripts/chembl_assay_lookup.py
"""
import json
import time
from pathlib import Path

import pandas as pd
import requests

from common import DIRS

R = DIRS["reports"]
bm = pd.read_csv(R / "chembl_audit_rows.csv")
ex = bm.assign(assay=bm["assays"].astype(str).str.split(";")).explode("assay")
ids = sorted(set(ex["assay"].dropna()))
print(f"{len(ids)} distinct assay ids")
cache = Path(R / "chembl_assays_cache.json")
info = json.loads(cache.read_text()) if cache.exists() else {}
tcache = {}


def get(url):
    for _ in range(3):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(2)
    return {}


for i, a in enumerate(ids):
    if a in info:
        continue
    d = get(f"https://www.ebi.ac.uk/chembl/api/data/assay/{a}.json")
    t = d.get("target_chembl_id")
    if t and t not in tcache:
        td = get(f"https://www.ebi.ac.uk/chembl/api/data/target/{t}.json")
        tcache[t] = td.get("pref_name", "")
    info[a] = {"assay_type": d.get("assay_type"), "description": (d.get("description") or "")[:160], "target": t, "target_name": tcache.get(t, ""),
               "organism": d.get("assay_organism"), "cell_type": d.get("assay_cell_type"), "confidence": d.get("confidence_score"), "doc": d.get("document_chembl_id")}
    if i % 20 == 0:
        cache.write_text(json.dumps(info))
cache.write_text(json.dumps(info))
a = pd.DataFrame(info).T.reset_index().rename(columns={"index": "assay"})
a.to_csv(R / "chembl_assays.csv", index=False)
m = ex.merge(a, on="assay", how="left")
for cls in ["opener_potent", "blocker", "opener_inactive", "opener_weak"]:
    g = m[m["class"] == cls]
    print(f"\n== {cls}: {g['inchikey'].nunique()} compounds, {g['assay'].nunique()} assays ==")
    for c in ["target_name", "assay_type", "organism", "cell_type", "confidence"]:
        print(f"[{c}]", g.drop_duplicates(["inchikey", c])[c].astype(str).value_counts().head(8).to_dict())
print("\nTop assays for opener_potent:")
print(m[m["class"] == "opener_potent"].groupby(["assay", "target_name", "assay_type", "cell_type", "description"]).size().sort_values(ascending=False).head(12).to_string())
print("\nSaved reports/chembl_assays.csv")
