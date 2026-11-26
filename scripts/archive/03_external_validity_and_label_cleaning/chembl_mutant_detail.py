#!/usr/bin/env python
"""
E55c (descriptive): the E55b table showed that most mutant records carry no numeric value in the standardised columns (W236L and F168L assays CHEMBL4403821/22: value empty).
This pulls the FULL activity record (type, value, relation, units, standard_text_value, activity_comment, data_validity_comment) for every compound x mutant-assay pair
in reports/chembl_mutant_records.csv, and checks whether any benchmark potency (median_pEC50) could come from a mutant assay (assay ids in the benchmark 'assays' column).
Output: reports/chembl_mutant_detail.csv and a printed table. Needs internet on YOUR machine. Usage: python scripts/chembl_mutant_detail.py
"""
import time

import pandas as pd
import requests

from common import DIRS

R = DIRS["reports"]
rec = pd.read_csv(R / "chembl_mutant_records.csv")
bm = pd.read_csv(R / "chembl_audit_rows.csv")
ik = "inchikey" if "inchikey" in bm.columns else "ik"
BASE = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
pairs = rec[["chembl_id", "assay_chembl_id", "inchikey", "class"]].drop_duplicates()
out = []
for _, p in pairs.iterrows():
    url = f"{BASE}?molecule_chembl_id={p['chembl_id']}&assay_chembl_id={p['assay_chembl_id']}&limit=50"
    d = None
    for _ in range(3):
        try:
            r = requests.get(url, timeout=40)
            if r.status_code == 200:
                d = r.json()
                break
        except requests.RequestException:
            time.sleep(2)
    for a in (d or {}).get("activities", []):
        out.append({"inchikey": p["inchikey"], "class": p["class"], "chembl_id": p["chembl_id"], "assay": p["assay_chembl_id"],
                    "type": a.get("type"), "relation": a.get("relation"), "value": a.get("value"), "units": a.get("units"),
                    "std_type": a.get("standard_type"), "std_value": a.get("standard_value"), "std_units": a.get("standard_units"),
                    "text_value": a.get("text_value"), "std_text": a.get("standard_text_value"), "comment": a.get("activity_comment"),
                    "validity": a.get("data_validity_comment"), "doc": a.get("document_chembl_id")})
    time.sleep(0.2)
df = pd.DataFrame(out)
df.to_csv(R / "chembl_mutant_detail.csv", index=False)
print(f"{len(df)} activity rows for {df['chembl_id'].nunique()} compounds")
show = ["chembl_id", "assay", "type", "relation", "value", "units", "text_value", "std_text", "comment", "validity"]
print(df[show].sort_values(["assay", "chembl_id"]).to_string(index=False, max_colwidth=26))

mut_assays = set(rec["assay_chembl_id"])
bm["assay_list"] = bm["assays"].fillna("").astype(str).str.split(";")   # blockers / opener_inactive have no assay ids (NaN)
leak = bm[bm["assay_list"].map(lambda L: any(a in mut_assays for a in L))]
print(f"\nBenchmark rows whose potency assay list contains a mutant assay: {len(leak)} (should be 0)")
if len(leak):
    print(leak[[ik, "class", "median_pEC50", "assays"]].to_string(index=False, max_colwidth=60))
