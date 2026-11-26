#!/usr/bin/env python
"""
E55 (descriptive, no model, no verdict): do the benchmark's ChEMBL compounds have mutant / site-relevant records in ChEMBL?
For every compound in reports/chembl_audit_rows.csv (all classes) it asks the ChEMBL REST API for ALL activity records of that molecule and keeps the
Kv7/KCNQ ones. A record is 'site-relevant' if the ChEMBL variant-mutation field is filled OR the assay description mentions
W236, Trp236, F137, 'mutant', 'insensitive', 'mutation'. Compounds are matched by full InChIKey, then by the first block (stereo-insensitive; flagged).
Output: reports/chembl_mutant_records.csv (one row per site-relevant record), reports/chembl_mutant_cache.json, and a printed summary.
Needs internet on YOUR machine. Usage: python scripts/chembl_mutant_lookup.py   (about 5-10 minutes; resumable, the cache is kept)
"""
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests

from common import DIRS

R = DIRS["reports"]
BASE = "https://www.ebi.ac.uk/chembl/api/data"
bm = pd.read_csv(R / "chembl_audit_rows.csv")
ik_col = "inchikey" if "inchikey" in bm.columns else "ik"
bm = bm.drop_duplicates(ik_col).reset_index(drop=True)
print(f"{len(bm)} unique compounds; classes: {bm['class'].value_counts().to_dict()}")
cache_path = Path(R / "chembl_mutant_cache.json")
cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
KV = re.compile(r"KQT|KCNQ|Kv7|Kv 7", re.I)
SITE = re.compile(r"W236|Trp236|F137|mutant|mutation|insensitive|W-L|knock", re.I)


def get(url):
    for _ in range(3):
        try:
            r = requests.get(url, timeout=40)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return {}
        except requests.RequestException:
            pass
        time.sleep(2)
    return None


def molecule_id(key):
    d = get(f"{BASE}/molecule.json?molecule_structures__standard_inchi_key={key}&limit=5")
    if d and d.get("molecules"):
        return d["molecules"][0]["molecule_chembl_id"], "full"
    d = get(f"{BASE}/molecule.json?molecule_structures__standard_inchi_key__startswith={key.split('-')[0]}-&limit=5")
    if d and d.get("molecules"):
        return d["molecules"][0]["molecule_chembl_id"], "first_block"
    return None, "not_found"


def kv_records(mid):
    out, url = [], f"{BASE}/activity.json?molecule_chembl_id={mid}&limit=1000"
    while url:
        d = get(url)
        if d is None:
            return None
        for a in d.get("activities", []):
            tn = a.get("target_pref_name") or ""
            desc = a.get("assay_description") or ""
            if KV.search(tn) or KV.search(desc):
                out.append({k: a.get(k) for k in ["assay_chembl_id", "assay_description", "target_pref_name", "assay_variant_mutation",
                                                    "assay_variant_accession", "standard_type", "standard_relation", "standard_value",
                                                    "standard_units", "pchembl_value", "document_chembl_id"]})
        nxt = (d.get("page_meta") or {}).get("next")
        url = ("https://www.ebi.ac.uk" + nxt) if nxt else None
    return out


for i, row in bm.iterrows():
    key = row[ik_col]
    if key in cache:
        continue
    mid, how = molecule_id(key)
    recs = kv_records(mid) if mid else []
    if recs is None:
        print(f"  {key}: API error, will retry on rerun")
        continue
    cache[key] = {"mid": mid, "match": how, "recs": recs}
    if i % 25 == 0:
        print(f"  {i}/{len(bm)}")
        cache_path.write_text(json.dumps(cache))
    time.sleep(0.2)
cache_path.write_text(json.dumps(cache))

rows = []
for _, row in bm.iterrows():
    c = cache.get(row[ik_col])
    if not c:
        continue
    for r in c["recs"]:
        mut = r.get("assay_variant_mutation")
        txt = r.get("assay_description") or ""
        if mut or SITE.search(txt):
            rows.append({"inchikey": row[ik_col], "class": row["class"], "chembl_id": c["mid"], "match": c["match"], **r})
df = pd.DataFrame(rows)
df.to_csv(R / "chembl_mutant_records.csv", index=False)

print("\n== coverage ==")
print("molecule match:", pd.Series([c["match"] for c in cache.values()]).value_counts().to_dict())
print("compounds with any Kv7 record in ChEMBL, by class:")
anykv = pd.Series({k: len(c["recs"]) > 0 for k, c in cache.items()})
print(bm.assign(any_kv=bm[ik_col].map(anykv)).groupby("class")["any_kv"].agg(["sum", "count"]).to_string())
if df.empty:
    print("\nNo site-relevant record found.")
else:
    print(f"\n== site-relevant records: {len(df)} rows, {df['inchikey'].nunique()} compounds ==")
    print("by class (compounds):", df.groupby("class")["inchikey"].nunique().to_dict())
    print("by variant mutation field:", df["assay_variant_mutation"].fillna("(none, text match only)").value_counts().to_dict())
    print("\nassays:")
    print(df.groupby(["assay_chembl_id", "assay_variant_mutation"], dropna=False).agg(n=("inchikey", "nunique"), desc=("assay_description", "first")).to_string(max_colwidth=110))
print("\nSaved reports/chembl_mutant_records.csv")
