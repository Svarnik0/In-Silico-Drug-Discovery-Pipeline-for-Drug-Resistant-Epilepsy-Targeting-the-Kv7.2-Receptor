#!/usr/bin/env python
"""
E63 step 1 (data only, no model, no verdict): build a pool of published med-chem compounds that are NOT Kv7 openers, to serve as style-matched decoys.
Why: the patent and ChEMBL positives are med-chem compounds, the current decoys come from the MLSMR screening library (the library-style confound of E57/E60).
Source: ChEMBL REST API. For a list of ion-channel / CNS target search terms it takes the top human single-protein hit and downloads compounds with a pChEMBL value
(these are optimised med-chem compounds, the same 'published chemistry' style as the positives). Compounds with any record against KCNQ1-5 are excluded.
Output: data/processed/e63_medchem_pool.csv (smiles, molecule_chembl_id, target), reports/e63_pool_targets.csv (the targets actually used), cache in reports/e63_pool_cache.json.
Needs internet on YOUR machine. Usage: python scripts/build_medchem_pool.py [--max-pages 3]     (about 5-15 minutes; resumable)
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests

from common import DIRS

R, P = DIRS["reports"], DIRS["processed"]
BASE = "https://www.ebi.ac.uk/chembl/api/data"
TERMS = ["Nav1.7 sodium channel", "Nav1.8 sodium channel", "Nav1.5 sodium channel", "hERG potassium channel", "Cav2.2 calcium channel", "Cav3.2 calcium channel",
         "Kv1.3 potassium channel", "Kv1.5 potassium channel", "KCa3.1 potassium channel", "Kir potassium channel", "TRPV1", "TRPA1", "TRPM8", "TRPC6",
         "GABA-A receptor alpha-1", "nicotinic acetylcholine receptor alpha-7", "P2X3 receptor", "P2X7 receptor", "ASIC1a", "NMDA receptor GluN2B",
         "AMPA receptor GluA2", "sigma opioid receptor", "cannabinoid CB2 receptor", "histamine H3 receptor", "5-HT6 receptor", "dopamine D3 receptor",
         "fatty acid amide hydrolase", "monoacylglycerol lipase", "cyclooxygenase-2", "p38 MAP kinase"]
cache_path = Path(R / "e63_pool_cache.json")
cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}


def get(url):
    if url in cache:
        return cache[url]
    for _ in range(3):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 200:
                cache[url] = r.json()
                return cache[url]
            if r.status_code == 404:
                return {}
        except requests.RequestException:
            pass
        time.sleep(2)
    return None


def top_target(term):
    d = get(f"{BASE}/target/search.json?q={requests.utils.quote(term)}&limit=20")
    for t in (d or {}).get("targets", []):
        if t.get("organism") == "Homo sapiens" and t.get("target_type") == "SINGLE PROTEIN":
            return t["target_chembl_id"], t.get("pref_name", "")
    return None, ""


def compounds(tid, pages):
    out, url, n = [], f"{BASE}/activity.json?target_chembl_id={tid}&pchembl_value__isnull=false&limit=1000", 0
    while url and n < pages:
        d = get(url)
        if d is None:
            break
        for a in d.get("activities", []):
            if a.get("canonical_smiles") and a.get("molecule_chembl_id"):
                out.append((a["canonical_smiles"], a["molecule_chembl_id"]))
        nxt = (d.get("page_meta") or {}).get("next")
        url = ("https://www.ebi.ac.uk" + nxt) if nxt else None
        n += 1
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--max-pages", type=int, default=3)
a = ap.parse_args()

kcnq_mols = set()
for q in ["KCNQ1", "KCNQ2", "KCNQ3", "KCNQ4", "KCNQ5", "Kv7"]:
    d = get(f"{BASE}/target/search.json?q={q}&limit=20")
    for t in (d or {}).get("targets", []):
        if "KCNQ" in (t.get("pref_name") or "").upper() or "KV7" in (t.get("pref_name") or "").upper() or "KQT" in (t.get("pref_name") or "").upper():
            for s, m in compounds(t["target_chembl_id"], 10):
                kcnq_mols.add(m)
print(f"Molecules with any KCNQ/Kv7 pChEMBL record (excluded): {len(kcnq_mols)}")

rows, used = [], []
for term in TERMS:
    tid, name = top_target(term)
    if tid is None or "KCNQ" in name.upper():
        print(f"  {term:42s} no target found")
        continue
    comp = compounds(tid, a.max_pages)
    used.append({"term": term, "target_chembl_id": tid, "pref_name": name, "n_records": len(comp)})
    rows += [(s, m, tid) for s, m in comp]
    print(f"  {term:42s} {tid} {name[:40]:40s} {len(comp)} records")
    cache_path.write_text(json.dumps(cache))
df = pd.DataFrame(rows, columns=["smiles", "molecule_chembl_id", "target"]).drop_duplicates("molecule_chembl_id")
df = df[~df["molecule_chembl_id"].isin(kcnq_mols)].reset_index(drop=True)
df.to_csv(P / "e63_medchem_pool.csv", index=False)
pd.DataFrame(used).to_csv(R / "e63_pool_targets.csv", index=False)
cache_path.write_text(json.dumps(cache))
print(f"\nPool: {len(df)} unique compounds from {len(used)} targets -> data/processed/e63_medchem_pool.csv")
