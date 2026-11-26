#!/usr/bin/env python
"""
E124 (declared in docs/experiment_log.md BEFORE it is run): is there ANY ChEMBL record that bears on a cysteine / thiol / covalent mechanism at Kv7.2, or any 2-sulfonylpyrimidine with a KCNQ record? Needs internet (ChEMBL REST), cached in reports/e124_cache.json, resumable. Descriptive; no gates except the stated readings.
Part A: resolve KCNQ targets (search 'KCNQ' / 'Kv7' / 'KQT'), fetch their assays, flag assay descriptions / variant fields matching CYS = C242|Cys242|cysteine|N-ethylmaleimide|\\bNEM\\b|maleimide|thiol|DTT|dithiothreitol|covalent|alkylat|oxidi|redox|H2O2.
Part B: ChEMBL substructure search for the 2-(methylsulfonyl)pyrimidine core CS(=O)(=O)c1ncccn1 (similarity-free substructure), then KCNQ-target activities of every hit.
Reading A: HITS (n flagged assays, listed) or NO RECORDS. Reading B: n core compounds, n with any KCNQ record (listed).
Usage: python scripts\\e124_chembl_cysteine_search.py
"""
import json, re, time
from pathlib import Path
import pandas as pd
import requests
from common import DIRS

BASE = "https://www.ebi.ac.uk/chembl/api/data"
CYS = re.compile(r"C242|Cys242|cysteine|N-ethylmaleimide|\bNEM\b|maleimide|thiol|DTT|dithiothreitol|covalent|alkylat|oxidi|redox|H2O2", re.I)
KV = re.compile(r"KCNQ|Kv7|Kv 7|KQT", re.I)


def get(url, cache):
    if url in cache:
        return cache[url]
    for i in range(4):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 200:
                cache[url] = r.json()
                return cache[url]
            if r.status_code == 404:
                cache[url] = {}
                return {}
        except requests.RequestException:
            pass
        time.sleep(2 + 3 * i)
    return None


def pages(url, key, cache):
    out = []
    while url:
        d = get(url, cache)
        if not d:
            break
        out += d.get(key, [])
        nxt = d.get("page_meta", {}).get("next")
        url = ("https://www.ebi.ac.uk" + nxt) if nxt else None
    return out


def main():
    R = DIRS["reports"]
    cf = R / "e124_cache.json"
    cache = json.loads(cf.read_text()) if cf.exists() else {}
    tg = {}
    for q in ("KCNQ", "Kv7", "KQT"):
        for t in pages(f"{BASE}/target/search.json?q={q}&limit=100", "targets", cache):
            txt = " ".join([t.get("pref_name") or ""] + [c.get("component_description") or "" for c in t.get("target_components", [])] + [s.get("component_synonym") or "" for c in t.get("target_components", []) for s in c.get("target_component_synonyms", [])])
            if KV.search(txt) and t.get("organism") in ("Homo sapiens", "Rattus norvegicus", "Mus musculus"):
                tg[t["target_chembl_id"]] = (t.get("pref_name"), t.get("organism"))
    print(f"KCNQ-like targets: {len(tg)}")
    for k, v in tg.items():
        print("  ", k, v)
    cf.write_text(json.dumps(cache))
    rows = []
    for tid in tg:
        for a in pages(f"{BASE}/assay.json?target_chembl_id={tid}&limit=1000", "assays", cache):
            txt = " | ".join(str(a.get(k) or "") for k in ("description", "assay_cell_type", "assay_parameters", "variant_sequence"))
            if CYS.search(txt):
                rows.append(dict(target=tid, assay=a["assay_chembl_id"], doc=a.get("document_chembl_id"), desc=(a.get("description") or "")[:160]))
    A = pd.DataFrame(rows)
    A.to_csv(R / "e124_cys_assays.csv", index=False)
    print(f"\nPart A: assays on KCNQ targets whose description matches the cysteine/thiol/covalent terms: {len(A)}")
    if len(A):
        print(A.to_string(index=False))
    else:
        print("READING A: NO RECORDS")
    cf.write_text(json.dumps(cache))
    mols = pages(f"{BASE}/substructure/CS(=O)(=O)c1ncccn1.json?limit=1000", "molecules", cache)
    ids = [m["molecule_chembl_id"] for m in mols]
    print(f"\nPart B: ChEMBL compounds containing the 2-(methylsulfonyl)pyrimidine core: {len(ids)}")
    hits = []
    for i in range(0, len(ids), 50):
        ch = ",".join(ids[i:i + 50])
        for tid in tg:
            for r in pages(f"{BASE}/activity.json?molecule_chembl_id__in={ch}&target_chembl_id={tid}&limit=1000", "activities", cache):
                hits.append(dict(mol=r["molecule_chembl_id"], target=tid, type=r.get("standard_type"), value=r.get("standard_value"), unit=r.get("standard_units"), assay=r.get("assay_chembl_id")))
    H = pd.DataFrame(hits)
    H.to_csv(R / "e124_core_kcnq_records.csv", index=False)
    print(f"READING B: {len(ids)} core compounds; with any KCNQ record: {H['mol'].nunique() if len(H) else 0}")
    if len(H):
        print(H.to_string(index=False))
    cf.write_text(json.dumps(cache))


if __name__ == "__main__":
    main()
