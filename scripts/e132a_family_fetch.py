#!/usr/bin/env python
"""
E132a (declared in docs/experiment_log.md together with E132b, BEFORE either is run): fetch potassium-channel potency data from ChEMBL for a family-specific profile-QSAR (Martin et al. 2019, J Chem Inf Model).
Needs internet (ChEMBL REST); cached and resumable in reports\\e132_family_cache.json. Targets: resolved by searching ChEMBL for 'potassium channel', KCNH2/hERG, KCNA, KCNB, KCNC, KCND, KCNK, KCNMA1/BK, KCNN/SK, KCNJ/Kir, KCNQ/Kv7; kept if the preferred name matches potassium|KCN|Kv|hERG|BK|SK|Kir and the organism is human, rat or mouse. Activities: standard_type IC50, EC50, XC50, AC50 with relation '='.
Usage: python scripts\\e132a_family_fetch.py [--max-pages 40]
"""
import argparse
import json
import re
import time

import requests

from common import DIRS

BASE = "https://www.ebi.ac.uk/chembl/api/data"
QUERIES = ["potassium channel", "KCNH2", "hERG", "KCNA", "KCNB", "KCNC", "KCND", "KCNK", "KCNMA1", "KCNN", "KCNJ", "KCNQ", "Kv7"]
NAME = re.compile(r"potassium|KCN|Kv|hERG|\bBK\b|\bSK\b|Kir", re.I)
KEEP = ("molecule_chembl_id", "canonical_smiles", "assay_chembl_id", "document_chembl_id", "target_chembl_id", "standard_type", "standard_relation", "standard_value", "standard_units")


def get(url):
    for i in range(4):
        try:
            r = requests.get(url, timeout=90, headers={"Accept": "application/json"})
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return {}
            print(f"  [http {r.status_code}] {url[:120]}")
        except requests.RequestException as e:
            print(f"  [request error] {type(e).__name__} {url[:120]}")
        time.sleep(2 + 3 * i)
    return None


def pages(url, key, max_pages):
    out, n = [], 0
    while url and n < max_pages:
        d = get(url)
        if not d:
            break
        out += d.get(key, [])
        nx = d.get("page_meta", {}).get("next")
        url = ("https://www.ebi.ac.uk" + nx) if nx else None
        n += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-pages", type=int, default=40)
    a = ap.parse_args()
    R = DIRS["reports"]
    cf = R / "e132_family_cache.json"
    cache = json.loads(cf.read_text()) if cf.exists() else {"targets": {}, "rows": {}}
    if not cache["targets"]:
        for q in QUERIES:
            for t in pages(f"{BASE}/target/search.json?q={q}&limit=100", "targets", 5):
                if t.get("organism") in ("Homo sapiens", "Rattus norvegicus", "Mus musculus") and NAME.search(t.get("pref_name") or "") and t.get("target_type") in ("SINGLE PROTEIN", "PROTEIN COMPLEX", "PROTEIN FAMILY"):
                    cache["targets"][t["target_chembl_id"]] = t.get("pref_name")
        cf.write_text(json.dumps(cache))
    print(f"potassium-channel-like targets: {len(cache['targets'])}")
    for i, (tid, nm) in enumerate(cache["targets"].items()):
        if tid in cache["rows"]:
            continue
        rows = []
        for st in ("IC50", "EC50", "XC50", "AC50"):
            for r in pages(f"{BASE}/activity.json?target_chembl_id={tid}&standard_type={st}&standard_relation=%3D&limit=1000", "activities", a.max_pages):
                rows.append({k: r.get(k) for k in KEEP})
        cache["rows"][tid] = rows
        print(f"  [{i + 1}/{len(cache['targets'])}] {tid} {nm}: {len(rows)} values")
        cf.write_text(json.dumps(cache))
    tot = sum(len(v) for v in cache["rows"].values())
    print(f"done: {len(cache['rows'])} targets, {tot} values -> {cf}")


if __name__ == "__main__":
    main()
