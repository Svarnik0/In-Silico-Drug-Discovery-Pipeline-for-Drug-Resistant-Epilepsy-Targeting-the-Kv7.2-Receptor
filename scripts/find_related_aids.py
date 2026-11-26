#!/usr/bin/env python
"""
Step 2a of the quality plan (E32): find PubChem assays that could tell us whether a KCNQ2 flux 'hit' is real or a flux artefact.
Idea: the NIH library was screened against several ion channels with the same thallium-flux technique. A compound that is active in many
UNRELATED flux assays is probably an artefact or a frequent hitter; one that is active only on KCNQ2 (and its relatives KCNQ1/4/5) is more likely real.

This script only SEARCHES and LISTS; you (or I) choose which assays to use. Needs internet (NCBI Entrez + PubChem), run it on your own machine.
It searches the PubChem BioAssay database with several text queries, fetches name, source and the number of active/inactive compounds for each hit
(lists cached in data/raw/pubchem/), and writes
    reports/related_aid_candidates.csv        aid, name, source, n_active, n_inactive, query
    data/processed/cross_assay_aids.csv       a TEMPLATE: aid, role (blank), name. Fill role with  unrelated | kcnq_family | ignore
Roles: unrelated = a different channel or a generic flux/fluorescence assay (counts towards 'artefact');  kcnq_family = KCNQ1/3/4/5 or other KCNQ
assays (a genuine opener may hit these, so they are NOT held against a compound);  ignore = not useful (inhibitor-mode assays of unrelated proteins, tiny screens).

Usage: python scripts/find_related_aids.py [--max-per-query 60]
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from common import DIRS, ensure_directories, make_session
from download_pubchem_hts import BASE, PAUSE, RAW, cid_list

ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
QUERIES = ["thallium flux potassium channel", "thallium flux Johns Hopkins Ion Channel Center", "KCNQ2 potentiator", "KCNQ potassium channel opener",
           "Kir2.1 thallium", "hERG thallium flux", "Kv thallium flux", "ion channel fluorescence thallium primary screen"]


def esearch(session, term, retmax):
    time.sleep(PAUSE)
    r = session.get(ESEARCH, params={"db": "pcassay", "term": term, "retmax": retmax, "retmode": "json"}, timeout=60)
    r.raise_for_status()
    return [int(x) for x in r.json()["esearchresult"]["idlist"]]


def pick(item, *names):
    for n in names:
        for k, v in item.items():
            if k.lower() == n.lower() and isinstance(v, (str, int, float)):
                return str(v).replace("\n", " ")[:160]
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-per-query", type=int, default=60)
    a = ap.parse_args()
    ensure_directories()
    RAW.mkdir(parents=True, exist_ok=True)
    session = make_session("kcnq2-pipeline/1.0")
    found = {}
    for q in QUERIES:
        try:
            ids = esearch(session, q, a.max_per_query)
        except Exception as e:  # noqa: BLE001
            print(f"query '{q}' failed ({e})")
            continue
        print(f"'{q}': {len(ids)} assays")
        for i in ids:
            found.setdefault(i, q)
    rows = []
    for n, (aid, q) in enumerate(sorted(found.items()), 1):
        name = source = ""
        try:
            time.sleep(PAUSE)
            r = session.get(f"{BASE}/assay/aid/{aid}/summary/JSON", timeout=90)
            r.raise_for_status()
            item = r.json()["AssaySummaries"]["AssaySummary"][0]
            name, source = pick(item, "Name"), pick(item, "SourceName", "Source")
            act, ina = len(cid_list(session, aid, "active")), len(cid_list(session, aid, "inactive"))
        except Exception as e:  # noqa: BLE001
            print(f"  AID {aid}: skipped ({str(e)[:80]})")
            continue
        rows.append({"aid": aid, "name": name, "source": source, "n_active": act, "n_inactive": ina, "query": q})
        if n % 10 == 0:
            print(f"  {n}/{len(found)} assays described")
    df = pd.DataFrame(rows).sort_values(["n_inactive"], ascending=False)
    df.to_csv(DIRS["reports"] / "related_aid_candidates.csv", index=False)
    tpl = df[["aid", "name"]].copy()
    tpl.insert(1, "role", "")
    tpl.to_csv(DIRS["processed"] / "cross_assay_aids.csv", index=False)
    print(df[["aid", "name", "source", "n_active", "n_inactive"]].head(40).to_string(index=False, max_colwidth=60))
    print("\nSaved reports/related_aid_candidates.csv and the template data/processed/cross_assay_aids.csv.")
    print("NEXT: send me the table (or the CSV). We pick roles together; then run fetch_cross_assay.py. Keep only assays that tested a large part of the same library (n_inactive in the hundreds of thousands).")


if __name__ == "__main__":
    main()
