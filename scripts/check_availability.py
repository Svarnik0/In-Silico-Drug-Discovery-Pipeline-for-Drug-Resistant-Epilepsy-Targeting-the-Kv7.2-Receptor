#!/usr/bin/env python
"""
Phase 3 step 3.7: can the compound be bought? A lookup, not a prediction (declared in E28).

  python scripts/check_availability.py --table reports/top_candidates.csv --smiles-col smiles --catalog my_vendor_catalogue.csv
  python scripts/check_availability.py --table reports/top_candidates.csv --cid-col cid --pubchem

--catalog FILE.csv   a vendor catalogue you downloaded (e.g. an in-stock subset from a vendor or ZINC); must have a column named smiles (or use --catalog-smiles-col).
                     Match = same structure skeleton (InChIKey connectivity block), so salts and stereo do not hide a match.
--pubchem            counts distinct sources in the PubChem 'Chemical Vendors' section of each compound page (needs internet, ~4 requests per second).
                     CONTROL FIRST: aspirin (CID 2244) must return vendors, otherwise the route is not working and the script stops rather than
                     reporting "no vendors" for everything. Untested against the live service when written: check the control line.
                     The ids in your table must be PubChem CIDs (true for the MLSMR HTS library).
Output: reports/library_availability.csv with avail_catalog (True/False) and avail_pubchem_vendors (count) and avail_status:
  AVAILABLE (catalogue hit or >= 1 vendor), NOT_FOUND, UNKNOWN. Vendors listing a compound does not guarantee stock or price.
"""
from __future__ import annotations

import argparse
import time

import pandas as pd
import requests
from rdkit import Chem

from admet_common import connectivity_key, std_mol
from common import PROJECT_DIR

URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}/JSON"


def vendors(cid):
    for i in range(3):
        try:
            r = requests.get(URL.format(cid=cid), params={"heading": "Chemical Vendors"}, timeout=40)
        except requests.RequestException:
            time.sleep(2)
            continue
        if r.status_code == 404:
            return 0
        if r.status_code == 200:
            refs = r.json().get("Record", {}).get("Reference", [])
            return len({x.get("SourceName") for x in refs if x.get("SourceName")})
        time.sleep(2 * (i + 1))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True)
    ap.add_argument("--smiles-col", default="smiles")
    ap.add_argument("--cid-col", default="cid")
    ap.add_argument("--catalog")
    ap.add_argument("--catalog-smiles-col", default="smiles")
    ap.add_argument("--pubchem", action="store_true")
    ap.add_argument("--out", default=str(PROJECT_DIR / "reports" / "library_availability.csv"))
    a = ap.parse_args()
    if not a.catalog and not a.pubchem:
        raise SystemExit("Give --catalog FILE and/or --pubchem.")
    tab = pd.read_csv(a.table)
    out = tab[[c for c in (a.cid_col, a.smiles_col) if c in tab.columns]].copy()
    out["avail_status"] = "UNKNOWN"
    hit = pd.Series(False, index=out.index)
    if a.catalog:
        cat = pd.read_csv(a.catalog)
        keys = set()
        for s in cat[a.catalog_smiles_col].dropna():
            m = std_mol(s)
            k = connectivity_key(m) if m is not None else None
            if k:
                keys.add(k)
        print(f"Catalogue: {len(keys)} distinct structures")
        out["avail_catalog"] = [(connectivity_key(m) in keys) if (m := std_mol(s)) is not None else False for s in tab[a.smiles_col]]
        hit |= out["avail_catalog"]
    if a.pubchem:
        ctl = vendors(2244)
        print(f"Control (aspirin, CID 2244): {ctl} vendor sources")
        if not ctl:
            raise SystemExit("The PubChem vendor route returned nothing for aspirin, so it is not working here; not reporting results. Use --catalog.")
        counts = []
        for cid in tab[a.cid_col]:
            counts.append(vendors(int(cid)))
            time.sleep(0.25)
        out["avail_pubchem_vendors"] = counts
        hit |= out["avail_pubchem_vendors"].fillna(0) >= 1
        unknown = out["avail_pubchem_vendors"].isna()
    else:
        unknown = pd.Series(False, index=out.index)
    out["avail_status"] = ["AVAILABLE" if h else ("UNKNOWN" if u else "NOT_FOUND") for h, u in zip(hit, unknown)]
    out.to_csv(a.out, index=False)
    print(out["avail_status"].value_counts().to_string())
    print(f"Saved {a.out}. Listing by a vendor is not a guarantee of stock; a low share is a finding about the library, not a bug.")


if __name__ == "__main__":
    main()
