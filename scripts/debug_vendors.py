#!/usr/bin/env python
"""
Diagnostic for check_availability.py --pubchem. In the last run the aspirin control returned only "1 vendor sources", but aspirin has many vendors,
so the script may be counting the wrong thing. This prints what PubChem sends for aspirin (CID 2244) and for one library compound, and saves the raw
JSON so the parser can be fixed from the real structure.

Usage: python scripts/debug_vendors.py            (uses the first compound of reports/top_candidates.csv as the library example)
       python scripts/debug_vendors.py 6467211    (or give a CID)
Output: reports/_vendors_<cid>.json for each, plus a summary printed here. Send me the printed summary.
"""
from __future__ import annotations

import json
import sys

import pandas as pd
import requests

from common import PROJECT_DIR

URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}/JSON"


def walk(node, depth=0, out=None):
    """Count sections and information items under the record."""
    out = out if out is not None else {"sections": [], "info_items": 0, "info_with_url": 0}
    if isinstance(node, dict):
        if "TOCHeading" in node:
            out["sections"].append(node["TOCHeading"])
        for info in node.get("Information", []) if isinstance(node.get("Information"), list) else []:
            out["info_items"] += 1
            if "URL" in info:
                out["info_with_url"] += 1
        for v in node.values():
            walk(v, depth + 1, out)
    elif isinstance(node, list):
        for v in node:
            walk(v, depth + 1, out)
    return out


def main():
    cids = [int(a) for a in sys.argv[1:]] or [2244]
    if len(sys.argv) == 1:
        cids.append(int(pd.read_csv(PROJECT_DIR / "reports" / "top_candidates.csv")["cid"].iloc[0]))
    for cid in cids:
        r = requests.get(URL.format(cid=cid), params={"heading": "Chemical Vendors"}, timeout=60)
        print(f"\nCID {cid}: HTTP {r.status_code}")
        if r.status_code != 200:
            continue
        js = r.json()
        (PROJECT_DIR / "reports" / f"_vendors_{cid}.json").write_text(json.dumps(js, indent=1), encoding="utf-8")
        refs = js.get("Record", {}).get("Reference", [])
        w = walk(js)
        print(f"  Reference entries: {len(refs)}, distinct SourceName: {len({x.get('SourceName') for x in refs})}")
        print(f"  first source names: {[x.get('SourceName') for x in refs[:8]]}")
        print(f"  Information items: {w['info_items']} (with URL: {w['info_with_url']}); section headings: {w['sections'][:6]}")
    print("\nSaved raw JSON in reports\\_vendors_<cid>.json")


if __name__ == "__main__":
    main()
