#!/usr/bin/env python
"""
E56b (descriptive): prints the title, source and the start of the description of the PubChem assays that E56 flagged (1942, 493009, 1946), so that they can be read
before they are interpreted. Usage: python scripts/pubchem_aid_names.py [aid aid ...]   (default 1942 493009 1946; needs internet on YOUR machine)
"""
import sys

import requests

aids = [int(a) for a in sys.argv[1:]] or [1942, 493009, 1946]
for a in aids:
    r = requests.get(f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/{a}/description/JSON", timeout=60)
    print(f"\n=== AID {a} (HTTP {r.status_code})")
    if r.status_code != 200:
        continue
    d = r.json()["PC_AssayContainer"][0]["assay"]["descr"]
    print("name:", d.get("name"))
    print("source:", d.get("aid_source", {}).get("db", {}).get("name"))
    print("description:", " ".join(d.get("description", []))[:1200])
    print("protocol:", " ".join(d.get("protocol", []))[:800])
    print("comment:", " ".join(d.get("comment", []))[:1200])
