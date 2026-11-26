#!/usr/bin/env python
"""
E48 step 1: fetch a random sample of the AID 2239 primary inactives that are NOT in our benchmark (never used for training or validation).
Reads the cached CID list data/raw/pubchem/aid2239_inactive_cids.txt (fetched if missing), removes every CID in hts_split.csv, hts_excluded.csv and pubchem_hts_compounds.csv,
samples N at random (seed 2026) and asks PubChem for SMILES. Output: data/processed/hts_unused_inactives.csv (cid, inchikey, smiles). Needs internet (PubChem, about 3 requests/s).
Usage: python scripts/fetch_unused_inactives.py [--n 5000]       (about 10 minutes for 5,000)
The existing frozen files are NOT touched.
"""
import argparse

import numpy as np
import pandas as pd

from common import DIRS, ensure_directories, make_session
from download_pubchem_hts import PRIMARY, RAW, cid_list, fetch_properties

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--n", type=int, default=5000)
a = ap.parse_args()
ensure_directories()
RAW.mkdir(parents=True, exist_ok=True)
P = DIRS["processed"]
session = make_session("kcnq2-epilepsy-project (academic research)")
inactive = cid_list(session, PRIMARY, "inactive")
used = set()
for f in ["hts_split.csv", "hts_excluded.csv", "pubchem_hts_compounds.csv"]:
    p = P / f
    if p.exists():
        used |= set(pd.read_csv(p, usecols=["cid"])["cid"].astype(int))
free = [c for c in inactive if c not in used]
print(f"AID {PRIMARY}: {len(inactive)} inactives; already in our files {len(used)}; unused {len(free)}")
rng = np.random.default_rng(2026)
sample = sorted(rng.choice(free, min(a.n, len(free)), replace=False).tolist())
props = fetch_properties(session, sample).drop_duplicates("cid").dropna(subset=["smiles"])
props.to_csv(P / "hts_unused_inactives.csv", index=False)
print(f"Saved data/processed/hts_unused_inactives.csv ({len(props)} compounds)")
