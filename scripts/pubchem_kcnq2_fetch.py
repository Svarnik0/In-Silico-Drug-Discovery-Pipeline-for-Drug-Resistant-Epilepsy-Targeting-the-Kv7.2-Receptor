#!/usr/bin/env python
"""
E78 step 1: build the KCNQ2 screen groups (P, H_art, H_unc, H_sel, R) from PubChem BioAssay tables. Declared in docs/experiment_log.md BEFORE any data was downloaded.
Input: data/external/pubchem/AID_<aid>.csv for aid in 2239, 2287, 2282, 2283, 2558. If a file is missing the script tries PUG REST
  https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/<aid>/CSV
which can be slow or time out for AID 2239 (~300k rows); then download the table by hand from https://pubchem.ncbi.nlm.nih.gov/bioassay/<aid> ("Download" -> CSV) and save it under the name above.
Output: reports/e78_pubchem_groups.csv (cid, group, smiles) and a printed audit (columns, outcome codes, counts per AID and per group).
Usage: python scripts/pubchem_kcnq2_fetch.py [--n-ref 2000]
"""
from __future__ import annotations

import argparse
import io
import time

import numpy as np
import pandas as pd
import requests

from common import DIRS

AIDS = [2239, 2287, 2282, 2283, 2558]
SEED = 2026


def find_file(aid, ext):
    """exact name first, then any file in the folder whose name contains the AID number (PubChem's own download names differ)"""
    f = ext / f"AID_{aid}.csv"
    if f.exists():
        return f
    hits = sorted(p for p in ext.glob(f"*{aid}*") if p.suffix.lower() in (".csv", ".gz", ".zip"))
    hits = [p for p in hits if not any(str(o) in p.name and o != aid for o in AIDS if str(o) != str(aid) and str(aid) in str(o))]
    return hits[0] if hits else None


def table(aid, ext):
    f = find_file(aid, ext)
    if f is None:
        raise SystemExit(f"AID {aid}: no file with '{aid}' in its name in {ext}. Files there: {[p.name for p in ext.iterdir()]}. "
                         "Save the PubChem CSV download in this folder (any name that contains the AID number).")
    print(f"AID {aid}: reading {f.name}")
    d = pd.read_csv(f, low_memory=False)
    print(f"AID {aid}: {len(d)} rows; columns {list(d.columns)[:8]} ...")
    return d


def outcome(d):
    c = [x for x in d.columns if "ACTIVITY_OUTCOME" in x.upper()]
    if not c:
        raise SystemExit("no PUBCHEM_ACTIVITY_OUTCOME column; paste the column list to me")
    v = d[c[0]]
    print("   outcome values:", v.value_counts(dropna=False).to_dict())
    m = {1: "inactive", 2: "active", 3: "inconclusive", "1": "inactive", "2": "active", "3": "inconclusive"}
    return v.map(lambda x: m.get(x, str(x).strip().lower()))


def per_cid(d):
    cid = [x for x in d.columns if x.upper() == "PUBCHEM_CID"][0]
    d = d.assign(cid=pd.to_numeric(d[cid], errors="coerce"), out=outcome(d)).dropna(subset=["cid"])
    d["cid"] = d["cid"].astype(int)
    rank = {"active": 3, "inconclusive": 2, "inactive": 1}
    d["r"] = d["out"].map(rank).fillna(0)
    return d.sort_values("r", ascending=False).drop_duplicates("cid").set_index("cid")["out"]


def smiles_for(cids, pause=0.25):
    out = {}
    cids = list(cids)
    for i in range(0, len(cids), 200):
        b = cids[i:i + 200]
        r = requests.post("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/property/CanonicalSMILES/CSV", data={"cid": ",".join(map(str, b))}, timeout=300)
        if r.status_code != 200:
            print("  PubChem property call failed", r.status_code, r.text[:200])
            continue
        t = pd.read_csv(io.StringIO(r.text))
        sc = [c for c in t.columns if "SMILES" in c.upper()][0]
        out.update(dict(zip(t["CID"], t[sc])))
        time.sleep(pause)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-ref", type=int, default=2000)
    a = ap.parse_args()
    ext = DIRS["reports"].parent / "data" / "external" / "pubchem"
    ext.mkdir(parents=True, exist_ok=True)
    O = {}
    for aid in AIDS:
        O[aid] = per_cid(table(aid, ext))
        print(f"   AID {aid}: {len(O[aid])} unique CIDs; " + ", ".join(f"{k} {v}" for k, v in O[aid].value_counts().items()))
    p = O[2239]
    act = set(p[p == "active"].index)
    ina = set(p[p == "inactive"].index)
    a2287 = O[2287]
    act87 = set(a2287[a2287 == "active"].index)
    inact87 = set(a2287[a2287 == "inactive"].index)
    tested87 = set(a2287.index)
    c82 = set(O[2282][O[2282] == "active"].index)
    c83 = set(O[2283][O[2283] == "active"].index)
    c58 = set(O[2558][O[2558] == "active"].index)
    G = {}
    G["H_art"] = act & c82
    G["P"] = (act & act87) - c82 - c83 - c58
    G["H_unc"] = ((act & inact87) - c82)
    G["H_sel"] = ((act & act87) - c82) & (c83 | c58)
    rng = np.random.default_rng(SEED)
    pool = sorted(ina - tested87)
    G["R"] = set(rng.choice(pool, min(a.n_ref, len(pool)), replace=False).tolist())
    print("\nGroups (before the dev-overlap removal):", {k: len(v) for k, v in G.items()})
    print(f"primary actives {len(act)}; of them tested in 2287: {len(act & tested87)}; active in 2282: {len(act & c82)}, 2283: {len(act & c83)}, 2558: {len(act & c58)}")
    allc = sorted(set().union(*G.values()))
    sm = smiles_for(allc)
    rows = [(c, g, sm.get(c)) for g, s in G.items() for c in sorted(s) if sm.get(c)]
    d = pd.DataFrame(rows, columns=["cid", "group", "smiles"])
    d.to_csv(DIRS["reports"] / "e78_pubchem_groups.csv", index=False)
    print("written reports/e78_pubchem_groups.csv:", d["group"].value_counts().to_dict())


if __name__ == "__main__":
    main()
