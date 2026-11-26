#!/usr/bin/env python
"""
E124b (declared in docs/experiment_log.md BEFORE it is run): what is ChEMBL assay CHEMBL1614242 (14 compounds with a 2-(methylsulfonyl)pyrimidine core and a KCNQ2 EC50 in E124), and does it contaminate the 'independent' ChEMBL positives used in E112d/E116?
Needs internet (ChEMBL REST); reads data/processed/kv7_benchmark_compounds.csv and hts_split.csv. Descriptive; no model is trained.
Steps: (1) print the assay record (description, type, document, source, target); (2) fetch ALL its activities (molecule, canonical SMILES, EC50); (3) standardise and take InChIKey first block; count how many are in (a) the benchmark class 'opener_potent' used by E116 chembl, (b) the benchmark at all, (c) the dev HTS (hts_split.csv, any label), (d) the whole AID 2239 file by standardised SMILES if reachable.
Reading: CONTAMINATED if >= 1 compound of this assay is in the E116 chembl positive set; CLEAN if none. Overlap with dev HTS is reported as the amount of non-independence between ChEMBL and the HTS.
Usage: python scripts\\e124b_chembl_assay_provenance.py
"""
import time
import pandas as pd
import requests
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey
from chem_utils import standardize
from common import DIRS

RDLogger.DisableLog("rdApp.*")
BASE = "https://www.ebi.ac.uk/chembl/api/data"
AID = "CHEMBL1614242"


def get(url):
    for i in range(4):
        try:
            r = requests.get(url, timeout=60, headers={"Accept": "application/json"})
            if r.status_code == 200:
                return r.json()
            print(f"  [http {r.status_code}] {url}")
        except requests.RequestException as e:
            print(f"  [request error] {type(e).__name__}: {str(e)[:120]} for {url}")
        time.sleep(2 + 3 * i)
    return None


def key(s):
    m = standardize(s) if isinstance(s, str) else None
    return MolToInchiKey(m)[:14] if m is not None else None


def main():
    P = DIRS["processed"]
    a = get(f"{BASE}/assay/{AID}.json")
    if not a:
        j = get(f"{BASE}/assay.json?assay_chembl_id={AID}")
        a = (j or {}).get("assays", [None])[0] if j else None
    if not a:
        print("could not fetch the assay record (continuing with the activities only)")
        a = {}
    for k in ("description", "assay_type", "assay_organism", "assay_cell_type", "target_chembl_id", "document_chembl_id", "src_id", "assay_category"):
        print(f"  {k}: {a.get(k)}")
    d = get(f"{BASE}/document/{a['document_chembl_id']}.json") if a.get("document_chembl_id") else None
    if d:
        print("  document:", {k: d.get(k) for k in ("title", "journal", "year", "doi", "src_id")})
    rows, url = [], f"{BASE}/activity.json?assay_chembl_id={AID}&limit=1000"
    while url:
        j = get(url)
        if not j:
            break
        rows += j["activities"]
        nx = j["page_meta"].get("next")
        url = ("https://www.ebi.ac.uk" + nx) if nx else None
    if not rows:
        print("no activities retrieved (see the http lines above): CANNOT BE RESOLVED")
        return
    act = pd.DataFrame([dict(mol=r["molecule_chembl_id"], smi=r.get("canonical_smiles"), type=r.get("standard_type"), value=r.get("standard_value")) for r in rows])
    act["ik"] = [key(s) for s in act["smi"]]
    ik = set(act["ik"].dropna())
    print(f"\nactivities in the assay: {len(act)}; unique structures {len(ik)}")
    bmk = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    bk_all = {key(s) for s in bmk["smiles"]}
    bk_pot = {key(s) for s in bmk.loc[bmk["class"] == "opener_potent", "smiles"]}
    sp = pd.read_csv(P / "hts_split.csv")
    dev_k = {key(s) for s in sp["smiles_std"].dropna()}
    print(f"(a) in the E116 chembl positive set (benchmark opener_potent): {len(ik & bk_pot)}")
    print(f"(b) anywhere in the benchmark file: {len(ik & bk_all)}")
    print(f"(c) in hts_split (any split, any label): {len(ik & dev_k)}")
    print("READING: " + ("CONTAMINATED - the ChEMBL positives contain compounds of this HTS-derived assay" if ik & bk_pot else "CLEAN - no compound of this assay is in the E116 chembl positive set"))
    act.to_csv(DIRS["reports"] / "e124b_assay_activities.csv", index=False)


if __name__ == "__main__":
    main()
