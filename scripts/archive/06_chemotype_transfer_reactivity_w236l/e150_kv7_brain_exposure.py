#!/usr/bin/env python
"""
E150 (declared in docs/experiment_log.md BEFORE it is run): is there MEASURED brain exposure for known Kv7.2 openers in ChEMBL? Descriptive inventory; no model, nothing trained.
Opener compounds = molecules with a Kv7.2 EC50/AC50/Potency activator row (relation '=' or '<', value <= 10 uM) in the E74b caches reports/e74b_cache_<target>.json (written by chembl_sar_inventory.py). For these molecules the ChEMBL REST API (needs internet on YOUR machine) is asked for activity rows whose assay description contains 'brain'. Positive control: ezogabine (retigabine) must return >= 1 brain row, else the query is suspect (FILTER SUSPECT, no reading).
A row is 'ratio-like' (quantitative brain exposure) if standard_type matches Kp, Kp,uu, B/P, brain/plasma, logBB or ratio; other brain rows (concentrations, % etc.) are listed but not counted.
Reading: ENOUGH TO USE if >= 15 openers with ratio-like brain data in >= 3 Butina clusters (0.50) and the control passes; SOME if 1-14 openers or < 3 clusters; NONE if 0; FILTER SUSPECT if the control fails. Predictions: ENOUGH ~25 %, SOME ~55 %, NONE ~12 %, FILTER SUSPECT ~8 %.
Optional --candidates file.csv (column smiles): for each candidate, max Tanimoto to openers with ratio-like data and that measured value if >= 0.60 (descriptive).
Usage: python scripts\\e150_kv7_brain_exposure.py [--candidates reports\\some_list.csv]
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import time

import numpy as np
import pandas as pd
import requests
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from common import DIRS

RDLogger.DisableLog("rdApp.*")
API = "https://www.ebi.ac.uk/chembl/api/data"
MG = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
EC50_LIKE = ("EC50", "AC50", "POTENCY")
RATIO_RE = re.compile(r"(^kp\b|kp,?\s*uu|kpuu|\bb\s*/\s*p\b|brain\s*/?\s*(to)?\s*plasma|log\s*bb|\bratio\b)", re.I)


def to_uM(v, u):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    u = (u or "").lower().replace("µ", "u")
    return v / 1000.0 if u == "nm" else v if u == "um" else v * 1000.0 if u == "mm" else None


def is_opener_row(r):
    t = (r.get("standard_type") or "").upper()
    if t not in EC50_LIKE or r.get("standard_relation") not in ("=", "<", "<="):
        return False
    x = to_uM(r.get("standard_value"), r.get("standard_units"))
    return x is not None and x <= 10.0


def is_ratio_like(standard_type):
    return bool(RATIO_RE.search(standard_type or ""))


def butina(fps, thr=0.50):
    n = len(fps)
    d = []
    for i in range(1, n):
        s = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        d.extend(1 - np.array(s))
    from rdkit.ML.Cluster import Butina
    cl = Butina.ClusterData(d, n, 1 - thr, isDistData=True)
    lab = np.zeros(n, int)
    for k, c in enumerate(cl):
        lab[list(c)] = k
    return lab


LAST = {}
MODE = ["filtered"]


def get(url, params=None):
    for _ in range(4):
        try:
            r = requests.get(url, params=params, timeout=120, headers={"Accept": "application/json"})
            LAST["status"], LAST["body"] = r.status_code, r.text[:300]
            if r.status_code == 200:
                return r.json()
        except (requests.RequestException, ValueError) as e:
            LAST["status"], LAST["body"] = "exception", repr(e)[:300]
        time.sleep(3)
    return None


def brain_rows(mol_ids):
    """activity rows whose assay description contains 'brain'. First tries the server-side filter assay_description__icontains; if ChEMBL refuses it, falls back
    (printing the HTTP status) to downloading all activity rows of each 40-molecule chunk and filtering on this side (same rows, more traffic)."""
    out = []
    ids = list(mol_ids)
    keep_f = ("molecule_chembl_id", "canonical_smiles", "standard_type", "standard_value", "standard_units", "standard_relation",
              "assay_chembl_id", "assay_description", "document_chembl_id", "assay_organism", "activity_comment")
    for i in range(0, len(ids), 40):
        chunk = ids[i:i + 40]
        while True:
            rows_chunk, url, failed = [], f"{API}/activity.json", False
            params = {"molecule_chembl_id__in": ",".join(chunk), "limit": 1000}
            if MODE[0] == "filtered":
                params["assay_description__icontains"] = "brain"
            while url:
                j = get(url, params)
                if j is None:
                    failed = True
                    break
                rows_chunk += [{k: r.get(k) for k in keep_f} for r in j.get("activities", [])]
                nxt = (j.get("page_meta") or {}).get("next")
                url, params = (f"https://www.ebi.ac.uk{nxt}" if nxt else None), None
            if failed and MODE[0] == "filtered":
                print(f"   server-side 'brain' filter refused (HTTP {LAST.get('status')}: {LAST.get('body')}); switching to client-side filtering")
                MODE[0] = "client"
                continue
            if failed:
                raise SystemExit(f"ChEMBL did not answer (HTTP {LAST.get('status')}: {LAST.get('body')}). Nothing was computed; try again later.")
            break
        out += [r for r in rows_chunk if "brain" in str(r.get("assay_description") or "").lower()]
        if (i // 40) % 5 == 0:
            print(f"   brain query ({MODE[0]}): {min(i + 40, len(ids))}/{len(ids)} molecules, {len(out)} brain rows so far")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", default=None)
    a = ap.parse_args()
    R = DIRS["reports"]
    files = sorted(glob.glob(str(R / "e74b_cache_*.json")))
    if not files:
        raise SystemExit("no reports/e74b_cache_*.json found: run scripts\\chembl_sar_inventory.py first (it writes the Kv7.2 activity caches)")
    smi = {}
    for f in files:
        for r in json.loads(open(f).read()):
            if is_opener_row(r) and r.get("molecule_chembl_id"):
                smi[r["molecule_chembl_id"]] = r.get("canonical_smiles")
    print(f"{len(files)} cache files; Kv7.2 opener molecules (EC50-like <= 10 uM): {len(smi)}")
    # positive control
    ctl = get(f"{API}/molecule.json", {"pref_name__iexact": "EZOGABINE", "limit": 5})
    ctl_ids = [m["molecule_chembl_id"] for m in (ctl or {}).get("molecules", [])]
    ctl_rows = brain_rows(ctl_ids) if ctl_ids else []
    control_ok = len(ctl_rows) >= 1
    print(f"positive control ezogabine {ctl_ids}: {len(ctl_rows)} brain rows -> {'OK' if control_ok else 'FAILED'}")
    rows = brain_rows(smi.keys())
    df = pd.DataFrame(rows)
    if df.empty:
        print("no brain rows for any opener")
    else:
        df["ratio_like"] = df["standard_type"].map(is_ratio_like)
        df["standard_value"] = pd.to_numeric(df["standard_value"], errors="coerce")
        df.to_csv(R / "e150_brain_rows.csv", index=False)
    rl = df[df["ratio_like"] & df["standard_value"].notna()] if not df.empty else df
    mols = sorted(set(rl["molecule_chembl_id"])) if not df.empty else []
    n_any = df["molecule_chembl_id"].nunique() if not df.empty else 0
    print(f"openers with any 'brain' assay row: {n_any}; with ratio-like quantitative brain data: {len(mols)}")
    n_cl = 0
    if mols:
        ms = [Chem.MolFromSmiles(smi[m]) for m in mols]
        keep = [(m, x) for m, x in zip(mols, ms) if x is not None]
        fps = [MG.GetFingerprint(x) for _, x in keep]
        lab = butina(fps) if len(fps) > 1 else np.zeros(len(fps), int)
        n_cl = len(set(lab))
        print(f"Butina (0.50) clusters among them: {n_cl}")
        print("standard_type counts (ratio-like): " + str(rl["standard_type"].value_counts().head(8).to_dict()))
        print("species: " + str(rl["assay_organism"].astype(str).value_counts().head(5).to_dict()))
        print(rl.groupby("molecule_chembl_id")["standard_value"].median().describe().round(3).to_string())
    if not control_ok:
        reading = "FILTER SUSPECT"
    elif len(mols) >= 15 and n_cl >= 3:
        reading = "ENOUGH TO USE"
    elif len(mols) >= 1:
        reading = "SOME"
    else:
        reading = "NONE"
    print(f"\nREADING (as declared): {reading}")
    if a.candidates and mols:
        cd = pd.read_csv(a.candidates)
        sc = [c for c in cd.columns if c.lower() in ("smiles", "smiles_std", "smi")][0]
        ref = [(m, MG.GetFingerprint(Chem.MolFromSmiles(smi[m]))) for m in mols if Chem.MolFromSmiles(smi[m]) is not None]
        med = rl.groupby("molecule_chembl_id")["standard_value"].median()
        hits = []
        for s in cd[sc].dropna().astype(str):
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            sims = DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(m), [f for _, f in ref])
            j = int(np.argmax(sims))
            if sims[j] >= 0.60:
                hits.append((s, ref[j][0], round(float(sims[j]), 2), float(med[ref[j][0]])))
        print(f"candidates with a measured-brain opener at Tanimoto >= 0.60: {len(hits)} of {len(cd)}")
        pd.DataFrame(hits, columns=["smiles", "neighbour", "sim", "median_brain_value"]).to_csv(R / "e150_candidate_neighbours.csv", index=False)
    (R / "e150_result.json").write_text(json.dumps(dict(reading=reading, n_openers=len(smi), n_with_brain=int(n_any), n_ratio_like=len(mols), n_clusters=int(n_cl), control_ok=control_ok)))


if __name__ == "__main__":
    main()
