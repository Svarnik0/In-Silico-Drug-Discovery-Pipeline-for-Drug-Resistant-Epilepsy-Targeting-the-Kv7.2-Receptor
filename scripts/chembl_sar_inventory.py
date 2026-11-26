#!/usr/bin/env python
"""
E74 stage 1, CORRECTED RUN (E74b; the first run is chembl_sar_inventory_v1.py): the first run fetched only 80 rows and recovered 61 of the 242 benchmark opener_potent compounds although both benchmark targets were queried, so the retrieval was incomplete (cause not established: a type filter of exactly 'EC50' and/or silently truncated paging).
Changes, declared in the log before this run: (1) ALL activity rows of the four targets are fetched (no standard_type filter) and the count is checked against ChEMBL's page_meta total_count (a mismatch is printed as a FAILURE); (2) EC50-equivalent types are EC50, AC50 and Potency (all functional potency of an activator; IC50, Ki, Kd stay ignored); (3) a coverage line compares the recovered compounds with the benchmark (no gate). Labels, thresholds and the candidate rule are unchanged.
E74 stage 1 (counts only, no model, no compound-level use): which ChEMBL documents hold a SERIES-MATCHED Kv7.2 / Kv7.2-7.3 opener SAR set, i.e. potent openers AND measured inactives from the same paper?
Declared in docs/experiment_log.md BEFORE this script was run.
For every ChEMBL document with activities on KCNQ2 targets (UniProt O43526: Kv7.2 homomer and Kv7.2/Kv7.3 complexes):
  positive = standard_type EC50, AC50 or Potency (activator), relation '=' or '<' and value <= 10 uM
  weak     = EC50 > 10 and <= 30 uM, relation '=' (grey zone, labelled neither)
  negative = EC50-like with relation '>' and value >= 30 uM, or an activity_comment of 'inactive' / 'not active' / 'no activity'
  (IC50, Ki, Kd rows are inhibition or binding and are ignored.)
Output: reports/chembl_sar_inventory.csv (one row per document) and a printed ranking. A document is a CANDIDATE if it has >= 5 positives and >= 5 negatives.
Needs internet on YOUR machine (ChEMBL REST API). Usage: python scripts/chembl_sar_inventory.py
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import requests
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.inchi import MolToInchiKey

from common import DIRS

RDLogger.DisableLog("rdApp.*")
API = "https://www.ebi.ac.uk/chembl/api/data"
MG = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
NEG_COMMENTS = ("inactive", "not active", "no activity")
EC50_LIKE = ("EC50", "AC50", "POTENCY")


def get(url, params=None):
    """GET with retries. A request that still fails raises RuntimeError with the reason: nothing is swallowed (the first inventory run could have been cut short silently)."""
    last = "no attempt"
    for k in range(6):
        try:
            r = requests.get(url, params=params, timeout=240, headers={"Accept": "application/json"})
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:120]!r}"
        except (requests.RequestException, ValueError) as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(3 * (k + 1))
    raise RuntimeError(f"ChEMBL request failed after 6 attempts ({last}) for {url} {params or ''}")


def paged(path, params, stats=None, page=200):
    """yields rows; stats (dict) receives total_count and the number of rows actually yielded, so a truncated download can be detected."""
    url, p, n = f"{API}/{path}.json", dict(params, limit=page), 0
    while url:
        d = get(url, p)
        key = [k for k in d if k != "page_meta"]
        if stats is not None and "total" not in stats:
            stats["total"] = (d.get("page_meta") or {}).get("total_count")
        for row in d.get(key[0], []) if key else []:
            n += 1
            yield row
        nxt = (d.get("page_meta") or {}).get("next")
        url, p = (f"https://www.ebi.ac.uk{nxt}" if nxt else None), None
    if stats is not None:
        stats["fetched"] = n


def to_uM(v, u):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return np.nan
    f = {"nM": 1e-3, "uM": 1.0, "um": 1.0, "µM": 1.0, "mM": 1e3, "M": 1e6, "pM": 1e-6}.get(u)
    return v * f if f else np.nan


def label(row):
    t, rel, v = (row.get("standard_type") or ""), row.get("standard_relation"), to_uM(row.get("standard_value"), row.get("standard_units"))
    cm = (row.get("activity_comment") or "").lower()
    if any(c in cm for c in NEG_COMMENTS) and (t.upper() in EC50_LIKE or t.upper() in ("ACTIVITY", "")):
        return "negative"
    if t.upper() not in EC50_LIKE or np.isnan(v):
        return None
    if rel in ("=", "<", "<=", "~") and v <= 10:
        return "positive"
    if rel == "=" and v <= 30:
        return "weak"
    if rel in (">", ">=") and v >= 30:
        return "negative"
    return None


def summarize(acts):
    """acts: DataFrame with columns doc, mol, smiles, lab (positive/weak/negative). One row per document."""
    rows = []
    for doc, g in acts.groupby("doc"):
        pos = g[g["lab"] == "positive"].drop_duplicates("mol")
        neg = g[g["lab"] == "negative"].drop_duplicates("mol")
        weak = g[g["lab"] == "weak"].drop_duplicates("mol")
        ncl = 0
        if len(pos):
            fps = [MG.GetFingerprint(m) for m in (Chem.MolFromSmiles(s) for s in pos["smiles"]) if m is not None]
            left, ncl = list(range(len(fps))), 0
            while left:  # greedy leader clusters at Tanimoto >= 0.5 (the series count only; Butina is used downstream)
                lead = left.pop(0)
                ncl += 1
                sims = DataStructs.BulkTanimotoSimilarity(fps[lead], [fps[i] for i in left]) if left else []
                left = [i for i, s_ in zip(left, sims) if s_ < 0.5]
        rows.append({"document": doc, "n_positive": len(pos), "n_weak": len(weak), "n_negative": len(neg), "positive_clusters_0.5": ncl,
                     "candidate": len(pos) >= 5 and len(neg) >= 5})
    return pd.DataFrame(rows)


def main():
    P, R = DIRS["processed"], DIRS["reports"]
    targets = {}
    for row in paged("target", {"target_components__accession": "O43526"}):
        targets[row["target_chembl_id"]] = row.get("pref_name", "")
    print(f"ChEMBL targets with UniProt O43526: {targets}")
    if not targets:
        raise SystemExit("No ChEMBL target was returned for UniProt O43526: the ChEMBL API did not answer properly (or the filter changed). Nothing was computed; try again later.")
    acts, bad = [], False
    keep_f = ("molecule_chembl_id", "canonical_smiles", "standard_type", "standard_relation", "standard_value", "standard_units", "activity_comment", "document_chembl_id", "assay_chembl_id")
    for t in targets:
        cf = R / f"e74b_cache_{t}.json"
        if cf.exists():
            rows = json.loads(cf.read_text())
            print(f"   {t}: {len(rows)} rows from the cache {cf.name} (complete download of an earlier attempt)")
        else:
            st, rows = {}, []
            for r in paged("activity", {"target_chembl_id": t}, st):
                rows.append({k: r.get(k) for k in keep_f})
            ok = st.get("total") is None or st.get("fetched") == st.get("total")
            bad = bad or not ok
            print(f"   {t}: fetched {st.get('fetched')} of {st.get('total')} rows" + ("" if ok else "   <-- FAILURE: truncated download, do not read the result"))
            if ok:
                cf.write_text(json.dumps(rows))
        acts += [(t, r) for r in rows]
    if bad or not acts:
        raise SystemExit("Download incomplete or empty: the result must not be read. Nothing was saved.")
    print(f"{len(acts)} activity rows fetched (all types); download complete (counts equal ChEMBL's totals)")
    print("standard_type counts: " + str(pd.Series([(r.get("standard_type") or "") for _, r in acts]).value_counts().head(12).to_dict()))
    recs = []
    for t, r in acts:
        lab = label(r)
        if lab and r.get("canonical_smiles"):
            recs.append({"target": t, "doc": r.get("document_chembl_id"), "mol": r.get("molecule_chembl_id"), "smiles": r["canonical_smiles"], "lab": lab, "assay": r.get("assay_chembl_id"),
                         "units_value": r.get("standard_value"), "rel": r.get("standard_relation")})
    df = pd.DataFrame(recs).drop_duplicates(["doc", "mol", "lab"])
    print(f"{len(df)} labelled compound-document rows: " + str(df["lab"].value_counts().to_dict()))
    inv = summarize(df)
    meta = {}
    for d in inv["document"].dropna().unique():
        j = get(f"{API}/document/{d}.json")
        meta[d] = {"year": j.get("year"), "journal": j.get("journal"), "title": (j.get("title") or "")[:110], "doi": j.get("doi")}
    inv = inv.join(inv["document"].map(meta).apply(pd.Series))
    # overlap with the existing benchmark and the HTS positives (descriptive)
    bm = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    ikc = "inchikey" if "inchikey" in bm.columns else bm.columns[0]
    bk = {str(k)[:14] for k in bm[ikc]}
    ov = {}
    for d, g in df[df["lab"] == "positive"].groupby("doc"):
        keys = [MolToInchiKey(m) for m in (Chem.MolFromSmiles(s) for s in g["smiles"].drop_duplicates()) if m is not None]
        ov[d] = sum(k[:14] in bk for k in keys if k)
    inv["positives_already_in_benchmark"] = inv["document"].map(ov).fillna(0).astype(int)
    pos_keys = {MolToInchiKey(m)[:14] for m in (Chem.MolFromSmiles(x) for x in df[df["lab"] == "positive"]["smiles"].drop_duplicates()) if m is not None}
    print(f"Coverage: {len(pos_keys & bk)} of the benchmark's {len(bk)} compounds (all classes) are among the {len(pos_keys)} positives recovered (descriptive, no gate)")
    inv = inv.sort_values(["candidate", "n_negative", "n_positive"], ascending=False)
    inv.to_csv(R / "chembl_sar_inventory.csv", index=False)
    cand = inv[inv["candidate"]]
    print(f"\nDocuments with Kv7.2 EC50 data: {len(inv)}; CANDIDATES (>= 5 positives and >= 5 negatives): {len(cand)}")
    print(f"Total positives in candidate documents: {int(cand['n_positive'].sum())}, negatives {int(cand['n_negative'].sum())}, positive clusters (sum) {int(cand['positive_clusters_0.5'].sum())}")
    print(inv.head(25)[["document", "year", "journal", "n_positive", "n_weak", "n_negative", "positive_clusters_0.5", "positives_already_in_benchmark", "candidate"]].to_string(index=False))
    print("\nSaved reports/chembl_sar_inventory.csv")


if __name__ == "__main__":
    main()
