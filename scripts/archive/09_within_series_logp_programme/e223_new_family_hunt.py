#!/usr/bin/env python
"""
E223 stage 1 (declared in docs/experiment_log.md BEFORE it is run): FIND UNSEEN KV7.2 SERIES that can serve as a prospective test of the within-series ranking (logP, specialists, production W/C), with no model scoring and no label use beyond counting.
Source: ChEMBL activities of the UniProt O43526 (KCNQ2) targets, read from the complete download cached by E74b (reports\\e74b_cache_<target>.json); with --refresh the cache is ignored and ChEMBL is queried again (needed to see documents added to ChEMBL after the E74b download; ChEMBL lags the literature by months, so this is expected to find few or no 2025-26 papers; patents are not in ChEMBL).
Per ChEMBL document: year, journal, title, number of compounds with a numeric potency (EC50/AC50/Potency, relation '=', converted to uM), pEC50 range, A = EC50 <= 10 uM, I = EC50 > 10 uM or an 'inactive' activity comment (the E216 rule), and NOVELTY: share of the document's compounds whose flat InChIKey block is NOT in (a) the E212 production pool, (b) reports\\all_extractions_combined.csv (all labelled series), (c) the dev HTS; plus the median max Morgan Tanimoto of the new compounds to the production pool (as E204).
CANDIDATE UNSEEN SERIES (declared rule): >= 5 new A and >= 5 new I (new = not in the pool, the extraction or the dev HTS), a pEC50 range of the new compounds >= 1.0, and a median max similarity to the pool printed (no cut-off: E204 context). A candidate with median max similarity < 0.40 is marked FAR. Output: reports\\e223_chembl_documents.csv (all documents with >= 5 numeric potencies) and a printed ranking. No model is scored.
How it is used: each candidate is a possible out-of-sample series. Only after the predictions are frozen (E223 stage 2, declared separately with the document ids from this output) are labels read. A document that is not a candidate is not used. If nothing qualifies the answer is that ChEMBL holds no unseen family and the hunt moves to patents and papers the user supplies (leads in the log).
Usage: python scripts\\e223_new_family_hunt.py [--refresh]
"""
from __future__ import annotations
import argparse
import json
import time

import numpy as np
import pandas as pd
import requests
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.inchi import MolToInchiKey

from chem_utils import standardize
from common import DIRS, ensure_directories
from icagen_eval import MG

RDLogger.DisableLog("rdApp.*")
API = "https://www.ebi.ac.uk/chembl/api/data"
KEEP = ("molecule_chembl_id", "canonical_smiles", "standard_type", "standard_relation", "standard_value", "standard_units", "activity_comment", "document_chembl_id", "assay_chembl_id")
NEG = ("inactive", "not active", "no activity")
UNIT = {"nM": 1e-3, "uM": 1.0, "µM": 1.0, "UM": 1.0, "mM": 1e3, "pM": 1e-6}


def get(url, params=None):
    last = ""
    for k in range(6):
        try:
            r = requests.get(url, params=params, timeout=240, headers={"Accept": "application/json"})
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}"
        except (requests.RequestException, ValueError) as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(3 * (k + 1))
    raise RuntimeError(f"ChEMBL request failed ({last}) for {url}")


def paged(path, params, page=200):
    url, p, rows, total = f"{API}/{path}.json", dict(params, limit=page), [], None
    while url:
        d = get(url, p)
        total = total or (d.get("page_meta") or {}).get("total_count")
        key = [k for k in d if k != "page_meta"]
        rows += d.get(key[0], []) if key else []
        nxt = (d.get("page_meta") or {}).get("next")
        url, p = (("https://www.ebi.ac.uk" + nxt) if nxt else None), None
    return rows, total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    import joblib
    R = DIRS["reports"]
    targets, _ = paged("target", {"target_components__accession": "O43526"})
    tids = [t["target_chembl_id"] for t in targets]
    print(f"targets: {tids}")
    acts = []
    for t in tids:
        cf = R / f"e74b_cache_{t}.json"
        if cf.exists() and not a.refresh:
            rows = json.loads(cf.read_text())
            print(f"  {t}: {len(rows)} rows (E74b cache)")
        else:
            rows, tot = paged("activity", {"target_chembl_id": t})
            rows = [{k: r.get(k) for k in KEEP} for r in rows]
            if tot is not None and len(rows) != tot:
                raise SystemExit(f"{t}: truncated download ({len(rows)} of {tot}); nothing computed")
            (R / f"e223_cache_{t}.json").write_text(json.dumps(rows))
            print(f"  {t}: {len(rows)} rows fetched")
        acts += rows
    recs = []
    for r in acts:
        smi = r.get("canonical_smiles")
        if not smi or not r.get("document_chembl_id"):
            continue
        typ = str(r.get("standard_type") or "").upper()
        val = r.get("standard_value")
        unit = r.get("standard_units")
        ec = None
        if typ in ("EC50", "AC50", "POTENCY") and r.get("standard_relation") == "=" and val not in (None, "") and unit in UNIT:
            ec = float(val) * UNIT[unit]
        neg = any(n_ in str(r.get("activity_comment") or "").lower() for n_ in NEG)
        if ec is None and not neg:
            continue
        recs.append((r["document_chembl_id"], r["molecule_chembl_id"], smi, ec, neg))
    df = pd.DataFrame(recs, columns=["doc", "mol", "smiles", "ec50_uM", "neg"]).drop_duplicates(["doc", "mol", "ec50_uM", "neg"])
    print(f"{len(df)} usable rows over {df['doc'].nunique()} documents")

    M = joblib.load(R.parent / "models" / "c_production_v2.joblib")
    seen = {MolToInchiKey(Chem.MolFromSmiles(s_))[:14] for s_ in M["pool"] if Chem.MolFromSmiles(s_) is not None}
    pool_fp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in M["pool"]]
    ext = pd.read_csv(R / "all_extractions_combined.csv", dtype=str, keep_default_na=False)
    seen |= {k_[:14] for k_ in ext["inchikey"] if k_}
    sp = pd.read_csv(DIRS["processed"] / "hts_split.csv")
    for s_ in sp.loc[sp["split"] == "dev", "smiles_std"]:
        m_ = Chem.MolFromSmiles(s_) if isinstance(s_, str) else None
        if m_ is not None:
            seen.add(MolToInchiKey(m_)[:14])
    keys, stds = [], []
    for s_ in df["smiles"]:
        m_ = standardize(s_)
        keys.append(MolToInchiKey(m_)[:14] if m_ is not None else None)
        stds.append(Chem.MolToSmiles(m_) if m_ is not None else None)
    df["key"], df["std"] = keys, stds
    df = df[df["key"].notna()].copy()
    df["new"] = ~df["key"].isin(seen)
    meta = {}
    out = []
    for doc, g in df.groupby("doc"):
        num = g[g["ec50_uM"].notna()]
        if num["key"].nunique() < 5:
            continue
        gn = g[g["new"]]
        a_ = gn[(gn["ec50_uM"] <= 10)]["key"].nunique()
        i_ = gn[(gn["ec50_uM"] > 10) | gn["neg"]]["key"].nunique()
        pe = 6 - np.log10(gn.loc[gn["ec50_uM"] > 0, "ec50_uM"]) if len(gn) else pd.Series([], dtype=float)
        rng_ = float(pe.max() - pe.min()) if len(pe) > 1 else 0.0
        out.append(dict(doc=doc, n_numeric=int(num["key"].nunique()), n_new=int(gn["key"].nunique()), new_A=int(a_), new_I=int(i_), new_range=rng_, share_new=float(gn["key"].nunique() / g["key"].nunique())))
    inv = pd.DataFrame(out)
    if inv.empty:
        raise SystemExit("no document with >= 5 numeric potencies")
    for d in inv["doc"]:
        j = get(f"{API}/document/{d}.json")
        meta[d] = dict(year=j.get("year"), journal=j.get("journal"), title=(j.get("title") or "")[:90], doi=j.get("doi"))
    inv = inv.join(inv["doc"].map(meta).apply(pd.Series))
    medsim = {}
    for doc in inv["doc"]:
        smi = df[(df["doc"] == doc) & df["new"]]["std"].dropna().unique()
        sims = [max(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(Chem.MolFromSmiles(s_)), pool_fp)) for s_ in smi]
        medsim[doc] = float(np.median(sims)) if sims else float("nan")
    inv["median_max_sim_pool"] = inv["doc"].map(medsim)
    inv["candidate"] = (inv["new_A"] >= 5) & (inv["new_I"] >= 5) & (inv["new_range"] >= 1.0)
    inv["far"] = inv["candidate"] & (inv["median_max_sim_pool"] < 0.40)
    inv = inv.sort_values(["candidate", "year", "new_A"], ascending=False)
    inv.to_csv(R / "e223_chembl_documents.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 70)
    print(inv[["doc", "year", "journal", "n_numeric", "n_new", "new_A", "new_I", "new_range", "median_max_sim_pool", "candidate", "far", "title"]].head(30).to_string(index=False))
    c = inv[inv["candidate"]]
    print(f"\nCANDIDATE UNSEEN SERIES (declared rule): {len(c)} ({int(c['far'].sum())} FAR); latest year among candidates: {c['year'].max() if len(c) else 'none'}")
    print("wrote reports\\e223_chembl_documents.csv")


if __name__ == "__main__":
    main()
