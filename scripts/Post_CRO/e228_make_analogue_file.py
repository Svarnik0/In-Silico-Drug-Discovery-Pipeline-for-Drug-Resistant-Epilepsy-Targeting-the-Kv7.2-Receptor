#!/usr/bin/env python
"""
E228 helper (declared in docs/experiment_log.md; convenience only, no scoring, no model): build the analogue file for scripts\\e228_followup_ranker.py from the VENDOR table.
Input: a hit as a SMILES (--hit-smiles) or a file with the SMILES in the first line / a smiles column (--hit-file). It reads reports\\phase3_table_newC2.csv (the same vendor table as E219-E227), standardises the structures, and writes the vendor compounds whose Morgan (radius 2, 2048 bits) Tanimoto similarity to the hit is >= --min-sim (default 0.40, the E219 cluster threshold), nearest first, at most --max (default 60), excluding the hit itself (flat InChIKey) and, by default, compounds with n_flags > 0 (use --keep-flagged to keep them). Columns written: id (vendor row id if present, else v1, v2, ...), smiles, similarity, logP, HA, rank_best. It prints how many analogues were found and warns if fewer than 8 (the follow-up ranker then defaults to logP).
Usage: python scripts\\e228_make_analogue_file.py --hit-smiles "<SMILES>" --out analogues_hitA.csv [--min-sim 0.40] [--max 60] [--keep-flagged]
Then: python scripts\\e228_followup_ranker.py rank --analogues analogues_hitA.csv --name hitA
Note: analogues found in a vendor catalogue are only what is available to buy; analogues you would synthesise have to be listed by hand in the same format (smiles column).
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # Post_CRO: make the scripts\ modules importable from Post_CRO\
for _d in (_pl.Path(__file__).resolve().parent, _pl.Path(__file__).resolve().parent.parent / "scripts"):
    if _d.is_dir() and str(_d) not in _sys.path: _sys.path.insert(0, str(_d))
import argparse

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, rdFingerprintGenerator
from rdkit.Chem.inchi import MolToInchiKey

from chem_utils import standardize
from common import DIRS

RDLogger.DisableLog("rdApp.*")
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hit-smiles")
    ap.add_argument("--hit-file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-sim", type=float, default=0.40)
    ap.add_argument("--max", type=int, default=60)
    ap.add_argument("--keep-flagged", action="store_true")
    a = ap.parse_args()
    hit = a.hit_smiles
    if not hit and a.hit_file:
        t = pd.read_csv(a.hit_file)
        hit = str(t["smiles"].iloc[0]) if "smiles" in t.columns else str(t.columns[0])
    if not hit:
        raise SystemExit("give --hit-smiles or --hit-file")
    hm = standardize(hit)
    if hm is None:
        raise SystemExit("the hit SMILES could not be parsed")
    hk, hf = MolToInchiKey(hm)[:14], GEN.GetFingerprint(hm)
    vt = pd.read_csv(DIRS["reports"] / "phase3_table_newC2.csv")
    idc = next((c_ for c_ in ("compound_id", "id", "vendor_id", "zinc_id", "name") if c_ in vt.columns), None)
    rows = []
    for i_, r_ in vt.iterrows():
        m_ = standardize(r_["smiles"]) if isinstance(r_["smiles"], str) else None
        if m_ is None or MolToInchiKey(m_)[:14] == hk:
            continue
        if not a.keep_flagged and "n_flags" in vt.columns and pd.to_numeric(r_["n_flags"], errors="coerce") > 0:
            continue
        sim = DataStructs.TanimotoSimilarity(hf, GEN.GetFingerprint(m_))
        if sim >= a.min_sim:
            rows.append(dict(id=str(r_[idc]) if idc else f"v{i_ + 1}", smiles=Chem.MolToSmiles(m_), similarity=round(sim, 3), logP=round(Crippen.MolLogP(m_), 2),
                             HA=m_.GetNumHeavyAtoms(), rank_best=r_["rank_best"] if "rank_best" in vt.columns else np.nan))
    df = pd.DataFrame(rows).sort_values("similarity", ascending=False).drop_duplicates("smiles").head(a.max) if rows else pd.DataFrame(columns=["id", "smiles", "similarity", "logP", "HA", "rank_best"])
    df.to_csv(a.out, index=False)
    print(f"{len(df)} vendor analogues with similarity >= {a.min_sim} to the hit written to {a.out}")
    if len(df) < 8:
        print("WARNING: fewer than 8 analogues; the follow-up ranker will default to logP and mark the route as not meaningful (lower --min-sim, or add analogues by hand)")
    elif len(df):
        print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
