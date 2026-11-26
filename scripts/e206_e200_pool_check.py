#!/usr/bin/env python
"""
E206 (declared in docs/experiment_log.md BEFORE it is run): WHERE ARE THE E200 COMPOUNDS IN THE POOL? E204 found all 29 compounds of E200 (Icagen/Roche US20240316020) at max similarity 1.000 to the E197 pool. This script lists, for each compound, the nearest pool compound, its family, the similarity, and whether the flat structure (InChIKey first block) is identical; then the family counts. Descriptive only, nothing is trained or scored.
Reading: if >= 90 % of the 29 are identical (first InChIKey block) to pool compounds of one family, E200 is a duplicate of that family's source and is closed as a test set; otherwise it is partly new and the non-identical compounds (similarity < 0.99) are listed for a possible later check.
Usage: python scripts\\e206_e200_pool_check.py     (needs E197 and the e200 rows csv)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.inchi import MolToInchiKey

from chem_utils import standardize
from common import DIRS, ensure_directories
from icagen_eval import MG

RDLogger.DisableLog("rdApp.*")


def main():
    ensure_directories()
    import joblib
    P, R = DIRS["processed"], DIRS["reports"]
    M = joblib.load(R.parent / "models" / "c_production.joblib")
    pool, fam = list(M["pool"]), list(M["famv"])
    pfp = [MG.GetFingerprint(Chem.MolFromSmiles(s_)) for s_ in pool]
    pik = [MolToInchiKey(Chem.MolFromSmiles(s_))[:14] for s_ in pool]
    fn = next((d / "e200_icagen_roche_us20240316020_rows.csv" for d in (R, P, R.parent / "data", R.parent) if (d / "e200_icagen_roche_us20240316020_rows.csv").exists()), None)
    if fn is None:
        raise SystemExit("e200_icagen_roche_us20240316020_rows.csv not found")
    df = pd.read_csv(fn, dtype=str, keep_default_na=False)
    rows = []
    for c_, s_ in zip(df["compound"], df["smiles"]):
        m_ = standardize(s_)
        if m_ is None:
            continue
        sims = np.array(DataStructs.BulkTanimotoSimilarity(MG.GetFingerprint(m_), pfp))
        j = int(sims.argmax())
        rows.append(dict(compound=c_, nearest_family=fam[j], sim=round(float(sims[j]), 3), identical=MolToInchiKey(m_)[:14] == pik[j],
                         identical_any=MolToInchiKey(m_)[:14] in set(pik), pool_smiles=pool[j], smiles=Chem.MolToSmiles(m_)))
    out = pd.DataFrame(rows)
    print(out[["compound", "nearest_family", "sim", "identical", "identical_any"]].to_string(index=False))
    print("\nnearest family counts:\n" + out["nearest_family"].value_counts().to_string())
    ident = float(out["identical_any"].mean())
    print(f"\nflat-identical to a pool compound: {int(out['identical_any'].sum())} of {len(out)} ({ident:.0%}); sim >= 0.99: {int((out['sim'] >= 0.99).sum())}")
    top = out["nearest_family"].value_counts()
    reading = (f"E200 DUPLICATES the pool family {top.index[0]} ({int(top.iloc[0])} of {len(out)}): closed as a test set"
               if ident >= 0.90 and top.iloc[0] >= 0.9 * len(out) else
               f"E200 is NOT a clean duplicate of one family; compounds with sim < 0.99: {', '.join(out.loc[out['sim'] < 0.99, 'compound'])}")
    print("READING (as declared): " + reading)
    out.to_csv(R / "e206_e200_pool_check.csv", index=False)
    print("wrote reports\\e206_e200_pool_check.csv")


if __name__ == "__main__":
    main()
