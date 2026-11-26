#!/usr/bin/env python
"""
E119b (descriptive audit, no gates, no decision; declared in the log with the E119 result): lists the 44 non-series, non-fused 2-sulfonylpyrimidines of E119 with their structures, their maximum Tanimoto similarity (Morgan r2, 2048) to the 58 series members, cell-free active fraction and Kv7.2 primary outcome, so that 'does the activated flag generalise or just recognise close analogues of the series' can be read from the structures.
Usage: python scripts\\e119b_list_sulfones.py
"""
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

from common import DIRS
from pubchem_kcnq2_fetch import outcome, table

RDLogger.DisableLog("rdApp.*")
R = DIRS["reports"]
ext = R.parent / "data" / "external" / "pubchem"
t = pd.read_csv(R / "e119_compounds.csv")
t = t[t["X"] == "SULF"]
raw = table(2239, ext)
raw["out"] = outcome(raw)
raw["cid"] = pd.to_numeric(raw["PUBCHEM_CID"], errors="coerce")
raw = raw.dropna(subset=["cid"]).drop_duplicates("cid")
raw["cid"] = raw["cid"].astype(int)
smi = [c for c in raw.columns if "SMILES" in c.upper()][0]
info = raw.set_index("cid")[[smi, "out"]]
S = Chem.MolFromSmarts("O=C([NX3])c1nc([SX4](=O)(=O)[#6])ncc1Cl")
ser = [m for m in (Chem.MolFromSmiles(s) for s in raw[smi]) if m is not None and m.HasSubstructMatch(S)]
fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) for m in ser]
print(f"series members {len(ser)}; non-series sulfonylpyrimidines {len(t)}")
for _, r in t.sort_values(["act", "f_bioch"], ascending=[True, False]).iterrows():
    s, o = info.loc[int(r["cid"])]
    m = Chem.MolFromSmiles(s)
    sim = max(DataStructs.BulkTanimotoSimilarity(AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048), fps)) if m is not None else np.nan
    print(f"{r['act']:8s} cellfree {r['f_bioch']:.3f} (n {int(r['n_bioch'])})  Kv7.2 primary {o:9s}  maxsim_to_series {sim:.2f}  {s}")
