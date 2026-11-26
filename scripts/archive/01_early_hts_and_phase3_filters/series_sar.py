#!/usr/bin/env python
"""
E45: is the 2-sulfonylpyrimidine-4-carboxamide series (13 of the 33 patch-clamp-active positives, 17 of 18 carriers W236L-active, 0 % cross-active) a real SAR series?
Descriptive substructure look over ALL HTS compounds (data/processed/hts_split.csv, 60,709; no model, nothing is tuned). Declared before the run.

Groups (SMARTS): A sulfonyl = [#6]S(=O)(=O)c1nccc(C(=O)N)n1 (the SNAr-reactive warhead);  B thioether = [#6][SX2]c1nccc(C(=O)N)n1 (same scaffold, NOT reactive, the usual synthetic precursor);
C other 2-substituted pyrimidine-4-carboxamides;  D any 2-sulfonylpyrimidine without the 4-carboxamide;  E aminothiadiazole amide, for the partner side.
For each group: compounds in the library, HTS-active (primary label), active rate vs the library base rate, share cross-active (1511/2648), and for actives W236L / patch-clamp status.
Declared reading: if A is strongly enriched while B (same scaffold, no leaving group) is not, that is consistent with a covalent (cysteine-reactive) mechanism rather than a classic binder, and the series is
reported as 'reactive but evidence-supported' (not dropped, not called a lead). If A and B are both enriched the scaffold, not the warhead, matters. If A has many inactive members the 'series' is only
as good as its hit rate says. Output: reports/series_sar_members.csv. Usage: python scripts/series_sar.py
"""
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from scipy.stats import fisher_exact

from common import DIRS, ensure_directories

RDLogger.DisableLog("rdApp.*")
ensure_directories()
R, P = DIRS["reports"], DIRS["processed"]
SMARTS = {
    "A_sulfonyl_pyrimidine_carboxamide": "[#6]S(=O)(=O)c1nccc(C(=O)N)n1",
    "B_thioether_pyrimidine_carboxamide": "[#6][SX2]c1nccc(C(=O)N)n1",
    "C_other_2sub_pyrimidine_carboxamide": "[!S;!#1]c1nccc(C(=O)N)n1",
    "D_sulfonylpyrimidine_no_carboxamide": "[#6]S(=O)(=O)c1ncccn1",
    "E_aminothiadiazole_amide": "C(=O)Nc1nncs1",
}
PAT = {k: Chem.MolFromSmarts(v) for k, v in SMARTS.items()}
sp = pd.read_csv(P / "hts_split.csv")
sp["cid"] = sp["cid"].astype(int)
try:
    lab = pd.read_csv(P / "hts_cross_labels.csv")
    sp = sp.merge(lab, on="cid", how="left")
except FileNotFoundError:
    sp["act_1511"] = np.nan
    sp["act_2648"] = np.nan
try:
    ev = pd.read_csv(R / "evidence_ranked_actives.csv")[["cid", "w236", "pc"]]
    ev["cid"] = ev["cid"].astype(int)
    sp = sp.merge(ev, on="cid", how="left")
except FileNotFoundError:
    sp["w236"], sp["pc"] = np.nan, np.nan
mols = [Chem.MolFromSmiles(s) for s in sp["smiles_std"]]
for k, p in PAT.items():
    sp[k] = [bool(m is not None and m.HasSubstructMatch(p)) for m in mols]
sp["cross"] = sp["act_1511"].fillna(False).astype(bool) | sp["act_2648"].fillna(False).astype(bool)
base = float((sp["label"] == 1).mean())
print(f"Library {len(sp)} compounds, {int((sp.label == 1).sum())} HTS-active, base rate {100 * base:.2f} %")
rows = []
for k in SMARTS:
    g = sp[sp[k]]
    n, a = len(g), int((g["label"] == 1).sum())
    odds, p = fisher_exact([[a, n - a], [int((sp.label == 1).sum()) - a, len(sp) - n - (int((sp.label == 1).sum()) - a)]]) if n else (np.nan, np.nan)
    ga = g[g["label"] == 1]
    rows.append({"group": k, "compounds": n, "active": a, "rate_%": round(100 * a / max(n, 1), 1), "enrichment_x": round(a / max(n, 1) / base, 1), "p": f"{p:.1e}" if n else "",
                 "active_cross": int(ga["cross"].sum()), "active_w236L_active": int((ga["w236"] == "active").sum()), "active_patchclamp_active": int((ga["pc"] == "active").sum())})
print(pd.DataFrame(rows).to_string(index=False))
both = sp[sp["A_sulfonyl_pyrimidine_carboxamide"] & sp["E_aminothiadiazole_amide"]]
print(f"\nA with the aminothiadiazole amide: {len(both)} compounds, {int((both.label == 1).sum())} active")
a_only = sp[sp["A_sulfonyl_pyrimidine_carboxamide"] & ~sp["E_aminothiadiazole_amide"]]
print(f"A WITHOUT the aminothiadiazole amide: {len(a_only)} compounds, {int((a_only.label == 1).sum())} active")
mem = sp[sp[list(SMARTS)[:4]].any(axis=1)].rename(columns={"smiles_std": "smiles"})[["cid", "smiles", "label", "cross", "w236", "pc"] + list(SMARTS)]
mem.sort_values(["label"], ascending=False).to_csv(R / "series_sar_members.csv", index=False)
print("\nInactive members of group A (SAR: what does NOT work):")
ina = sp[sp["A_sulfonyl_pyrimidine_carboxamide"] & (sp["label"] == 0)]
print(ina[["cid", "smiles_std"]].head(25).to_string(index=False, max_colwidth=90))
print("\nSaved reports/series_sar_members.csv")
