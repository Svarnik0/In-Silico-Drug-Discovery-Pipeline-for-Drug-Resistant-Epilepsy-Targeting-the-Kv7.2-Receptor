#!/usr/bin/env python
"""
E113: is activity in the 2-sulfonylpyrimidine carboxamide series explained by intrinsic SNAr (cysteine) reactivity? Declared in docs/experiment_log.md BEFORE the real run. No lab, no model training.
Input: reports\\e80_sulfonylpyrimidine_table.csv (E80; columns used: smiles, x, tda, active; optional a82). Uses only rows with x == 'sulfone'. Needs: pip install tblite ase (or conda install -c conda-forge tblite-python ase) and scripts\\e113_snar_desc.py next to this file.
Descriptors (GFN2-xTB, gas phase, relative only; sulfone R truncated to methyl): dE_sub = E(thioether) - E(methylsulfone) of the same ring system (LOWER = easier substitution; PRIMARY); LUMO energy of the methylsulfone (secondary).
Reference ladder (computed in the same run, validation of the tool): 2-(methylsulfonyl)pyrimidines with 5-NO2, CF3, COOMe, Cl, H, Me, OMe, NH2. Literature direction (from memory of Baud et al., JACS 2023, not re-checked here): 5-electron-withdrawing groups raise SNAr reactivity, 5-donors lower it. VALIDITY CHECK declared: the ladder must be ordered NO2 < Cl < H < NH2 in dE_sub (lower = more reactive) or the run is invalid for interpretation.
Analyses: A1 AUC of -dE_sub for active vs inactive among unique sulfones (label permutation p, 10000; bootstrap 95% CI); A2 same for LUMO (descriptive); A3 TDA vs non-TDA sulfones: Mann-Whitney on dE_sub; A4 series position in the reference ladder.
READINGS (fixed now): R1 'intrinsic reactivity could explain the partner dependence': A1 AUC >= 0.80 with bootstrap lower bound > 0.65 AND TDA sulfones have lower dE_sub than non-TDA (p < 0.05). R2 'intrinsic reactivity does not explain it': A1 AUC <= 0.65 or its interval includes 0.5, AND TDA not lower. Otherwise inconclusive. Neither reading establishes or excludes covalent action: gas-phase xTB ranks warhead electronics only, not binding or the protein environment.
Usage: python scripts\\e113_snar_reactivity.py [--table reports\\e80_sulfonylpyrimidine_table.csv] [--quick]
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).parent))
from e113_snar_desc import descriptors
LADDER = [("5-NO2", "CS(=O)(=O)c1ncc([N+](=O)[O-])cn1"), ("5-CF3", "CS(=O)(=O)c1ncc(C(F)(F)F)cn1"), ("5-COOMe", "CS(=O)(=O)c1ncc(C(=O)OC)cn1"), ("5-Cl", "CS(=O)(=O)c1ncc(Cl)cn1"), ("5-H", "CS(=O)(=O)c1ncccn1"), ("5-Me", "CS(=O)(=O)c1ncc(C)cn1"), ("5-OMe", "CS(=O)(=O)c1ncc(OC)cn1"), ("5-NH2", "CS(=O)(=O)c1ncc(N)cn1")]
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default="reports/e80_sulfonylpyrimidine_table.csv"); ap.add_argument("--quick", action="store_true"); ap.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args(); rng = np.random.default_rng(113)
    lad = {n: descriptors(s) for n, s in LADDER}
    print("reference ladder (dE_sub eV, LUMO eV; lower dE_sub = more reactive):")
    for n, d in lad.items(): print(f"  {n:8s} {d['dE_sub']:+.3f}  {d['lumo']:+.3f}")
    valid = lad["5-NO2"]["dE_sub"] < lad["5-Cl"]["dE_sub"] < lad["5-H"]["dE_sub"] < lad["5-NH2"]["dE_sub"]
    print("VALIDITY CHECK (NO2 < Cl < H < NH2):", "OK" if valid else "FAILED - do not interpret")
    d = pd.read_csv(a.table); d = d[d["x"] == "sulfone"].copy()
    d["can"] = [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in d["smiles"]]
    g = d.groupby("can").agg(active=("active", "max"), tda=("tda", "max"), n=("can", "size"), conflict=("active", lambda v: v.nunique() > 1)).reset_index()
    print(f"sulfone rows {len(d)}, unique structures {len(g)}, label conflicts among duplicates {int(g['conflict'].sum())}")
    if a.quick: g = g.head(12)
    ds = [descriptors(s) for s in g["can"]]
    g["dE"] = [x["dE_sub"] if x else np.nan for x in ds]; g["lumo"] = [x["lumo"] if x else np.nan for x in ds]
    g = g.dropna(subset=["dE"]); y = g["active"].astype(int).to_numpy(); tda = g["tda"].astype(bool).to_numpy()
    print(f"evaluated {len(g)}: active {int(y.sum())}, TDA {int(tda.sum())}")
    def auc_ci(score):
        auc = roc_auc_score(y, score); bs = []
        for _ in range(a.n_boot):
            i = rng.integers(0, len(y), len(y))
            if len(set(y[i])) == 2: bs.append(roc_auc_score(y[i], score[i]))
        pv = np.mean([roc_auc_score(y, score[rng.permutation(len(y))]) >= auc for _ in range(2000)])
        return auc, np.percentile(bs, [2.5, 97.5]), pv
    r1 = auc_ci(-g["dE"].to_numpy()); r2 = auc_ci(-g["lumo"].to_numpy())
    print(f"A1 AUC(-dE_sub) active vs inactive {r1[0]:.3f} [{r1[1][0]:.3f}, {r1[1][1]:.3f}] perm p {r1[2]:.4f}")
    print(f"A2 AUC(-LUMO)   {r2[0]:.3f} [{r2[1][0]:.3f}, {r2[1][1]:.3f}] perm p {r2[2]:.4f} (descriptive)")
    p3 = mannwhitneyu(g.loc[tda, "dE"], g.loc[~tda, "dE"], alternative="less").pvalue if tda.any() and (~tda).any() else np.nan
    print(f"A3 dE_sub TDA median {g.loc[tda,'dE'].median():+.3f} vs non-TDA {g.loc[~tda,'dE'].median():+.3f}; MW one-sided (TDA lower) p {p3:.4f}")
    print("A4 series dE_sub quantiles (min / median / max):", f"{g['dE'].min():+.3f} / {g['dE'].median():+.3f} / {g['dE'].max():+.3f}", "; ladder 5-Cl", f"{lad['5-Cl']['dE_sub']:+.3f}", "5-H", f"{lad['5-H']['dE_sub']:+.3f}", "(note: series carry the 4-carboxamide too, so compare the series to itself, not absolutely)")
    r1ok = r1[0] >= 0.80 and r1[1][0] > 0.65 and p3 < 0.05; r2ok = (r1[0] <= 0.65 or r1[1][0] <= 0.5) and not (p3 < 0.05)
    print("\nREADING:", "R1 intrinsic reactivity could explain the partner dependence" if r1ok else "R2 intrinsic reactivity does not explain it" if r2ok else "inconclusive", "| validity:", "ok" if valid else "FAILED")
    g.to_csv("reports/e113_snar_descriptors.csv", index=False)
if __name__ == "__main__": main()
