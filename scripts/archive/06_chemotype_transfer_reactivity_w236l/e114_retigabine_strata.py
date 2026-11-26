#!/usr/bin/env python
"""
E114: does literature training (E112d L2) reduce the blindness to retigabine-type chemotypes? Declared in docs/experiment_log.md BEFORE E112d is run and BEFORE this script is run. Reads E112d output only; trains nothing.
Input: reports\\e112d_robust_rows_d_chembl.csv (per-positive repeat-averaged scores BASE, B0, L1, L2, CTRL; NaN = off-support) joined to the benchmark file data\\processed\\kv7_benchmark_compounds.csv (column sim_to_retigabine) by standardized SMILES. The benchmark's own site_hint column is almost empty (E55c) and is NOT used: site is proxied by chemotype.
Strata (fixed now): R = sim_to_retigabine >= 0.40 ('retigabine-like', a chemotype proxy for retigabine-pocket binders, not a site label); O = all other evaluated positives.
Per stratum: n, Butina groups, cw-AUC of BASE / L2 / CTRL / B0, L2-BASE and L2-CTRL with group bootstrap (5000) when >= 3 groups, else point estimate only.
READINGS (fixed now): BLIND = BASE cw-AUC in R < 0.60 (HTS-only model near chance on retigabine-like chemotypes). IMPROVED = L2-BASE in R >= +0.05 with lower bound > 0 AND >= 3 groups. If R has < 3 groups or < 8 evaluated positives: 'cannot be resolved'. No gate, no adoption; this is a description of where the E112d gain sits.
Usage: python scripts\\e114_retigabine_strata.py
"""
import numpy as np, pandas as pd
from rdkit import Chem
from chem_utils import standardize
from common import DIRS
from icagen_eval import boot, cw_mean
def main():
    P, R = DIRS["processed"], DIRS["reports"]
    rows = pd.read_csv(R / "e112d_robust_rows_d_chembl.csv")
    bm = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    can = lambda s: (lambda m: Chem.MolToSmiles(m) if m is not None else None)(standardize(s))
    bm["can"] = [can(s) for s in bm["smiles"]]
    sim = bm.dropna(subset=["can"]).groupby("can")["sim_to_retigabine"].max()
    rows["sim_ret"] = rows["smiles"].map(sim)
    print(f"rows {len(rows)}; matched to benchmark {int(rows['sim_ret'].notna().sum())}")
    ok = rows["BASE"].notna() & rows["sim_ret"].notna()
    rows = rows[ok].reset_index(drop=True)
    rng = np.random.default_rng(114); lab = pd.factorize(rows["group"])[0]
    for name, m in (("R retigabine-like (sim >= 0.40)", rows["sim_ret"] >= 0.40), ("O other", rows["sim_ret"] < 0.40)):
        idx = np.where(m)[0]; ng = len(np.unique(lab[idx]))
        print(f"\n== {name}: n {len(idx)}, groups {ng}")
        if len(idx) == 0: continue
        print("  cw-AUC " + "  ".join(f"{k} {cw_mean(rows[k].to_numpy(), lab, idx):.3f}" for k in ("BASE", "L1", "L2", "CTRL", "B0")))
        for nm, v, w in (("L2-BASE", "L2", "BASE"), ("L2-CTRL", "L2", "CTRL")):
            d = cw_mean(rows[v].to_numpy() - rows[w].to_numpy(), lab, idx)
            ci = boot(rows[v].to_numpy(), lab, idx, 5000, rng, w=rows[w].to_numpy()) if ng >= 3 else (np.nan, np.nan)
            print(f"  {nm} {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
        if name.startswith("R"):
            b = cw_mean(rows["BASE"].to_numpy(), lab, idx); d = cw_mean(rows["L2"].to_numpy() - rows["BASE"].to_numpy(), lab, idx)
            ci = boot(rows["L2"].to_numpy(), lab, idx, 5000, rng, w=rows["BASE"].to_numpy()) if ng >= 3 else (np.nan, np.nan)
            if len(idx) < 8 or ng < 3: print("  READING: cannot be resolved (< 8 positives or < 3 groups)")
            else: print("  READING:", "BLIND" if b < 0.60 else "not blind", "|", "IMPROVED" if d >= 0.05 and ci[0] > 0 else "not improved beyond the declared bar")
if __name__ == "__main__": main()
