#!/usr/bin/env python
"""
E155 (declared in docs/experiment_log.md BEFORE it is run): issue 4 follow-up after E116. E140 (E112d rows) asked whether the HTS-only model BASE is blind to retigabine-type chemotypes (NOT BLIND, BASE cw-AUC 0.648) and whether the literature arm L2 helps (+0.271 [+0.076, +0.462]). E116 adopted-candidate arm is W (literature rows weight 0.3), which E140 never scored. This script re-reads the saved E116 per-positive scores (reports/e116_rows_e116_chembl.csv) and applies E140's SMARTS strata unchanged (RETSITE = RET_CARB, ML213_TYPE, ACRYLAMIDE; VSD_BENZAMIDE; REST). Evaluation only, no training.
Per stratum: n, groups (the rows file 'group' column, Butina 0.60), cw-AUC BASE / W / WC / L2 / L2C / S25 (descriptive), W-BASE and W-WC (and L2-BASE) with group bootstrap (5,000) when >= 3 groups.
Readings (fixed now): RETSITE needs >= 8 positives and >= 3 groups, else CANNOT BE RESOLVED. W IMPROVED IN RETSITE if W-BASE >= +0.05 with lower bound > 0 AND W-WC > 0; W HELPS BUT NOT SHOWN if W-BASE >= +0.05 but the bound <= 0 (or W-WC <= 0); W NO GAIN otherwise. W HURTS if W-BASE <= -0.05. Robustness of the E140 'not blind' call (it was fragile: one single-compound group, the mesityl norbornane amide Cc1cc(C)c(NC(=O)C2CC3CCC2C3)c(C)c1, scores 1.00; E152: that compound is NOT in dev): BASE cw-AUC in RETSITE with and without that group; NOT BLIND is ROBUST if BASE >= 0.60 both ways, FRAGILE otherwise (descriptive; the bar 0.60 is E114/E140's). Same for W.
Predictions: BASE without the single compound < 0.60 (FRAGILE) ~60 %; W IMPROVED IN RETSITE ~50 %, HELPS BUT NOT SHOWN ~30 %, NO GAIN ~15 %, HURTS ~5 %. Limits: 34 RETSITE positives in 5 groups, group 1 has about 21; one group dominates; chemotype labels from memory-based SMARTS, not binding-site proofs; same 238 ChEMBL positives as E116 (no new data).
Usage: python scripts\\e155_retsite_w_arm.py
"""
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from common import DIRS
from icagen_eval import boot, cw_mean
from e140_retsite_smarts_strata import fam

RDLogger.DisableLog("rdApp.*")
SINGLE = "Cc1cc(C)c(NC(=O)C2CC3CCC2C3)c(C)c1"
BAR = 0.60


def canon(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return Chem.MolToSmiles(m) if m is not None else None


def w_reading(d, lo, dc, n, ng):
    if n < 8 or ng < 3:
        return "CANNOT BE RESOLVED"
    if d <= -0.05:
        return "W HURTS"
    if d >= 0.05 and lo > 0 and dc > 0:
        return "W IMPROVED IN RETSITE"
    if d >= 0.05:
        return "W HELPS BUT NOT SHOWN"
    return "W NO GAIN"


def main(rows=None, n_boot=5000):
    R = DIRS["reports"]
    if rows is None:
        rows = pd.read_csv(R / "e116_rows_e116_chembl.csv")
    rows = rows[rows["BASE"].notna()].reset_index(drop=True)
    f = [fam(s) for s in rows["smiles"]]
    rows["stratum"] = [x[0] for x in f]
    lab = pd.factorize(rows["group"])[0]
    rng = np.random.default_rng(155)
    arms = [k for k in ("BASE", "W", "WC", "L2", "L2C", "S25") if k in rows.columns]
    print(f"evaluated positives {len(rows)}; per stratum: " + ", ".join(f"{k} {int((rows['stratum'] == k).sum())}" for k in ("RETSITE", "VSD_BENZAMIDE", "REST")))
    res = {}
    for name in ("RETSITE", "VSD_BENZAMIDE", "REST"):
        idx = np.where(rows["stratum"].to_numpy() == name)[0]
        ng = len(np.unique(lab[idx])) if len(idx) else 0
        print(f"\n== {name}: n {len(idx)}, groups {ng}")
        if len(idx) == 0:
            continue
        print("  cw-AUC " + "  ".join(f"{k} {cw_mean(rows[k].to_numpy(), lab, idx):.3f}" for k in arms))
        for nm, v, w in (("W-BASE", "W", "BASE"), ("W-WC", "W", "WC"), ("L2-BASE", "L2", "BASE")):
            if v not in rows.columns or w not in rows.columns:
                continue
            d = cw_mean(rows[v].to_numpy() - rows[w].to_numpy(), lab, idx)
            ci = boot(rows[v].to_numpy(), lab, idx, n_boot, rng, w=rows[w].to_numpy()) if ng >= 3 else (np.nan, np.nan)
            print(f"  {nm} {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
            res[(name, nm)] = (d, ci)
        res[(name, "n")] = (len(idx), ng)
    n, ng = res.get(("RETSITE", "n"), (0, 0))
    if n < 8 or ng < 3:
        print(f"\nREADING (as declared): CANNOT BE RESOLVED (RETSITE has {n} positives in {ng} groups)")
        return "CANNOT BE RESOLVED"
    d, ci = res[("RETSITE", "W-BASE")]
    dc = res[("RETSITE", "W-WC")][0]
    rd = w_reading(d, ci[0], dc, n, ng)
    print(f"\nREADING (as declared): {rd} (W-BASE {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}], W-WC {dc:+.3f})")
    can = canon(SINGLE)
    single = np.array([canon(s) == can for s in rows["smiles"]])
    print(f"\nrobustness of NOT BLIND (bar {BAR}); the single-compound compound is in the rows: {bool(single.any())}")
    ridx = np.where(rows["stratum"].to_numpy() == "RETSITE")[0]
    sg = np.unique(lab[single]) if single.any() else np.array([], int)
    kidx = np.array([i for i in ridx if lab[i] not in set(sg.tolist())])
    for k in ("BASE", "W"):
        a1 = cw_mean(rows[k].to_numpy(), lab, ridx)
        a2 = cw_mean(rows[k].to_numpy(), lab, kidx) if len(kidx) else float("nan")
        print(f"  {k}: RETSITE cw-AUC with {a1:.3f}, without the single-compound group {a2:.3f} -> {'ROBUST' if (a1 >= BAR and a2 >= BAR) else 'FRAGILE'} (groups kept {len(np.unique(lab[kidx]))})")
    return rd


if __name__ == "__main__":
    main()
