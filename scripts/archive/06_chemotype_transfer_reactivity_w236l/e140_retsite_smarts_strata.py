#!/usr/bin/env python
"""
E140 (declared in docs/experiment_log.md BEFORE it is run): issue 4, retigabine-site blindness, with a SMARTS chemotype-family stratification instead of the E114 similarity proxy (E114: only 8 positives in 1 group matched sim_to_retigabine >= 0.40, CANNOT BE RESOLVED). Evaluation only; reads the E112d output (reports\\e112d_robust_rows_d_chembl.csv: per-positive repeat-averaged scores BASE, B0, L1, L2, CTRL, group); trains nothing.
Families (generic SMARTS, fixed now; the site assignments are literature knowledge recalled from memory and NOT verified here, they are chemotype labels, not binding-site proofs): RET_CARB = para-(benzylamino/benzyloxy) anilide or carbamate (retigabine, flupirtine and relatives): [NX3H](C(=O)[#6,O])c1[c,n][c,n]c([NX3,OX2][CH2]c)[c,n][c,n]1; ML213_TYPE = 2,6-disubstituted anilide of an aliphatic acid: [NX3H](C(=O)[CX4])c1c([CH3,Cl,F,Br])cccc1[CH3,Cl,F,Br]; ACRYLAMIDE = [CH]=[CH]C(=O)N[CH]([CH3])c ((S)-1 type). RETSITE = union of the three. Contrast family VSD_BENZAMIDE = O=C(Nc1ccc(Cl)nc1)c (ICA-27243 type, voltage-sensor site, expected NOT retigabine-site). The matched structures are printed so the assignment can be checked by eye.
Per stratum (RETSITE, VSD_BENZAMIDE, REST): n, Butina groups, cw-AUC BASE / L1 / L2 / CTRL / B0, L2-BASE and L2-CTRL with group bootstrap (5,000) when >= 3 groups.
Readings (fixed now, same bars as E114): RETSITE needs >= 8 positives and >= 3 groups, else CANNOT BE RESOLVED. BLIND = BASE cw-AUC in RETSITE < 0.60; NOT BLIND otherwise. IMPROVED = L2-BASE in RETSITE >= +0.05 with lower bound > 0. Additional descriptive line: RETSITE BASE minus REST BASE with group bootstrap.
Predictions (mine): CANNOT BE RESOLVED ~45 % (the E112d ChEMBL positives are 238 compounds in 23 groups and few are retigabine-type); BLIND ~20 %; NOT BLIND ~35 %; IMPROVED, if resolvable, ~40 %.
Usage: python scripts\\e140_retsite_smarts_strata.py
"""
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from common import DIRS
from icagen_eval import boot, cw_mean

RDLogger.DisableLog("rdApp.*")
FAM = {
    "RET_CARB": "[NX3H](C(=O)[#6,O])c1[c,n][c,n]c([NX3,OX2][CH2]c)[c,n][c,n]1",
    "ML213_TYPE": "[NX3H](C(=O)[CX4])c1c([CH3,Cl,F,Br])cccc1[CH3,Cl,F,Br]",
    "ACRYLAMIDE": "[CH]=[CH]C(=O)N[CH]([CH3])c",
}
VSD = "O=C(Nc1ccc(Cl)nc1)c"
PAT = {k: Chem.MolFromSmarts(v) for k, v in FAM.items()}
PVSD = Chem.MolFromSmarts(VSD)


def fam(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return "REST", []
    hit = [k for k, p in PAT.items() if m.HasSubstructMatch(p)]
    if hit:
        return "RETSITE", hit
    return ("VSD_BENZAMIDE", []) if m.HasSubstructMatch(PVSD) else ("REST", [])


def main():
    R = DIRS["reports"]
    rows = pd.read_csv(R / "e112d_robust_rows_d_chembl.csv")
    rows = rows[rows["BASE"].notna()].reset_index(drop=True)
    f = [fam(s) for s in rows["smiles"]]
    rows["stratum"] = [x[0] for x in f]
    rows["fam"] = [",".join(x[1]) for x in f]
    lab = pd.factorize(rows["group"])[0]
    rng = np.random.default_rng(140)
    print(f"evaluated positives {len(rows)}; per stratum: " + ", ".join(f"{k} {int((rows['stratum'] == k).sum())}" for k in ("RETSITE", "VSD_BENZAMIDE", "REST")))
    for k in FAM:
        print(f"   {k}: {int(rows['fam'].str.contains(k).sum())}")
    for _, r in rows[rows["stratum"] != "REST"].iterrows():
        print(f"   {r['stratum']:14s} group {r['group']}  BASE {r['BASE']:.2f}  {r['smiles']}")
    res = {}
    for name in ("RETSITE", "VSD_BENZAMIDE", "REST"):
        idx = np.where(rows["stratum"].to_numpy() == name)[0]
        ng = len(np.unique(lab[idx])) if len(idx) else 0
        print(f"\n== {name}: n {len(idx)}, groups {ng}")
        if len(idx) == 0:
            continue
        cw = {k: cw_mean(rows[k].to_numpy(), lab, idx) for k in ("BASE", "L1", "L2", "CTRL", "B0")}
        print("  cw-AUC " + "  ".join(f"{k} {v:.3f}" for k, v in cw.items()))
        for nm, v, w in (("L2-BASE", "L2", "BASE"), ("L2-CTRL", "L2", "CTRL")):
            d = cw_mean(rows[v].to_numpy() - rows[w].to_numpy(), lab, idx)
            ci = boot(rows[v].to_numpy(), lab, idx, 5000, rng, w=rows[w].to_numpy()) if ng >= 3 else (np.nan, np.nan)
            print(f"  {nm} {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
            res[(name, nm)] = (d, ci)
        res[(name, "BASE")] = cw["BASE"]
        res[(name, "n")] = (len(idx), ng)
    n, ng = res.get(("RETSITE", "n"), (0, 0))
    if n < 8 or ng < 3:
        print(f"\nREADING (as declared): CANNOT BE RESOLVED (RETSITE has {n} positives in {ng} groups)")
        return
    b = res[("RETSITE", "BASE")]
    d, ci = res[("RETSITE", "L2-BASE")]
    print(f"\nREADING (as declared): {'BLIND' if b < 0.60 else 'NOT BLIND'} (BASE cw-AUC {b:.3f}) | {'IMPROVED' if d >= 0.05 and ci[0] > 0 else 'not improved beyond the declared bar'} (L2-BASE {d:+.3f})")
    ridx, oidx = np.where(rows["stratum"] == "RETSITE")[0], np.where(rows["stratum"] == "REST")[0]
    base = rows["BASE"].to_numpy()
    dd = cw_mean(base, lab, ridx) - cw_mean(base, lab, oidx)
    cs = np.unique(lab[ridx])
    pr = {c: base[ridx][lab[ridx] == c].mean() for c in cs}
    rest = cw_mean(base, lab, oidx)
    v = [np.mean([pr[c] for c in rng.choice(cs, len(cs), replace=True)]) - rest for _ in range(5000)]
    print(f"descriptive: RETSITE BASE minus REST BASE {dd:+.3f} [{np.percentile(v, 2.5):+.3f}, {np.percentile(v, 97.5):+.3f}] (REST held fixed)")


if __name__ == "__main__":
    main()
