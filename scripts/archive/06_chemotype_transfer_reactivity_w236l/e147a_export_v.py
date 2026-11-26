#!/usr/bin/env python
"""
E147 step A (declared in docs/experiment_log.md BEFORE it is run). Run in the kcnq2_project environment from the project folder.
Rebuilds the E42 fresh validation set V exactly as scripts/bbb_b3db.py defines it (same imports, seed 2026, same removal rules), STOPS unless it reproduces the E42 numbers (V 842 = 418 BBB+ / 424 BBB-, 551 scaffold groups), and writes reports/e147_v_set.csv with: smiles (standardised), y, scaffold, group_q, max_sim_martins (max Tanimoto, Morgan-2 2048, to the BBB_Martins compounds), p_old (the old project BBB model on V).
Usage: python scripts\\e147a_export_v.py [--b3db data\\admet\\B3DB_classification.tsv]
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

from admet_common import connectivity_key, featurize, reference_keys, scaffold, std_mol, tree_matrix
from bbb_b3db import V_FRACTION, SEED, load_b3db, martins_keys
from common import PROJECT_DIR

EXPECT = dict(n_v=842, pos=418, neg=424, groups=551)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b3db", default=str(PROJECT_DIR / "data" / "admet" / "B3DB_classification.tsv"))
    ap.add_argument("--asd", default=str(PROJECT_DIR / "data" / "reference" / "asd_reference.csv"))
    a = ap.parse_args()
    mols, tab = load_b3db(a.b3db)
    is_ref = tab["key"].isin(reference_keys(a.asd)).to_numpy()
    mk = martins_keys(PROJECT_DIR / "data" / "admet" / "BBB.csv")
    if mk is None:
        raise SystemExit("data/admet/BBB.csv missing: V cannot be defined")
    in_martins = tab["key"].isin(mk).to_numpy()
    scaf = np.array([scaffold(m) or f"acyclic_{i}" for i, m in enumerate(mols)])
    cand = np.where(~in_martins & ~is_ref)[0]
    rng = np.random.default_rng(SEED)
    groups = rng.permutation(np.unique(scaf[cand]))
    in_v = np.zeros(len(tab), bool)
    v_groups, n_v = set(), 0
    for g in groups:
        if n_v >= V_FRACTION * len(cand):
            break
        members = cand[scaf[cand] == g]
        v_groups.add(g)
        in_v[members] = True
        n_v += len(members)
    y = tab["y"].to_numpy()
    got = dict(n_v=int(in_v.sum()), pos=int(y[in_v].sum()), neg=int((1 - y[in_v]).sum()), groups=len(v_groups))
    print(f"rebuilt V: {got}; E42 logged: {EXPECT}")
    if got != EXPECT:
        raise SystemExit("STOP: V does not reproduce the E42 numbers; do not use this export. Send this message.")
    idx = np.where(in_v)[0]
    vm = [mols[i] for i in idx]
    # similarity to BBB_Martins
    mart = pd.read_csv(PROJECT_DIR / "data" / "admet" / "BBB.csv")
    fm = []
    for s in mart["smiles"]:
        m = std_mol(s)
        if m is not None:
            fm.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048))
    sims = [max(DataStructs.BulkTanimotoSimilarity(AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048), fm)) for m in vm]
    # old model
    counts, desc, _ = featurize(vm)
    old = joblib.load(PROJECT_DIR / "models" / "admet" / "BBB.joblib")
    p_old = old["model"].predict_proba(tree_matrix(counts, desc, old["keep"]))[:, 1]
    out = pd.DataFrame({"smiles": [Chem.MolToSmiles(m) for m in vm], "y": y[idx], "scaffold": scaf[idx], "group_q": tab.loc[idx, "group_q"].to_numpy(),
                        "max_sim_martins": sims, "p_old": p_old})
    from sklearn.metrics import roc_auc_score
    print(f"check: old model AUC on V {roc_auc_score(out.y, out.p_old):.3f} (E42 logged 0.744)")
    (PROJECT_DIR / "reports").mkdir(exist_ok=True)
    out.to_csv(PROJECT_DIR / "reports" / "e147_v_set.csv", index=False)
    print(f"written reports/e147_v_set.csv ({len(out)} rows)")


if __name__ == "__main__":
    main()
