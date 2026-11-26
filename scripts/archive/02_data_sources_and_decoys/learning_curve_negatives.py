#!/usr/bin/env python
"""
E47: would MORE HTS negatives help C2? (declared before the real run; no download, no new data)
AID 2239 screened 305,600 compounds. Our benchmark keeps ALL 793 confirmed positives and a random sample of 59,916 inactives (60,709 compounds). The ~244,000 unused compounds
are inactives only, so they can add no positives, only negatives. Before downloading and featurising them, this learning curve asks whether C2 still improves as the number of
training negatives grows.
Design: dev rows only (the locked set is consumed). Training negatives are subsampled to 25 % and 50 % (3 random draws each) and 100 %; positives are never subsampled; the test fold
always keeps all its negatives. class_weight='balanced' (C2 settings) stays on. Metrics: (1) 5-fold grouped dev out-of-fold AUC (the hts_split dev_fold column), (2) G-C AUC (46 novel
ChEMBL openers vs 2,420 decoys) of a model fit on all dev rows with that fraction of negatives.
Declared reading: let gain = AUC(100 %) - mean AUC(50 %) on the dev OOF. gain >= +0.010 -> still climbing: downloading the rest is worth a declared fork (E48). 0.005-0.010 -> marginal.
< 0.005 -> flat: the full set will not help; stop. G-C is reported but is too noisy (+/-0.1) to decide anything.
Usage: python scripts/learning_curve_negatives.py [--workers 4] [--draws 3] [--quick]       (about 30 min)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from sklearn.metrics import roc_auc_score

from common import DIRS, ensure_directories
from train_hts_models import compute_features
from transfer_chembl_test import GEN, NOVEL_SIM, SEED, dev_features, fit, matrix, percentile_among, scaffold

RDLogger.DisableLog("rdApp.*")
FRACS = [0.25, 0.5, 1.0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    cand = json.loads((R / "hts_final_candidate.json").read_text())
    if cand["candidate"] != "C2":
        raise SystemExit("Final candidate is not C2.")
    par = dict(cand["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    t0 = time.time()
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)
    fold = dev["dev_fold"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    print(f"dev {len(dev)} rows, {int(y.sum())} positives, {int((y == 0).sum())} negatives; folds {sorted(set(fold))}")

    bm = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    bm = bm[bm["class"] == "opener_potent"].reset_index(drop=True)
    bm = bm[[isinstance(s, str) and Chem.MolFromSmiles(s) is not None for s in bm["smiles"]]].reset_index(drop=True)
    pos_fps = [GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in sp.loc[sp["label"] == 1, "smiles_std"] if Chem.MolFromSmiles(s) is not None]
    hts_scaf = {scaffold(s) for s in sp["smiles_std"]}
    sim = np.array([max(DataStructs.BulkTanimotoSimilarity(GEN.GetFingerprint(Chem.MolFromSmiles(s)), pos_fps)) for s in bm["smiles"]])
    new_scaf = np.array([scaffold(s) not in hts_scaf for s in bm["smiles"]])
    novel = bm[(sim < NOVEL_SIM) & new_scaf].reset_index(drop=True)
    dcy = pd.read_csv(P / "kv7_decoys.csv")
    scol = "smiles" if "smiles" in dcy else "smiles_std"
    dcy = dcy[[Chem.MolFromSmiles(s) is not None for s in dcy[scol]]].reset_index(drop=True)
    pc_, pd_ = compute_features(list(novel["smiles"]), a.workers)
    dc_, dd_ = compute_features(list(dcy[scol]), a.workers)
    Xp, Xd = matrix(pc_, pd_, keep), matrix(dc_, dd_, keep)
    print(f"G-C: {len(novel)} novel openers, {len(dcy)} decoys")

    def subsample(mask_train, frac, seed):
        idx = np.where(mask_train)[0]
        neg, pos = idx[y[idx] == 0], idx[y[idx] == 1]
        if frac < 1.0:
            neg = np.random.default_rng(seed).choice(neg, int(round(frac * len(neg))), replace=False)
        return np.concatenate([pos, neg])

    rows = []
    for frac in FRACS:
        for k in range(1 if frac == 1.0 else a.draws):
            seed = SEED + 17 * k
            oof = np.zeros(len(dev))
            for f in sorted(set(fold)):
                tr = subsample(fold != f, frac, seed)
                m = fit(X[tr], y[tr], par)
                oof[fold == f] = m.predict_proba(X[fold == f])[:, 1]
            auc = float(roc_auc_score(y, oof))
            tr = subsample(np.ones(len(dev), bool), frac, seed)
            m = fit(X[tr], y[tr], par)
            gc = float(percentile_among(m.predict_proba(Xp)[:, 1], m.predict_proba(Xd)[:, 1]).mean())
            rows.append({"fraction": frac, "draw": k, "n_neg_train_full_dev": int((y[tr] == 0).sum()), "dev_oof_auc": round(auc, 4), "gc_auc": round(gc, 3)})
            print(f"  {int(frac * 100):3d} % negatives, draw {k + 1}: dev OOF AUC {auc:.4f}, G-C {gc:.3f}  [{(time.time() - t0) / 60:.1f} min]")
    t = pd.DataFrame(rows)
    g = t.groupby("fraction").agg(dev_oof_auc=("dev_oof_auc", "mean"), dev_sd=("dev_oof_auc", "std"), gc_auc=("gc_auc", "mean")).round(4)
    print("\n== Learning curve (means over draws) ==")
    print(g.to_string())
    gain = float(g.loc[1.0, "dev_oof_auc"] - g.loc[0.5, "dev_oof_auc"])
    print(f"\ngain 50 % -> 100 % negatives on dev OOF AUC: {gain:+.4f}")
    print("== PRE-DECLARED VERDICT ==")
    verdict = ("still climbing: downloading the remaining ~244k negatives is worth a declared fork (E48)" if gain >= 0.010 else
               "marginal: the full set would add little; optional" if gain >= 0.005 else
               "flat: the full set will not help C2; stop")
    print(verdict)
    t.to_csv(R / "learning_curve_negatives.csv", index=False)
    (R / "learning_curve_negatives.json").write_text(json.dumps({"gain_50_to_100": gain, "verdict": verdict, "quick": a.quick}, indent=2))
    print("Saved reports/learning_curve_negatives.csv and .json")


if __name__ == "__main__":
    main()
