#!/usr/bin/env python
"""
E81: Musella 2022 retigabine-analogue series (reports/e81_musella_compounds.csv). Declared in docs/experiment_log.md BEFORE scoring.
Models fitted on the dev HTS only: BAG8, C2, B0 (8-property logistic), NN (max Tanimoto to dev positives). Nothing trained on the panel.
Usage: python scripts/musella_sar_eval.py [--workers 8] [--n-boot 5000] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from bagged_c2 import bag_logit, fit_bag
from common import DIRS, ensure_directories
from company_eval import butina
from gc_v2_decoys import props
from icagen_eval import MG
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix

RDLogger.DisableLog("rdApp.*")
MODELS = ["BAG8", "C2", "B0", "NN"]


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def strat_boot(y, S, n, rng):
    ia, ib = np.where(y == 1)[0], np.where(y == 0)[0]
    out = {k: [] for k in S}
    for _ in range(n):
        ix = np.concatenate([rng.choice(ia, len(ia)), rng.choice(ib, len(ib))])
        for k in S:
            out[k].append(roc_auc_score(y[ix], S[k][ix]))
    return {k: np.array(v) for k, v in out.items()}


def report(name, y, S, smi, n, rng):
    print(f"\n== {name}: {len(y)} compounds, {int(y.sum())} active / {int((1 - y).sum())} inactive; Butina-0.50 clusters {len(np.unique(butina(smi)[0]))}")
    if y.sum() < 3 or (1 - y).sum() < 3:
        print("   fewer than 3 in a class: not evaluated")
        return None
    dr = strat_boot(y, S, n, rng)
    pt = {k: auc(y, S[k]) for k in MODELS}
    for k in MODELS:
        lo, hi = np.percentile(dr[k], [2.5, 97.5])
        print(f"   {k:5s} {pt[k]:.3f}  [{lo:.3f}, {hi:.3f}]")
    dB = np.percentile(dr["BAG8"] - dr["B0"], [2.5, 97.5])
    dN = np.percentile(dr["BAG8"] - dr["NN"], [2.5, 97.5])
    print(f"   BAG8 - B0 {pt['BAG8'] - pt['B0']:+.3f} [{dB[0]:+.3f}, {dB[1]:+.3f}]   BAG8 - NN {pt['BAG8'] - pt['NN']:+.3f} [{dN[0]:+.3f}, {dN[1]:+.3f}]")
    lo = np.percentile(dr["BAG8"], 2.5)
    ranks = pt["BAG8"] >= 0.65 and lo > 0.5
    beyond = pt["BAG8"] - pt["B0"] >= 0.05 and pt["BAG8"] - pt["NN"] >= 0.05
    verdict = "SAR-informative in this series" if ranks and beyond else ("ranks, but not beyond baselines" if ranks else "not shown")
    print(f"   DECLARED READING: {verdict}")
    return verdict


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    d = pd.read_csv(R / "e81_musella_compounds.csv", dtype=str, keep_default_na=False)
    d = d[d["label"].isin(["A", "I"])].copy()
    d["y"] = (d["label"] == "A").astype(int)
    d = d.groupby("inchikey").agg(smiles=("smiles", "first"), y=("y", "max"), compound=("compound", lambda s: ",".join(s))).reset_index()
    smi, y = list(d["smiles"]), d["y"].to_numpy()
    print(f"Musella set: {len(d)} unique labelled structures, {int(y.sum())} active, {int((1 - y).sum())} inactive")
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    ydev = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    c2 = fit(X, ydev, par)
    bag = fit_bag(X, ydev, par, n=3 if a.quick else 8)
    cc, dd = compute_features(smi, a.workers)
    Xp = matrix(cc, dd, keep)
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    S = {"BAG8": bag_logit(bag, Xp), "C2": lg(c2.predict_proba(Xp)[:, 1])}
    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), ydev)
    S["B0"] = b0.decision_function(scal.transform(props(smi)))
    pf = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in dev.loc[ydev == 1, "smiles_std"]]
    fps = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in smi]
    S["NN"] = np.array([max(DataStructs.BulkTanimotoSimilarity(f, pf)) for f in fps])
    print(f"Max Tanimoto to dev HTS positives: median {np.median(S['NN']):.2f}, max {S['NN'].max():.2f}, >= 0.5 in {(S['NN'] >= 0.5).sum()} of {len(d)}; actives: {(S['NN'][y == 1] >= 0.5).sum()}, inactives: {(S['NN'][y == 0] >= 0.5).sum()}")
    # overlap with the other SAR panels (same structure counted twice would be double evidence)
    dup = np.zeros(len(d), bool)
    for f in ["e75_compounds.csv", "e77a_liu_compounds.csv", "e77b_amato_compounds.csv", "e75b_ml213_compounds.csv", "e75c_hernandez_compounds.csv"]:
        try:
            o = pd.read_csv(R / f, dtype=str, keep_default_na=False)
            m = d["inchikey"].isin(set(o["inchikey"]))
            print(f"  identical structures also in {f}: {int(m.sum())}")
            dup |= m.to_numpy()
        except Exception as e:
            print(f"  {f}: not read ({e})")
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(d))
    sub = lambda m: ([smi[i] for i in idx[m]], y[m], {k: S[k][m] for k in MODELS})
    s, yy, SS = sub(np.ones(len(d), bool))
    v1 = report("PRIMARY: all labelled unique structures", yy, SS, s, a.n_boot, rng)
    s, yy, SS = sub(S["NN"] < 0.5)
    report("SECONDARY A: only structures with NN < 0.5 to dev positives", yy, SS, s, a.n_boot, rng)
    s, yy, SS = sub(~dup)
    report("SECONDARY B: structures not identical to any earlier panel", yy, SS, s, a.n_boot, rng)
    out = d.assign(**{k: S[k] for k in MODELS})
    out.to_csv(R / "e81_scores.csv", index=False)
    print(f"\nPrimary reading: {v1}")


if __name__ == "__main__":
    main()
