#!/usr/bin/env python
"""
E53e: the same 80 verified Icagen positives scored by plain C2 against the ZINC decoys used in G-C (data/processed/kv7_decoys.csv).
Purpose: separate 'decoy type' from 'chemistry' (E53d: 0.678 vs matched MLSMR-style decoys; G-C: about 0.54 vs ZINC with other positives). Declared in the log before running; nothing is retrained.
Validity check (declared): B0 (8-property logistic) cluster-weighted AUC on the ZINC decoys must lie within 0.50 +/- 0.08 (0.42-0.58), i.e. the ZINC decoys must be property-matched to THESE positives; otherwise no verdict.
Declared reading (cluster-weighted C2 AUC vs ZINC, all 8 series):
  DECOY TYPE explains the gap : C2 <= 0.60  (back at G-C level within the +/-0.1 noise)
  CHEMISTRY explains the gap  : C2 >= 0.65 AND bootstrap lower bound > 0.5 AND C2 - B0 >= 0.10
  otherwise UNRESOLVED.   Also reported without the largest series and per patent. Every statement: "2 source families, one programme".
Usage: python scripts/icagen_zinc.py [--workers 4] [--n-boot 5000] [--quick]     (about 2 min)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.ML.Cluster import Butina
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import DIRS, ensure_directories
from gc_v2_decoys import props
from icagen_eval import MG, PASSED, boot, col, cw_mean
from train_hts_models import compute_features
from transfer_chembl_test import SEED, dev_features, fit, matrix, percentile_among

RDLogger.DisableLog("rdApp.*")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    rng = np.random.default_rng(SEED)
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)

    c = pd.read_csv(R / "bindingdb_candidates.csv", dtype=str, keep_default_na=False)
    src, smi = col(c, "source"), col(c, "smiles", "bindingdb_smiles", "smiles_std")
    c = c[c[src].isin(PASSED)]
    if "new_positive" in c.columns:
        c = c[c["new_positive"].str.lower().isin(["true", "1", "yes"])]
    c = c[[Chem.MolFromSmiles(s) is not None for s in c[smi]]].drop_duplicates(smi).reset_index(drop=True)
    pos_smi, patent = list(c[smi]), c[src].to_numpy()
    fps = [MG.GetFingerprint(Chem.MolFromSmiles(s)) for s in pos_smi]
    dist = [1 - x for i in range(1, len(fps)) for x in DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])]
    groups = Butina.ClusterData(dist, len(fps), 0.5, isDistData=True)
    ncl = np.zeros(len(fps), int)
    for k_, g in enumerate(groups):
        ncl[list(g)] = k_
    sizes = np.bincount(ncl)
    print(f"Positives {len(pos_smi)} (declared: 80), series {len(groups)} (declared: 8), sizes {sorted(sizes.tolist(), reverse=True)}")
    biggest = int(np.argmax(sizes))

    z = pd.read_csv(P / "kv7_decoys.csv")
    zs = [s for s in z["smiles" if "smiles" in z else "smiles_std"] if Chem.MolFromSmiles(s) is not None]
    pp, pz = props(pos_smi), props(zs)
    print(f"ZINC decoys {len(zs)}")
    for j, n in enumerate(["heavy atoms", "MolWt", "logP", "TPSA", "HBD", "HBA", "rotatable", "aromatic rings"]):
        print(f"  {n:15s} positives {pp[:, j].mean():7.2f}  ZINC {pz[:, j].mean():7.2f}")

    scal = StandardScaler().fit(props(dev["smiles_std"]))
    b0 = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scal.transform(props(dev["smiles_std"])), y)
    b0v = percentile_among(b0.decision_function(scal.transform(pp)), b0.decision_function(scal.transform(pz)))
    allx = np.arange(len(pos_smi))
    b0cw = cw_mean(b0v, ncl, allx)
    print(f"\nValidity check: B0 cluster-weighted AUC on ZINC {b0cw:.3f} (must be within 0.42-0.58)")
    valid = 0.42 <= b0cw <= 0.58

    pc_, pd_ = compute_features(pos_smi, a.workers)
    zc_, zd_ = compute_features(zs, a.workers)
    model = fit(X, y, par)
    c2 = percentile_among(model.predict_proba(matrix(pc_, pd_, keep))[:, 1], model.predict_proba(matrix(zc_, zd_, keep))[:, 1])

    sets = {"(a) all series": allx, "(b) without largest series": allx[ncl != biggest]}
    for p in PASSED:
        sets[f"(c) {p}"] = allx[patent == p]
    out = {"b0_validity": b0cw, "valid": valid}
    print(f"\n{'set':34s}{'n':>4s}{'series':>7s}{'C2 cw-AUC':>11s}{'95% CI':>18s}{'B0':>8s}{'C2-B0':>8s}")
    for name, idx in sets.items():
        if len(idx) == 0:
            continue
        m, bb = cw_mean(c2, ncl, idx), cw_mean(b0v, ncl, idx)
        lo, hi = boot(c2, ncl, idx, a.n_boot, rng)
        print(f"{name:34s}{len(idx):4d}{len(np.unique(ncl[idx])):7d}{m:11.3f}   [{lo:5.3f},{hi:5.3f}]{bb:8.3f}{m - bb:+8.3f}")
        out[name] = {"c2": m, "ci": [lo, hi], "b0": bb}
    ma = out["(a) all series"]
    if not valid and not a.quick:
        verdict = "NO VERDICT (ZINC decoys not property-matched to these positives)"
    elif ma["c2"] <= 0.60:
        verdict = "DECOY TYPE explains the gap"
    elif ma["c2"] >= 0.65 and ma["ci"][0] > 0.5 and ma["c2"] - ma["b0"] >= 0.10:
        verdict = "CHEMISTRY explains the gap"
    else:
        verdict = "UNRESOLVED"
    print(f"\n== PRE-DECLARED READING == {verdict}   (2 source families, one programme; E53d vs matched MLSMR: 0.678; G-C vs ZINC: about 0.54)")
    out["verdict"] = verdict
    (R / "icagen_zinc.json").write_text(json.dumps(out, indent=2))
    print("Saved reports/icagen_zinc.json")


if __name__ == "__main__":
    main()
