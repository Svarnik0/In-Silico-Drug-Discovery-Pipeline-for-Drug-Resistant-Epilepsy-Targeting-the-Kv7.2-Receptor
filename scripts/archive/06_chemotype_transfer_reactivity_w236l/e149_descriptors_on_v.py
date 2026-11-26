#!/usr/bin/env python
"""
E149 (declared in docs/experiment_log.md BEFORE it is run): polarity-descriptor baseline for BBB on the E42 fresh set V (reports/e147_v_set.csv from e147a_export_v.py).
Score for BBB+ = -(z(TPSA) + z(HBD)); also TPSA, HBD, MW alone (descriptive). Fixed rule (literature-style, not tuned on V): BBB+ if TPSA <= 90 and HBD <= 3.
Gates: D1 AUC(TPSA+HBD) >= 0.75; D2 AUC(TPSA+HBD) - AUC(old project model p_old) >= +0.02 with paired scaffold-group bootstrap 95 % CI above 0; D3 sensitivity of the fixed rule >= 0.85.
Readings: DESCRIPTORS BEAT THE OLD MODEL (D2) / DESCRIPTORS MATCH IT (D1, not D2) / WORSE THAN THE OLD MODEL (not D1). Predictions: D1 ~55 %, D2 ~30 %, D3 ~40 %; BEAT ~30 %, MATCH ~30 %, WORSE ~40 %.
Usage: python scripts\\e149_descriptors_on_v.py --v reports\\e147_v_set.csv
"""
import argparse
import json

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
from sklearn.metrics import roc_auc_score

SEED = 2026


def zs(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-12)


def auc_safe(y, p):
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def boot_diff(y, a, b, groups, n_boot, rng):
    ug = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in ug}
    d = []
    for _ in range(n_boot):
        ii = np.concatenate([idx_by[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        if y[ii].min() == y[ii].max():
            continue
        d.append(roc_auc_score(y[ii], a[ii]) - roc_auc_score(y[ii], b[ii]))
    d = np.array(d)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def verdict(d1, d2):
    return "DESCRIPTORS BEAT THE OLD MODEL" if d2 else "DESCRIPTORS MATCH IT" if d1 else "WORSE THAN THE OLD MODEL"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v", default="reports/e147_v_set.csv")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    v = pd.read_csv(a.v)
    mols = [Chem.MolFromSmiles(s) for s in v["smiles"]]
    tpsa = np.array([rdMolDescriptors.CalcTPSA(m) for m in mols])
    hbd = np.array([Lipinski.NumHDonors(m) for m in mols], float)
    mw = np.array([Descriptors.MolWt(m) for m in mols])
    y = v["y"].to_numpy(int)
    g = v["scaffold"].to_numpy()
    p_old = v["p_old"].to_numpy(float)
    sc = {"TPSA+HBD": -(zs(tpsa) + zs(hbd)), "TPSA": -tpsa, "HBD": -hbd, "MW": -mw}
    res = {k: auc_safe(y, s) for k, s in sc.items()}
    print(f"V: {len(v)} compounds ({int(y.sum())} BBB+); old project model AUC {auc_safe(y, p_old):.3f}")
    for k, au in res.items():
        print(f"   {k:9s} AUC {au:.3f}")
    rule = (tpsa <= 90) & (hbd <= 3)
    sens, spec = float(rule[y == 1].mean()), float((~rule[y == 0]).mean())
    dm, lo, hi = boot_diff(y, sc["TPSA+HBD"], p_old, g, a.n_boot, np.random.default_rng(SEED))
    d1, d2, d3 = res["TPSA+HBD"] >= 0.75, (dm >= 0.02 and lo > 0), sens >= 0.85
    print(f"D1 AUC(TPSA+HBD) {res['TPSA+HBD']:.3f} (needs >= 0.75): {d1}")
    print(f"D2 TPSA+HBD - old {dm:+.3f} [{lo:+.3f}, {hi:+.3f}] (needs >= +0.02 and lower bound > 0): {d2}")
    print(f"D3 rule TPSA <= 90 and HBD <= 3: sensitivity {sens:.3f} (needs >= 0.85): {d3}; specificity {spec:.3f} (descriptive)")
    if "max_sim_martins" in v:
        low = v["max_sim_martins"].to_numpy(float) < 0.50
        print(f"   descriptive TPSA+HBD AUC: similarity to Martins < 0.50 (n {int(low.sum())}) {auc_safe(y[low], sc['TPSA+HBD'][low]):.3f}; >= 0.50 (n {int((~low).sum())}) {auc_safe(y[~low], sc['TPSA+HBD'][~low]):.3f}")
    rd = verdict(d1, d2)
    print(f"\nREADING (as declared): {rd}")
    open("reports/e149_result.json", "w").write(json.dumps(dict(reading=rd, auc=res, diff=[dm, lo, hi], sens=sens, spec=spec, gates=dict(D1=d1, D2=d2, D3=d3)), default=float))


if __name__ == "__main__":
    main()
