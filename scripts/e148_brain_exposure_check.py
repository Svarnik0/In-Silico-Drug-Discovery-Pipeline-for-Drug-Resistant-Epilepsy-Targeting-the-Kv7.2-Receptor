#!/usr/bin/env python
"""
E148 (declared in docs/experiment_log.md BEFORE it is run): what predicts measured brain exposure in Table S5 (85 compounds with Kp,uu,brain) of the 2025 ABC-transporter paper (Mol Pharm, mp5c01065_si_002.xlsx)?
LOW exposure = Kp,uu,brain < 0.1. Predictors (higher score = lower exposure): TPSA, HBD, MW, HBA, authors' P-gp prob, authors' BCRP prob, their mean, and TPSA+HBD (z-sum). AUC with bootstrap 95 % interval over compounds.
Q1: best simple descriptor AUC >= 0.75. Q2: the authors' efflux probabilities (P-gp, BCRP or mean) beat the best simple descriptor by >= +0.05 with paired bootstrap lower bound > 0.
Readings: EFFLUX MODEL ADDS INFORMATION (Q2) / DESCRIPTORS SUFFICE (Q1 and not Q2) / NEITHER. Predictions: Q1 ~65 %, Q2 ~12 %. Descriptive; nothing adopted.
Usage: python scripts\\e148_brain_exposure_check.py --xlsx path\\mp5c01065_si_002.xlsx
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SEED = 2026


def zs(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-12)


def paired_boot(y, a, b, n_boot, rng):
    n = len(y)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    d = np.array(d)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    d = pd.read_excel(a.xlsx, sheet_name="Table S5", header=2).dropna(subset=["Kp,uu,brain"]).reset_index(drop=True)
    y = (d["Kp,uu,brain"] < 0.1).to_numpy().astype(int)
    print(f"{len(d)} compounds; low exposure (Kp,uu,brain < 0.1): {int(y.sum())}; CNS drugs {int(d['CNS drug'].sum())} (of which low exposure {int(y[d['CNS drug'] == 1].sum())})")
    pr = {"TPSA": d["TPSA"].to_numpy(float), "HBD": d["HBD"].to_numpy(float), "MW": d["MW"].to_numpy(float), "HBA": d["HBA"].to_numpy(float),
          "authors P-gp": d["P-gp Substrate"].to_numpy(float), "authors BCRP": d["BCRP Substrate"].to_numpy(float)}
    pr["authors P-gp+BCRP mean"] = (pr["authors P-gp"] + pr["authors BCRP"]) / 2
    pr["TPSA+HBD (z-sum)"] = zs(pr["TPSA"]) + zs(pr["HBD"])
    rng = np.random.default_rng(SEED)
    res = {}
    for k, v in pr.items():
        au = float(roc_auc_score(y, v))
        bs = []
        for _ in range(a.n_boot):
            i = rng.integers(0, len(y), len(y))
            if y[i].min() != y[i].max():
                bs.append(roc_auc_score(y[i], v[i]))
        res[k] = (au, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
        print(f"   {k:24s} AUC {au:.3f} [{res[k][1]:.3f}, {res[k][2]:.3f}]")
    simple = ["TPSA", "HBD", "MW", "HBA", "TPSA+HBD (z-sum)"]
    efflux = ["authors P-gp", "authors BCRP", "authors P-gp+BCRP mean"]
    best_s = max(simple, key=lambda k: res[k][0])
    best_e = max(efflux, key=lambda k: res[k][0])
    q1 = res[best_s][0] >= 0.75
    dm, lo, hi = paired_boot(y, pr[best_e], pr[best_s], a.n_boot, np.random.default_rng(SEED))
    q2 = (res[best_e][0] - res[best_s][0]) >= 0.05 and lo > 0
    print(f"\nQ1 best simple descriptor {best_s} AUC {res[best_s][0]:.3f} (needs >= 0.75): {q1}")
    print(f"Q2 best efflux probability {best_e} {res[best_e][0]:.3f} minus {best_s} {res[best_s][0]:.3f} = {res[best_e][0] - res[best_s][0]:+.3f}; paired bootstrap mean {dm:+.3f} [{lo:+.3f}, {hi:+.3f}] (needs >= +0.05 and lower bound > 0): {q2}")
    reading = "EFFLUX MODEL ADDS INFORMATION" if q2 else "DESCRIPTORS SUFFICE" if q1 else "NEITHER"
    print(f"\nREADING (as declared): {reading}")
    open("e148_result.json", "w").write(json.dumps(dict(reading=reading, auc=res, q1=q1, q2=q2, paired=[dm, lo, hi]), default=float))


if __name__ == "__main__":
    main()
