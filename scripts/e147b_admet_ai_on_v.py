#!/usr/bin/env python
"""
E147 step B (declared in docs/experiment_log.md BEFORE it is run). STANDALONE; run in the 'admet' environment after step A:
    python scripts\\e147b_admet_ai_on_v.py --v reports\\e147_v_set.csv
ADMET-AI BBB_Martins probability on the E42 fresh set V. Gates (none moved): G2 AUC >= 0.85; G3 AUC(ADMET-AI) - AUC(old project model) >= +0.02 with paired scaffold-group bootstrap 95 % CI above 0; G4 sensitivity at p >= 0.5 >= 0.85; G5 AUC in the stratum max Tanimoto to BBB_Martins < 0.50 >= 0.80 (n >= 150, else not evaluated). Readings: ACCEPT / BETTER THAN OLD, NOT ACCEPTED / NOT BETTER THAN OLD.
Predictions: G2 ~25 %, G3 ~40 %, G4 ~30 %, G5 ~20 %; ACCEPT ~7 %, BETTER NOT ACCEPTED ~33 %, NOT BETTER ~60 %. Descriptive: specificity, AUC by quality group and by similarity stratum, comparison with the E42 retrain (0.807, unpaired).
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SEED = 2026
MIN_STRATUM = 150


def auc_safe(y, p):
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def boot_diff(y, p_a, p_b, groups, n_boot, rng):
    ug = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in ug}
    d = []
    for _ in range(n_boot):
        ii = np.concatenate([idx_by[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        if y[ii].min() == y[ii].max():
            continue
        d.append(roc_auc_score(y[ii], p_a[ii]) - roc_auc_score(y[ii], p_b[ii]))
    d = np.array(d)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def verdict(g2, g3, g4, g5):
    if g2 and g3 and g4 and g5:
        return "ACCEPT"
    return "BETTER THAN OLD, NOT ACCEPTED" if g3 else "NOT BETTER THAN OLD"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--v", default="reports/e147_v_set.csv")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    v = pd.read_csv(a.v)
    try:
        from admet_ai import ADMETModel
        model = ADMETModel()
        pred = model.predict(smiles=list(v["smiles"]))
    except Exception as e:  # noqa
        raise SystemExit(f"PREFLIGHT FAILED: {type(e).__name__}: {e}. Send this message; do not run further.")
    col = "BBB_Martins" if "BBB_Martins" in pred.columns else [c for c in pred.columns if "BBB" in c and "percentile" not in c][0]
    p = pred[col].to_numpy(float)
    y = v["y"].to_numpy(int)
    g = v["scaffold"].to_numpy()
    auc, auc_old = auc_safe(y, p), auc_safe(y, v["p_old"])
    sens, spec = float((p[y == 1] >= 0.5).mean()), float((p[y == 0] < 0.5).mean())
    dm, lo, hi = boot_diff(y, p, v["p_old"].to_numpy(float), g, a.n_boot, np.random.default_rng(SEED))
    low = v["max_sim_martins"].to_numpy(float) < 0.50
    n_low = int(low.sum())
    auc_low = auc_safe(y[low], p[low]) if n_low else float("nan")
    g2, g3, g4 = auc >= 0.85, (dm >= 0.02 and lo > 0), sens >= 0.85
    g5 = (n_low >= MIN_STRATUM and auc_low >= 0.80)
    print(f"V: {len(v)} compounds ({int(y.sum())} BBB+); endpoint column {col}")
    print(f"G2 ADMET-AI AUC on V {auc:.3f} (needs >= 0.85): {g2}   [old project model {auc_old:.3f}; E42 retrain 0.807, unpaired]")
    print(f"G3 ADMET-AI - old {dm:+.3f} [{lo:+.3f}, {hi:+.3f}] (needs >= +0.02 and lower bound > 0): {g3}")
    print(f"G4 sensitivity at 0.5 {sens:.3f} (needs >= 0.85): {g4}; specificity {spec:.3f} (descriptive)")
    print(f"G5 stratum max sim to Martins < 0.50: n {n_low}, AUC {auc_low:.3f} (needs n >= {MIN_STRATUM} and AUC >= 0.80): {g5}" + ("" if n_low >= MIN_STRATUM else "  [not evaluated: stratum too small]"))
    for lab, m in (("sim >= 0.50", ~low),):
        print(f"   descriptive stratum {lab}: n {int(m.sum())}, AUC {auc_safe(y[m], p[m]):.3f}")
    print("   descriptive AUC by B3DB quality group: " + ", ".join(f"{q} {auc_safe(y[(v.group_q == q).to_numpy()], p[(v.group_q == q).to_numpy()]):.3f} (n={(v.group_q == q).sum()})" for q in sorted(v.group_q.dropna().unique()) if len(set(y[(v.group_q == q).to_numpy()])) == 2))
    rd = verdict(g2, g3, g4, g5)
    print(f"\nREADING (as declared): {rd}")
    open("reports/e147_result.json", "w").write(json.dumps(dict(reading=rd, auc=auc, auc_old=auc_old, diff=[dm, lo, hi], sens=sens, spec=spec, auc_low=auc_low, n_low=n_low, gates=dict(G2=g2, G3=g3, G4=g4, G5=g5)), default=float))
