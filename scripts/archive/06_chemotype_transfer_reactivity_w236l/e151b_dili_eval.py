#!/usr/bin/env python
"""
E151 step B (declared in docs/experiment_log.md BEFORE it is run). Run in the kcnq2_project env after steps A and C:
    python scripts\\e151b_dili_eval.py
Fresh set F = drugs with a DILIst label (1/0) whose structure is NOT in the TDC DILI training file (both the old project DILI model and ADMET-AI were trained on it). USABLE only if F >= 200 drugs with >= 60 per class, else NO VERDICT.
Predictors: old project DILI model (models/admet/DILI.joblib, E28) and ADMET-AI DILI (from step C, if present). Baselines (descriptors, best of them on F is used, which is conservative): Crippen logP, MW, TPSA, aromatic ring count.
Gates per predictor (none moved): M1 AUC on F >= 0.70 with scaffold-group bootstrap 95 % lower bound > 0.60; M2 AUC - best baseline >= +0.03 with paired bootstrap lower bound > 0. Verdict: USABLE AS A SHOWN PREDICTOR (M1 and M2) / NOT USABLE.
Electrophile flag (E137's 14-SMARTS list, imported unchanged): E1 among F, drugs flagged vs unflagged: DILI-positive rate difference >= +0.10 with Fisher p < 0.05 and >= 15 flagged drugs -> FLAG SUPPORTED AS CAUTION; enough flagged but not met -> NOT SUPPORTED; < 15 flagged -> CANNOT BE RESOLVED.
Descriptive: stricter DILIrank 2.0 labels (vMost vs vNo, Ambiguous and Less excluded) AUC per predictor on F; drugs labelled 'New' in DILIrank 2.0 (approved 2010-2021).
Predictions: old model M1 ~35 %, M2 ~15 %; ADMET-AI M1 ~35 %, M2 ~15 %; E1 SUPPORTED ~25 %, NOT SUPPORTED ~55 %, CANNOT ~20 %.
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
from scipy.stats import fisher_exact
from sklearn.metrics import roc_auc_score

from admet_common import featurize, scaffold, tree_matrix
from common import PROJECT_DIR
from e137_electrophile_flag import flags

SEED = 2026
MIN_F, MIN_CLASS = 200, 60


def auc_safe(y, p):
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def boot(y, p, groups, n_boot, rng, q=None):
    ug = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in ug}
    a, d = [], []
    for _ in range(n_boot):
        ii = np.concatenate([idx_by[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        if y[ii].min() == y[ii].max():
            continue
        a.append(roc_auc_score(y[ii], p[ii]))
        if q is not None:
            d.append(a[-1] - roc_auc_score(y[ii], q[ii]))
    return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)), (float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))) if q is not None else None)


def verdict(m1, m2):
    return "USABLE AS A SHOWN PREDICTOR" if (m1 and m2) else "NOT USABLE"


def e1_reading(n_flag, rate_f, rate_u, p):
    if n_flag < 15:
        return "CANNOT BE RESOLVED"
    return "FLAG SUPPORTED AS CAUTION" if (rate_f - rate_u >= 0.10 and p < 0.05) else "NOT SUPPORTED"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drugs", default=str(PROJECT_DIR / "reports" / "e151_dili_drugs.csv"))
    ap.add_argument("--admet-ai", default=str(PROJECT_DIR / "reports" / "e151_admet_ai_dili.csv"))
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    d = pd.read_csv(a.drugs)
    F = d[(~d["in_tdc"]) & d["dilist"].isin([0, 1])].reset_index(drop=True)
    y = F["dilist"].to_numpy(int)
    print(f"drugs {len(d)}; fresh (not in TDC DILI) with a DILIst label: {len(F)} ({int(y.sum())} positive)")
    if len(F) < MIN_F or y.sum() < MIN_CLASS or (len(y) - y.sum()) < MIN_CLASS:
        raise SystemExit("F is NOT USABLE under the declared minimums; no verdict.")
    mols = [Chem.MolFromSmiles(s) for s in F["smiles"]]
    grp = np.array([scaffold(m) or f"acyclic_{i}" for i, m in enumerate(mols)])
    base = {"logP": np.array([Crippen.MolLogP(m) for m in mols]), "MW": np.array([Descriptors.MolWt(m) for m in mols]),
            "TPSA": np.array([rdMolDescriptors.CalcTPSA(m) for m in mols]), "aromatic rings": np.array([rdMolDescriptors.CalcNumAromaticRings(m) for m in mols], float)}
    bauc = {k: auc_safe(y, v) for k, v in base.items()}
    # a descriptor may be negatively related; take the better orientation (conservative for the models)
    bsc = {k: (v if bauc[k] >= 0.5 else -v) for k, v in base.items()}
    bauc = {k: max(a_, 1 - a_) for k, a_ in bauc.items()}
    kbest = max(bauc, key=bauc.get)
    print("baselines (AUC, better orientation): " + ", ".join(f"{k} {v:.3f}" for k, v in bauc.items()) + f"; best = {kbest}")
    preds = {}
    old_path = PROJECT_DIR / "models" / "admet" / "DILI.joblib"
    if old_path.exists():
        old = joblib.load(old_path)
        c, de, _ = featurize(mols)
        preds["old project DILI model (E28)"] = old["model"].predict_proba(tree_matrix(c, de, old["keep"]))[:, 1]
    else:
        print(f"old model {old_path} not found: skipped")
    if pd.io.common.file_exists(a.admet_ai):
        ai = pd.read_csv(a.admet_ai).drop_duplicates("key").set_index("key")["p"]
        preds["ADMET-AI DILI"] = F["key"].map(ai).to_numpy(float)
    else:
        print("ADMET-AI file not found: skipped (run step C)")
    rng = np.random.default_rng(SEED)
    res = {}
    for name, p in preds.items():
        ok = ~np.isnan(p)
        au = auc_safe(y[ok], p[ok])
        lo, hi, dd = boot(y[ok], p[ok], grp[ok], a.n_boot, rng, bsc[kbest][ok])
        m1, m2 = (au >= 0.70 and lo > 0.60), (dd[0] >= 0.03 and dd[1] > 0)
        ys = F["rank_class"].astype(str).str.lower()
        sm = ok & ys.isin(["vmost-dili-concern", "vno-dili-concern"]).to_numpy()
        au_s = auc_safe((ys[sm] == "vmost-dili-concern").astype(int).to_numpy(), p[sm]) if sm.sum() > 20 else float("nan")
        res[name] = dict(auc=au, lo=lo, hi=hi, vs_base=dd, M1=bool(m1), M2=bool(m2), verdict=verdict(m1, m2), auc_strict=au_s, n=int(ok.sum()))
        print(f"\n{name}: n {int(ok.sum())}  AUC {au:.3f} [{lo:.3f}, {hi:.3f}]  (M1 needs >= 0.70 and lower bound > 0.60): {m1}")
        print(f"   minus best baseline ({kbest}) {dd[0]:+.3f} [{dd[1]:+.3f}, {dd[2]:+.3f}] (M2 needs >= +0.03, lb > 0): {m2}   -> {verdict(m1, m2)}")
        print(f"   descriptive: stricter labels (vMost vs vNo) AUC {au_s:.3f}")
    fl = np.array([bool(flags(s)) for s in F["smiles"]])
    nf = int(fl.sum())
    rf, ru = (float(y[fl].mean()) if nf else float("nan")), float(y[~fl].mean())
    p = float(fisher_exact([[int(y[fl].sum()), int(nf - y[fl].sum())], [int(y[~fl].sum()), int((~fl).sum() - y[~fl].sum())]])[1]) if nf else float("nan")
    e1 = e1_reading(nf, rf, ru, p)
    print(f"\nE1 electrophile flag: flagged {nf} drugs, DILI-positive rate {rf:.2f} vs {ru:.2f} unflagged (difference {rf - ru:+.2f}, Fisher p {p:.3g}) -> {e1}")
    (PROJECT_DIR / "reports" / "e151_result.json").write_text(json.dumps(dict(n_fresh=len(F), baselines=bauc, best_baseline=kbest, predictors=res, e1=dict(n_flagged=nf, rate_flagged=rf, rate_unflagged=ru, p=p, reading=e1)), default=float))


if __name__ == "__main__":
    main()
