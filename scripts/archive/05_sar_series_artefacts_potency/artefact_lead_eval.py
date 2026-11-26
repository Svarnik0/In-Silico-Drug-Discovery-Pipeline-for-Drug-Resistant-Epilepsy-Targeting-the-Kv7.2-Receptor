#!/usr/bin/env python
"""
E106: does the E102 part-4 lead replicate? The dev-trained structure model of the artefact (logistic, C 0.1, log1p Morgan counts, trained on the dev retested hits) reached P vs H_art AUC 0.602 on the non-dev pool. Declared in docs/experiment_log.md BEFORE it is run. No Angelini data, nothing from the locked split beyond what E102 used.
Pool: unique structures of P and H_art from reports/e78_pubchem_groups.csv (as E102 part 4); dev / non-dev by CID in hts_split.csv. Label: H_art = 1 (the model scores artefact-likeness; AUC > 0.5 = it ranks artefacts above clean openers).
  R0  reproduction (descriptive): forward AUC on the e78_scores rows as E102 (0.602) and on the unique non-dev structures.
  R1  reverse direction: train on the non-dev structures, test on the dev structures.   Gate: AUC >= 0.55, cluster-bootstrap lower bound > 0.50.
  R2  within-dev out-of-fold (Butina-0.50 grouped 5 folds x 5 repeats).               Gate: AUC >= 0.55, lower bound > 0.50.
  R3  label-permutation null for the forward AUC (dev labels shuffled, retrained, tested on non-dev).  Gate: p <= 0.05 (one-sided).
  R4  forward AUC restricted to non-dev compounds with max Tanimoto < 0.50 to every dev training compound.  Gate: AUC >= 0.55, lower bound > 0.50.
  R5  beyond properties: forward structure AUC minus a property-logistic trained on the same dev compounds (floored at 0.5).  Gate: >= +0.03, lower bound > 0.
  Descriptive: dev-vs-non-dev shift within each class (can a model tell the sources apart?).
Reading: REPLICATED = R1 and R2 and R3 and R4; STRUCTURE-SPECIFIC = additionally R5.
Usage: python scripts/artefact_lead_eval.py [--n-boot 2000] [--n-perm 500]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator as G
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from analog_ranking_suite import counts_fp
from artefact_alternatives_eval import auc, cl_auc_boot, load_pool
from artefact_rules_eval import butina_labels
from common import DIRS, ensure_directories
from gc_v2_decoys import props
from transfer_chembl_test import SEED

MG = G.GetMorganGenerator(radius=2, fpSize=2048)
AUC_G, INC_G, P_G = 0.55, 0.03, 0.05


def fit(X, y):
    return LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(X, y)


def grouped_oof(X, y, lab, rng, reps=5, k=5):
    ids = np.unique(lab)
    acc = np.zeros(len(y))
    for _ in range(reps):
        fold_of = dict(zip(rng.permutation(ids), np.arange(len(ids)) % k))
        f = np.array([fold_of[c] for c in lab])
        o = np.zeros(len(y))
        for j in range(k):
            tr, te = f != j, f == j
            if 0 < y[tr].sum() < tr.sum() and te.any():
                o[te] = fit(X[tr], y[tr]).decision_function(X[te])
        acc += (o - o.mean()) / (o.std() or 1.0)
    return acc / reps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=500)
    a = ap.parse_args()
    ensure_directories()
    P_, R = DIRS["processed"], DIRS["reports"]
    rng = np.random.default_rng(SEED)
    g, y, _ = load_pool(R)
    sp = pd.read_csv(P_ / "hts_split.csv")
    cidc = [c for c in sp.columns if c.lower() in ("cid", "pubchem_cid")]
    devc = set(pd.to_numeric(sp.loc[sp["split"] == "dev", cidc[0]], errors="coerce").dropna().astype(int))
    dev = g["cid"].isin(devc).to_numpy()
    nd = ~dev
    X = np.log1p(counts_fp(list(g["smi"])))
    mols = [Chem.MolFromSmiles(s) for s in g["smi"]]
    print(f"pool: dev P {int((dev & (y == 0)).sum())}, H_art {int((dev & (y == 1)).sum())}; non-dev P {int((nd & (y == 0)).sum())}, H_art {int((nd & (y == 1)).sum())} (unique structures)")
    lab_nd = butina_labels([m for m, f in zip(mols, nd) if f])
    lab_dev = butina_labels([m for m, f in zip(mols, dev) if f])

    # ---- R0 reproduction
    clf = fit(X[dev], y[dev])
    s_nd = clf.decision_function(X[nd])
    A_f = auc(y[nd], s_nd)
    s78 = pd.read_csv(R / "e78_scores.csv")
    s78 = s78[s78["group"].isin(["P", "H_art"])].reset_index(drop=True)
    A78 = auc((s78["group"] == "H_art").to_numpy().astype(int), clf.decision_function(np.log1p(counts_fp(list(s78["smi"])))))
    print(f"\nR0 reproduction (descriptive): forward AUC on the E102 rows (e78_scores, P {int((s78['group'] == 'P').sum())} / H_art {int((s78['group'] == 'H_art').sum())}) {A78:.3f} (E102: 0.602); on unique non-dev structures {A_f:.3f}")
    lo, hi = cl_auc_boot(y[nd], s_nd, lab_nd, a.n_boot, rng)
    print(f"   forward AUC, unique non-dev structures {A_f:.3f} [{lo:.3f}, {hi:.3f}]")

    # ---- R1 reverse
    s_dev = fit(X[nd], y[nd]).decision_function(X[dev])
    A1 = auc(y[dev], s_dev)
    l1, h1 = cl_auc_boot(y[dev], s_dev, lab_dev, a.n_boot, rng)
    r1 = A1 >= AUC_G and l1 > 0.50
    print(f"\nR1 reverse (train non-dev, test dev): AUC {A1:.3f} [{l1:.3f}, {h1:.3f}]  GATE R1: {r1}")

    # ---- R2 within-dev OOF
    o = grouped_oof(X[dev], y[dev], lab_dev, rng)
    A2 = auc(y[dev], o)
    l2, h2 = cl_auc_boot(y[dev], o, lab_dev, a.n_boot, rng)
    r2 = A2 >= AUC_G and l2 > 0.50
    print(f"R2 within-dev grouped OOF: AUC {A2:.3f} [{l2:.3f}, {h2:.3f}]  GATE R2: {r2}")
    o_nd = grouped_oof(X[nd], y[nd], lab_nd, rng)
    print(f"   (descriptive) within-non-dev grouped OOF: AUC {auc(y[nd], o_nd):.3f}")

    # ---- R3 permutation
    null = []
    for _ in range(a.n_perm):
        yp = rng.permutation(y[dev])
        null.append(auc(y[nd], fit(X[dev], yp).decision_function(X[nd])))
    null = np.array(null)
    p3 = float((np.sum(null >= A_f) + 1) / (len(null) + 1))
    r3 = p3 <= P_G
    print(f"R3 permutation null (n {len(null)}): mean {null.mean():.3f}, sd {null.std():.3f}, 97.5 % {np.percentile(null, 97.5):.3f}; observed {A_f:.3f}; p {p3:.4f}  GATE R3: {r3}")

    # ---- R4 near-duplicates
    fps = [MG.GetFingerprint(m) for m in mols]
    dev_fps = [f for f, d in zip(fps, dev) if d]
    nd_idx = np.where(nd)[0]
    mx = np.array([max(DataStructs.BulkTanimotoSimilarity(fps[i], dev_fps)) for i in nd_idx])
    keep = mx < 0.50
    A4 = auc(y[nd][keep], s_nd[keep])
    l4, h4 = cl_auc_boot(y[nd][keep], s_nd[keep], lab_nd[keep], a.n_boot, rng)
    A4b = auc(y[nd][~keep], s_nd[~keep]) if (~keep).sum() > 10 else float("nan")
    r4 = A4 >= AUC_G and l4 > 0.50
    print(f"R4 non-dev compounds with max Tanimoto < 0.50 to dev: n {int(keep.sum())} of {len(keep)}; AUC {A4:.3f} [{l4:.3f}, {h4:.3f}]  GATE R4: {r4}   (descriptive: with a close dev analog, n {int((~keep).sum())}: AUC {A4b:.3f})")

    # ---- R5 beyond properties
    Pm = props(list(g["smi"]))
    sc = StandardScaler().fit(Pm[dev])
    pb = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Pm[dev]), y[dev])
    s_p = pb.decision_function(sc.transform(Pm[nd]))
    Ap = auc(y[nd], s_p)
    ids = np.unique(lab_nd)
    mem = {c: np.where(lab_nd == c)[0] for c in ids}
    inc = []
    for _ in range(a.n_boot):
        ix = np.concatenate([mem[c] for c in rng.choice(ids, len(ids))])
        if 0 < y[nd][ix].sum() < len(ix):
            inc.append(roc_auc_score(y[nd][ix], s_nd[ix]) - max(roc_auc_score(y[nd][ix], s_p[ix]), 0.5))
    l5, h5 = np.percentile(inc, [2.5, 97.5])
    d5 = A_f - max(Ap, 0.5)
    r5 = d5 >= INC_G and l5 > 0
    print(f"R5 properties-only (same training) AUC {Ap:.3f}; structure - max(properties, 0.5) {d5:+.3f} [{l5:+.3f}, {h5:+.3f}]  GATE R5: {r5}")

    # ---- shift (descriptive)
    print("\nDescriptive: can a model tell dev from non-dev compounds within a class? (plain stratified 5-fold, not grouped: inflated by analogs)")
    for nm, cls in (("P", 0), ("H_art", 1)):
        m_ = y == cls
        pr = cross_val_predict(LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"), X[m_], dev[m_].astype(int), cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="decision_function")
        print(f"   {nm}: dev vs non-dev AUC {auc(dev[m_].astype(int), pr):.3f} (n {int(m_.sum())}, dev share {dev[m_].mean():.2f})")

    rep = r1 and r2 and r3 and r4
    print("\n== PRE-DECLARED READING (E106), descriptive; nothing adopted ==")
    print(f"   R1 {r1}  R2 {r2}  R3 {r3}  R4 {r4}  R5 {r5}   -> REPLICATED (R1-R4): {rep};  STRUCTURE-SPECIFIC (also R5): {rep and r5}")
    pd.DataFrame([{"forward": A_f, "reverse": A1, "oof_dev": A2, "perm_p": p3, "lowsim": A4, "props": Ap, "inc_vs_props": d5, "R1": r1, "R2": r2, "R3": r3, "R4": r4, "R5": r5}]).to_csv(R / "e106_summary.csv", index=False)


if __name__ == "__main__":
    main()
