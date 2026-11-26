#!/usr/bin/env python
"""
E162 (declared in docs/experiment_log.md BEFORE it is run): does multi-task information from the counter-screen labels help? (user item 7.) Related tests already done and not repeated: E95 (dropping or relabelling the 189 parental-active positives: artefact separation +0.01, within-series AUC -0.016 to -0.021) and the pore-site model of E19/E20 (training on W236L-inactive positives did not help). What was NOT tried: using the counter-screen outcomes as AUXILIARY TASKS whose predictions feed the main model, so that no positive is dropped or relabelled.
Design (gradient-boosted trees have no native multi-task mode, so stacking is used): auxiliary tasks T1 = parental activity (AID 2282 active vs inactive, among dev compounds tested in it) and T2 = W236L retention (AID 2558 active vs inactive, among dev compounds tested in it). Each task has its own model of the same recipe (fit() with the frozen parameters) trained on the labelled dev compounds only; its probability is added as an extra column to the main model's inputs. To avoid leakage, inside each main fold the aux column of the TRAINING rows is out-of-fold from an inner 5-fold group split of the training rows, and the aux column of the test rows comes from a model fitted on all labelled training rows. Arms: BASE (frozen C2 recipe on the dev HTS features) and MT (same recipe + the two aux columns), both scored out of fold, 5-fold group cross-validation on the dev cluster column, 3 random group-fold assignments (seeds 2026, 2039, 2052 = SEED + 13 k).
Measures: (a) dev HTS out-of-fold AUC (all dev compounds); (b) artefact separation: AUC of the main score for confirmed-clean positives (label 1, AID 2287 active, AID 2282 not active) vs parental-active positives (label 1, AID 2282 active), the E93/E95 'P vs H_art' contrast.
Gates (fixed now): COST if (a) MT - BASE, mean over the 3 assignments, < -0.01. HELPS RANKING if (a) mean >= +0.01 and > 0 in all 3 assignments. HELPS ARTEFACT SEPARATION if (b) mean MT - BASE >= +0.03 with a cluster-bootstrap (over dev groups, 1,000) lower bound > 0 on the assignment-averaged scores. Reading: MULTI-TASK HELPS (HELPS RANKING or HELPS ARTEFACT SEPARATION, and not COST) / NO GAIN / COSTS.
Predictions: NO GAIN ~75 %; HELPS ~15 % (most likely artefact separation); COSTS ~10 %. Reason: E95 and the pore-site model gave nothing; the aux labels exist only for compounds that were retested (mostly primary actives), so the aux models learn within-active distinctions that earlier tests already found uninformative.
Limits: aux labels cover ~1,200 compounds (1,193 in 2282, 940 in 2558), all selected primary actives; stacking, not a joint network; the transfer arm (W with aux columns) is not tested here and would need its own declaration; same dev data as the model, so (b) is a within-screen property; nothing is adopted.
Usage: python scripts\\e162_aux_stack_multitask.py [--workers 8] [--n-boot 1000] [--quick]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from chembl_variant_eval import addcol
from e130_strength_recovery import setup
from transfer_chembl_test import SEED, dev_features, fit, matrix


def make_folds(groups, seed, k=5):
    ug = np.unique(groups)
    rg = np.random.default_rng(seed)
    gfold = dict(zip(rg.permutation(ug), np.arange(len(ug)) % k))
    return np.array([gfold[g] for g in groups])


def aux_column(X, tr, te, lab, par, groups, k_inner=5, seed=0):
    """aux probability for the training rows (inner out-of-fold) and the test rows (fit on all labelled training rows); lab: 1/0 labelled, -1 unlabelled"""
    col_tr = np.zeros(len(tr))
    fi = make_folds(groups[tr], seed, k_inner)
    for f in range(k_inner):
        itr, ite = tr[fi != f], np.where(fi == f)[0]
        L = itr[lab[itr] >= 0]
        if len(L) < 20 or len(set(lab[L])) < 2:
            col_tr[ite] = 0.5
            continue
        col_tr[ite] = fit(X[L], lab[L], par).predict_proba(X[tr[ite]])[:, 1]
    L = tr[lab[tr] >= 0]
    col_te = fit(X[L], lab[L], par).predict_proba(X[te])[:, 1] if len(L) >= 20 and len(set(lab[L])) == 2 else np.full(len(te), 0.5)
    return col_tr, col_te


def reading(cost, helps_rank, helps_art):
    if cost:
        return "COSTS"
    return "MULTI-TASK HELPS" if (helps_rank or helps_art) else "NO GAIN"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    R, raw, smi_col, dev, devcids, devset, par = setup(a.workers, a.quick)
    y = dev["label"].to_numpy().astype(int)
    m82 = dict(zip(raw["cid"], raw["r82"]))
    m58 = dict(zip(raw["cid"], raw["r58"]))
    m87 = dict(zip(raw["cid"], raw["r87"]))
    r82, r58, r87 = (dev["cid"].map(m).to_numpy(object) for m in (m82, m58, m87))
    lab1 = np.array([1 if v == "active" else 0 if v == "inactive" else -1 for v in r82])
    lab2 = np.array([1 if v == "active" else 0 if v == "inactive" else -1 for v in r58])
    print(f"dev {len(dev)}: positives {int(y.sum())}; aux T1 (parental) labelled {int((lab1 >= 0).sum())} (active {int((lab1 == 1).sum())}); aux T2 (W236L) labelled {int((lab2 >= 0).sum())} (active {int((lab2 == 1).sum())})")
    clean = (y == 1) & (np.array([v == "active" for v in r87])) & (lab1 == 0)
    art = (y == 1) & (lab1 == 1)
    print(f"artefact-separation contrast: confirmed-clean positives {int(clean.sum())} vs parental-active positives {int(art.sum())}")
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)
    gcol = [x for x in dev.columns if "cluster" in x.lower()]
    groups = pd.factorize(dev[gcol[0]])[0] if gcol else pd.factorize(dev["smiles_std"])[0]
    seeds = [SEED + 13 * k for k in range(3)]
    oof = {"BASE": [], "MT": []}
    for si, sd in enumerate(seeds):
        fo = make_folds(groups, sd)
        ob, om = np.zeros(len(y)), np.zeros(len(y))
        for f in range(5):
            te, tr = np.where(fo == f)[0], np.where(fo != f)[0]
            ob[te] = fit(X[tr], y[tr], par).predict_proba(X[te])[:, 1]
            c1tr, c1te = aux_column(X, tr, te, lab1, par, groups, seed=sd + 1)
            c2tr, c2te = aux_column(X, tr, te, lab2, par, groups, seed=sd + 2)
            Xtr = addcol(addcol(X[tr], c1tr), c2tr)
            Xte = addcol(addcol(X[te], c1te), c2te)
            om[te] = fit(Xtr, y[tr], par).predict_proba(Xte)[:, 1]
            print(f"  assignment {si} fold {f} done", flush=True)
        oof["BASE"].append(ob)
        oof["MT"].append(om)
        print(f"assignment {si}: AUC BASE {roc_auc_score(y, ob):.4f}  MT {roc_auc_score(y, om):.4f}", flush=True)
    sel = clean | art
    ysel = art[sel].astype(int)
    a_d, b_d = [], []
    for k in range(3):
        a_d.append(roc_auc_score(y, oof["MT"][k]) - roc_auc_score(y, oof["BASE"][k]))
        b_d.append(roc_auc_score(ysel == 0, oof["MT"][k][sel]) - roc_auc_score(ysel == 0, oof["BASE"][k][sel]))
    cost = float(np.mean(a_d)) < -0.01
    helps_rank = float(np.mean(a_d)) >= 0.01 and all(d > 0 for d in a_d)
    print("\n(a) overall dev AUC MT - BASE per assignment: " + ", ".join(f"{d:+.4f}" for d in a_d) + f"; mean {np.mean(a_d):+.4f}")
    print("(b) clean-P vs parental-active-P AUC MT - BASE per assignment: " + ", ".join(f"{d:+.4f}" for d in b_d) + f"; mean {np.mean(b_d):+.4f}")
    avg = {k: np.mean(oof[k], axis=0) for k in oof}
    gs = groups[sel]
    ug = np.unique(gs)
    mem = {g: np.where(gs == g)[0] for g in ug}
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(a.n_boot):
        ii = np.concatenate([mem[g] for g in rng.choice(ug, len(ug), replace=True)])
        yy = ysel[ii] == 0
        if 0 < yy.sum() < len(yy):
            bs.append(roc_auc_score(yy, avg["MT"][sel][ii]) - roc_auc_score(yy, avg["BASE"][sel][ii]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    helps_art = float(np.mean(b_d)) >= 0.03 and lo > 0
    print(f"(b) assignment-averaged scores, cluster bootstrap: [{lo:+.3f}, {hi:+.3f}] (needs mean >= +0.03 and lower bound > 0)")
    rd = reading(cost, helps_rank, helps_art)
    print(f"\nREADING (as declared): {rd} (COST {cost}, HELPS RANKING {helps_rank}, HELPS ARTEFACT SEPARATION {helps_art})")
    (R / "e162_result.json").write_text(json.dumps(dict(reading=rd, a=a_d, b=b_d, ci=[float(lo), float(hi)]), default=float))


if __name__ == "__main__":
    main()
