#!/usr/bin/env python
"""
E50: do the 'failed confirmation' primary hits (G-B, 384) help C2 as hard negatives? (declared before the real run; one new fork)
G-B = compounds active in the primary screen (AID 2239) that the confirmatory flux assay (AID 2287) did NOT reproduce. They are excluded from the benchmark today. They are exactly the
non-reproducible look-alikes a screen produces, so labelling them 0 could teach C2 to tell a reproducible hit from an artefact-like one.
Variants (C2 settings, dev rows only, 5 grouped dev folds, G-B rows assigned to the same 5 folds by scaffold so a scaffold never sits in train and test):
  BASE  plain C2.   GB  C2 plus the G-B rows of the other folds as extra negatives.
Metrics (out-of-fold, pooled): (1) dev AUC (all positives vs all negatives); (2) 'artefact discrimination' AUC = dev positives vs held-out G-B compounds (does the model rank reproducible hits above
non-reproducible ones?); (3) G-C AUC (46 novel openers vs 2,420 ZINC decoys), models fit on all dev rows (+ all G-B for GB). Paired bootstrap CIs: (1) over dev clusters, (2) over dev clusters and G-B scaffolds.
Acceptance (all required, declared now): (a) GB - BASE on artefact discrimination >= +0.03 with CI above 0; (b) GB - BASE on dev AUC >= -0.01 (point estimate); (c) GB - BASE on G-C >= -0.03 (a guard; G-C is noisy).
ACCEPT means 'candidate worth a fresh test', not an adopted model. Otherwise rejected and plain C2 stays. Counted as one fork.
Usage: python scripts/gb_hard_negatives.py [--workers 4] [--n-boot 1000] [--quick]      (about 12 min)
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


def boot_auc_diff(pos_a, pos_b, gb_a, gb_b, pos_cl, gb_cl, n_boot, rng):
    """Paired bootstrap of AUC(pos vs gb) for variants a and b; resamples positive clusters and G-B scaffolds."""
    up, ug = np.unique(pos_cl), np.unique(gb_cl)
    ip = {c: np.where(pos_cl == c)[0] for c in up}
    ig = {c: np.where(gb_cl == c)[0] for c in ug}
    out = []
    for _ in range(n_boot):
        p = np.concatenate([ip[c] for c in rng.choice(up, len(up))])
        g = np.concatenate([ig[c] for c in rng.choice(ug, len(ug))])
        yy = np.r_[np.ones(len(p)), np.zeros(len(g))]
        out.append(roc_auc_score(yy, np.r_[pos_b[p], gb_b[g]]) - roc_auc_score(yy, np.r_[pos_a[p], gb_a[g]]))
    o = np.array(out)
    return float(o.mean()), float(np.percentile(o, 2.5)), float(np.percentile(o, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ensure_directories()
    P, R = DIRS["processed"], DIRS["reports"]
    par = dict(json.loads((R / "hts_final_candidate.json").read_text())["params"])
    if a.quick:
        par["iters"] = min(par["iters"], 30)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    sp = pd.read_csv(P / "hts_split.csv")
    dev = sp[sp["split"] == "dev"].reset_index(drop=True)
    y = dev["label"].to_numpy().astype(int)
    fold = dev["dev_fold"].to_numpy().astype(int)
    dcl = dev["cluster"].to_numpy()
    counts, desc = dev_features(dev, a.workers)
    keep = np.where((counts > 0).sum(axis=0) >= 10)[0]
    X = matrix(counts, desc, keep)

    ex = pd.read_csv(P / "hts_excluded.csv")
    ex = ex[ex["excluded"] == "failed_confirmation"].reset_index(drop=True)
    ex = ex[[isinstance(s, str) and Chem.MolFromSmiles(s) is not None for s in ex["smiles_std"]]].reset_index(drop=True)
    gscaf = np.array([scaffold(s) or f"acyc{i}" for i, s in enumerate(ex["smiles_std"])])
    sid = pd.factorize(gscaf)[0]
    perm = np.random.default_rng(SEED).permutation(sid.max() + 1)
    gfold = perm[sid] % 5
    gc_, gd_ = compute_features(list(ex["smiles_std"]), a.workers)
    XG = matrix(gc_, gd_, keep)
    print(f"dev {len(dev)} rows ({int(y.sum())} positives); G-B {len(ex)} failed-confirmation compounds in {len(set(gscaf))} scaffolds")

    oof = {"BASE": np.zeros(len(dev)), "GB": np.zeros(len(dev))}
    gbo = {"BASE": np.zeros(len(ex)), "GB": np.zeros(len(ex))}
    for f in range(5):
        tr, te = fold != f, fold == f
        gtr, gte = gfold != f, gfold == f
        mb = fit(X[tr], y[tr], par)
        oof["BASE"][te] = mb.predict_proba(X[te])[:, 1]
        gbo["BASE"][gte] = mb.predict_proba(XG[gte])[:, 1]
        Xa, ya = np.vstack([X[tr], XG[gtr]]), np.r_[y[tr], np.zeros(int(gtr.sum()), int)]
        mg = fit(Xa, ya, par)
        oof["GB"][te] = mg.predict_proba(X[te])[:, 1]
        gbo["GB"][gte] = mg.predict_proba(XG[gte])[:, 1]
        print(f"  fold {f} done [{(time.time() - t0) / 60:.1f} min]")

    pos = np.where(y == 1)[0]
    res = {}
    for k in oof:
        res[k] = {"dev": roc_auc_score(y, oof[k]),
                  "artefact": roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(ex))], np.r_[oof[k][pos], gbo[k]])}
    # G-C
    bm = pd.read_csv(P / "kv7_benchmark_compounds.csv")
    bm = bm[bm["class"] == "opener_potent"].reset_index(drop=True)
    bm = bm[[isinstance(s, str) and Chem.MolFromSmiles(s) is not None for s in bm["smiles"]]].reset_index(drop=True)
    pos_fps = [GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in sp.loc[sp["label"] == 1, "smiles_std"] if Chem.MolFromSmiles(s) is not None]
    hts_scaf = {scaffold(s) for s in sp["smiles_std"]}
    sim = np.array([max(DataStructs.BulkTanimotoSimilarity(GEN.GetFingerprint(Chem.MolFromSmiles(s)), pos_fps)) for s in bm["smiles"]])
    novel = bm[(sim < NOVEL_SIM) & np.array([scaffold(s) not in hts_scaf for s in bm["smiles"]])].reset_index(drop=True)
    dcy = pd.read_csv(P / "kv7_decoys.csv")
    dcy = dcy[[Chem.MolFromSmiles(s) is not None for s in dcy["smiles" if "smiles" in dcy else "smiles_std"]]].reset_index(drop=True)
    pc_, pd_ = compute_features(list(novel["smiles"]), a.workers)
    zc_, zd_ = compute_features(list(dcy["smiles" if "smiles" in dcy else "smiles_std"]), a.workers)
    Xp, Xz = matrix(pc_, pd_, keep), matrix(zc_, zd_, keep)
    m_b = fit(X, y, par)
    m_g = fit(np.vstack([X, XG]), np.r_[y, np.zeros(len(ex), int)], par)
    res["BASE"]["gc"] = float(percentile_among(m_b.predict_proba(Xp)[:, 1], m_b.predict_proba(Xz)[:, 1]).mean())
    res["GB"]["gc"] = float(percentile_among(m_g.predict_proba(Xp)[:, 1], m_g.predict_proba(Xz)[:, 1]).mean())

    # bootstrap: artefact discrimination (positives vs G-B) and dev AUC
    d_art = boot_auc_diff(oof["BASE"][pos], oof["GB"][pos], gbo["BASE"], gbo["GB"], dcl[pos], gscaf, a.n_boot, rng)
    uc = np.unique(dcl)
    idx = {c: np.where(dcl == c)[0] for c in uc}
    dd = []
    for _ in range(a.n_boot):
        ii = np.concatenate([idx[c] for c in rng.choice(uc, len(uc))])
        dd.append(roc_auc_score(y[ii], oof["GB"][ii]) - roc_auc_score(y[ii], oof["BASE"][ii]))
    d_dev = (float(np.mean(dd)), float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5)))

    print("\n== Results ==")
    print(f"{'':6s}{'dev AUC':>10s}{'positives vs G-B':>19s}{'G-C':>8s}")
    for k in ("BASE", "GB"):
        print(f"{k:6s}{res[k]['dev']:10.4f}{res[k]['artefact']:19.4f}{res[k]['gc']:8.3f}")
    print(f"GB - BASE: artefact discrimination {d_art[0]:+.4f} [{d_art[1]:+.4f}, {d_art[2]:+.4f}];  dev AUC {d_dev[0]:+.4f} [{d_dev[1]:+.4f}, {d_dev[2]:+.4f}];  G-C {res['GB']['gc'] - res['BASE']['gc']:+.3f} (point)")
    ok_a = d_art[0] >= 0.03 and d_art[1] > 0
    ok_b = res["GB"]["dev"] - res["BASE"]["dev"] >= -0.01
    ok_c = res["GB"]["gc"] - res["BASE"]["gc"] >= -0.03
    print("\n== PRE-DECLARED VERDICT ==")
    print(f"(a) artefact discrimination gain {'PASS' if ok_a else 'FAIL'}; (b) dev AUC not worse by > 0.01 {'PASS' if ok_b else 'FAIL'}; (c) G-C guard {'PASS' if ok_c else 'FAIL'}")
    verdict = "ACCEPT as a candidate for a fresh test (not adopted)" if (ok_a and ok_b and ok_c) else "REJECT: plain C2 stays"
    print(verdict)
    (R / "gb_hard_negatives.json").write_text(json.dumps({"res": res, "artefact_diff": d_art, "dev_diff": d_dev, "verdict": verdict, "quick": a.quick}, indent=2))
    print("Saved reports/gb_hard_negatives.json")


if __name__ == "__main__":
    main()
